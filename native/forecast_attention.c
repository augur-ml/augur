#include "march_ffi.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

enum { HEADS = 8, HEAD_WIDTH = 64, WIDTH = HEADS * HEAD_WIDTH, MAX_TOKENS = 577, MAX_SERIES = 8 };

static march_value fail(const char *message) {
    return march_err(march_str_new((const uint8_t *)message, strlen(message)));
}

static void normalize(float *scores, const float *visible, int stride, int n) {
    float maximum = -INFINITY;
    for (int i = 0; i < n; i++) {
        if (visible[i * stride] > 0 && scores[i] > maximum) maximum = scores[i];
    }
    if (maximum == -INFINITY) {
        /* An entirely masked patch has no distinguished key. */
        for (int i = 0; i < n; i++) scores[i] = 1.0f / (float)n;
        return;
    }
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        scores[i] = visible[i * stride] > 0 ? expf(scores[i] - maximum) : 0.0f;
        sum += scores[i];
    }
    for (int i = 0; i < n; i++) scores[i] /= sum;
}

static void rotate(float *dst, const float *src, const float *cosines, const float *sines, int tokens) {
    for (int t = 0; t < tokens; t++) {
        for (int j = 0; j < HEAD_WIDTH / 2; j++) {
            int idx = t * HEAD_WIDTH + j;
            int right = j + HEAD_WIDTH / 2;
            float a = src[t * WIDTH + j], b = src[t * WIDTH + right];
            float c = cosines[idx], s = sines[idx];
            dst[idx] = a * c - b * s;
            dst[t * HEAD_WIDTH + right] = b * c + a * s;
        }
    }
}

/* Rows are series-major, then token-major. Rotary embeddings apply only to the time axis. */
static int attend_time(float *dst, const float *q, const float *k, const float *v,
                       const float *visible, int series, int tokens) {
    size_t matrix = (size_t)tokens * (size_t)tokens;
    size_t vector = (size_t)tokens * HEAD_WIDTH;
    float *scratch = malloc((matrix + 4 * vector) * sizeof(*scratch));
    if (!scratch) return 0;
    float *scores = scratch, *rot_q = scores + matrix, *rot_k = rot_q + vector;
    float *cosines = rot_k + vector, *sines = cosines + vector;
    for (int j = 0; j < HEAD_WIDTH / 2; j++) {
        float freq = 1.0f / powf(10000.0f, (float)j / (HEAD_WIDTH / 2));
        for (int t = 0; t < tokens; t++) {
            cosines[t * HEAD_WIDTH + j] = cosf((float)t * freq);
            sines[t * HEAD_WIDTH + j] = sinf((float)t * freq);
        }
    }
    for (int s = 0; s < series; s++) {
        for (int head = 0; head < HEADS; head++) {
            int offset = (s * tokens) * WIDTH + head * HEAD_WIDTH;
            rotate(rot_q, q + offset, cosines, sines, tokens);
            rotate(rot_k, k + offset, cosines, sines, tokens);
            /* Chronos-2 uses unscaled dot products before softmax. */
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, tokens, tokens,
                        HEAD_WIDTH, 1.0f, rot_q, HEAD_WIDTH, rot_k, HEAD_WIDTH,
                        0.0f, scores, tokens);
            for (int t = 0; t < tokens; t++) normalize(scores + t * tokens, visible + s * tokens, 1, tokens);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, tokens, HEAD_WIDTH,
                        tokens, 1.0f, scores, tokens, v + offset, WIDTH,
                        0.0f, dst + offset, WIDTH);
        }
    }
    free(scratch);
    return 1;
}

static void attend_series(float *dst, const float *q, const float *k, const float *v,
                          const float *visible, int series, int tokens) {
    int stride = tokens * WIDTH;
    for (int s = 0; s < series; s++) {
        for (int t = 0; t < tokens; t++) {
            for (int head = 0; head < HEADS; head++) {
                int offset = t * WIDTH + head * HEAD_WIDTH;
                const float *query = q + s * stride + offset;
                float scores[MAX_SERIES];
                for (int i = 0; i < series; i++) {
                    const float *key = k + i * stride + offset;
                    float dot = 0.0f;
                    for (int j = 0; j < HEAD_WIDTH; j++) dot += query[j] * key[j];
                    scores[i] = dot;
                }
                normalize(scores, visible + t, tokens, series);
                float *out = dst + s * stride + offset;
                for (int j = 0; j < HEAD_WIDTH; j++) {
                    float value = 0.0f;
                    for (int i = 0; i < series; i++) value += scores[i] * v[i * stride + offset + j];
                    out[j] = value;
                }
            }
        }
    }
}

march_value march_ml_forecast_attention(march_value query, march_value key, march_value value,
                                        march_value mask, int64_t series, int64_t across_series) {
    march_f32_slice q = march_f32_arr_borrow(query), k = march_f32_arr_borrow(key);
    march_f32_slice v = march_f32_arr_borrow(value), visible = march_f32_arr_borrow(mask);
    if (series < 1 || series > MAX_SERIES || visible.len < series ||
        visible.len > series * MAX_TOKENS || visible.len % series != 0 ||
        q.len != visible.len * WIDTH || k.len != q.len || v.len != q.len) {
        return fail("invalid forecast attention shape");
    }
    int tokens = (int)(visible.len / series);
    float *dst;
    march_value result = march_f32_arr_alloc(q.len, &dst);
    if (!result) return fail("forecast attention output allocation failed");
    if (across_series) {
        attend_series(dst, q.ptr, k.ptr, v.ptr, visible.ptr, (int)series, tokens);
    } else if (!attend_time(dst, q.ptr, k.ptr, v.ptr, visible.ptr, (int)series, tokens)) {
        march_drop(result);
        return fail("forecast attention scratch allocation failed");
    }
    return march_ok(result);
}

/* Process CPU time includes work on native BLAS worker threads. */
double march_ml_forecast_cpu_ms(void) {
    clock_t ticks = clock();
    return ticks == (clock_t)-1 ? NAN : (double)ticks * 1000.0 / CLOCKS_PER_SEC;
}
