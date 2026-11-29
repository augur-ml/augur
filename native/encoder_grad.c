#include "march_ffi.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

enum { MAX_TOKENS = 512 };

typedef struct {
    march_value values[3];
    float *data[3];
} gradient_arrays;

static march_value fail(const char *message) {
    return march_err(march_str_new((const uint8_t *)message, strlen(message)));
}

static int all_finite(const float *data, int64_t len) {
    for (int64_t i = 0; i < len; i++) if (!isfinite(data[i])) return 0;
    return 1;
}

static int store_finite(float *dest, double value) {
    if (!isfinite(value) || fabs(value) > FLT_MAX) return 0;
    *dest = (float)value;
    return 1;
}

static void drop_gradients(gradient_arrays *arrays) {
    for (int i = 0; i < 3; i++) if (arrays->values[i]) march_drop(arrays->values[i]);
}

static int alloc_gradients(gradient_arrays *arrays, int64_t len0, int64_t len1, int64_t len2) {
    const int64_t lengths[] = {len0, len1, len2};
    for (int i = 0; i < 3; i++) {
        arrays->values[i] = march_f32_arr_alloc(lengths[i], &arrays->data[i]);
        if (!arrays->values[i]) {
            drop_gradients(arrays);
            return 0;
        }
    }
    return 1;
}

static march_value return_gradients(gradient_arrays *arrays) {
    /* NativeGradients is the first constructor of EncoderGrad.NativeGradients. */
    return march_ok(march_make_variant(0, 3, arrays->values));
}

march_value march_ml_gelu_with_gradient(march_value x_value, march_value upstream_value) {
    const double inv_sqrt2 = 0.7071067811865475;
    const double inv_sqrt2pi = 0.3989422804014327;
    march_f32_slice x = march_f32_arr_borrow(x_value);
    march_f32_slice upstream = {NULL, 0};
    if (upstream_value) {
        upstream = march_f32_arr_borrow(upstream_value);
        if (upstream.len != x.len) return fail("invalid GELU gradient shape");
    }
    if (!all_finite(x.ptr, x.len) || !all_finite(upstream.ptr, upstream.len)) {
        return fail("GELU input and upstream gradient must be finite");
    }

    float *out;
    march_value result = march_f32_arr_alloc(x.len, &out);
    if (!result) return fail("GELU output is too large");
    for (int64_t i = 0; i < x.len; i++) {
        double z = x.ptr[i];
        double phi = 0.5 * erfc(-z * inv_sqrt2);
        double value = z * phi;
        if (upstream_value) {
            double density = inv_sqrt2pi * exp(-0.5 * z * z);
            value = (phi + z * density) * upstream.ptr[i];
        }
        if (!store_finite(out + i, value)) {
            march_drop(result);
            return fail("GELU result does not fit in finite FP32 storage");
        }
    }
    return march_ok(result);
}

march_value march_ml_encoder_layer_norm_backward(march_value x_value, march_value scale_value,
                                                 march_value upstream_value) {
    march_f32_slice x = march_f32_arr_borrow(x_value);
    march_f32_slice scale = march_f32_arr_borrow(scale_value);
    march_f32_slice upstream = march_f32_arr_borrow(upstream_value);
    int64_t width = scale.len;
    if (width <= 0 || x.len % width != 0 || upstream.len != x.len) {
        return fail("invalid LayerNorm gradient shape");
    }
    if (!all_finite(x.ptr, x.len) || !all_finite(scale.ptr, width) || !all_finite(upstream.ptr, upstream.len)) {
        return fail("LayerNorm input, scale and upstream gradient must be finite");
    }

    struct { double scale, bias; } *sums = calloc((size_t)width, sizeof(*sums));
    if (!sums) return fail("LayerNorm gradient scratch allocation failed");
    gradient_arrays gradients = {0};
    if (!alloc_gradients(&gradients, x.len, width, width)) {
        free(sums);
        return fail("LayerNorm gradients are too large");
    }
    float *dx = gradients.data[0];
    float *dscale = gradients.data[1];
    float *dbias = gradients.data[2];

    for (int64_t row = 0; row < x.len; row += width) {
        const float *input = x.ptr + row;
        const float *dy = upstream.ptr + row;
        double mean = 0.0;
        for (int64_t col = 0; col < width; col++) mean += input[col];
        mean /= (double)width;

        double variance = 0.0;
        for (int64_t col = 0; col < width; col++) {
            double centered = input[col] - mean;
            variance += centered * centered;
        }
        double inv_std = 1.0 / sqrt(variance / (double)width + 1e-12);

        double sum_weighted = 0.0;
        double sum_weighted_normalized = 0.0;
        for (int64_t col = 0; col < width; col++) {
            double normalized = (input[col] - mean) * inv_std;
            double weighted = (double)dy[col] * scale.ptr[col];
            sum_weighted += weighted;
            sum_weighted_normalized += weighted * normalized;
            sums[col].scale += (double)dy[col] * (float)normalized;
            sums[col].bias += dy[col];
        }
        double mean_weighted = sum_weighted / (double)width;
        double mean_weighted_normalized = sum_weighted_normalized / (double)width;
        for (int64_t col = 0; col < width; col++) {
            double normalized = (input[col] - mean) * inv_std;
            double weighted = (double)dy[col] * scale.ptr[col];
            double gradient = (weighted - mean_weighted - normalized * mean_weighted_normalized) * inv_std;
            if (!store_finite(dx + row + col, gradient)) goto overflow;
        }
    }

    for (int64_t col = 0; col < width; col++) {
        if (!store_finite(dscale + col, sums[col].scale) || !store_finite(dbias + col, sums[col].bias)) goto overflow;
    }
    free(sums);
    return return_gradients(&gradients);

overflow:
    free(sums);
    drop_gradients(&gradients);
    return fail("LayerNorm gradients do not fit in finite FP32 storage");
}

/* Transform a finite row of logits into probabilities as in encoder attention. */
static int softmax_row(float *probabilities, int len) {
    float peak = probabilities[0];
    for (int col = 0; col < len; col++) {
        if (!isfinite(probabilities[col])) return 0;
        if (probabilities[col] > peak) peak = probabilities[col];
    }
    float sum = 0.0f;
    for (int col = 0; col < len; col++) {
        probabilities[col] = expf(probabilities[col] - peak);
        sum += probabilities[col];
    }
    for (int col = 0; col < len; col++) probabilities[col] /= sum;
    return 1;
}

march_value march_ml_encoder_attention_backward(march_value q_value, march_value k_value, march_value v_value,
                                                 int64_t hidden, int64_t heads, march_value upstream_value) {
    march_f32_slice q = march_f32_arr_borrow(q_value);
    march_f32_slice k = march_f32_arr_borrow(k_value);
    march_f32_slice v = march_f32_arr_borrow(v_value);
    march_f32_slice dy = march_f32_arr_borrow(upstream_value);
    if (hidden <= 0 || hidden > INT_MAX || heads <= 0 || hidden % heads != 0 ||
        q.len <= 0 || q.len > MAX_TOKENS * hidden || q.len % hidden != 0 ||
        k.len != q.len || v.len != q.len || dy.len != q.len) {
        return fail("invalid bidirectional attention gradient shape");
    }
    if (!all_finite(q.ptr, q.len) || !all_finite(k.ptr, k.len) || !all_finite(v.ptr, v.len) || !all_finite(dy.ptr, dy.len)) {
        return fail("Attention inputs and upstream gradient must be finite");
    }

    int width = (int)hidden;
    int head_width = (int)(hidden / heads);
    int tokens = (int)(q.len / hidden);
    float scale = 1.0f / sqrtf((float)head_width);
    size_t score_count = (size_t)tokens * (size_t)tokens;
    float *probabilities = malloc(2 * score_count * sizeof(*probabilities));
    if (!probabilities) return fail("Attention gradient scratch allocation failed");
    float *d_scores = probabilities + score_count;
    gradient_arrays gradients = {0};
    if (!alloc_gradients(&gradients, q.len, k.len, v.len)) {
        free(probabilities);
        return fail("Attention gradients are too large");
    }
    float *dq = gradients.data[0];
    float *dk = gradients.data[1];
    float *dv = gradients.data[2];

    for (int head = 0; head < heads; head++) {
        /* Each head is a strided view of a token-major matrix. */
        int offset = head * head_width;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, tokens, tokens,
                    head_width, scale, q.ptr + offset, width, k.ptr + offset, width,
                    0.0f, probabilities, tokens);
        for (int row = 0; row < tokens; row++) {
            if (!softmax_row(probabilities + row * tokens, tokens)) goto overflow;
        }

        /* Y = P V, so dV = P^T dY and dP = dY V^T. */
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, tokens, head_width,
                    tokens, 1.0f, probabilities, tokens, dy.ptr + offset, width,
                    0.0f, dv + offset, width);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, tokens, tokens,
                    head_width, 1.0f, dy.ptr + offset, width, v.ptr + offset, width,
                    0.0f, d_scores, tokens);

        /* Rowwise softmax backward replaces dP with dS. */
        for (int row = 0; row < tokens; row++) {
            const float *p = probabilities + row * tokens;
            float *ds = d_scores + row * tokens;
            double dot = 0.0;
            for (int col = 0; col < tokens; col++) dot += (double)p[col] * ds[col];
            for (int col = 0; col < tokens; col++) {
                if (!store_finite(ds + col, p[col] * (ds[col] - dot))) goto overflow;
            }
        }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, tokens, head_width,
                    tokens, scale, d_scores, tokens, k.ptr + offset, width,
                    0.0f, dq + offset, width);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, tokens, head_width,
                    tokens, scale, d_scores, tokens, q.ptr + offset, width,
                    0.0f, dk + offset, width);
    }

    if (!all_finite(dq, q.len) || !all_finite(dk, k.len) || !all_finite(dv, v.len)) goto overflow;
    free(probabilities);
    return return_gradients(&gradients);

overflow:
    free(probabilities);
    drop_gradients(&gradients);
    return fail("Attention scores or gradients do not fit in finite FP32 storage");
}
