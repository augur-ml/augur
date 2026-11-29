#include "march_ffi.h"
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

enum { MAX_TOKENS = 512, MINILM_HIDDEN = 384 };

static march_value fail(const char *message) {
    return march_err(march_str_new((const uint8_t *)message, strlen(message)));
}

march_value march_ml_encoder_embeddings(march_value ids, march_value segment_ids, march_value word_value,
                                        march_value pos_value, march_value type_value,
                                        int64_t hidden) {
    int tokens = march_list_length(ids);
    int segment_count = march_list_length(segment_ids);
    march_f32_slice words = march_f32_arr_borrow(word_value);
    march_f32_slice positions = march_f32_arr_borrow(pos_value);
    march_f32_slice types = {NULL, 0};
    if (type_value) types = march_f32_arr_borrow(type_value);
    if (hidden <= 0 || hidden > INT_MAX || tokens <= 0 || tokens > MAX_TOKENS ||
        positions.len < tokens * hidden ||
        (types.ptr && (types.len < hidden || types.len % hidden != 0)) ||
        words.len % hidden != 0) {
        return fail("invalid embedding shape");
    }
    if (segment_count != 0 && (!types.ptr || segment_count != tokens)) {
        return fail("token type IDs do not match the input sequence or embedding table");
    }
    float *dst;
    march_value result = march_f32_arr_alloc(tokens * hidden, &dst);
    if (!result) return fail("embedding output is too large");
    for (int row = 0; row < tokens; row++) {
        int64_t token = march_get_int(march_variant_field(ids, 0));
        ids = march_variant_field(ids, 1);
        if (token < 0 || token >= words.len / hidden) {
            march_drop(result);
            return fail("token ID is outside the embedding vocabulary");
        }
        int64_t segment = 0;
        if (segment_count != 0) {
            segment = march_get_int(march_variant_field(segment_ids, 0));
            segment_ids = march_variant_field(segment_ids, 1);
            if (segment < 0 || segment >= types.len / hidden) {
                march_drop(result);
                return fail("token type ID is outside the embedding vocabulary");
            }
        }
        const float *type_row = types.ptr ? types.ptr + segment * hidden : NULL;
        for (int64_t col = 0; col < hidden; col++) {
            float word = words.ptr[token * hidden + col];
            if (type_row) word += type_row[col];
            dst[row * hidden + col] = word + positions.ptr[row * hidden + col];
        }
    }
    return march_ok(result);
}

march_value march_ml_bias(march_value value, march_value bias_value, int64_t gelu) {
    march_f32_slice input = march_f32_arr_borrow(value);
    march_f32_slice bias = march_f32_arr_borrow(bias_value);
    if (bias.len <= 0 || input.len % bias.len != 0) return fail("invalid bias shape");
    float *dst;
    march_value result = march_f32_arr_alloc(input.len, &dst);
    if (!result) return fail("bias output is too large");
    for (int64_t row = 0; row < input.len; row += bias.len) {
        for (int64_t col = 0; col < bias.len; col++) {
            float x = input.ptr[row + col] + bias.ptr[col];
            dst[row + col] = gelu ? x * 0.5f * (1.0f + erff(x * 0.7071067811865475f)) : x;
        }
    }
    return march_ok(result);
}

march_value march_ml_encoder_layer_norm(march_value value, march_value residual_value,
                                        march_value scale_value, march_value bias_value) {
    march_f32_slice input = march_f32_arr_borrow(value);
    march_f32_slice residual = {NULL, 0};
    if (residual_value) residual = march_f32_arr_borrow(residual_value);
    march_f32_slice scale = march_f32_arr_borrow(scale_value);
    march_f32_slice bias = march_f32_arr_borrow(bias_value);
    int64_t hidden = scale.len;
    if (hidden <= 0 || bias.len != hidden || input.len % hidden != 0 ||
        (residual.ptr && residual.len != input.len)) {
        return fail("invalid layer norm shape");
    }
    float *dst;
    march_value result = march_f32_arr_alloc(input.len, &dst);
    if (!result) return fail("layer norm output is too large");
    for (int64_t row = 0; row < input.len; row += hidden) {
        float *out = dst + row;
        double mean = 0.0;
        for (int64_t col = 0; col < hidden; col++) {
            out[col] = input.ptr[row + col] + (residual.ptr ? residual.ptr[row + col] : 0.0f);
            mean += out[col];
        }
        mean /= (double)hidden;
        double variance = 0.0;
        for (int64_t col = 0; col < hidden; col++) {
            double centered = out[col] - mean;
            variance += centered * centered;
        }
        double inverse = 1.0 / sqrt(variance / (double)hidden + 1e-12);
        for (int64_t col = 0; col < hidden; col++) {
            out[col] = (float)((out[col] - mean) * inverse) * scale.ptr[col] + bias.ptr[col];
        }
    }
    return march_ok(result);
}

/* Heads share packed token-major matrices. CBLAS consumes each strided view. */
march_value march_ml_encoder_attention(march_value q_value, march_value k_value, march_value v_value,
                                      int64_t hidden, int64_t heads) {
    march_f32_slice q = march_f32_arr_borrow(q_value);
    march_f32_slice k = march_f32_arr_borrow(k_value);
    march_f32_slice v = march_f32_arr_borrow(v_value);
    if (hidden <= 0 || hidden > INT_MAX || heads <= 0 || hidden % heads != 0 ||
        q.len <= 0 || q.len > MAX_TOKENS * hidden || q.len % hidden != 0 ||
        k.len != q.len || v.len != q.len) {
        return fail("invalid attention shape");
    }
    int width = (int)hidden;
    int head_width = (int)(hidden / heads);
    int tokens = (int)(q.len / hidden);
    float scale = 1.0f / sqrtf((float)head_width);
    float *scores = malloc((size_t)tokens * (size_t)tokens * sizeof(*scores));
    if (!scores) return fail("attention scratch allocation failed");
    float *dst;
    march_value result = march_f32_arr_alloc(q.len, &dst);
    if (!result) {
        free(scores);
        return fail("attention output is too large");
    }
    for (int head = 0; head < heads; head++) {
        int offset = head * head_width;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, tokens, tokens,
                    head_width, scale, q.ptr + offset, width,
                    k.ptr + offset, width, 0.0f, scores, tokens);
        for (int row = 0; row < tokens; row++) {
            float *p = scores + row * tokens;
            float max = p[0];
            for (int col = 1; col < tokens; col++) if (p[col] > max) max = p[col];
            float sum = 0.0f;
            for (int col = 0; col < tokens; col++) {
                p[col] = expf(p[col] - max);
                sum += p[col];
            }
            for (int col = 0; col < tokens; col++) p[col] /= sum;
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, tokens, head_width,
                    tokens, 1.0f, scores, tokens, v.ptr + offset, width,
                    0.0f, dst + offset, width);
    }
    free(scores);
    return march_ok(result);
}

march_value march_ml_pool(march_value value, int64_t cls_pooling) {
    march_f32_slice input = march_f32_arr_borrow(value);
    if (input.len <= 0 || input.len % MINILM_HIDDEN != 0) return fail("invalid pooling shape");
    float *dst;
    march_value result = march_f32_arr_alloc(MINILM_HIDDEN, &dst);
    if (cls_pooling) {
        memcpy(dst, input.ptr, MINILM_HIDDEN * sizeof(*dst));
    } else {
        for (int col = 0; col < MINILM_HIDDEN; col++) {
            double sum = 0.0;
            for (int64_t row = 0; row < input.len; row += MINILM_HIDDEN) sum += input.ptr[row + col];
            dst[col] = (float)(sum / (double)(input.len / MINILM_HIDDEN));
        }
    }
    double square_sum = 0.0;
    for (int col = 0; col < MINILM_HIDDEN; col++) square_sum += (double)dst[col] * dst[col];
    double norm = fmax(sqrt(square_sum), 1e-12);
    for (int col = 0; col < MINILM_HIDDEN; col++) dst[col] = (float)(dst[col] / norm);
    return march_ok(result);
}
