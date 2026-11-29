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

enum {
    MAX_HEAD_WIDTH = 128,
    MAX_TOKENS = 2048,
    ATTENTION_BLOCK_ROWS = 32
};

static march_value fail(const char *message) {
    return march_err(march_str_new((const uint8_t *)message, strlen(message)));
}

static int valid_matrix(int64_t len, int64_t width, int max_rows) {
    return width > 0 && width <= INT_MAX && len > 0 &&
           len % width == 0 && len / width <= max_rows;
}

march_value march_ml_decoder_gather(march_value ids, march_value embedding_value, int64_t width) {
    march_f32_slice embedding = march_f32_arr_borrow(embedding_value);
    if (!valid_matrix(embedding.len, width, INT_MAX)) return fail("invalid embedding shape");
    int64_t vocab = embedding.len / width;

    int tokens[MAX_TOKENS];
    int count = 0;
    while (march_variant_tag(ids) == 1) {
        if (count == MAX_TOKENS) return fail("too many input tokens");
        int64_t token = march_get_int(march_variant_field(ids, 0));
        if (token < 0 || token >= vocab) return fail("token ID is outside the vocabulary");
        tokens[count++] = (int)token;
        ids = march_variant_field(ids, 1);
    }
    if (count == 0) return fail("at least one input token is required");

    float *dst;
    march_value result = march_f32_arr_alloc(count * width, &dst);
    if (!result) return fail("embedding output is too large");
    for (int row = 0; row < count; ++row) {
        memcpy(dst + row * width, embedding.ptr + tokens[row] * width, (size_t)width * sizeof(*dst));
    }
    return march_ok(result);
}

march_value march_ml_decoder_rope(march_value value, int64_t width, int64_t position,
                               double theta, int64_t head_width) {
    march_f32_slice input = march_f32_arr_borrow(value);
    if (head_width < 2 || head_width > MAX_HEAD_WIDTH || head_width % 2 != 0 ||
        width % head_width != 0 || !valid_matrix(input.len, width, MAX_TOKENS)) {
        return fail("invalid rotary embedding shape");
    }
    if (!isfinite(theta) || theta < 1.0) {
        return fail("invalid rotary embedding parameters");
    }
    int64_t rows = input.len / width;
    if (position < 0 || position > INT64_MAX - (rows - 1)) {
        return fail("invalid rotary embedding position");
    }

    float *dst;
    march_value result = march_f32_arr_alloc(input.len, &dst);
    if (!result) return fail("rotary embedding output is too large");

    int half_head = (int)head_width / 2;
    double inverse_frequency[MAX_HEAD_WIDTH / 2];
    for (int i = 0; i < half_head; ++i) {
        inverse_frequency[i] = pow(theta, -(double)i / half_head);
    }
    for (int64_t row = 0; row < rows; ++row) {
        float cosine[MAX_HEAD_WIDTH / 2], sine[MAX_HEAD_WIDTH / 2];
        for (int i = 0; i < half_head; ++i) {
            double angle = (double)(position + row) * inverse_frequency[i];
            cosine[i] = (float)cos(angle);
            sine[i] = (float)sin(angle);
        }
        for (int64_t head = 0; head < width; head += head_width) {
            const float *src = input.ptr + row * width + head;
            float *out = dst + row * width + head;
            for (int i = 0; i < half_head; ++i) {
                int b = i + half_head;
                float first = src[i];
                float second = src[b];
                out[i] = first * cosine[i] - second * sine[i];
                out[b] = second * cosine[i] + first * sine[i];
            }
        }
    }
    return march_ok(result);
}

march_value march_ml_decoder_append(march_value prev_value, march_value rows_value, int64_t width) {
    march_f32_slice prev = {NULL, 0};
    if (prev_value) prev = march_f32_arr_borrow(prev_value);
    march_f32_slice rows = march_f32_arr_borrow(rows_value);
    if (!valid_matrix(rows.len, width, MAX_TOKENS) || prev.len < 0 ||
        prev.len % width != 0 || prev.len / width > MAX_TOKENS - rows.len / width) {
        return fail("invalid KV cache shape");
    }

    float *dst;
    march_value result = march_f32_arr_alloc(prev.len + rows.len, &dst);
    if (!result) return fail("KV cache is too large");
    if (prev.len > 0) memcpy(dst, prev.ptr, (size_t)prev.len * sizeof(*dst));
    memcpy(dst + prev.len, rows.ptr, (size_t)rows.len * sizeof(*dst));
    return march_ok(result);
}

static void causal_softmax(float *scores, int columns, int visible) {
    float max = scores[0];
    for (int col = 1; col < visible; ++col) {
        if (scores[col] > max) max = scores[col];
    }
    float sum = 0.0f;
    for (int col = 0; col < visible; ++col) {
        scores[col] = expf(scores[col] - max);
        sum += scores[col];
    }
    float inverse = 1.0f / sum;
    for (int col = 0; col < visible; ++col) {
        scores[col] *= inverse;
    }
    memset(scores + visible, 0, (size_t)(columns - visible) * sizeof(*scores));
}

march_value march_ml_decoder_attention(march_value q_value, march_value k_value, march_value v_value,
                                    int64_t query_heads, int64_t kv_heads, int64_t head_width) {
    if (head_width < 1 || head_width > MAX_HEAD_WIDTH ||
        query_heads < 1 || query_heads > INT_MAX / head_width ||
        kv_heads < 1 || query_heads % kv_heads != 0) {
        return fail("invalid attention head counts");
    }
    int head_dim = (int)head_width;
    int q_width = (int)query_heads * head_dim;
    int kv_width = (int)kv_heads * head_dim;
    int group_size = (int)(query_heads / kv_heads);
    march_f32_slice q = march_f32_arr_borrow(q_value);
    march_f32_slice k = march_f32_arr_borrow(k_value);
    march_f32_slice v = march_f32_arr_borrow(v_value);
    if (!valid_matrix(q.len, q_width, MAX_TOKENS) || !valid_matrix(k.len, kv_width, MAX_TOKENS) ||
        k.len != v.len || k.len / kv_width < q.len / q_width) {
        return fail("invalid attention shape");
    }
    int queries = (int)(q.len / q_width);
    int keys = (int)(k.len / kv_width);
    int prefix = keys - queries;
    int block_rows = queries < ATTENTION_BLOCK_ROWS ? queries : ATTENTION_BLOCK_ROWS;
    float *scores = malloc((size_t)block_rows * (size_t)keys * sizeof(*scores));
    if (!scores) return fail("attention scratch allocation failed");

    float *dst;
    march_value result = march_f32_arr_alloc(q.len, &dst);
    if (!result) {
        free(scores);
        return fail("attention output is too large");
    }

    /* Token-major storage gives each head a strided view of Q, K, V and output.
       Each query block scores only the keys visible to at least one row. */
    float scale = 1.0f / sqrtf((float)head_dim);
    for (int head = 0; head < query_heads; ++head) {
        int query_offset = head * head_dim;
        int kv_offset = (head / group_size) * head_dim;
        for (int start = 0; start < queries; start += block_rows) {
            int remaining = queries - start;
            int rows = remaining < block_rows ? remaining : block_rows;
            int columns = prefix + start + rows;
            int64_t offset = (int64_t)start * q_width + query_offset;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, columns, head_dim,
                        scale, q.ptr + offset, q_width, k.ptr + kv_offset, kv_width,
                        0.0f, scores, columns);
            for (int row = 0; row < rows; ++row) {
                causal_softmax(scores + row * columns, columns, prefix + start + row + 1);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, head_dim, columns,
                        1.0f, scores, columns, v.ptr + kv_offset, kv_width,
                        0.0f, dst + offset, q_width);
        }
    }
    free(scores);
    return march_ok(result);
}

march_value march_ml_decoder_rmsnorm(march_value value, march_value weight_value, double epsilon,
                                    int64_t groups) {
    march_f32_slice input = march_f32_arr_borrow(value);
    march_f32_slice weight = march_f32_arr_borrow(weight_value);
    int64_t width = weight.len;
    if (groups < 1 || groups > INT_MAX / MAX_TOKENS ||
        !valid_matrix(input.len, width, MAX_TOKENS * (int)groups) ||
        (input.len / width) % groups != 0) {
        return fail("invalid RMSNorm shape");
    }
    if (!isfinite(epsilon) || epsilon <= 0.0) return fail("invalid RMSNorm epsilon");

    float *dst;
    march_value result = march_f32_arr_alloc(input.len, &dst);
    if (!result) return fail("RMSNorm output is too large");
    for (int64_t row = 0; row < input.len; row += width) {
        double square_sum = 0.0;
        for (int64_t col = 0; col < width; ++col) {
            double x = input.ptr[row + col];
            square_sum += x * x;
        }
        double inverse = 1.0 / sqrt(square_sum / (double)width + epsilon);
        for (int64_t col = 0; col < width; ++col) {
            float normalized = (float)(input.ptr[row + col] * inverse);
            dst[row + col] = normalized * weight.ptr[col];
        }
    }
    return march_ok(result);
}

march_value march_ml_decoder_swiglu(march_value gate_value, march_value up_value) {
    march_f32_slice gate = march_f32_arr_borrow(gate_value);
    march_f32_slice up = march_f32_arr_borrow(up_value);
    if (gate.len != up.len) return fail("invalid SwiGLU shape");

    float *dst;
    march_value result = march_f32_arr_alloc(gate.len, &dst);
    if (!result) return fail("SwiGLU output is too large");
    for (int64_t i = 0; i < gate.len; ++i) {
        float x = gate.ptr[i];
        dst[i] = (x / (1.0f + expf(-x))) * up.ptr[i];
    }
    return march_ok(result);
}

march_value march_ml_decoder_argmax(march_value value, march_value embedding_value, int64_t width) {
    march_f32_slice input = march_f32_arr_borrow(value);
    march_f32_slice embedding = march_f32_arr_borrow(embedding_value);
    if (!valid_matrix(input.len, width, MAX_TOKENS) || !valid_matrix(embedding.len, width, INT_MAX)) {
        return fail("invalid vocabulary projection shape");
    }
    int vocab = (int)(embedding.len / width);
    float *logits = malloc((size_t)vocab * sizeof(*logits));
    if (!logits) return fail("vocabulary scratch allocation failed");

    const float *last = input.ptr + input.len - width;
    cblas_sgemv(CblasRowMajor, CblasNoTrans, vocab, (int)width, 1.0f, embedding.ptr, (int)width,
                last, 1, 0.0f, logits, 1);
    int best = 0;
    for (int token = 1; token < vocab; ++token) {
        if (logits[token] > logits[best]) best = token;
    }
    free(logits);
    return march_ok(march_make_int(best));
}
