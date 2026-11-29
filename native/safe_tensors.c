#include "march_ffi.h"

#include <float.h>
#include <string.h>

/* Match the reference SafeTensors header size limit. */
static const uint64_t max_header_size = 100000000;

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "SafeTensors FP32 requires an IEEE-754 binary32 float");

static march_value safetensors_error(const char *message) {
    return march_err(march_str_new((const uint8_t *)message, strlen(message)));
}

march_value march_ml_safetensors_header(march_value contents) {
    march_slice file = march_str_borrow(contents);
    if (file.len < 8) return safetensors_error("missing SafeTensors header length");

    uint64_t header_size = 0;
    for (size_t i = 0; i < 8; ++i) {
        header_size |= (uint64_t)file.ptr[i] << (8 * i);
    }
    if (header_size == 0 || header_size > max_header_size || header_size > file.len - 8) {
        return safetensors_error("invalid SafeTensors header length");
    }

    const uint8_t *header = file.ptr + 8;
    if (header[0] != '{' || !march_utf8_valid(header, (size_t)header_size)) {
        return safetensors_error("SafeTensors header must start with '{' and be valid UTF-8");
    }
    return march_ok(march_str_new(header, (size_t)header_size));
}

static int valid_tensor_range(march_slice file, int64_t offset, int64_t size, int64_t width) {
    return offset >= 0 && size >= 0 && (uint64_t)offset <= file.len &&
           (uint64_t)size <= file.len - (size_t)offset && size % width == 0;
}

march_value march_ml_safetensors_f32(march_value contents, int64_t offset, int64_t size) {
    march_slice file = march_str_borrow(contents);
    if (!valid_tensor_range(file, offset, size, 4)) {
        return safetensors_error("invalid SafeTensors FP32 byte range");
    }

    float *output;
    const int64_t count = size / 4;
    march_value tensor = march_f32_arr_alloc(count, &output);
    if (tensor == 0) return safetensors_error("SafeTensors FP32 tensor is too large");

    const uint8_t *data = file.ptr + (size_t)offset;
    const uint16_t endian_test = 1;
    if (*(const uint8_t *)&endian_test == 1) {
        memcpy(output, data, (size_t)size);
    } else {
        for (int64_t i = 0; i < count; ++i, data += 4) {
            uint32_t bits = (uint32_t)data[0] | (uint32_t)data[1] << 8 |
                            (uint32_t)data[2] << 16 | (uint32_t)data[3] << 24;
            memcpy(output + i, &bits, sizeof(bits));
        }
    }
    return march_ok(tensor);
}

static uint32_t read_le16(const uint8_t *data) {
    return (uint32_t)data[0] | (uint32_t)data[1] << 8;
}

static uint32_t widen_f16(uint32_t half) {
    const uint32_t sign = (half & 0x8000) << 16;
    uint32_t exponent = (half >> 10) & 0x1f;
    uint32_t fraction = half & 0x03ff;

    if (exponent == 0) {
        if (fraction == 0) return sign;
        /* Normalize the hidden leading bit before applying the FP32 bias. */
        exponent = 113;
        while ((fraction & 0x0400) == 0) {
            fraction <<= 1;
            --exponent;
        }
        fraction &= 0x03ff;
    } else {
        /* The all-ones exponent retains infinity or a NaN payload. */
        exponent = exponent == 0x1f ? 255 : exponent + 112;
    }

    return sign | (exponent << 23) | (fraction << 13);
}

march_value march_ml_safetensors_widen(march_value contents, int64_t offset, int64_t size,
                                      int64_t bf16) {
    march_slice file = march_str_borrow(contents);
    if (!valid_tensor_range(file, offset, size, 2)) {
        return safetensors_error("invalid SafeTensors 16-bit float byte range");
    }

    float *output;
    const int64_t count = size / 2;
    march_value tensor = march_f32_arr_alloc(count, &output);
    if (tensor == 0) return safetensors_error("SafeTensors FP32 tensor is too large");

    const uint8_t *data = file.ptr + (size_t)offset;
    if (bf16) {
        for (int64_t i = 0; i < count; ++i, data += 2) {
            uint32_t bits = read_le16(data) << 16;
            memcpy(output + i, &bits, sizeof(bits));
        }
    } else {
        for (int64_t i = 0; i < count; ++i, data += 2) {
            uint32_t bits = widen_f16(read_le16(data));
            memcpy(output + i, &bits, sizeof(bits));
        }
    }
    return march_ok(tensor);
}
