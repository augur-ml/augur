#include "march_ffi.h"

#include <float.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

#define MAX_MARCH_INT UINT64_C(4611686018427387903)

enum { max_dimensions = 4, max_metadata_depth = 32, default_alignment = 32 };
enum { meta_u32 = 4, meta_bool = 7, meta_string = 8, meta_array = 9 };
enum { quant_block = 32, q4_0_bytes = 18, q8_0_bytes = 34 };
enum { ggml_q4_0 = 2, ggml_q8_0 = 8 };
enum { packed_tile_rows = 128, packed_tile_cols = 8192, max_gather_ids = 2048 };

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "GGUF decoding requires IEEE-754 binary32");
_Static_assert(packed_tile_cols % quant_block == 0,
               "packed GGUF tiles must align to quantization blocks");

typedef struct {
    const uint8_t *data;
    size_t size;
    size_t pos;
} Reader;

typedef struct {
    march_slice name;
    uint64_t dimensions[max_dimensions];
    uint64_t count;
    uint64_t offset;
    size_t bytes;
    uint32_t rank;
    uint32_t dtype;
} Tensor;

typedef void (*Decoder)(const uint8_t *source, float *out, size_t blocks);

typedef struct {
    const char *name;
    uint16_t elements;
    uint16_t bytes;
    Decoder decode;
} GgmlType;

static void decode_f32(const uint8_t *data, float *out, size_t count);
static void decode_f16(const uint8_t *data, float *out, size_t count);
static void decode_bf16(const uint8_t *data, float *out, size_t count);
static void decode_q4_0(const uint8_t *data, float *out, size_t blocks);
static void decode_q8_0(const uint8_t *data, float *out, size_t blocks);

/* Geometry of the serialized GGML types (ggml.h and ggml-common.h).
   Retaining geometry for non-decodable types lets mixed-type files be
   range-checked without rejecting tensors the caller never requests. */
static const GgmlType ggml_types[] = {
    [0] = {"F32", 1, 4, decode_f32},
    [1] = {"F16", 1, 2, decode_f16},
    [ggml_q4_0] = {"Q4_0", quant_block, q4_0_bytes, decode_q4_0},
    [3] = {"Q4_1", 32, 20, NULL},
    [6] = {"Q5_0", 32, 22, NULL},
    [7] = {"Q5_1", 32, 24, NULL},
    [ggml_q8_0] = {"Q8_0", quant_block, q8_0_bytes, decode_q8_0},
    [9] = {"Q8_1", 32, 36, NULL},
    [10] = {"Q2_K", 256, 84, NULL},
    [11] = {"Q3_K", 256, 110, NULL},
    [12] = {"Q4_K", 256, 144, NULL},
    [13] = {"Q5_K", 256, 176, NULL},
    [14] = {"Q6_K", 256, 210, NULL},
    [15] = {"Q8_K", 256, 292, NULL},
    [16] = {"IQ2_XXS", 256, 66, NULL},
    [17] = {"IQ2_XS", 256, 74, NULL},
    [18] = {"IQ3_XXS", 256, 98, NULL},
    [19] = {"IQ1_S", 256, 50, NULL},
    [20] = {"IQ4_NL", 32, 18, NULL},
    [21] = {"IQ3_S", 256, 110, NULL},
    [22] = {"IQ2_S", 256, 82, NULL},
    [23] = {"IQ4_XS", 256, 136, NULL},
    [24] = {"I8", 1, 1, NULL},
    [25] = {"I16", 1, 2, NULL},
    [26] = {"I32", 1, 4, NULL},
    [27] = {"I64", 1, 8, NULL},
    [28] = {"F64", 1, 8, NULL},
    [29] = {"IQ1_M", 256, 56, NULL},
    [30] = {"BF16", 1, 2, decode_bf16},
    [34] = {"TQ1_0", 256, 54, NULL},
    [35] = {"TQ2_0", 256, 66, NULL},
    [39] = {"MXFP4", 32, 17, NULL},
    [40] = {"NVFP4", 64, 36, NULL},
    [41] = {"Q1_0", 128, 18, NULL},
    [42] = {"Q2_0", 64, 18, NULL},
    [43] = {"F8_E4M3", 1, 1, NULL},
};

static const GgmlType *ggml_type(uint64_t id) {
    if (id >= sizeof(ggml_types) / sizeof(ggml_types[0]) || !ggml_types[id].name) {
        return NULL;
    }
    return &ggml_types[id];
}

static march_value gguf_error(const char *message) {
    return march_err(march_str_new((const uint8_t *)message, strlen(message)));
}

static uint32_t le16(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8;
}

static uint32_t le32(const uint8_t *p) {
    return le16(p) | le16(p + 2) << 16;
}

static size_t remaining(const Reader *r) {
    return r->size - r->pos;
}

static const uint8_t *take(Reader *r, size_t n) {
    if (n > remaining(r)) return NULL;
    const uint8_t *p = r->data + r->pos;
    r->pos += n;
    return p;
}

static bool read_u32(Reader *r, uint32_t *value) {
    const uint8_t *p = take(r, 4);
    if (!p) return false;
    *value = le32(p);
    return true;
}

static bool read_u64(Reader *r, uint64_t *value) {
    const uint8_t *p = take(r, 8);
    if (!p) return false;
    *value = (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32;
    return true;
}

static bool read_string(Reader *r, march_slice *value) {
    uint64_t len;
    if (!read_u64(r, &len) || len > remaining(r)) return false;
    value->len = (size_t)len;
    value->ptr = take(r, value->len);
    return march_utf8_valid(value->ptr, value->len);
}

static bool slice_is(march_slice value, const char *literal) {
    size_t len = strlen(literal);
    return value.len == len && memcmp(value.ptr, literal, len) == 0;
}

static int compare_slices(const void *a, const void *b) {
    const march_slice *left = a;
    const march_slice *right = b;
    size_t common = left->len < right->len ? left->len : right->len;
    int cmp = memcmp(left->ptr, right->ptr, common);
    if (cmp != 0) return cmp;
    return (left->len > right->len) - (left->len < right->len);
}

static bool skip_values(Reader *r, uint32_t type, uint64_t count, unsigned depth) {
    static const uint8_t widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type >= sizeof(widths)) return false;
    size_t width = widths[type];
    if (width != 0) {
        if (count > remaining(r) / width) return false;
        const uint8_t *data = take(r, (size_t)count * width);
        if (type == meta_bool) {
            for (size_t i = 0; i < count; ++i) {
                if (data[i] > 1) return false;
            }
        }
        return true;
    }
    if (type == meta_string) {
        if (count > remaining(r) / 8) return false;
        for (uint64_t i = 0; i < count; ++i) {
            march_slice ignored;
            if (!read_string(r, &ignored)) return false;
        }
        return true;
    }
    if (depth == max_metadata_depth || count > remaining(r) / 12) return false;
    for (uint64_t i = 0; i < count; ++i) {
        uint32_t item_type;
        uint64_t items;
        if (!read_u32(r, &item_type) || !read_u64(r, &items) ||
            !skip_values(r, item_type, items, depth + 1)) {
            return false;
        }
    }
    return true;
}

static bool valid_metadata_key(march_slice key) {
    if (key.len == 0 || key.len > UINT16_MAX) return false;
    bool segment_start = true;
    for (size_t i = 0; i < key.len; ++i) {
        uint8_t c = key.ptr[i];
        if (c == '.') {
            if (segment_start) return false;
            segment_start = true;
        } else {
            if (!(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9') && c != '_') {
                return false;
            }
            segment_start = false;
        }
    }
    return !segment_start;
}

static const char *read_metadata(Reader *r, uint64_t count, size_t *alignment) {
    if (count == 0) return NULL;
    if (count > remaining(r) / 13 || count > SIZE_MAX / sizeof(march_slice)) {
        return "invalid GGUF metadata count";
    }
    march_slice *keys = malloc((size_t)count * sizeof(*keys));
    if (!keys) return "could not allocate GGUF metadata index";

    const char *error = NULL;
    for (size_t i = 0; i < count; ++i) {
        uint32_t type;
        if (!read_string(r, &keys[i]) || !valid_metadata_key(keys[i]) || !read_u32(r, &type)) {
            error = "invalid GGUF metadata key or type";
            break;
        }
        if (slice_is(keys[i], "general.alignment")) {
            uint32_t value;
            if (type != meta_u32 || !read_u32(r, &value) || value == 0 || value % 8 != 0) {
                error = "invalid GGUF general.alignment";
                break;
            }
            *alignment = value;
        } else if (!skip_values(r, type, 1, 0)) {
            error = "invalid or truncated GGUF metadata value";
            break;
        }
    }
    if (!error && count > 1) {
        qsort(keys, (size_t)count, sizeof(*keys), compare_slices);
        for (size_t i = 1; i < count; ++i) {
            if (compare_slices(&keys[i - 1], &keys[i]) == 0) {
                error = "duplicate metadata key in GGUF file";
                break;
            }
        }
    }
    free(keys);
    return error;
}

static const char *read_tensor(Reader *r, Tensor *t) {
    if (!read_string(r, &t->name) || t->name.len == 0 || t->name.len > 64 ||
        memchr(t->name.ptr, 0, t->name.len) || !read_u32(r, &t->rank)) {
        return "invalid or truncated GGUF tensor descriptor";
    }
    if (t->rank > max_dimensions) return "invalid GGUF tensor rank";

    uint64_t elements = 1;
    bool empty = false;
    for (uint32_t i = 0; i < t->rank; ++i) {
        uint64_t dimension;
        if (!read_u64(r, &dimension)) return "truncated GGUF tensor shape";
        t->dimensions[i] = dimension;
        if (dimension == 0) {
            empty = true;
        } else {
            if (elements > MAX_MARCH_INT / dimension) return "GGUF tensor shape overflow";
            elements *= dimension;
        }
    }
    t->count = empty ? 0 : elements;
    if (!read_u32(r, &t->dtype) || !read_u64(r, &t->offset)) {
        return "truncated GGUF tensor type or offset";
    }
    const GgmlType *type = ggml_type(t->dtype);
    if (!type) return "unknown or removed GGML tensor type in GGUF file";

    uint64_t row = t->rank == 0 ? 1 : t->dimensions[0];
    if (row % type->elements != 0) return "GGUF tensor row is not a multiple of its quantization block";
    uint64_t blocks = t->count / type->elements;
    if (blocks > SIZE_MAX / type->bytes) return "GGUF tensor byte length overflow";
    t->bytes = (size_t)blocks * type->bytes;
    return NULL;
}

static int compare_ranges(const void *a, const void *b) {
    const Tensor *left = a;
    const Tensor *right = b;
    if (left->offset != right->offset) return left->offset < right->offset ? -1 : 1;
    return (left->bytes > right->bytes) - (left->bytes < right->bytes);
}

static int compare_names(const void *a, const void *b) {
    const Tensor *left = a;
    const Tensor *right = b;
    return compare_slices(&left->name, &right->name);
}

static const char *check_layout(Reader *r, Tensor *tensors, size_t count, size_t alignment) {
    size_t padding = (alignment - r->pos % alignment) % alignment;
    const uint8_t *pad = take(r, padding);
    if (!pad) return "truncated GGUF header alignment padding";
    for (size_t i = 0; i < padding; ++i) {
        if (pad[i] != 0) return "invalid GGUF header alignment padding";
    }

    if (count > 1) {
        qsort(tensors, count, sizeof(*tensors), compare_ranges);
    }
    size_t end = 0;
    for (size_t i = 0; i < count; ++i) {
        Tensor *t = &tensors[i];
        if (t->offset % alignment != 0) return "invalid GGUF tensor offset alignment";
        if (t->offset > remaining(r) || t->bytes > remaining(r) - (size_t)t->offset) {
            return "GGUF tensor range extends beyond the file";
        }
        if (t->offset < end) return "overlapping GGUF tensor ranges";
        end = (size_t)t->offset + t->bytes;
        t->offset += r->pos;
    }

    if (count > 1) {
        qsort(tensors, count, sizeof(*tensors), compare_names);
        for (size_t i = 1; i < count; ++i) {
            if (compare_names(&tensors[i - 1], &tensors[i]) == 0) {
                return "duplicate tensor name in GGUF file";
            }
        }
    }
    return NULL;
}

static march_value encode_index(const Tensor *tensors, size_t count) {
    march_value entries = march_list_nil();
    for (size_t i = count; i > 0; --i) {
        const Tensor *t = &tensors[i - 1];
        march_value shape = march_list_nil();
        for (uint32_t d = 0; d < t->rank; ++d) {
            shape = march_list_cons(march_make_int((int64_t)t->dimensions[d]), shape);
        }
        march_value fields[] = {
            (int64_t)t->count,
            t->dtype,
            march_str_new(t->name.ptr, t->name.len),
            (int64_t)t->offset,
            shape,
        };
        march_value entry = march_make_record("count:i;dtype:i;name:p;offset:i;shape:p;", 5, fields);
        entries = march_list_cons(entry, entries);
    }
    return march_ok(entries);
}

march_value march_ml_gguf_index(march_value contents) {
    march_slice file = march_str_borrow(contents);
    if (file.len > MAX_MARCH_INT) return gguf_error("GGUF file exceeds the March byte range");

    Reader r = {file.ptr, file.len, 0};
    uint32_t version;
    uint64_t tensor_count, metadata_count;
    const uint8_t *magic = take(&r, 4);
    if (!magic || memcmp(magic, "GGUF", 4) != 0) return gguf_error("invalid GGUF magic");
    if (!read_u32(&r, &version) || version != 3) {
        return gguf_error("unsupported GGUF version or byte order; expected little-endian v3");
    }
    if (!read_u64(&r, &tensor_count) || !read_u64(&r, &metadata_count)) {
        return gguf_error("truncated GGUF header counts");
    }

    size_t alignment = default_alignment;
    const char *error = read_metadata(&r, metadata_count, &alignment);
    if (error) return gguf_error(error);
    if (tensor_count > remaining(&r) / 24 || tensor_count > SIZE_MAX / sizeof(Tensor)) {
        return gguf_error("invalid GGUF tensor count");
    }
    size_t count = (size_t)tensor_count;
    Tensor *tensors = count ? malloc(count * sizeof(*tensors)) : NULL;
    if (count && !tensors) return gguf_error("could not allocate GGUF tensor index");

    for (size_t i = 0; i < count; ++i) {
        error = read_tensor(&r, &tensors[i]);
        if (error) break;
    }
    if (!error) error = check_layout(&r, tensors, count, alignment);
    march_value result = error ? gguf_error(error) : encode_index(tensors, count);
    free(tensors);
    return result;
}

static uint32_t f16_bits(uint32_t half) {
    const uint32_t sign = (half & 0x8000) << 16;
    uint32_t exponent = (half >> 10) & 0x1f;
    uint32_t fraction = half & 0x03ff;

    if (exponent == 0) {
        if (fraction == 0) return sign;
        exponent = 113;
        while ((fraction & 0x0400) == 0) {
            fraction <<= 1;
            --exponent;
        }
        fraction &= 0x03ff;
    } else {
        exponent = exponent == 0x1f ? 255 : exponent + 112;
    }

    return sign | (exponent << 23) | (fraction << 13);
}

static float read_f16(const uint8_t *data) {
    uint32_t bits = f16_bits(le16(data));
    float value;
    memcpy(&value, &bits, sizeof(bits));
    return value;
}

static void decode_f32(const uint8_t *data, float *out, size_t count) {
    const uint16_t endian_test = 1;
    if (*(const uint8_t *)&endian_test == 1) {
        memcpy(out, data, count * sizeof(*out));
    } else {
        for (size_t i = 0; i < count; ++i, data += 4) {
            uint32_t bits = le32(data);
            memcpy(out + i, &bits, sizeof(bits));
        }
    }
}

static void decode_f16(const uint8_t *data, float *out, size_t count) {
    for (size_t i = 0; i < count; ++i, data += 2) {
        uint32_t bits = f16_bits(le16(data));
        memcpy(out + i, &bits, sizeof(bits));
    }
}

static void decode_bf16(const uint8_t *data, float *out, size_t count) {
    for (size_t i = 0; i < count; ++i, data += 2) {
        uint32_t bits = le16(data) << 16;
        memcpy(out + i, &bits, sizeof(bits));
    }
}

static void decode_q4_0(const uint8_t *data, float *out, size_t blocks) {
    for (size_t b = 0; b < blocks; ++b, data += q4_0_bytes, out += quant_block) {
        float scale = read_f16(data);
        for (size_t j = 0; j < quant_block / 2; ++j) {
            uint8_t packed = data[2 + j];
            out[j] = ((packed & 0x0f) - 8) * scale;
            out[j + quant_block / 2] = ((packed >> 4) - 8) * scale;
        }
    }
}

static void decode_q8_0(const uint8_t *data, float *out, size_t blocks) {
    for (size_t b = 0; b < blocks; ++b, data += q8_0_bytes, out += quant_block) {
        float scale = read_f16(data);
        for (size_t j = 0; j < quant_block; ++j) {
            int quant = data[2 + j];
            if (quant >= 128) quant -= 256;
            out[j] = quant * scale;
        }
    }
}

march_value march_ml_gguf_decode(march_value contents, int64_t offset, int64_t count,
                                 int64_t dtype) {
    const GgmlType *type = ggml_type((uint64_t)dtype);
    if (!type) return gguf_error("unknown GGML tensor type");
    if (!type->decode) {
        char message[80];
        snprintf(message, sizeof(message), "unsupported GGML tensor type %s", type->name);
        return gguf_error(message);
    }
    march_slice file = march_str_borrow(contents);
    if (offset < 0 || (uint64_t)offset > file.len || count < 0 || count % type->elements != 0) {
        return gguf_error("invalid GGUF tensor byte range");
    }
    uint64_t blocks = (uint64_t)count / type->elements;
    if (blocks > (file.len - (size_t)offset) / type->bytes) {
        return gguf_error("invalid GGUF tensor byte range");
    }
    float *out;
    march_value array = march_f32_arr_alloc(count, &out);
    if (!array) return gguf_error("decoded GGUF tensor is too large");
    type->decode(file.ptr + (size_t)offset, out, (size_t)blocks);
    return march_ok(array);
}

typedef struct {
    const uint8_t *data;
    const GgmlType *type;
    size_t row_bytes;
    int rows;
    int cols;
} PackedMatrix;

static const char *packed_matrix(march_value contents, int64_t offset, int64_t dtype,
                                 int64_t rows, int64_t cols, PackedMatrix *matrix) {
    if (dtype != ggml_q4_0 && dtype != ggml_q8_0) {
        return "packed GGUF matrices require Q4_0 or Q8_0";
    }
    if (rows <= 0 || rows > INT_MAX || cols <= 0 || cols > INT_MAX ||
        cols % quant_block != 0) {
        return "invalid packed GGUF matrix shape";
    }
    const GgmlType *type = &ggml_types[dtype];
    size_t row_bytes = (size_t)(cols / quant_block) * type->bytes;
    march_slice file = march_str_borrow(contents);
    if (offset < 0 || (uint64_t)offset > file.len ||
        (uint64_t)rows > (file.len - (size_t)offset) / row_bytes) {
        return "invalid packed GGUF matrix byte range";
    }
    *matrix = (PackedMatrix){file.ptr + (size_t)offset, type, row_bytes, (int)rows, (int)cols};
    return NULL;
}

static int packed_tile_size(int remaining, int limit) {
    return remaining < limit ? remaining : limit;
}

/* Bound decoded weight scratch to 4 MiB, with column tiles on block boundaries. */
static float *packed_tile_alloc(const PackedMatrix *matrix) {
    return malloc((size_t)packed_tile_size(matrix->rows, packed_tile_rows) *
                  (size_t)packed_tile_size(matrix->cols, packed_tile_cols) * sizeof(float));
}

static void decode_packed_tile(const PackedMatrix *matrix, int row, int col,
                               int rows, int cols, float *tile) {
    const uint8_t *source = matrix->data + (size_t)row * matrix->row_bytes;
    size_t col_bytes = (size_t)(col / quant_block) * matrix->type->bytes;
    for (int i = 0; i < rows; ++i) {
        matrix->type->decode(source + (size_t)i * matrix->row_bytes + col_bytes,
                             tile + (size_t)i * (size_t)cols, (size_t)(cols / quant_block));
    }
}

march_value march_ml_gguf_matrix_matmul(march_value contents, int64_t offset, int64_t dtype,
                                        int64_t rows, int64_t cols, march_value input_value) {
    PackedMatrix matrix;
    const char *error = packed_matrix(contents, offset, dtype, rows, cols, &matrix);
    if (error) return gguf_error(error);
    march_f32_slice input = march_f32_arr_borrow(input_value);
    if (input.len <= 0 || input.len % matrix.cols != 0 || input.len / matrix.cols > INT_MAX) {
        return gguf_error("invalid packed GGUF matmul input shape");
    }
    int tokens = (int)(input.len / matrix.cols);

    float *tile = packed_tile_alloc(&matrix);
    if (!tile) return gguf_error("could not allocate packed GGUF matrix scratch");
    float *out;
    march_value result = march_f32_arr_alloc((int64_t)tokens * matrix.rows, &out);
    if (!result) {
        free(tile);
        return gguf_error("packed GGUF matmul result is too large");
    }

    for (int row = 0; row < matrix.rows;) {
        int tile_rows = packed_tile_size(matrix.rows - row, packed_tile_rows);
        for (int col = 0; col < matrix.cols;) {
            int tile_cols = packed_tile_size(matrix.cols - col, packed_tile_cols);
            decode_packed_tile(&matrix, row, col, tile_rows, tile_cols, tile);
            float beta = col == 0 ? 0.0f : 1.0f;
            if (tokens == 1) {
                cblas_sgemv(CblasRowMajor, CblasNoTrans, tile_rows, tile_cols, 1.0f,
                            tile, tile_cols, input.ptr + col, 1, beta, out + row, 1);
            } else {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, tokens, tile_rows,
                            tile_cols, 1.0f, input.ptr + col, matrix.cols, tile, tile_cols,
                            beta, out + row, matrix.rows);
            }
            col += tile_cols;
        }
        row += tile_rows;
    }
    free(tile);
    return march_ok(result);
}

march_value march_ml_gguf_matrix_gather(march_value contents, int64_t offset, int64_t dtype,
                                        int64_t rows, int64_t cols, march_value ids) {
    PackedMatrix matrix;
    const char *error = packed_matrix(contents, offset, dtype, rows, cols, &matrix);
    if (error) return gguf_error(error);

    int indices[max_gather_ids];
    int count = 0;
    while (march_variant_tag(ids) == 1) {
        if (count == max_gather_ids) return gguf_error("too many packed GGUF gather IDs");
        int64_t index = march_get_int(march_variant_field(ids, 0));
        if (index < 0 || index >= matrix.rows) return gguf_error("packed GGUF gather ID is out of range");
        indices[count++] = (int)index;
        ids = march_variant_field(ids, 1);
    }

    float *out;
    march_value result = march_f32_arr_alloc((int64_t)count * matrix.cols, &out);
    if (!result) return gguf_error("packed GGUF gather result is too large");
    for (int i = 0; i < count; ++i) {
        decode_packed_tile(&matrix, indices[i], 0, 1, matrix.cols,
                           out + (size_t)i * (size_t)matrix.cols);
    }
    return march_ok(result);
}

march_value march_ml_gguf_matrix_argmax(march_value contents, int64_t offset, int64_t dtype,
                                        int64_t rows, int64_t cols, march_value input_value) {
    PackedMatrix matrix;
    const char *error = packed_matrix(contents, offset, dtype, rows, cols, &matrix);
    if (error) return gguf_error(error);
    march_f32_slice input = march_f32_arr_borrow(input_value);
    if (input.len <= 0 || input.len % matrix.cols != 0) {
        return gguf_error("invalid packed GGUF argmax input shape");
    }

    int max_tile_cols = packed_tile_size(matrix.cols, packed_tile_cols);
    float *tile = malloc((size_t)max_tile_cols * sizeof(*tile));
    if (!tile) return gguf_error("could not allocate packed GGUF matrix scratch");
    const float *last = input.ptr + (input.len - matrix.cols);
    float best_score = 0.0f;
    int best = 0;
    for (int row = 0; row < matrix.rows; ++row) {
        /* Use the same reduction for every row. GEMV can round identical rows
           differently when its kernel changes for the final row tile. */
        float score = 0.0f;
        for (int col = 0; col < matrix.cols;) {
            int tile_cols = packed_tile_size(matrix.cols - col, max_tile_cols);
            decode_packed_tile(&matrix, row, col, 1, tile_cols, tile);
            score += cblas_sdot(tile_cols, tile, 1, last + col, 1);
            col += tile_cols;
        }
        if (row == 0 || score > best_score) {
            best_score = score;
            best = row;
        }
    }
    free(tile);
    return march_ok(march_make_int(best));
}
