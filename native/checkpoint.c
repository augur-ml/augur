#define _POSIX_C_SOURCE 200809L
#include "march_ffi.h"

#include <errno.h>
#include <float.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "SafeTensors FP32 requires an IEEE-754 binary32 float");

static march_value checkpoint_error(const char *message) {
    return march_err(march_str_new((const uint8_t *)message, strlen(message)));
}

static march_value checkpoint_io_error(const char *operation, int error) {
    char message[256];
    snprintf(message, sizeof(message), "%s: %s", operation, strerror(error));
    return checkpoint_error(message);
}

march_value march_ml_checkpoint_format_rate(double rate) {
    locale_t numeric_locale = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
    if (!numeric_locale) return checkpoint_io_error("format checkpoint learning rate", errno);
    locale_t previous = uselocale(numeric_locale);
    if (!previous) {
        int error = errno;
        freelocale(numeric_locale);
        return checkpoint_io_error("format checkpoint learning rate", error);
    }

    char text[64];
    int length = snprintf(text, sizeof(text), "%.*g", DBL_DECIMAL_DIG, rate);
    uselocale(previous);
    freelocale(numeric_locale);
    if (length < 0 || (size_t)length >= sizeof(text)) {
        return checkpoint_error("could not format checkpoint learning rate");
    }
    return march_ok(march_str_new((const uint8_t *)text, (size_t)length));
}

static int write_all(int fd, const void *data, size_t length) {
    const uint8_t *bytes = data;
    while (length) {
        size_t chunk = length < (1u << 20) ? length : (1u << 20);
        ssize_t written = write(fd, bytes, chunk);
        if (written < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (written == 0) {
            errno = EIO;
            return -1;
        }
        bytes += (size_t)written;
        length -= (size_t)written;
    }
    return 0;
}

static int write_tensor(int fd, march_f32_slice tensor) {
    if (tensor.len < 0 || (uint64_t)tensor.len > SIZE_MAX / sizeof(float)) {
        errno = EOVERFLOW;
        return -1;
    }
    size_t count = (size_t)tensor.len;
    const uint16_t endian_test = 1;
    if (*(const uint8_t *)&endian_test == 1) {
        return write_all(fd, tensor.ptr, count * sizeof(float));
    }

    uint8_t block[4096];
    for (size_t offset = 0; offset < count;) {
        size_t chunk = count - offset;
        if (chunk > sizeof(block) / 4) chunk = sizeof(block) / 4;
        for (size_t i = 0; i < chunk; ++i) {
            uint32_t bits;
            memcpy(&bits, tensor.ptr + offset + i, sizeof(bits));
            for (size_t j = 0; j < 4; ++j) block[4 * i + j] = (uint8_t)(bits >> (8 * j));
        }
        if (write_all(fd, block, chunk * 4) < 0) return -1;
        offset += chunk;
    }
    return 0;
}

static int write_contents(int fd, march_slice header, size_t padding, march_value tensors) {
    uint64_t header_length = (uint64_t)(header.len + padding);
    uint8_t prefix[8];
    for (size_t i = 0; i < sizeof(prefix); ++i) prefix[i] = (uint8_t)(header_length >> (8 * i));
    if (write_all(fd, prefix, sizeof(prefix)) < 0 || write_all(fd, header.ptr, header.len) < 0 ||
        write_all(fd, "       ", padding) < 0) return -1;

    // The March header builder lists these arrays in the same order as the offsets.
    while (march_variant_tag(tensors) == 1) {
        march_f32_slice tensor = march_f32_arr_borrow(march_variant_field(tensors, 0));
        if (write_tensor(fd, tensor) < 0) return -1;
        tensors = march_variant_field(tensors, 1);
    }
    return 0;
}

march_value march_ml_checkpoint_write(march_value destination, march_value header_value, march_value tensors) {
    march_slice path = march_str_borrow(destination);
    march_slice header = march_str_borrow(header_value);
    size_t padding = (8 - header.len % 8) % 8;
    if (path.len == 0 || path.len == SIZE_MAX || memchr(path.ptr, 0, path.len) || path.ptr[path.len - 1] == '/') {
        return checkpoint_error("invalid checkpoint destination path");
    }
    if (header.len == 0 || header.len > 100000000 - padding || header.ptr[0] != '{' ||
        !march_utf8_valid(header.ptr, header.len)) {
        return checkpoint_error("invalid or oversized SafeTensors header");
    }

    char *name = malloc(path.len + 1);
    if (!name) return checkpoint_io_error("allocate checkpoint path", errno);
    memcpy(name, path.ptr, path.len);
    name[path.len] = '\0';
    const char *slash = strrchr(name, '/');
    size_t parent = slash ? (size_t)(slash - name) + 1 : 0;
    // Keep the temporary name disjoint even when the requested file has our usual prefix.
    const char prefix[] = ".march-checkpoint.";
    const char *pattern = strncmp(name + parent, prefix, sizeof(prefix) - 1) == 0
                          ? ".march-staged.XXXXXX" : ".march-checkpoint.XXXXXX";
    size_t pattern_size = strlen(pattern) + 1;
    char *temporary = parent <= SIZE_MAX - pattern_size ? malloc(parent + pattern_size) : NULL;
    if (!temporary) {
        free(name);
        return checkpoint_error("could not allocate sibling checkpoint path");
    }
    memcpy(temporary, name, parent);
    memcpy(temporary + parent, pattern, pattern_size);

    const char *operation = "create temporary checkpoint";
    int fd = mkstemp(temporary);
    int failure = fd < 0 ? errno : 0;
    if (fd >= 0) {
        operation = "write checkpoint";
        if (write_contents(fd, header, padding, tensors) < 0) failure = errno;
        if (!failure) {
            operation = "sync checkpoint";
            int status;
            do { status = fsync(fd); } while (status < 0 && errno == EINTR);
            if (status < 0) failure = errno;
        }
        if (close(fd) < 0 && !failure) {
            operation = "close checkpoint";
            failure = errno;
        }
        if (!failure) {
            operation = "replace checkpoint";
            if (rename(temporary, name) < 0) failure = errno;
        }
        if (failure) unlink(temporary);
    }
    free(temporary);
    free(name);
    if (failure) return checkpoint_io_error(operation, failure);
    return march_ok(march_make_bool(1));
}
