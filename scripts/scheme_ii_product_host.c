// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <cuda.h>
#include <limits.h>
#include <nvrtc.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_once_t initialized = PTHREAD_ONCE_INIT;
static CUcontext product_context;
static CUdevice product_device;
static CUmodule product_module;
static CUfunction products_function;
static int initialization_status = 2;

static char* read_file(const char* path)
{
    FILE* file = fopen(path, "rb");
    if (!file) return NULL;
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return NULL;
    }
    long size = ftell(file);
    if (size < 0 || (uintmax_t)size >= SIZE_MAX) {
        fclose(file);
        return NULL;
    }
    rewind(file);
    char* text = malloc((size_t)size + 1);
    if (!text) {
        fclose(file);
        return NULL;
    }
    if (fread(text, 1, (size_t)size, file) != (size_t)size) {
        free(text);
        fclose(file);
        return NULL;
    }
    text[size] = 0;
    fclose(file);
    return text;
}

static char* include_option(const char* path)
{
    const size_t size = strlen(path);
    if (size > SIZE_MAX - 3) return NULL;
    char* option = malloc(size + 3);
    if (option) {
        memcpy(option, "-I", 2);
        memcpy(option + 2, path, size + 1);
    }
    return option;
}

static void release_module(void)
{
    if (!product_context) return;
    CUcontext previous;
    if (cuCtxPushCurrent(product_context) == CUDA_SUCCESS) {
        if (product_module) cuModuleUnload(product_module);
        cuCtxPopCurrent(&previous);
    }
    cuDevicePrimaryCtxRelease(product_device);
    product_context = NULL;
    product_module = NULL;
    products_function = NULL;
}

static void initialize_module(void)
{
    const char* source_path = getenv("SCHEME_II_SOURCE");
    const char* paths[] = {getenv("KERNEL_FLOAT_INCLUDE"),
                           getenv("CUDA_INCLUDE"), getenv("LINALG_INCLUDE")};
    if (!source_path || !paths[0] || !paths[1] || !paths[2]) return;
    char* source = read_file(source_path);
    char* includes[3] = {NULL, NULL, NULL};
    char* ptx = NULL;
    nvrtcProgram program = NULL;
    CUcontext previous;
    int pushed = 0;
    if (!source) return;
    for (int i = 0; i < 3; ++i) {
        includes[i] = include_option(paths[i]);
        if (!includes[i]) goto cleanup;
    }
    if (nvrtcCreateProgram(&program, source, "scheme_ii_product.cu", 0, NULL,
                           NULL) != NVRTC_SUCCESS)
        goto cleanup;
    // PTX is JIT-compiled for the visible device, including architectures
    // newer than the runtime compiler. Product proofs require separate adds.
    const char* options[] = {"--std=c++17",  "--gpu-architecture=compute_80",
                             "--fmad=false", includes[0],
                             includes[1],    includes[2]};
    if (nvrtcCompileProgram(program, 6, options) != NVRTC_SUCCESS) {
        size_t size = 0;
        if (nvrtcGetProgramLogSize(program, &size) == NVRTC_SUCCESS) {
            char* log = calloc(size + 1, 1);
            if (log) {
                if (nvrtcGetProgramLog(program, log) == NVRTC_SUCCESS)
                    fputs(log, stderr);
                free(log);
            }
        }
        goto cleanup;
    }
    size_t size = 0;
    if (nvrtcGetPTXSize(program, &size) != NVRTC_SUCCESS) goto cleanup;
    ptx = malloc(size);
    if (!ptx || nvrtcGetPTX(program, ptx) != NVRTC_SUCCESS) goto cleanup;
    if (cuInit(0) != CUDA_SUCCESS ||
        cuDeviceGet(&product_device, 0) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&product_context, product_device) !=
            CUDA_SUCCESS)
        goto cleanup;
    if (cuCtxPushCurrent(product_context) != CUDA_SUCCESS) goto cleanup;
    pushed = 1;
    if (cuModuleLoadData(&product_module, ptx) != CUDA_SUCCESS ||
        cuModuleGetFunction(&products_function, product_module,
                            "scheme_ii_products") != CUDA_SUCCESS)
        goto cleanup;
    if (atexit(release_module) != 0) goto cleanup;
    initialization_status = 0;
cleanup:
    if (pushed && cuCtxPopCurrent(&previous) != CUDA_SUCCESS)
        initialization_status = 2;
    if (initialization_status) release_module();
    if (program) nvrtcDestroyProgram(&program);
    for (int i = 0; i < 3; ++i)
        free(includes[i]);
    free(ptx);
    free(source);
}

int scheme_ii_products_launch_v1(const double* const* left,
                                 const double* const* right, const int* lengths,
                                 int count, double* out)
{
    if (count < 0 || (count > 0 && (!left || !right || !lengths || !out)))
        return 1;
    if (count == 0) return 0;
    if ((size_t)count > SIZE_MAX / sizeof(int) - 1 ||
        (size_t)count > SIZE_MAX / sizeof(double))
        return 1;
    size_t total = 0;
    for (int i = 0; i < count; ++i) {
        if (lengths[i] < 0 || (lengths[i] > 0 && (!left[i] || !right[i])) ||
            (size_t)lengths[i] > SIZE_MAX / sizeof(double) - total ||
            (size_t)lengths[i] > INT_MAX - total)
            return 1;
        total += (size_t)lengths[i];
    }
    if (total == 0) {
        memset(out, 0, (size_t)count * sizeof(double));
        return 0;
    }
    if (pthread_once(&initialized, initialize_module) != 0 ||
        initialization_status)
        return 2;
    int status = 3;
    const size_t bytes = total * sizeof(double);
    const size_t offset_bytes = ((size_t)count + 1) * sizeof(int);
    const size_t output_bytes = (size_t)count * sizeof(double);
    double* packed_left = malloc(bytes);
    double* packed_right = malloc(bytes);
    double* values = malloc(output_bytes);
    int* offsets = malloc(offset_bytes);
    CUdeviceptr device_left = 0, device_right = 0, device_offsets = 0,
                device_out = 0;
    CUcontext previous;
    int pushed = 0;
    if (!packed_left || !packed_right || !values || !offsets) goto cleanup;
    offsets[0] = 0;
    for (int i = 0; i < count; ++i) {
        const size_t size = (size_t)lengths[i] * sizeof(double);
        if (size) {
            memcpy(packed_left + offsets[i], left[i], size);
            memcpy(packed_right + offsets[i], right[i], size);
        }
        offsets[i + 1] = offsets[i] + lengths[i];
    }
#define CHECK_CUDA(call)          \
    do {                          \
        status = (int)(call);     \
        if (status) goto cleanup; \
    } while (0)
    CHECK_CUDA(cuCtxPushCurrent(product_context));
    pushed = 1;
    CHECK_CUDA(cuMemAlloc(&device_left, bytes));
    CHECK_CUDA(cuMemAlloc(&device_right, bytes));
    CHECK_CUDA(cuMemAlloc(&device_offsets, offset_bytes));
    CHECK_CUDA(cuMemAlloc(&device_out, output_bytes));
    CHECK_CUDA(cuMemcpyHtoD(device_left, packed_left, bytes));
    CHECK_CUDA(cuMemcpyHtoD(device_right, packed_right, bytes));
    CHECK_CUDA(cuMemcpyHtoD(device_offsets, offsets, offset_bytes));
    void* args[] = {&device_left, &device_right, &device_offsets, &device_out};
    CHECK_CUDA(cuLaunchKernel(products_function, (unsigned)count, 1, 1, 32, 1,
                              1, 0, NULL, args, NULL));
    CHECK_CUDA(cuMemcpyDtoH(values, device_out, output_bytes));
#undef CHECK_CUDA
cleanup:
    if (pushed) {
        CUdeviceptr buffers[] = {device_left, device_right, device_offsets,
                                 device_out};
        for (int i = 0; i < 4; ++i) {
            if (buffers[i]) {
                const int freed = (int)cuMemFree(buffers[i]);
                if (!status) status = freed;
            }
        }
        const int popped = (int)cuCtxPopCurrent(&previous);
        if (!status) status = popped;
    }
    if (!status) {
        memcpy(out, values, output_bytes);
        printf("kernel_float_device_launch=1\n");
        fflush(stdout);
    }
    free(packed_left);
    free(packed_right);
    free(values);
    free(offsets);
    return status;
}

int scheme_ii_product_launch_v2(const double* left, const double* right, int n,
                                double* out)
{
    return scheme_ii_products_launch_v1(&left, &right, &n, 1, out);
}

int scheme_ii_product_launch(const double* left, const double* right, int n,
                             double* out)
{
    return scheme_ii_product_launch_v2(left, right, n, out);
}
