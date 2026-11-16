// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// nvrtc launch of the Scheme I and Scheme II device products.
#include <cuda.h>
#include <nvrtc.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_once_t initialized = PTHREAD_ONCE_INIT;
static CUcontext product_context;
static CUdevice product_device;
static CUmodule scheme_i_module;
static CUmodule scheme_ii_module;
static CUfunction scheme_i_function;
static CUfunction scheme_ii_function;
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
    if (size < 0) {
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

static int compile_kernel(const char* source_path, const char* kernel,
                          CUmodule* module, CUfunction* function)
{
    const char* cuda_include = getenv("CUDA_INCLUDE");
    const char* linalg_include = getenv("LINALG_INCLUDE");
    if (!source_path || !cuda_include || !linalg_include) return 2;
    char* source = read_file(source_path);
    if (!source) return 2;
    char option_cuda[512];
    char option_linalg[512];
    snprintf(option_cuda, sizeof option_cuda, "-I%s", cuda_include);
    snprintf(option_linalg, sizeof option_linalg, "-I%s", linalg_include);
    const char* options[] = {"--std=c++17", "--gpu-architecture=compute_80",
                             "--fmad=false", option_cuda, option_linalg};
    nvrtcProgram program;
    if (nvrtcCreateProgram(&program, source, source_path, 0, NULL, NULL) !=
        NVRTC_SUCCESS) {
        free(source);
        return 2;
    }
    free(source);
    if (nvrtcCompileProgram(program, 5, options) != NVRTC_SUCCESS) {
        size_t log_size = 0;
        if (nvrtcGetProgramLogSize(program, &log_size) == NVRTC_SUCCESS) {
            char* log = calloc(log_size + 1, 1);
            if (log && nvrtcGetProgramLog(program, log) == NVRTC_SUCCESS)
                fputs(log, stderr);
            free(log);
        }
        nvrtcDestroyProgram(&program);
        return 2;
    }
    size_t ptx_size = 0;
    if (nvrtcGetPTXSize(program, &ptx_size) != NVRTC_SUCCESS) {
        nvrtcDestroyProgram(&program);
        return 2;
    }
    char* ptx = malloc(ptx_size);
    int status = 2;
    if (ptx && nvrtcGetPTX(program, ptx) == NVRTC_SUCCESS &&
        cuModuleLoadData(module, ptx) == CUDA_SUCCESS &&
        cuModuleGetFunction(function, *module, kernel) == CUDA_SUCCESS)
        status = 0;
    free(ptx);
    nvrtcDestroyProgram(&program);
    return status;
}

static void release_module(void)
{
    if (!product_context) return;
    CUcontext previous;
    if (cuCtxPushCurrent(product_context) == CUDA_SUCCESS) {
        if (scheme_i_module) cuModuleUnload(scheme_i_module);
        if (scheme_ii_module) cuModuleUnload(scheme_ii_module);
        cuCtxPopCurrent(&previous);
    }
    cuDevicePrimaryCtxRelease(product_device);
    product_context = NULL;
}

static void initialize_module(void)
{
    if (cuInit(0) != CUDA_SUCCESS ||
        cuDeviceGet(&product_device, 0) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&product_context, product_device) !=
            CUDA_SUCCESS)
        return;
    if (cuCtxPushCurrent(product_context) != CUDA_SUCCESS) return;
    initialization_status = 0;
    if (compile_kernel(getenv("SCHEME_I_SOURCE"), "scheme_i_product",
                       &scheme_i_module, &scheme_i_function) != 0 ||
        compile_kernel(getenv("SCHEME_II_NATIVE_SOURCE"),
                       "scheme_ii_native_product", &scheme_ii_module,
                       &scheme_ii_function) != 0)
        initialization_status = 2;
    CUcontext previous;
    cuCtxPopCurrent(&previous);
    if (initialization_status)
        release_module();
    else
        atexit(release_module);
}

static int launch_dot(CUfunction function, const double* left,
                      const double* right, int n, double* out,
                      const char* label)
{
    if (initialization_status || !function || n < 0 || !out) return 2;
    if (n > 0 && (!left || !right)) return 2;
    CUcontext previous;
    int pushed = 0;
    int status = 0;
    CUdeviceptr device_left = 0, device_right = 0, device_out = 0;
    if (cuCtxPushCurrent(product_context) != CUDA_SUCCESS) return 2;
    pushed = 1;
    const size_t bytes = (size_t)n * sizeof(double);
    if (cuMemAlloc(&device_left, bytes ? bytes : 1) != CUDA_SUCCESS ||
        cuMemAlloc(&device_right, bytes ? bytes : 1) != CUDA_SUCCESS ||
        cuMemAlloc(&device_out, sizeof(double)) != CUDA_SUCCESS)
        status = 2;
    if (!status && bytes &&
        (cuMemcpyHtoD(device_left, left, bytes) != CUDA_SUCCESS ||
         cuMemcpyHtoD(device_right, right, bytes) != CUDA_SUCCESS))
        status = 2;
    void* args[] = {&device_left, &device_right, &n, &device_out};
    if (!status && cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, NULL, args,
                                  NULL) != CUDA_SUCCESS)
        status = 2;
    if (!status &&
        cuMemcpyDtoH(out, device_out, sizeof(double)) != CUDA_SUCCESS)
        status = 2;
    if (device_left) cuMemFree(device_left);
    if (device_right) cuMemFree(device_right);
    if (device_out) cuMemFree(device_out);
    if (pushed) cuCtxPopCurrent(&previous);
    if (!status) {
        printf("%s\n", label);
        fflush(stdout);
    }
    return status;
}

int scheme_i_product_launch_v1(const double* left, const double* right, int n,
                               double* out)
{
    pthread_once(&initialized, initialize_module);
    return launch_dot(scheme_i_function, left, right, n, out,
                      "scheme1_device_launch=1");
}

int scheme_ii_native_launch_v1(const double* left, const double* right, int n,
                               double* out)
{
    pthread_once(&initialized, initialize_module);
    return launch_dot(scheme_ii_function, left, right, n, out,
                      "scheme2_device_launch=1");
}
