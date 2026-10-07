#include <cuda.h>
#include <nvrtc.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char* read_file(const char* path, size_t* length)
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
    *length = (size_t)size;
    return text;
}

static CUfunction product_function(void)
{
    static CUfunction function = NULL;
    static int ready = 0;
    if (ready) return function;
    ready = 1;
    const char* source_path = getenv("SCHEME_II_SOURCE");
    const char* kernel_float_include = getenv("KERNEL_FLOAT_INCLUDE");
    const char* cuda_include = getenv("CUDA_INCLUDE");
    const char* linalg_include = getenv("LINALG_INCLUDE");
    if (!source_path || !kernel_float_include || !cuda_include || !linalg_include)
        return NULL;
    size_t length = 0;
    char* source = read_file(source_path, &length);
    if (!source) return NULL;
    nvrtcProgram program;
    if (nvrtcCreateProgram(&program, source, "scheme_ii_product.cu", 0, NULL,
                           NULL) != NVRTC_SUCCESS) {
        free(source);
        return NULL;
    }
    free(source);
    char include_kernel[1024], include_cuda[1024], include_linalg[1024];
    snprintf(include_kernel, sizeof include_kernel, "-I%s", kernel_float_include);
    snprintf(include_cuda, sizeof include_cuda, "-I%s", cuda_include);
    snprintf(include_linalg, sizeof include_linalg, "-I%s", linalg_include);
    const char* options[] = {"--std=c++17", "--gpu-architecture=sm_80",
                             include_kernel, include_cuda, include_linalg};
    nvrtcResult compiled = nvrtcCompileProgram(program, 5, options);
    size_t log_size = 0;
    nvrtcGetProgramLogSize(program, &log_size);
    char* log = calloc(log_size + 1, 1);
    nvrtcGetProgramLog(program, log);
    if (compiled != NVRTC_SUCCESS) {
        fputs(log, stderr);
        free(log);
        return NULL;
    }
    free(log);
    size_t cubin_size = 0;
    nvrtcGetCUBINSize(program, &cubin_size);
    char* cubin = malloc(cubin_size);
    if (!cubin || nvrtcGetCUBIN(program, cubin) != NVRTC_SUCCESS) return NULL;
    if (cuInit(0) != CUDA_SUCCESS) return NULL;
    CUdevice device;
    if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) return NULL;
    CUcontext context;
    if (cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS) return NULL;
    cuCtxSetCurrent(context);
    CUmodule module;
    if (cuModuleLoadData(&module, cubin) != CUDA_SUCCESS) return NULL;
    if (cuModuleGetFunction(&function, module, "scheme_ii_product") !=
        CUDA_SUCCESS)
        return NULL;
    return function;
}

int scheme_ii_product_launch_v2(const double* left, const double* right, int n,
                                double* out)
{
    if (out == NULL || n < 0 || (n > 0 && (left == NULL || right == NULL)))
        return 1;
    if (n == 0) {
        *out = 0.0;
        return 0;
    }
    CUfunction function = product_function();
    if (function == NULL) return 2;
    CUdeviceptr device_left = 0, device_right = 0, device_out = 0;
    size_t bytes = sizeof(double) * (size_t)n;
    if (cuMemAlloc(&device_left, bytes) != CUDA_SUCCESS) return 3;
    if (cuMemAlloc(&device_right, bytes) != CUDA_SUCCESS) return 3;
    if (cuMemAlloc(&device_out, sizeof(double)) != CUDA_SUCCESS) return 3;
    if (cuMemcpyHtoD(device_left, left, bytes) != CUDA_SUCCESS) return 4;
    if (cuMemcpyHtoD(device_right, right, bytes) != CUDA_SUCCESS) return 4;
    void* args[] = {&device_left, &device_right, &n, &device_out};
    CUresult launched =
        cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, 0, args, NULL);
    if (launched != CUDA_SUCCESS) return 5;
    if (cuCtxSynchronize() != CUDA_SUCCESS) return 6;
    double result = 0.0;
    if (cuMemcpyDtoH(&result, device_out, sizeof result) != CUDA_SUCCESS)
        return 4;
    cuMemFree(device_left);
    cuMemFree(device_right);
    cuMemFree(device_out);
    *out = result;
    return 0;
}

int scheme_ii_product_launch(const double* left, const double* right, int n,
                             double* out)
{
    return scheme_ii_product_launch_v2(left, right, n, out);
}
