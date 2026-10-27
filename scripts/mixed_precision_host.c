#include <cuda.h>
#include <nvrtc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void die(const char* what)
{
    fprintf(stderr, "%s\n", what);
    exit(1);
}

static char* read_file(const char* path, size_t* length)
{
    FILE* file = fopen(path, "rb");
    if (!file) die("open source");
    if (fseek(file, 0, SEEK_END) != 0) die("seek");
    long size = ftell(file);
    if (size < 0) die("size");
    rewind(file);
    char* text = malloc((size_t)size + 1);
    if (!text) die("malloc");
    if (fread(text, 1, (size_t)size, file) != (size_t)size) die("read");
    text[size] = 0;
    fclose(file);
    *length = (size_t)size;
    return text;
}

static double seconds_since(const struct timespec* start)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (now.tv_sec - start->tv_sec) + 1e-9 * (now.tv_nsec - start->tv_nsec);
}

static double launch_dot(CUfunction function, CUdeviceptr left,
                         CUdeviceptr right, int n, CUdeviceptr out)
{
    void* args[] = {&left, &right, &n, &out};
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    if (cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, 0, args, NULL) !=
        CUDA_SUCCESS)
        die("cuLaunchKernel");
    if (cuCtxSynchronize() != CUDA_SUCCESS) die("cuCtxSynchronize");
    return seconds_since(&start);
}

int main(int argc, char** argv)
{
    const char* source_path =
        argc > 1 ? argv[1] : "scripts/mixed_precision_product.cu";
    const char* kernel_float_include = getenv("KERNEL_FLOAT_INCLUDE");
    const char* cuda_include = getenv("CUDA_INCLUDE");
    if (kernel_float_include == NULL || cuda_include == NULL)
        die("set KERNEL_FLOAT_INCLUDE and CUDA_INCLUDE");

    size_t length = 0;
    char* source = read_file(source_path, &length);
    nvrtcProgram program;
    if (nvrtcCreateProgram(&program, source, "mixed_precision_product.cu", 0,
                           NULL, NULL) != NVRTC_SUCCESS)
        die("nvrtcCreateProgram");
    char include_kernel[1024];
    char include_cuda[1024];
    snprintf(include_kernel, sizeof include_kernel, "-I%s",
             kernel_float_include);
    snprintf(include_cuda, sizeof include_cuda, "-I%s", cuda_include);
    const char* options[] = {"--std=c++17", "--gpu-architecture=sm_80",
                             include_kernel, include_cuda};
    nvrtcResult compiled = nvrtcCompileProgram(program, 4, options);
    size_t log_size = 0;
    nvrtcGetProgramLogSize(program, &log_size);
    char* log = calloc(log_size + 1, 1);
    nvrtcGetProgramLog(program, log);
    if (log_size > 1) fputs(log, stderr);
    if (compiled != NVRTC_SUCCESS) die("nvrtcCompileProgram");

    size_t cubin_size = 0;
    nvrtcGetCUBINSize(program, &cubin_size);
    char* cubin = malloc(cubin_size);
    if (nvrtcGetCUBIN(program, cubin) != NVRTC_SUCCESS) die("nvrtcGetCUBIN");
    if (cuInit(0) != CUDA_SUCCESS) die("cuInit");
    CUdevice device;
    if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) die("cuDeviceGet");
    CUcontext context;
    if (cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS) die("ctx");
    cuCtxSetCurrent(context);
    CUmodule module;
    if (cuModuleLoadData(&module, cubin) != CUDA_SUCCESS)
        die("cuModuleLoadData");

    const int n = 8;
    double left[8] = {1, 2, 3, 4, 0.5, -1, 1.5, 2.5};
    double right[8] = {1, 1, 1, 1, 2, 2, 2, 2};
    CUdeviceptr d_left, d_right, d_out;
    cuMemAlloc(&d_left, sizeof left);
    cuMemAlloc(&d_right, sizeof right);
    cuMemAlloc(&d_out, sizeof(double));
    cuMemcpyHtoD(d_left, left, sizeof left);
    cuMemcpyHtoD(d_right, right, sizeof right);
    CUfunction dot_f64, dot_f16, dot_bf16;
    if (cuModuleGetFunction(&dot_f64, module, "dot_f64") != CUDA_SUCCESS)
        die("dot_f64");
    if (cuModuleGetFunction(&dot_f16, module, "dot_f16") != CUDA_SUCCESS)
        die("dot_f16");
    if (cuModuleGetFunction(&dot_bf16, module, "dot_bf16") != CUDA_SUCCESS)
        die("dot_bf16");
    printf("storage=binary64\n");

    double binary64_seconds = 0;
    for (int rep = 0; rep < 20; ++rep)
        binary64_seconds += launch_dot(dot_f64, d_left, d_right, n, d_out);
    binary64_seconds /= 20.0;
    double binary64_value = 0;
    cuMemcpyDtoH(&binary64_value, d_out, sizeof binary64_value);
    printf("binary64_result=%.17g binary64_seconds=%.9f\n", binary64_value,
           binary64_seconds);

    double half_seconds = 0;
    for (int rep = 0; rep < 20; ++rep)
        half_seconds += launch_dot(dot_f16, d_left, d_right, n, d_out);
    half_seconds /= 20.0;
    double half_value = 0;
    cuMemcpyDtoH(&half_value, d_out, sizeof half_value);
    printf("half_result=%.17g half_seconds=%.9f\n", half_value, half_seconds);

    double bfloat16_seconds = 0;
    for (int rep = 0; rep < 20; ++rep)
        bfloat16_seconds += launch_dot(dot_bf16, d_left, d_right, n, d_out);
    bfloat16_seconds /= 20.0;
    double bfloat16_value = 0;
    cuMemcpyDtoH(&bfloat16_value, d_out, sizeof bfloat16_value);
    printf("bfloat16_result=%.17g bfloat16_seconds=%.9f\n", bfloat16_value,
           bfloat16_seconds);
    return 0;
}
