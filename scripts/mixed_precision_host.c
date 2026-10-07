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

static double launch_dot(CUfunction function, CUdeviceptr left, CUdeviceptr right,
                         int n, CUdeviceptr out)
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
    const char* names[] = {"dot_f64", "dot_f16", "dot_bf16"};
    const char* labels[] = {"binary64", "half", "bfloat16"};
    printf("storage=binary64\n");
    for (int i = 0; i < 3; ++i) {
        CUfunction function;
        if (cuModuleGetFunction(&function, module, names[i]) != CUDA_SUCCESS)
            die(names[i]);
        double elapsed = 0;
        double value = 0;
        for (int rep = 0; rep < 20; ++rep)
            elapsed += launch_dot(function, d_left, d_right, n, d_out);
        cuMemcpyDtoH(&value, d_out, sizeof value);
        printf("%s_result=%.17g %s_seconds=%.9f\n", labels[i], value, labels[i],
               elapsed / 20.0);
    }
    return 0;
}
