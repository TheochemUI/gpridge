// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "../TrainingProductApi.h"

#include <gemmul8.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
#if defined(__HIPCC__)
using Handle = hipblasHandle_t;
using Operation = hipblasOperation_t;
constexpr auto normal = HIPBLAS_OP_N;
constexpr auto transposed = HIPBLAS_OP_T;
constexpr auto to_device = hipMemcpyHostToDevice;
constexpr auto to_host = hipMemcpyDeviceToHost;
#define GPU_MALLOC hipMalloc
#define GPU_FREE hipFree
#define GPU_COPY_2D hipMemcpy2D
#define GPU_GET_DEVICE hipGetDevice
#define GPU_SET_DEVICE hipSetDevice
#define GPU_SYNC hipDeviceSynchronize
#define BLAS_CREATE hipblasCreate
#define BLAS_DESTROY hipblasDestroy
#else
using Handle = cublasHandle_t;
using Operation = cublasOperation_t;
constexpr auto normal = CUBLAS_OP_N;
constexpr auto transposed = CUBLAS_OP_T;
constexpr auto to_device = cudaMemcpyHostToDevice;
constexpr auto to_host = cudaMemcpyDeviceToHost;
#define GPU_MALLOC cudaMalloc
#define GPU_FREE cudaFree
#define GPU_COPY_2D cudaMemcpy2D
#define GPU_GET_DEVICE cudaGetDevice
#define GPU_SET_DEVICE cudaSetDevice
#define GPU_SYNC cudaDeviceSynchronize
#define BLAS_CREATE cublasCreate
#define BLAS_DESTROY cublasDestroy
#endif

constexpr int moduli = 20;
constexpr size_t workspace_limit = size_t{256} << 20;

void check(int status, const char* operation)
{
    if (status != 0)
        throw std::runtime_error(std::string(operation) + " returned " +
                                 std::to_string(status));
}

struct Buffer {
    void* pointer = nullptr;
    size_t capacity = 0;
    ~Buffer() { if (pointer) GPU_FREE(pointer); }
    void reserve(size_t bytes)
    {
        if (bytes <= capacity) return;
        if (pointer) check(GPU_FREE(pointer), "device free");
        pointer = nullptr;
        capacity = 0;
        check(GPU_MALLOC(&pointer, bytes), "device allocation");
        capacity = bytes;
    }
    double* data() { return static_cast<double*>(pointer); }
};

struct Workspace {
    int device = 0;
    Handle handle = nullptr;
    Buffer a, b, c, work;
    std::vector<double> result;
    size_t calls = 0;
    double seconds = 0.0;
    ~Workspace()
    {
        GPU_SET_DEVICE(device);
        if (handle) {
            gemmul8::clear_config(handle);
            BLAS_DESTROY(handle);
        }
        std::fprintf(stderr,
                     "[training-product] scheme2 calls=%zu wall_seconds=%.9g "
                     "moduli=%d workspace_bytes=%zu\n",
                     calls, seconds, moduli, work.capacity);
    }
};

void diagnostic(char* error, size_t capacity, const char* text)
{
    if (error && capacity) std::snprintf(error, capacity, "%s", text);
}

size_t matrixBytes(int64_t rows, int64_t columns)
{
    if (rows <= 0 || columns <= 0 ||
        static_cast<uint64_t>(rows) >
            std::numeric_limits<size_t>::max() / sizeof(double) /
                static_cast<uint64_t>(columns))
        throw std::invalid_argument("invalid training matrix size");
    return static_cast<size_t>(rows) * columns * sizeof(double);
}

void finiteInput(const double* values, int64_t rows, int64_t columns,
                 int64_t stride)
{
    if (!values || stride < rows)
        throw std::invalid_argument("invalid training matrix storage");
    for (int64_t j = 0; j < columns; ++j)
        for (int64_t i = 0; i < rows; ++i)
            if (!std::isfinite(values[j * stride + i]))
                throw std::invalid_argument("nonfinite training matrix input");
}
}  // namespace

extern "C" void* gpr_training_product_create_v1(char* error, size_t capacity)
{
    try {
        auto state = std::make_unique<Workspace>();
        check(GPU_GET_DEVICE(&state->device), "get device");
        check(BLAS_CREATE(&state->handle), "BLAS create");
        gemmul8::set_memory_saving(state->handle, true);
        gemmul8::set_max_worksize(state->handle, workspace_limit);
        std::fprintf(stderr,
                     "[training-product] GEMMul8 revision=%s INT8 moduli=%d "
                     "fastmode=false device=%d\n",
                     GPR_GEMMUL8_REVISION, moduli, state->device);
        return state.release();
    } catch (const std::exception& exception) {
        diagnostic(error, capacity, exception.what());
        return nullptr;
    }
}

extern "C" void gpr_training_product_destroy_v1(void* workspace)
{
    delete static_cast<Workspace*>(workspace);
}

extern "C" int gpr_training_product_gemm_v1(
    void* workspace, int transpose_a, int transpose_b,
    int64_t m, int64_t n, int64_t k, double alpha,
    const double* a, int64_t lda, const double* b, int64_t ldb,
    double beta, double* c, int64_t ldc, char* error, size_t capacity)
{
    try {
        if (!workspace || !c || ldc < m || k > (1 << 17) ||
            (transpose_a != 0 && transpose_a != 1) ||
            (transpose_b != 0 && transpose_b != 1) ||
            !std::isfinite(alpha) || !std::isfinite(beta))
            throw std::invalid_argument("invalid Scheme II training product");
        auto& state = *static_cast<Workspace*>(workspace);
        const auto start = std::chrono::steady_clock::now();
        check(GPU_SET_DEVICE(state.device), "set device");
        const int64_t ar = transpose_a ? k : m;
        const int64_t ac = transpose_a ? m : k;
        const int64_t br = transpose_b ? n : k;
        const int64_t bc = transpose_b ? k : n;
        const size_t ab = matrixBytes(ar, ac);
        const size_t bb = matrixBytes(br, bc);
        const size_t cb = matrixBytes(m, n);
        finiteInput(a, ar, ac, lda);
        finiteInput(b, br, bc, ldb);
        if (beta != 0.0) finiteInput(c, m, n, ldc);
        state.a.reserve(ab);
        state.b.reserve(bb);
        state.c.reserve(cb);
        check(GPU_COPY_2D(state.a.pointer, ar * sizeof(double), a,
                          lda * sizeof(double), ar * sizeof(double), ac,
                          to_device), "copy A");
        check(GPU_COPY_2D(state.b.pointer, br * sizeof(double), b,
                          ldb * sizeof(double), br * sizeof(double), bc,
                          to_device), "copy B");
        if (beta != 0.0)
            check(GPU_COPY_2D(state.c.pointer, m * sizeof(double), c,
                              ldc * sizeof(double), m * sizeof(double), n,
                              to_device), "copy C");
        const Operation op_a = transpose_a ? transposed : normal;
        const Operation op_b = transpose_b ? transposed : normal;
        const auto invoke = [&](void* scratch) {
            return gemmul8::gemm<double, gemmul8::Backend::INT8>(
                state.handle, op_a, op_b, m, n, k, &alpha, state.a.data(), ar,
                state.b.data(), br, &beta, state.c.data(), m, moduli, false,
                scratch);
        };
        const auto sizes = invoke(nullptr);
        if (sizes.empty() || !std::isfinite(sizes[0]) || sizes[0] <= 0.0)
            throw std::runtime_error("invalid Scheme II workspace query");
        // The query reports full workspace. Memory-saving execution tiles the
        // product to fit the handle's limit and consumes this capped buffer.
        state.work.reserve(static_cast<size_t>(
            std::min(sizes[0], static_cast<double>(workspace_limit))));
        invoke(state.work.pointer);
        check(GPU_SYNC(), "Scheme II product");
        state.result.resize(cb / sizeof(double));
        check(GPU_COPY_2D(state.result.data(), m * sizeof(double),
                          state.c.pointer, m * sizeof(double),
                          m * sizeof(double), n, to_host), "copy result");
        if (!std::all_of(state.result.begin(), state.result.end(),
                          [](double value) { return std::isfinite(value); }))
            throw std::runtime_error("nonfinite Scheme II training result");
        for (int64_t j = 0; j < n; ++j)
            std::copy_n(state.result.data() + j * m, m, c + j * ldc);
        ++state.calls;
        state.seconds += std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start).count();
        return 0;
    } catch (const std::exception& exception) {
        diagnostic(error, capacity, exception.what());
        return 1;
    }
}
