// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <cuda_runtime_api.h>

#include <cutlass/cutlass.h>
#include <cutlass/arch/arch.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/layout/matrix.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

void writeError(char* buffer, std::size_t buffer_len, const std::string& msg)
{
    if (buffer == nullptr || buffer_len == 0) return;
    const std::size_t n = std::min(buffer_len - 1, msg.size());
    std::memcpy(buffer, msg.data(), n);
    buffer[n] = '\0';
}

void checkCuda(cudaError_t status, const char* where)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " +
                                 cudaGetErrorString(status));
    }
}

void checkCutlass(::cutlass::Status status, const char* where)
{
    if (status != ::cutlass::Status::kSuccess) {
        throw std::runtime_error(std::string(where) + ": CUTLASS status " +
                                 ::cutlass::cutlassGetStatusString(status));
    }
}

#if defined(GPR_CUTLASS_ARCH_SM90)
using CutlassArchTag = ::cutlass::arch::Sm90;
#elif defined(GPR_CUTLASS_ARCH_SM89)
using CutlassArchTag = ::cutlass::arch::Sm89;
#elif defined(GPR_CUTLASS_ARCH_SM86)
using CutlassArchTag = ::cutlass::arch::Sm86;
#elif defined(GPR_CUTLASS_ARCH_SM80)
using CutlassArchTag = ::cutlass::arch::Sm80;
#elif defined(GPR_CUTLASS_ARCH_SM75)
using CutlassArchTag = ::cutlass::arch::Sm75;
#else
using CutlassArchTag = ::cutlass::arch::Sm70;
#endif

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count)
    {
        if (count_ > 0) {
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&ptr_),
                                 count_ * sizeof(T)),
                      "cudaMalloc");
        }
    }

    ~DeviceBuffer()
    {
        if (ptr_ != nullptr) cudaFree(ptr_);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() noexcept { return ptr_; }
    const T* get() const noexcept { return ptr_; }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

}  // namespace

extern "C" bool gpr_cutlass_compiled() noexcept { return true; }

extern "C" bool gpr_cutlass_available() noexcept
{
    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (device_count <= 0) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const int cc = props.major * 10 + props.minor;
    return cc >= CutlassArchTag::kMinComputeCapability;
}

extern "C" int gpr_cutlass_gemm_nn(int m, int n, int k,
                                   const double* A, int lda,
                                   const double* B, int ldb,
                                   double* C, int ldc,
                                   char* error, std::size_t error_len) noexcept
{
    try {
        if (m < 0 || n < 0 || k < 0 || lda < std::max(1, m) ||
            ldb < std::max(1, k) || ldc < std::max(1, m)) {
            throw std::invalid_argument("invalid CUTLASS GEMM dimensions");
        }
        if (m == 0 || n == 0 || k == 0) return 0;

        if (!gpr_cutlass_available()) {
            throw std::runtime_error(
                "CUTLASS GEMM requested without a CUDA device");
        }

        DeviceBuffer<double> d_A(static_cast<std::size_t>(lda) * k);
        DeviceBuffer<double> d_B(static_cast<std::size_t>(ldb) * n);
        DeviceBuffer<double> d_C(static_cast<std::size_t>(ldc) * n);

        checkCuda(cudaMemcpy(d_A.get(), A,
                             static_cast<std::size_t>(lda) * k *
                                 sizeof(double),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy(A)");
        checkCuda(cudaMemcpy(d_B.get(), B,
                             static_cast<std::size_t>(ldb) * n *
                                 sizeof(double),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy(B)");
        checkCuda(cudaMemset(d_C.get(), 0,
                             static_cast<std::size_t>(ldc) * n *
                                 sizeof(double)),
                  "cudaMemset(C)");

        using Gemm = ::cutlass::gemm::device::Gemm<
            double, ::cutlass::layout::ColumnMajor,
            double, ::cutlass::layout::ColumnMajor,
            double, ::cutlass::layout::ColumnMajor,
            double, ::cutlass::arch::OpClassSimt, CutlassArchTag>;

        typename Gemm::Arguments args(
            {m, n, k},
            {d_A.get(), lda},
            {d_B.get(), ldb},
            {d_C.get(), ldc},
            {d_C.get(), ldc},
            {1.0, 0.0});

        Gemm gemm;
        checkCutlass(gemm.can_implement(args),
                     "cutlass::gemm::device::Gemm::can_implement");
        checkCutlass(gemm(args), "cutlass::gemm::device::Gemm");
        checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

        checkCuda(cudaMemcpy(C, d_C.get(),
                             static_cast<std::size_t>(ldc) * n *
                                 sizeof(double),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy(C)");
        return 0;
    } catch (const std::exception& exc) {
        writeError(error, error_len, exc.what());
        return 1;
    }
}
