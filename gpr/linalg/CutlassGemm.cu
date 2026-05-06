// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "CutlassGemm.h"

#include <cuda_runtime_api.h>

#include <cutlass/cutlass.h>
#include <cutlass/arch/arch.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/layout/matrix.h>

#include <stdexcept>
#include <string>

namespace gpr {
namespace linalg {
namespace cutlass {
namespace {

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

bool compiled() noexcept { return true; }

bool available() noexcept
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

EigenMatrix gemm_nn(const EigenMatrix& A, const EigenMatrix& B)
{
    if (A.cols() != B.rows()) {
        throw std::invalid_argument(
            "CUTLASS GEMM dimension mismatch: A.cols() != B.rows()");
    }

    const int m = static_cast<int>(A.rows());
    const int n = static_cast<int>(B.cols());
    const int k = static_cast<int>(A.cols());
    EigenMatrix C = EigenMatrix::Zero(m, n);
    if (m == 0 || n == 0 || k == 0) return C;

    if (!available()) {
        throw std::runtime_error("CUTLASS GEMM requested without a CUDA device");
    }

    DeviceBuffer<double> d_A(static_cast<std::size_t>(A.size()));
    DeviceBuffer<double> d_B(static_cast<std::size_t>(B.size()));
    DeviceBuffer<double> d_C(static_cast<std::size_t>(C.size()));

    checkCuda(cudaMemcpy(d_A.get(), A.data(), A.size() * sizeof(double),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy(A)");
    checkCuda(cudaMemcpy(d_B.get(), B.data(), B.size() * sizeof(double),
                         cudaMemcpyHostToDevice),
              "cudaMemcpy(B)");
    checkCuda(cudaMemset(d_C.get(), 0, C.size() * sizeof(double)),
              "cudaMemset(C)");

    using Gemm = ::cutlass::gemm::device::Gemm<
        double, ::cutlass::layout::ColumnMajor,
        double, ::cutlass::layout::ColumnMajor,
        double, ::cutlass::layout::ColumnMajor,
        double, ::cutlass::arch::OpClassSimt, CutlassArchTag>;

    typename Gemm::Arguments args(
        {m, n, k},
        {d_A.get(), m},
        {d_B.get(), k},
        {d_C.get(), m},
        {d_C.get(), m},
        {1.0, 0.0});

    Gemm gemm;
    checkCutlass(gemm.can_implement(args),
                 "cutlass::gemm::device::Gemm::can_implement");
    checkCutlass(gemm(args), "cutlass::gemm::device::Gemm");
    checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    checkCuda(cudaMemcpy(C.data(), d_C.get(), C.size() * sizeof(double),
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy(C)");
    return C;
}

}  // namespace cutlass
}  // namespace linalg
}  // namespace gpr
