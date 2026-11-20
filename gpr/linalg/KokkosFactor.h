// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Cholesky>
#include <Kokkos_Core.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "KokkosAuditedCopy.h"
#include "KokkosBackend.h"

#if defined(KOKKOS_ENABLE_CUDA)
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#endif
#if defined(KOKKOS_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#include <rocsolver/rocsolver.h>
#endif

namespace gpr::linalg::detail {

#if defined(KOKKOS_ENABLE_CUDA)
inline void kokkosCudaCheck(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
}
inline void kokkosCusolverCheck(cusolverStatus_t status, const char* operation)
{
    if (status != CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) +
                                 " failed with status " +
                                 std::to_string(static_cast<int>(status)));
}
class KokkosCudaDeviceScope {
public:
    explicit KokkosCudaDeviceScope(int selected)
    {
        kokkosCudaCheck(cudaGetDevice(&previous_), "cudaGetDevice");
        changed_ = selected != previous_;
        if (changed_) kokkosCudaCheck(cudaSetDevice(selected), "cudaSetDevice");
    }
    ~KokkosCudaDeviceScope()
    {
        if (changed_) (void)cudaSetDevice(previous_);
    }
    KokkosCudaDeviceScope(const KokkosCudaDeviceScope&) = delete;
    KokkosCudaDeviceScope& operator=(const KokkosCudaDeviceScope&) = delete;

private:
    int previous_ = 0;
    bool changed_ = false;
};
#endif

#if defined(KOKKOS_ENABLE_HIP)
inline void kokkosHipCheck(hipError_t status, const char* operation)
{
    if (status != hipSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 hipGetErrorString(status));
}
inline void kokkosRocblasCheck(rocblas_status status, const char* operation)
{
    if (status != rocblas_status_success)
        throw std::runtime_error(std::string(operation) +
                                 " failed with status " +
                                 std::to_string(static_cast<int>(status)));
}
class KokkosHipDeviceScope {
public:
    explicit KokkosHipDeviceScope(int selected)
    {
        kokkosHipCheck(hipGetDevice(&previous_), "hipGetDevice");
        changed_ = selected != previous_;
        if (changed_) kokkosHipCheck(hipSetDevice(selected), "hipSetDevice");
    }
    ~KokkosHipDeviceScope()
    {
        if (changed_) (void)hipSetDevice(previous_);
    }
    KokkosHipDeviceScope(const KokkosHipDeviceScope&) = delete;
    KokkosHipDeviceScope& operator=(const KokkosHipDeviceScope&) = delete;

private:
    int previous_ = 0;
    bool changed_ = false;
};
#endif

/// Numerical rejection returns false so conditioning can retry its jitter.
/// Vendor API and device failures propagate; they are not covariance failures.
/// Kokkos Kernels' potrf aborts on a rejected leading minor, so this bridge
/// calls the status-returning vendor routine on the Kokkos execution stream.
template <class ExecutionSpace, class MatrixView>
bool kokkosFactorLower(const ExecutionSpace& space, MatrixView& matrix)
{
    const int n = kokkosSolverExtent(matrix.extent(0));
    const int lda = kokkosSolverExtent(matrix.stride(1));
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<ExecutionSpace, Kokkos::Cuda>) {
        KokkosCudaDeviceScope device(space.cuda_device());
        cusolverDnHandle_t raw = nullptr;
        kokkosCusolverCheck(cusolverDnCreate(&raw), "cusolverDnCreate");
        const std::unique_ptr<std::remove_pointer_t<cusolverDnHandle_t>,
                              decltype(&cusolverDnDestroy)>
            handle(raw, &cusolverDnDestroy);
        kokkosCusolverCheck(
            cusolverDnSetStream(handle.get(), space.cuda_stream()),
            "cusolverDnSetStream");
        int size = 0;
        kokkosCusolverCheck(
            cusolverDnDpotrf_bufferSize(handle.get(), CUBLAS_FILL_MODE_LOWER, n,
                                        matrix.data(), lda, &size),
            "cusolverDnDpotrf_bufferSize");
        using MemorySpace = typename MatrixView::memory_space;
        Kokkos::View<double*, MemorySpace> work("gpr potrf work",
                                                size > 0 ? size : 1);
        Kokkos::View<int, MemorySpace> info("gpr potrf info");
        kokkosCusolverCheck(
            cusolverDnDpotrf(handle.get(), CUBLAS_FILL_MODE_LOWER, n,
                             matrix.data(), lda, work.data(), size,
                             info.data()),
            "cusolverDnDpotrf");
        space.fence("gpr CUDA Cholesky");
        int status_value = 0;
        const Kokkos::View<int, Kokkos::HostSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            status(&status_value);
        ::gpr::linalg::detail::audited_deep_copy(
            status, info, sizeof(int), ::gpr::linalg::detail::CopyRole::ToHost);
        if (status() < 0)
            throw std::runtime_error("cuSOLVER rejected a Cholesky argument");
        return status() == 0;
    } else
#endif
#if defined(KOKKOS_ENABLE_HIP)
        if constexpr (std::is_same_v<ExecutionSpace, Kokkos::HIP>) {
        KokkosHipDeviceScope device(space.hip_device());
        rocblas_handle raw = nullptr;
        kokkosRocblasCheck(rocblas_create_handle(&raw),
                           "rocblas_create_handle");
        const std::unique_ptr<std::remove_pointer_t<rocblas_handle>,
                              decltype(&rocblas_destroy_handle)>
            handle(raw, &rocblas_destroy_handle);
        kokkosRocblasCheck(rocblas_set_stream(handle.get(), space.hip_stream()),
                           "rocblas_set_stream");
        Kokkos::View<rocblas_int, typename MatrixView::memory_space> info(
            "gpr potrf info");
        kokkosRocblasCheck(rocsolver_dpotrf(handle.get(), rocblas_fill_lower, n,
                                            matrix.data(), lda, info.data()),
                           "rocsolver_dpotrf");
        space.fence("gpr HIP Cholesky");
        rocblas_int status_value = 0;
        const Kokkos::View<rocblas_int, Kokkos::HostSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            status(&status_value);
        ::gpr::linalg::detail::audited_deep_copy(
            status, info, sizeof(rocblas_int),
            ::gpr::linalg::detail::CopyRole::ToHost);
        if (status() < 0)
            throw std::runtime_error("rocSOLVER rejected a Cholesky argument");
        return status() == 0;
    } else
#endif
    {
        static_assert(
            Kokkos::SpaceAccessibility<
                Kokkos::HostSpace,
                typename MatrixView::memory_space>::accessible,
            "Kokkos GP Cholesky supports CPU, CUDA and HIP execution");
        (void)space;
        using Stride = Eigen::OuterStride<>;
        Eigen::Map<EigenMatrix, Eigen::Unaligned, Stride> mapped(
            matrix.data(), n, n, Stride(lda));
        Eigen::LLT<EigenMatrix> factor(
            mapped.template selfadjointView<Eigen::Lower>());
        if (factor.info() != Eigen::Success) return false;
        mapped.template triangularView<Eigen::Lower>() = factor.matrixL();
        return true;
    }
}

}  // namespace gpr::linalg::detail
