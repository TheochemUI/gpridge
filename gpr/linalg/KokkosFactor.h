// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Cholesky>
#include <Kokkos_Core.hpp>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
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

struct CusolverHandlePool {
    std::mutex mutex;
    std::map<int, cusolverDnHandle_t> handles;
    std::atomic<bool> exiting{false};
    bool hook_registered = false;
    bool finalized = false;

    static CusolverHandlePool& instance()
    {
        // Keep the mutex and handle map alive past function-local static
        // teardown: ensure_kokkos() registers Kokkos::finalize() with
        // std::atexit() before the first factorization constructs this pool,
        // so LIFO exit order would destroy a local static before Kokkos runs
        // our finalize hook.
        static CusolverHandlePool* pool = new CusolverHandlePool();
        return *pool;
    }

    // Caller holds `mutex` and has already bound `device_id`.
    cusolverDnHandle_t acquireLocked(int device_id)
    {
        if (finalized)
            throw std::logic_error(
                "cannot use cuSOLVER after Kokkos::finalize");
        auto it = handles.find(device_id);
        if (it != handles.end() && it->second != nullptr) return it->second;
        cusolverDnHandle_t raw = nullptr;
        kokkosCusolverCheck(cusolverDnCreate(&raw), "cusolverDnCreate");
        handles[device_id] = raw;
        if (!hook_registered) {
            // Register after cusolverDnCreate so LIFO std::atexit marks
            // process exit before libcusolver tears down its internal state
            // and before ensure_kokkos()'s atexit calls Kokkos::finalize().
            std::atexit([]() noexcept {
                CusolverHandlePool::instance().exiting.store(
                    true, std::memory_order_release);
            });
            Kokkos::push_finalize_hook([]() noexcept {
                auto& pool = CusolverHandlePool::instance();
                std::lock_guard<std::mutex> guard(pool.mutex);
                pool.finalized = true;
                if (!pool.exiting.load(std::memory_order_acquire)) {
                    int prev = 0;
                    const cudaError_t probe = cudaGetDevice(&prev);
                    if (probe != cudaErrorCudartUnloading) {
                        const bool has_prev = (probe == cudaSuccess);
                        for (auto& [dev, handle]: pool.handles) {
                            if (handle != nullptr) {
                                (void)cudaSetDevice(dev);
                                (void)cusolverDnDestroy(handle);
                            }
                        }
                        if (has_prev) (void)cudaSetDevice(prev);
                    }
                }
                pool.handles.clear();
            });
            hook_registered = true;
        }
        return raw;
    }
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

struct RocblasHandlePool {
    std::mutex mutex;
    std::map<int, rocblas_handle> handles;
    std::atomic<bool> exiting{false};
    bool hook_registered = false;
    bool finalized = false;

    static RocblasHandlePool& instance()
    {
        // Keep the mutex and handle map alive until Kokkos::finalize() runs
        // its finalize hook during std::atexit() (see CusolverHandlePool).
        static RocblasHandlePool* pool = new RocblasHandlePool();
        return *pool;
    }

    // Caller holds `mutex` and has already bound `device_id`.
    rocblas_handle acquireLocked(int device_id)
    {
        if (finalized)
            throw std::logic_error("cannot use rocBLAS after Kokkos::finalize");
        auto it = handles.find(device_id);
        if (it != handles.end() && it->second != nullptr) return it->second;
        rocblas_handle raw = nullptr;
        kokkosRocblasCheck(rocblas_create_handle(&raw),
                           "rocblas_create_handle");
        handles[device_id] = raw;
        if (!hook_registered) {
            std::atexit([]() noexcept {
                RocblasHandlePool::instance().exiting.store(
                    true, std::memory_order_release);
            });
            Kokkos::push_finalize_hook([]() noexcept {
                auto& pool = RocblasHandlePool::instance();
                std::lock_guard<std::mutex> guard(pool.mutex);
                pool.finalized = true;
                if (!pool.exiting.load(std::memory_order_acquire)) {
                    int prev = 0;
                    const hipError_t probe = hipGetDevice(&prev);
                    if (probe != hipErrorDeinitialized) {
                        const bool has_prev = (probe == hipSuccess);
                        for (auto& [dev, handle]: pool.handles) {
                            if (handle != nullptr) {
                                (void)hipSetDevice(dev);
                                (void)rocblas_destroy_handle(handle);
                            }
                        }
                        if (has_prev) (void)hipSetDevice(prev);
                    }
                }
                pool.handles.clear();
            });
            hook_registered = true;
        }
        return raw;
    }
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
        auto& pool = CusolverHandlePool::instance();
        std::lock_guard<std::mutex> guard(pool.mutex);
        KokkosCudaDeviceScope device(space.cuda_device());
        cusolverDnHandle_t handle = pool.acquireLocked(space.cuda_device());
        kokkosCusolverCheck(cusolverDnSetStream(handle, space.cuda_stream()),
                            "cusolverDnSetStream");
        int size = 0;
        kokkosCusolverCheck(
            cusolverDnDpotrf_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, n,
                                        matrix.data(), lda, &size),
            "cusolverDnDpotrf_bufferSize");
        using MemorySpace = typename MatrixView::memory_space;
        Kokkos::View<double*, MemorySpace> work("gpr potrf work",
                                                size > 0 ? size : 1);
        Kokkos::View<int, MemorySpace> info("gpr potrf info");
        kokkosCusolverCheck(
            cusolverDnDpotrf(handle, CUBLAS_FILL_MODE_LOWER, n, matrix.data(),
                             lda, work.data(), size, info.data()),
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
        auto& pool = RocblasHandlePool::instance();
        std::lock_guard<std::mutex> guard(pool.mutex);
        KokkosHipDeviceScope device(space.hip_device());
        rocblas_handle handle = pool.acquireLocked(space.hip_device());
        kokkosRocblasCheck(rocblas_set_stream(handle, space.hip_stream()),
                           "rocblas_set_stream");
        Kokkos::View<rocblas_int, typename MatrixView::memory_space> info(
            "gpr potrf info");
        kokkosRocblasCheck(rocsolver_dpotrf(handle, rocblas_fill_lower, n,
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
