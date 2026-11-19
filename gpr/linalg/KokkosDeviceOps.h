// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <KokkosBlas3_gemm.hpp>
#include <KokkosBlas3_trsm.hpp>
#include <Kokkos_Core.hpp>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "KokkosBackend.h"
#include "KokkosFactor.h"

namespace gpr::linalg::detail {

using exec_space = Kokkos::DefaultExecutionSpace;
using mem_space = typename exec_space::memory_space;

using device_matrix_t = Kokkos::View<double**, Kokkos::LayoutLeft, mem_space>;
using device_vector_t = Kokkos::View<double*, mem_space>;

struct KokkosDeviceFactor {
    device_matrix_t view;
};

using host_matrix_t =
    Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using host_const_matrix_t =
    Kokkos::View<const double**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using host_vector_t = Kokkos::View<double*, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using host_const_vector_t =
    Kokkos::View<const double*, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

template <class MemorySpace>
inline constexpr bool is_host_space_v =
    std::is_same_v<std::remove_cv_t<MemorySpace>, Kokkos::HostSpace>;

enum class CopyRole { Internal, ToExecution, ToHost };

template <class DestinationView, class SourceView>
inline void audited_deep_copy(const DestinationView& destination,
                              const SourceView& source, std::size_t bytes,
                              CopyRole role)
{
    constexpr bool source_host =
        is_host_space_v<typename SourceView::memory_space>;
    constexpr bool destination_host =
        is_host_space_v<typename DestinationView::memory_space>;
    if (role == CopyRole::ToExecution) {
        recordKokkosBoundaryToExecution(bytes);
        if (source_host && destination_host) recordKokkosMirrorCreate(bytes);
    } else if (role == CopyRole::ToHost) {
        recordKokkosBoundaryToHost(bytes);
        if (source_host && destination_host) recordKokkosMirrorCreate(bytes);
    }
    recordKokkosDeepCopy(source_host, destination_host, bytes);
    Kokkos::deep_copy(destination, source);
}

template <class ExecutionSpace, class DestinationView, class SourceView>
inline void audited_deep_copy(const ExecutionSpace& execution,
                              const DestinationView& destination,
                              const SourceView& source, std::size_t bytes,
                              CopyRole role)
{
    constexpr bool source_host =
        is_host_space_v<typename SourceView::memory_space>;
    constexpr bool destination_host =
        is_host_space_v<typename DestinationView::memory_space>;
    if (role == CopyRole::ToExecution) {
        recordKokkosBoundaryToExecution(bytes);
        if (source_host && destination_host) recordKokkosMirrorCreate(bytes);
    } else if (role == CopyRole::ToHost) {
        recordKokkosBoundaryToHost(bytes);
        if (source_host && destination_host) recordKokkosMirrorCreate(bytes);
    }
    recordKokkosDeepCopy(source_host, destination_host, bytes);
    Kokkos::deep_copy(execution, destination, source);
}

template <class ViewType>
inline auto audited_create_mirror_view(const ViewType& view)
{
    recordKokkosMirrorCreate(view.size() *
                             sizeof(typename ViewType::value_type));
    return Kokkos::create_mirror_view(view);
}

inline void ensure_kokkos()
{
    if (Kokkos::is_finalized())
        throw std::logic_error("cannot use a finalized Kokkos runtime");
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        if (!Kokkos::is_initialized()) {
            Kokkos::initialize();
            std::atexit([]() {
                if (Kokkos::is_initialized() && !Kokkos::is_finalized())
                    Kokkos::finalize();
            });
        }
    });
}

// Wrap Eigen data in unmanaged host views
inline host_const_matrix_t wrap(const EigenMatrix& M)
{
    return host_const_matrix_t(M.data(), M.rows(), M.cols());
}
inline host_matrix_t wrap(EigenMatrix& M)
{
    return host_matrix_t(M.data(), M.rows(), M.cols());
}
inline host_const_vector_t wrap(const Eigen::VectorXd& v)
{
    return host_const_vector_t(v.data(), v.size());
}
inline host_vector_t wrap(Eigen::VectorXd& v)
{
    return host_vector_t(v.data(), v.size());
}

// Copy input storage into an owned view in the execution memory space.
inline device_matrix_t to_device(host_const_matrix_t h,
                                 const std::string& label)
{
    device_matrix_t d(std::string(label), h.extent(0), h.extent(1));
    audited_deep_copy(d, h, h.size() * sizeof(double), CopyRole::ToExecution);
    return d;
}
inline device_vector_t to_device(host_const_vector_t h,
                                 const std::string& label)
{
    device_vector_t d(std::string(label), h.extent(0));
    audited_deep_copy(d, h, h.size() * sizeof(double), CopyRole::ToExecution);
    return d;
}

// Copy device view back to Eigen
inline void to_eigen(const device_matrix_t& d, EigenMatrix& M)
{
    M.resize(d.extent(0), d.extent(1));
    auto h = wrap(M);
    audited_deep_copy(h, d, d.size() * sizeof(double), CopyRole::ToHost);
}
inline void to_eigen(const device_vector_t& d, Eigen::VectorXd& v)
{
    v.resize(d.extent(0));
    auto h = wrap(v);
    audited_deep_copy(h, d, d.size() * sizeof(double), CopyRole::ToHost);
}

template <class ExecutionSpace, class FactorView, class RhsView>
void solve_lower(const ExecutionSpace& space, const FactorView& factor,
                 RhsView& rhs, bool transpose)
{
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
        const double alpha = 1.0;
        kokkosRocblasCheck(
            rocblas_dtrsm(handle.get(), rocblas_side_left, rocblas_fill_lower,
                          transpose ? rocblas_operation_transpose
                                    : rocblas_operation_none,
                          rocblas_diagonal_non_unit,
                          kokkosSolverExtent(rhs.extent(0)),
                          kokkosSolverExtent(rhs.extent(1)), &alpha,
                          factor.data(), kokkosSolverExtent(factor.stride(1)),
                          rhs.data(), kokkosSolverExtent(rhs.stride(1))),
            "rocblas_dtrsm");
        space.fence("gpr HIP triangular solve");
    } else
#endif
    {
        // Solve on the views' own execution space. Kokkos::Serial on an
        // OpenMP build partitions through the default space and does not
        // match a column-wise substitution.
        KokkosBlas::trsm(space, "L", "L", transpose ? "T" : "N", "N", 1.0,
                         factor, rhs);
        space.fence("gpr triangular solve");
    }
}

inline void fill_identity(const device_matrix_t& identity)
{
    const std::size_t n = identity.extent(0);
    Kokkos::parallel_for(
        "eye",
        Kokkos::RangePolicy<exec_space, Kokkos::IndexType<std::size_t>>(0,
                                                                        n * n),
        KOKKOS_LAMBDA(std::size_t index) {
            const std::size_t i = index % n;
            const std::size_t j = index / n;
            identity(i, j) = (i == j) ? 1.0 : 0.0;
        });
}

// C^{-1} = L^{-T} L^{-1}; work receives L^{-1}.
inline void cholesky_inverse_on_device(const device_matrix_t& factor,
                                       device_matrix_t& work,
                                       const device_matrix_t& inverse)
{
    fill_identity(work);
    solve_lower(exec_space{}, factor, work, false);
    KokkosBlas::gemm("T", "N", 1.0, work, work, 0.0, inverse);
    Kokkos::fence();
}

inline void column_squared_norms(const device_matrix_t& matrix,
                                 const device_vector_t& norms)
{
    const int rows = kokkosSolverExtent(matrix.extent(0));
    const int cols = kokkosSolverExtent(matrix.extent(1));
    // Each column is summed from row 0 upward. A team reduction changes
    // the bits when the thread count changes.
    Kokkos::parallel_for(
        "gpr column squared norms", Kokkos::RangePolicy<exec_space>(0, cols),
        KOKKOS_LAMBDA(const int j) {
            double sum = 0.0;
            for (int i = 0; i < rows; ++i) {
                const double value = matrix(i, j);
                sum += value * value;
            }
            norms(j) = sum;
        });
    exec_space{}.fence("gpr column squared norms");
}

// Reallocates only on a shape change; contents are always overwritten.
inline void reserve_view(device_matrix_t& view, std::size_t rows,
                         std::size_t cols, const char* label)
{
    if (view.data() != nullptr && view.extent(0) == rows &&
        view.extent(1) == cols)
        return;
    view = device_matrix_t();
    view = device_matrix_t(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
        rows, cols);
}
inline void reserve_view(device_vector_t& view, std::size_t size,
                         const char* label)
{
    if (view.data() != nullptr && view.extent(0) == size) return;
    view = device_vector_t();
    view = device_vector_t(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
        size);
}

inline std::size_t byte_count(Eigen::Index entries)
{
    return static_cast<std::size_t>(entries) * sizeof(double);
}

inline bool same_entries(const EigenMatrix& a, const EigenMatrix& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a.size() == 0 ||
            std::memcmp(a.data(), b.data(), byte_count(a.size())) == 0);
}

}  // namespace gpr::linalg::detail
