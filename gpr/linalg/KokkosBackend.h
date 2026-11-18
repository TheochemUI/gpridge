// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file KokkosBackend.h
 * @brief Kokkos + KokkosKernels backend for portable CPU/GPU execution.
 *
 * Uses @c Kokkos::DefaultExecutionSpace, so the same code runs on:
 * - **CPU** (Serial / OpenMP): Cholesky uses Eigen's blocked factorization;
 *   KokkosBlas supplies the remaining dense operations.
 * - **GPU** (CUDA / HIP): cuSOLVER or rocSOLVER factors on the Kokkos stream;
 *   cuBLAS or rocBLAS supplies triangular solves and GEMM.
 *
 * Inputs are copied into Kokkos views and results return in host memory.
 * Non-positive covariance factors return false for the GP jitter retry.
 * KokkosBlas supplies CUDA solves and GEMM. HIP solves call rocBLAS on the
 * Kokkos stream because KokkosBlas has no rocBLAS TRSM specialization.
 *
 * @par Dependencies
 * - Kokkos (core)
 * - KokkosKernels (BLAS component)
 * - cuSOLVER or rocSOLVER for the selected GPU execution space
 *
 * @par Meson usage
 * @code
 * meson setup builddir -Dlinalg_backend=kokkos
 * @endcode
 *
 * @note An initialized Kokkos runtime is borrowed. Otherwise the backend
 *       initializes it and registers its own finalizer.
 */

#ifndef GPR_LINALG_KOKKOSBACKEND_H_
#define GPR_LINALG_KOKKOSBACKEND_H_

#include <KokkosBlas3_gemm.hpp>
#include <KokkosBlas3_trsm.hpp>
#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <stdexcept>

#include "KokkosFactor.h"
#include "TeamFactor.h"

namespace gpr {
namespace linalg {

namespace detail {

using exec_space = Kokkos::DefaultExecutionSpace;
using mem_space = typename exec_space::memory_space;

using device_matrix_t = Kokkos::View<double**, Kokkos::LayoutLeft, mem_space>;
using device_vector_t = Kokkos::View<double*, mem_space>;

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
inline device_matrix_t to_device(host_const_matrix_t h, const char* label)
{
    device_matrix_t d(label, h.extent(0), h.extent(1));
    Kokkos::deep_copy(d, h);
    return d;
}
inline device_vector_t to_device(host_const_vector_t h, const char* label)
{
    device_vector_t d(label, h.extent(0));
    Kokkos::deep_copy(d, h);
    return d;
}

// Copy device view back to Eigen
inline void to_eigen(const device_matrix_t& d, EigenMatrix& M)
{
    M.resize(d.extent(0), d.extent(1));
    auto h = wrap(M);
    Kokkos::deep_copy(h, d);
}
inline void to_eigen(const device_vector_t& d, Eigen::VectorXd& v)
{
    v.resize(d.extent(0));
    auto h = wrap(v);
    Kokkos::deep_copy(h, d);
}

template <class ExecutionSpace, class MatrixView>
void solve_lower(const ExecutionSpace& space, const MatrixView& factor,
                 MatrixView& rhs, bool transpose)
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
        KokkosBlas::trsm(space, "L", "L", transpose ? "T" : "N", "N", 1.0,
                         factor, rhs);
        space.fence("gpr triangular solve");
    }
}

}  // namespace detail

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols()) return false;
    CovarianceEquilibration scaling;
    if (!scaling.compute(C.diagonal())) return false;
    detail::ensure_kokkos();
    KernelWall wall(KernelWall::Kind::Factor);
    const int n =
        detail::kokkosSolverExtent(static_cast<std::size_t>(C.rows()));

    EigenMatrix scaled = C;
    scaling.scaleLower(scaled);
    auto d_L = detail::to_device(detail::wrap(scaled), "chol_L");

    if (!detail::kokkosFactorLower(detail::exec_space{}, d_L)) return false;
    EigenMatrix factor;
    detail::to_eigen(d_L, factor);
    scaling.restoreFactor(factor);

    // Zero upper triangle (potrf leaves original values there)
    for (int j = 1; j < n; ++j)
        for (int i = 0; i < j; ++i)
            factor(i, j) = 0.0;
    if (!factor.allFinite()) return false;
    L = std::move(factor);
    return true;
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    if (L.rows() != L.cols() || B.rows() != L.rows())
        throw std::invalid_argument(
            "Kokkos triangular solve has incompatible shapes");
    if (L.rows() == 0 || B.cols() == 0) return EigenMatrix(L.rows(), B.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    detail::ensure_kokkos();
    auto d_L = detail::to_device(detail::wrap(L), "trsm_L");
    auto d_X = detail::to_device(detail::wrap(B), "trsm_X");

    // Solve L X = B  (Left, Lower, NoTrans, NonUnit)
    detail::solve_lower(detail::exec_space{}, d_L, d_X, false);

    EigenMatrix X;
    detail::to_eigen(d_X, X);
    return X;
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    if (L.rows() != L.cols() || B.rows() != L.rows())
        throw std::invalid_argument(
            "Kokkos triangular solve has incompatible shapes");
    if (L.rows() == 0 || B.cols() == 0) return EigenMatrix(L.rows(), B.cols());
    KernelWall wall(KernelWall::Kind::Solve);
    detail::ensure_kokkos();
    auto d_L = detail::to_device(detail::wrap(L), "trsm_t_L");
    auto d_X = detail::to_device(detail::wrap(B), "trsm_t_X");

    // Solve L^T X = B  (Left, Lower, Trans, NonUnit)
    detail::solve_lower(detail::exec_space{}, d_L, d_X, true);

    EigenMatrix X;
    detail::to_eigen(d_X, X);
    return X;
}

inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
    const EigenMatrix rhs = b;
    const EigenMatrix solved = forward_solve_mat(L, rhs);
    return solved.col(0);
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
    const EigenMatrix rhs = b;
    const EigenMatrix solved = back_solve_mat(L, rhs);
    return solved.col(0);
}

inline Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
    const EigenMatrix& L, const EigenMatrix& B)
{
    const EigenMatrix X = forward_solve_mat(L, B);
    return X.colwise().squaredNorm().transpose();
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
    if (L.rows() != L.cols())
        throw std::invalid_argument("Kokkos inverse requires a square factor");
    if (L.rows() == 0) return EigenMatrix(0, 0);
    KernelWall wall(KernelWall::Kind::Solve);
    detail::ensure_kokkos();
    const int n =
        detail::kokkosSolverExtent(static_cast<std::size_t>(L.rows()));

    auto d_L = detail::to_device(detail::wrap(L), "chinv_L");

    // Step 1: L_inv = L^{-1}  via  L * L_inv = I
    detail::device_matrix_t d_I("I", n, n);
    Kokkos::parallel_for(
        "eye",
        Kokkos::RangePolicy<detail::exec_space, Kokkos::IndexType<std::size_t>>(
            0, static_cast<std::size_t>(n) * n),
        KOKKOS_LAMBDA(std::size_t index) {
            const std::size_t i = index % n;
            const std::size_t j = index / n;
            d_I(i, j) = (i == j) ? 1.0 : 0.0;
        });

    detail::solve_lower(detail::exec_space{}, d_L, d_I, false);
    // d_I now contains L_inv

    // Step 2: C^{-1} = L_inv^T * L_inv
    detail::device_matrix_t d_invC("invC", n, n);
    KokkosBlas::gemm("T", "N", 1.0, d_I, d_I, 0.0, d_invC);
    Kokkos::fence();

    EigenMatrix invC;
    detail::to_eigen(d_invC, invC);
    return invC;
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    if (A.rows() != B.rows() || A.cols() != B.cols())
        throw std::invalid_argument(
            "Kokkos trace product has incompatible shapes");
    // Both operands are host results; a linear reduction needs no device copy.
    return (A.cwiseProduct(B)).sum();
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    // The physical host factor supplies its diagonal without a matrix transfer.
    return L.diagonal().array().log().sum();
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_KOKKOSBACKEND_H_
