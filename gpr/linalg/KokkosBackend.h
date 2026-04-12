// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/**
 * @file KokkosBackend.h
 * @brief Kokkos + KokkosKernels backend for portable CPU/GPU execution.
 *
 * Uses @c Kokkos::DefaultExecutionSpace, so the same code runs on:
 * - **CPU** (Serial / OpenMP) — @c KokkosBlas dispatches to BLAS/LAPACK TPLs
 *   when configured; data stays in host memory (deep_copy is a no-op).
 * - **GPU** (CUDA / HIP / SYCL) — data is deep-copied to device memory,
 *   computed there, and copied back.
 *
 * Cholesky uses @c KokkosBatched::SerialPotrf (single-threaded on device).
 * For large-matrix GPU workloads, prefer the cuSOLVER backend instead.
 * Triangular solves and GEMM use the high-level @c KokkosBlas API, which
 * dispatches to cuBLAS / rocBLAS when the corresponding TPL is enabled.
 *
 * @par Dependencies
 * - Kokkos (core)
 * - KokkosKernels (batched + blas components)
 *
 * @par Meson usage
 * @code
 * meson setup builddir -Dlinalg_backend=kokkos
 * @endcode
 *
 * @note The application must call @c Kokkos::initialize() before the first
 *       linalg call, or build Kokkos with @c Kokkos_ENABLE_INIT_ON_DEMAND=ON.
 *       As a convenience, these functions auto-initialise Kokkos with default
 *       settings if it has not been initialised yet.
 */

#ifndef GPR_LINALG_KOKKOSBACKEND_H_
#define GPR_LINALG_KOKKOSBACKEND_H_

#include <KokkosBatched_Potrf.hpp>
#include <KokkosBlas2_trsv.hpp>
#include <KokkosBlas3_gemm.hpp>
#include <KokkosBlas3_trsm.hpp>
#include <Kokkos_Core.hpp>
#include <cmath>

namespace gpr {
namespace linalg {

namespace detail {

using exec_space = Kokkos::DefaultExecutionSpace;
using mem_space = typename exec_space::memory_space;

using device_matrix_t = Kokkos::View<double**, Kokkos::LayoutLeft, mem_space>;
using device_vector_t = Kokkos::View<double*, mem_space>;

using host_matrix_t = Kokkos::View<double**, Kokkos::LayoutLeft,
                                   Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
using host_const_matrix_t =
    Kokkos::View<const double**, Kokkos::LayoutLeft, Kokkos::HostSpace,
                 Kokkos::MemoryUnmanaged>;
using host_vector_t =
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
using host_const_vector_t =
    Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;

inline void ensure_kokkos()
{
    if (!Kokkos::is_initialized()) {
        Kokkos::initialize();
        std::atexit([]() {
            if (Kokkos::is_initialized()) Kokkos::finalize();
        });
    }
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

// Copy host view to device (no-op when execution space is host)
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

}  // namespace detail

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    detail::ensure_kokkos();
    const int n = static_cast<int>(C.rows());

    auto d_L = detail::to_device(detail::wrap(C), "chol_L");

    // SerialPotrf modifies in-place, storing L in the lower triangle.
    // Wrapped in parallel_for(1) so it compiles for both host and device
    // spaces.
    Kokkos::View<int, detail::mem_space> d_info("info");
    Kokkos::parallel_for(
        "potrf", Kokkos::RangePolicy<detail::exec_space>(0, 1),
        KOKKOS_LAMBDA(int) {
            d_info() = KokkosBatched::SerialPotrf<
                KokkosBatched::Uplo::Lower,
                KokkosBatched::Algo::Potrf::Unblocked>::invoke(d_L);
        });
    Kokkos::fence();

    auto h_info =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_info);
    if (h_info() != 0) return false;

    detail::to_eigen(d_L, L);

    // Zero upper triangle (potrf leaves original values there)
    for (int j = 1; j < n; ++j)
        for (int i = 0; i < j; ++i)
            L(i, j) = 0.0;
    return true;
}

inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
    detail::ensure_kokkos();
    auto d_L = detail::to_device(detail::wrap(L), "trsv_L");
    auto d_x = detail::to_device(detail::wrap(b), "trsv_x");

    // Solve L x = b  (Lower, NoTrans, NonUnit) — x is modified in-place
    KokkosBlas::trsv("L", "N", "N", d_L, d_x);
    Kokkos::fence();

    Eigen::VectorXd x;
    detail::to_eigen(d_x, x);
    return x;
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
    detail::ensure_kokkos();
    auto d_L = detail::to_device(detail::wrap(L), "trsv_L");
    auto d_x = detail::to_device(detail::wrap(b), "trsv_x");

    // Solve L^T x = b  (Lower, Transpose, NonUnit)
    KokkosBlas::trsv("L", "T", "N", d_L, d_x);
    Kokkos::fence();

    Eigen::VectorXd x;
    detail::to_eigen(d_x, x);
    return x;
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    detail::ensure_kokkos();
    auto d_L = detail::to_device(detail::wrap(L), "trsm_L");
    auto d_X = detail::to_device(detail::wrap(B), "trsm_X");

    // Solve L X = B  (Left, Lower, NoTrans, NonUnit)
    KokkosBlas::trsm("L", "L", "N", "N", 1.0, d_L, d_X);
    Kokkos::fence();

    EigenMatrix X;
    detail::to_eigen(d_X, X);
    return X;
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    detail::ensure_kokkos();
    auto d_L = detail::to_device(detail::wrap(L), "trsm_t_L");
    auto d_X = detail::to_device(detail::wrap(B), "trsm_t_X");

    KokkosBlas::trsm("L", "L", "T", "N", 1.0, d_L, d_X);
    Kokkos::fence();

    EigenMatrix X;
    detail::to_eigen(d_X, X);
    return X;
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
    detail::ensure_kokkos();
    const int n = static_cast<int>(L.rows());

    auto d_L = detail::to_device(detail::wrap(L), "chinv_L");

    // Step 1: L_inv = L^{-1}  via  L * L_inv = I
    detail::device_matrix_t d_I("I", n, n);
    Kokkos::parallel_for(
        "eye", Kokkos::RangePolicy<detail::exec_space>(0, n),
        KOKKOS_LAMBDA(int i) {
            for (int j = 0; j < n; ++j)
                d_I(i, j) = (i == j) ? 1.0 : 0.0;
        });

    KokkosBlas::trsm("L", "L", "N", "N", 1.0, d_L, d_I);
    Kokkos::fence();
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
    detail::ensure_kokkos();
    const int rows = static_cast<int>(A.rows());
    const int cols = static_cast<int>(A.cols());

    auto d_A = detail::to_device(detail::wrap(A), "tp_A");
    auto d_B = detail::to_device(detail::wrap(B), "tp_B");

    double result = 0.0;
    Kokkos::parallel_reduce(
        "trace_product",
        Kokkos::RangePolicy<detail::exec_space>(0, rows * cols),
        KOKKOS_LAMBDA(int idx, double& lsum) {
            const int j = idx / rows;  // ColMajor: column index
            const int i = idx % rows;  // ColMajor: row index
            lsum += d_A(i, j) * d_B(i, j);
        },
        result);
    return result;
}

/**
 * @brief Compute tr(C^{-1} B) via Cholesky factor without forming C^{-1}.
 */
inline double trace_cholesky_solve(const EigenMatrix& L, const EigenMatrix& B)
{
    detail::ensure_kokkos();
    const int m = static_cast<int>(L.rows());
    const int n = static_cast<int>(B.cols());

    auto d_L = detail::to_device(detail::wrap(L), "tcs_L");
    detail::device_matrix_t d_X("tcs_X", m, n);
    Kokkos::deep_copy(d_X, detail::wrap(B));

    // X = L^{-1} B
    KokkosBlas::trsm("L", "L", "N", "N", 1.0, d_L, d_X);
    // X = L^{-T} X = C^{-1} B
    KokkosBlas::trsm("L", "L", "T", "N", 1.0, d_L, d_X);

    const int diag_n = std::min(m, n);
    double result = 0.0;
    Kokkos::parallel_reduce(
        "trace_cholesky_solve", Kokkos::RangePolicy<detail::exec_space>(0, diag_n),
        KOKKOS_LAMBDA(int i, double& lsum) { lsum += d_X(i, i); },
        result);
    return result;
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    detail::ensure_kokkos();
    const int n = static_cast<int>(L.rows());

    auto d_L = detail::to_device(detail::wrap(L), "logdet_L");

    double result = 0.0;
    Kokkos::parallel_reduce(
        "log_det_cholesky", Kokkos::RangePolicy<detail::exec_space>(0, n),
        KOKKOS_LAMBDA(int i, double& lsum) { lsum += Kokkos::log(d_L(i, i)); },
        result);
    return result;
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_KOKKOSBACKEND_H_
