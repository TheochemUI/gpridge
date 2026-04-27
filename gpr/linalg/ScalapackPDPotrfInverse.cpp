// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ScalapackPDPotrfInverse.h"

#ifdef GPR_LINALG_SCALAPACK

#include <algorithm>
#include <stdexcept>

#include "Backend.h"
#include "ScalapackState.h"

// All four virtuals route through the distributed primitives in
// ScalapackBackend.h. Each linalg::back_solve / forward_solve here is one
// pdtrsm; KernelInverse::solve is K x = b under K = L L^T, so it costs
// the pair (L y = b then L^T x = y), not a single triangular solve:
//
//   solve(b)            -> linalg::forward_solve then back_solve
//                          (two pdtrsm's: L y = b, L^T x = y => x = K^{-1} b)
//   solve_mat(B)        -> linalg::forward_solve_mat then back_solve_mat
//                          (two pdtrsm's, matrix RHS)
//   log_det()           -> 2 * linalg::log_det_cholesky on the cached L
//                          (diag traversal of L with ordered_sum_bcast,
//                          times 2 to convert sum log L_ii into log|K|)
//   trace_inv_times(A)  -> linalg::trace_cholesky_solve_scalapack (two
//                          pdtrsm's + diag-of-Z reduction; Z = K^{-1} A)
//
// None of the four go through Eigen LLT; the dense fallback in the backend
// triggers only when the caller passes a non-empty L AND the cache is stale,
// which never happens here because prime_cache_for_op() always seeds the
// cache with this operator's own L_dist_/L_desc_/n_ before each op.

namespace gpr {
namespace linalg {

bool ScalapackPDPotrfInverse::factorise(std::vector<double> K_distributed,
                                        const int desc[9], int n)
{
    // Reset to the unfactored state up-front. Prevents a partial-failure
    // path (n <= 0, cholesky_distributed returns false, future exception
    // out of the in-place pdpotrf) from leaving the operator silently
    // re-using a stale L from a prior successful factorise on a different
    // K. Subsequent solve/log_det/trace_inv_times will then throw via the
    // factored_ guard rather than return numerically wrong answers.
    factored_ = false;
    L_dist_.clear();
    n_ = 0;
    std::fill_n(L_desc_, 9, 0);

    if (n <= 0) return false;

    // cholesky_distributed performs in-place pdpotrf on the moved-in buffer
    // and writes the resulting distributed L into ScalapackState's cache.
    // The EigenMatrix& L it takes is left empty on success (the dense L
    // is intentionally not materialised; see the contract comment in
    // ScalapackBackend.h::cholesky).
    EigenMatrix unused_dense_L;
    int desc_copy[9];
    std::copy_n(desc, 9, desc_copy);

    if (!cholesky_distributed(std::move(K_distributed), desc_copy, n,
                              unused_dense_L)) {
        return false;
    }

    // Copy (not alias) the cached distributed L into this operator's own
    // state. Aliasing would defeat the multi-operator safety guarantee in
    // prime_cache_for_op(): if op A held a pointer-equivalent view into
    // ScalapackState::L_cache_, op B's factorise would reassign that
    // singleton and op A's solve would silently see B's factor. The
    // cache size is local_rows(n) * local_cols(n) for the active grid
    // descriptor; at np=1 that is exactly n*n.
    auto& st = ScalapackState::instance();
    const int lr = st.local_rows(n);
    const int lc = st.local_cols(n);
    L_dist_.assign(st.cached_L(),
                   st.cached_L() + static_cast<size_t>(lr) * lc);
    std::copy_n(st.cached_L_desc(), 9, L_desc_);
    n_ = n;
    factored_ = true;
    return true;
}

void ScalapackPDPotrfInverse::prime_cache_for_op() const
{
    auto& st = ScalapackState::instance();
    // Always reseed the singleton cache from this operator's own L_dist_.
    // The previous fast-path (return when has_cached_L() && cached_n() ==
    // n_) was unsafe across multiple operators of the same n: if op A
    // factorised K_A, then op B factorised K_B (overwriting the singleton
    // L_cache_), then A.solve(b) would have used B's L and produced a
    // silently wrong answer. Reseed cost is O(n_local^2) bytes per op
    // call (a copy of L_dist_ + 9 ints of descriptor); the pdtrsm pair
    // that follows is O(n^2) FLOPs at np=1 and asymptotically heavier
    // at np>1, so the reseed sits in the noise of the surrounding solve.
    std::vector<double> reseed = L_dist_;
    st.cache_L(std::move(reseed), L_desc_, n_);
}

Eigen::VectorXd ScalapackPDPotrfInverse::solve(const Eigen::VectorXd& b) const
{
    if (!factored_) {
        throw std::logic_error(
            "ScalapackPDPotrfInverse: solve called before factorise");
    }
    prime_cache_for_op();
    // K x = b with K = L L^T factors as: solve L y = b (forward, pdtrsm
    // with trans=N), then L^T x = y (back, pdtrsm with trans=T). Each
    // backend free function is exactly one pdtrsm; the distinction from
    // KernelInverse::solve (which is K^{-1} b end-to-end) is that the
    // backend names mirror BLAS levels, not Cholesky-solve semantics.
    // Pass empty L on each call so the backend hits the cached
    // distributed L path (cached_n() == n_ guarantees the cache hit
    // after prime_cache_for_op).
    EigenMatrix empty_L;
    const Eigen::VectorXd y = forward_solve(empty_L, b);
    return back_solve(empty_L, y);
}

EigenMatrix ScalapackPDPotrfInverse::solve_mat(const EigenMatrix& B) const
{
    if (!factored_) {
        throw std::logic_error(
            "ScalapackPDPotrfInverse: solve_mat called before factorise");
    }
    prime_cache_for_op();
    // Solve K X = B via L L^T X = B: forward solve L Y = B, then back
    // solve L^T X = Y. Both legs go through pdtrsm on the cached
    // distributed L (forward_solve_mat does the L Y = B leg, back_solve_mat
    // does the L^T X = Y leg). At np=1 this matches DenseLLT to 1e-10.
    EigenMatrix empty_L;
    EigenMatrix Y = forward_solve_mat(empty_L, B);
    return back_solve_mat(empty_L, Y);
}

double ScalapackPDPotrfInverse::log_det() const
{
    if (!factored_) {
        throw std::logic_error(
            "ScalapackPDPotrfInverse: log_det called before factorise");
    }
    prime_cache_for_op();
    // log_det_cholesky on an empty dense L falls through to the cached
    // distributed L diagonal traversal in ScalapackBackend.h. Returns
    // sum_i log L_ii (which equals (1/2) log |K|), matching DenseLLT's
    // convention used in KernelInverseTest.cpp::LogDetMatchesDenseLLT.
    EigenMatrix empty_L;
    // log_det_cholesky returns sum_i log(L_ii) i.e. (1/2) log|K|. The
    // KernelInverse contract returns log|K|, so multiply by 2 to match
    // DenseLLTInverse::log_det's convention (which is also 2 *
    // sum_i log(L_ii) per its docstring).
    return 2.0 * log_det_cholesky(empty_L);
}

double ScalapackPDPotrfInverse::trace_inv_times(const EigenMatrix& A) const
{
    if (!factored_) {
        throw std::logic_error(
            "ScalapackPDPotrfInverse: trace_inv_times called before factorise");
    }
    prime_cache_for_op();
    // trace_cholesky_solve_scalapack scatters A through the BLACS layout,
    // applies two pdtrsm's (L Y = A, L^T Z = Y so Z = K^{-1} A), then
    // sums the diagonal via owner-aware local extraction +
    // ordered_sum_bcast. No symmetry exploitation on A; matches the base
    // contract documented on KernelInverse::trace_inv_times.
    EigenMatrix empty_L;
    return trace_cholesky_solve_scalapack(empty_L, A);
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SCALAPACK
