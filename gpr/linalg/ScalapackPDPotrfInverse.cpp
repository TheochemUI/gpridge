// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ScalapackPDPotrfInverse.h"

#ifdef GPR_LINALG_SCALAPACK

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "Backend.h"
#include "DistributedState.h"
#ifdef GPR_LINALG_SLATE
#include "SlateKernels.h"
#endif

// All four virtuals operate directly on the distributed L factor owned by
// this object. Each pdtrsm is one triangular solve; KernelInverse::solve is
// K x = b under K = L L^T, so it costs the pair (L y = b then L^T x = y),
// not a single triangular solve:
//
//   solve(b)            -> two pdtrsm's over an n x 1 RHS
//                          (two pdtrsm's: L y = b, L^T x = y => x = K^{-1} b)
//   solve_mat(B)        -> two pdtrsm's over an n x nrhs RHS
//                          (two pdtrsm's, matrix RHS)
//   log_det()           -> diagonal traversal of owned distributed L
//                          (diag traversal of L with ordered_sum_bcast,
//                          times 2 to convert sum log L_ii into log|K|)
//   trace_inv_times(A)  -> two pdtrsm's over A's distributed buffer
//                          pdtrsm's + diag-of-Z reduction; Z = K^{-1} A)
//
// None of the four go through Eigen LLT or DistributedState's singleton factor
// storage. DistributedState supplies the BLACS grid, descriptors, and scatter /
// gather helpers; numerical kernels consume L_dist_/L_desc_ directly.

namespace gpr {
namespace linalg {

ScalapackPDPotrfInverse::ScalapackPDPotrfInverse(
    std::shared_ptr<DistributedState> state)
    : state_(std::move(state))
{
    if (!state_)
        throw std::invalid_argument(
            "distributed inverse requires a process grid");
}

DistributedState& ScalapackPDPotrfInverse::state() const
{
    return state_ ? *state_ : DistributedState::instance();
}

void ScalapackPDPotrfInverse::require_factor() const
{
    if (!factored_ || grid_generation_ != state().grid_generation())
        throw std::logic_error(
            "distributed inverse requires a factor on its active grid");
}

bool ScalapackPDPotrfInverse::factorise(const EigenMatrix& covariance)
{
    if (covariance.rows() <= 0 || covariance.rows() != covariance.cols() ||
        covariance.rows() > std::numeric_limits<int>::max() ||
        !covariance.allFinite())
        return factorise({}, nullptr, 0);
    auto& st = state();
    st.initialize();
    const int order = static_cast<int>(covariance.rows());
    int descriptor[9];
    auto values = st.scatter(covariance, order, order, descriptor);
    return factorise(std::move(values), descriptor, order);
}

EigenMatrix ScalapackPDPotrfInverse::lowerFactor() const
{
    require_factor();
    EigenMatrix lower = state().gather(L_dist_.data(), L_desc_, n_, n_);
    lower.triangularView<Eigen::StrictlyUpper>().setZero();
    return lower;
}

CholeskyPanels ScalapackPDPotrfInverse::lowerFactorPanels() const
{
    require_factor();
    const auto& st = state();
    std::vector<Eigen::MatrixXd> panels;
    constexpr int transfer_elements = 1024 * 1024;
    const int panel_columns = std::min<int>(
        CholeskyPanels::panel_columns, std::max(1, transfer_elements / n_));
    double dummy = 0.0;
    const double* source = L_dist_.empty() ? &dummy : L_dist_.data();
    for (int first = 0; first < n_;) {
        const int rows = n_ - first;
        const int columns = std::min(panel_columns, rows);
        Eigen::MatrixXd panel(rows, columns);
        if (st.nprocs() == 1) {
            for (int column = 0; column < columns; ++column)
                std::copy_n(
                    source +
                        static_cast<std::size_t>(first + column) * L_desc_[8] +
                        first,
                    rows, panel.col(column).data());
        } else {
            int descriptor[9], zero = 0, info = 0;
            const int context = st.context();
            descinit_(descriptor, &rows, &columns, &rows, &columns, &zero,
                      &zero, &context, &rows, &info);
            if (info != 0)
                throw std::runtime_error("invalid Cholesky panel descriptor");
            Cpdgemr2d(rows, columns, source, first + 1, first + 1, L_desc_,
                      panel.data(), 1, 1, descriptor, context);
            MPI_Bcast(panel.data(), rows * columns, MPI_DOUBLE, 0,
                      st.world_comm());
        }
        panels.push_back(std::move(panel));
        first += columns;
    }
    return CholeskyPanels(std::move(panels));
}

EigenMatrix ScalapackPDPotrfInverse::precision() const
{
    require_factor();
    auto work = L_dist_;
#ifdef GPR_LINALG_SLATE
    if (!slate_kernels::potri_lower(work.data(), L_desc_, n_, state()))
        throw std::runtime_error("distributed Cholesky inverse failed");
#else
    int info = 0, one = 1;
    pdpotri_("L", &n_, work.data(), &one, &one, L_desc_, &info);
    if (info != 0)
        throw std::runtime_error("distributed Cholesky inverse failed");
#endif
    EigenMatrix inverse = state().gather(work.data(), L_desc_, n_, n_);
    inverse = inverse.selfadjointView<Eigen::Lower>();
    return inverse;
}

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

    auto& st = state();
    st.initialize();
    if (desc == nullptr || desc[1] != st.context() || desc[2] != n ||
        desc[3] != n)
        return false;

    int local_desc[9];
    std::copy_n(desc, 9, local_desc);
#ifdef GPR_LINALG_SLATE
    if (!slate_kernels::potrf_lower(K_distributed.data(), local_desc, n, st)) {
        return false;
    }
#else
    int info = 0;
    int one = 1;
    pdpotrf_("L", &n, K_distributed.data(), &one, &one, local_desc, &info);
    if (info != 0) {
        return false;
    }
#endif

    L_dist_ = std::move(K_distributed);
    std::copy_n(local_desc, 9, L_desc_);
    n_ = n;
    grid_generation_ = st.grid_generation();
    factored_ = true;
    return true;
}

Eigen::VectorXd ScalapackPDPotrfInverse::solve(const Eigen::VectorXd& b) const
{
    require_factor();
    // K x = b with K = L L^T factors as: solve L y = b (forward, pdtrsm
    // with trans=N), then L^T x = y (back, pdtrsm with trans=T).
    auto& st = state();
    int desc_b[9];
    int ncols = 1;
    std::vector<double> work = st.scatter_colvector_root(b, n_, desc_b);
#ifdef GPR_LINALG_SLATE
    if (!slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                        work.data(), desc_b, ncols,
                                        /*transpose=*/false, st) ||
        !slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                        work.data(), desc_b, ncols,
                                        /*transpose=*/true, st)) {
        throw std::runtime_error(
            "ScalapackPDPotrfInverse: SLATE triangular solve failed");
    }
#else
    int one = 1;
    double alpha = 1.0;
    pdtrsm_("L", "L", "N", "N", &n_, &ncols, &alpha, L_dist_.data(), &one, &one,
            L_desc_, work.data(), &one, &one, desc_b);
    pdtrsm_("L", "L", "T", "N", &n_, &ncols, &alpha, L_dist_.data(), &one, &one,
            L_desc_, work.data(), &one, &one, desc_b);
#endif
    return st.gather_colvector_root(work.data(), desc_b, n_);
}

EigenMatrix ScalapackPDPotrfInverse::solve_mat(const EigenMatrix& B) const
{
    require_factor();
    // Solve K X = B via L L^T X = B: forward solve L Y = B, then back
    // solve L^T X = Y. At np=1 this matches DenseLLT to 1e-10.
    auto& st = state();
    int desc_b[9];
    int ncols = static_cast<int>(B.cols());
    std::vector<double> work = st.scatter(B, n_, ncols, desc_b);
#ifdef GPR_LINALG_SLATE
    if (!slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                        work.data(), desc_b, ncols,
                                        /*transpose=*/false, st) ||
        !slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                        work.data(), desc_b, ncols,
                                        /*transpose=*/true, st)) {
        throw std::runtime_error(
            "ScalapackPDPotrfInverse: SLATE triangular solve failed");
    }
#else
    int one = 1;
    double alpha = 1.0;
    pdtrsm_("L", "L", "N", "N", &n_, &ncols, &alpha, L_dist_.data(), &one, &one,
            L_desc_, work.data(), &one, &one, desc_b);
    pdtrsm_("L", "L", "T", "N", &n_, &ncols, &alpha, L_dist_.data(), &one, &one,
            L_desc_, work.data(), &one, &one, desc_b);
#endif
    return st.gather(work.data(), desc_b, n_, ncols);
}

double ScalapackPDPotrfInverse::log_det() const
{
    require_factor();
    auto& st = state();
    const int local_rows = st.local_rows(n_);
    double local_sum = 0.0;
    for (int i = 0; i < n_; ++i) {
        const int owner_row = (i / st.block_size()) % st.nprow();
        const int owner_col = (i / st.block_size()) % st.npcol();
        if (owner_row != st.myrow() || owner_col != st.mycol()) continue;

        const int local_i = st.local_index_for_global(i, st.block_size(),
                                                      st.myrow(), st.nprow());
        const int local_j = st.local_index_for_global(i, st.block_size(),
                                                      st.mycol(), st.npcol());
        local_sum += std::log(L_dist_[static_cast<size_t>(local_i) +
                                      static_cast<size_t>(local_j) *
                                          static_cast<size_t>(local_rows)]);
    }
    if (st.nprocs() > 1) ordered_sum_bcast(&local_sum, 1, st);
    return 2.0 * local_sum;
}

double ScalapackPDPotrfInverse::trace_inv_times(const EigenMatrix& A) const
{
    require_factor();
    // Scatter A through the BLACS layout, apply two pdtrsm's
    // (L Y = A, L^T Z = Y so Z = K^{-1} A), then sum the diagonal via
    // owner-aware local extraction + ordered_sum_bcast. No symmetry
    // exploitation on A; matches the base KernelInverse contract.
    auto& st = state();
    int desc_a[9];
    int ncols = static_cast<int>(A.cols());
    std::vector<double> work = st.scatter(A, n_, ncols, desc_a);
#ifdef GPR_LINALG_SLATE
    if (!slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                        work.data(), desc_a, ncols,
                                        /*transpose=*/false, st) ||
        !slate_kernels::trsm_left_lower(L_dist_.data(), L_desc_, n_,
                                        work.data(), desc_a, ncols,
                                        /*transpose=*/true, st)) {
        throw std::runtime_error(
            "ScalapackPDPotrfInverse: SLATE triangular solve failed");
    }
#else
    int one = 1;
    double alpha = 1.0;
    pdtrsm_("L", "L", "N", "N", &n_, &ncols, &alpha, L_dist_.data(), &one, &one,
            L_desc_, work.data(), &one, &one, desc_a);
    pdtrsm_("L", "L", "T", "N", &n_, &ncols, &alpha, L_dist_.data(), &one, &one,
            L_desc_, work.data(), &one, &one, desc_a);
#endif

    const int diag_n = std::min(n_, ncols);
    const int local_rows = st.local_rows(n_);
    double local_trace = 0.0;
    for (int i = 0; i < diag_n; ++i) {
        const int owner_row = (i / st.block_size()) % st.nprow();
        const int owner_col = (i / st.block_size()) % st.npcol();
        if (owner_row != st.myrow() || owner_col != st.mycol()) continue;

        const int local_i = st.local_index_for_global(i, st.block_size(),
                                                      st.myrow(), st.nprow());
        const int local_j = st.local_index_for_global(i, st.block_size(),
                                                      st.mycol(), st.npcol());
        local_trace += work[static_cast<size_t>(local_i) +
                            static_cast<size_t>(local_j) *
                                static_cast<size_t>(local_rows)];
    }
    if (st.nprocs() > 1) ordered_sum_bcast(&local_trace, 1, st);
    return local_trace;
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SCALAPACK
