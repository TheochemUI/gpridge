// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

// ScaLAPACK backend -- MPI-distributed dense linear algebra.
// Implements the 7 gpr::linalg functions using pdpotrf/pdtrsm/pdpotri
// over a 2D block-cyclic BLACS process grid.

#ifndef GPR_LINALG_SCALAPACKBACKEND_H_
#define GPR_LINALG_SCALAPACKBACKEND_H_

#include <algorithm>
#include <cmath>
#include <vector>

#include "ScalapackState.h"

// ScaLAPACK computational routines (Fortran, lowercase + underscore)
extern "C" {
void pdpotrf_(const char* uplo, const int* n, double* a,
              const int* ia, const int* ja, const int* desca, int* info);
void pdpotri_(const char* uplo, const int* n, double* a,
              const int* ia, const int* ja, const int* desca, int* info);
void pdtrsm_(const char* side, const char* uplo, const char* trans,
             const char* diag, const int* m, const int* n,
             const double* alpha,
             const double* a, const int* ia, const int* ja, const int* desca,
             double* b, const int* ib, const int* jb, const int* descb);
}

namespace gpr {
namespace linalg {

inline void ordered_sum_bcast(double* data, int count)
{
    if (count <= 0) return;

    auto& st = ScalapackState::instance();
    if (st.nprocs() == 1) return;

    std::vector<double> gathered;
    if (st.is_root())
        gathered.resize(static_cast<size_t>(count) *
                        static_cast<size_t>(st.nprocs()));

    MPI_Gather(data, count, MPI_DOUBLE,
               st.is_root() ? gathered.data() : nullptr, count, MPI_DOUBLE, 0,
               MPI_COMM_WORLD);

    if (st.is_root()) {
        for (int i = 0; i < count; ++i) {
            long double accum = 0.0L;
            for (int rank = 0; rank < st.nprocs(); ++rank) {
                accum += static_cast<long double>(
                    gathered[static_cast<size_t>(rank) * count + i]);
            }
            data[i] = static_cast<double>(accum);
        }
    }

    MPI_Bcast(data, count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
}

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    auto& st = ScalapackState::instance();
    st.initialize();

    const int n = static_cast<int>(C.rows());

    // nprocs == 1: factor on the primary 1x1 grid. The linear sub-context
    // is also 1x1, so determinism is automatic; skip the cross-context
    // dance to avoid a buggy Cpdgemr2d round-trip on a degenerate grid.
    if (st.nprocs() == 1) {
        int desc[9];
        std::vector<double> buf = st.scatter(C, n, n, desc);
        int info = 0, one = 1;
        pdpotrf_("L", &n, buf.data(), &one, &one, desc, &info);
        if (info != 0) return false;
        st.cache_L(buf, desc, n);
        st.cache_L_lin(std::move(buf), desc, n);
        L.resize(0, 0);
        return true;
    }

    // ELPA-style determinism: factor on the linear (nprocs x 1) sub-context.
    // With a single process column, pdpotrf's panel reductions traverse
    // ranks 0..nprocs-1 in fixed order, producing an L factor that is
    // bit-identical regardless of the primary 2D grid topology. The
    // alternative -- pdpotrf on the primary 2x2 grid -- emits an L whose
    // FP rounding shifts with every grid-shape change, which compounded
    // into an 8-iteration trajectory drift on the d016 PET-MAD fixture
    // (np=4 took 24 outer iters vs np=1 at 16). Verified by a 4x1 NPROW
    // override at np=4: 15 iters, matching np=1 to within one iter.
    int desc_lin[9];
    std::vector<double> buf_lin = st.scatter_lin(C, n, n, desc_lin);

    int info = 0, one = 1;
    pdpotrf_("L", &n, buf_lin.data(), &one, &one, desc_lin, &info);
    if (info != 0) return false;

    // Mirror the L factor onto the primary grid for downstream pdsyrk and
    // any caller that expects cached_L on the standard descriptor
    // (ScalapackPDPotrfInverse, RFF normal-equation paths). The
    // redistribution costs n^2 doubles of bandwidth, negligible relative
    // to the factorisation itself.
    const int lr_std = st.local_rows(n);
    const int lc_std = st.local_cols(n);
    std::vector<double> buf_std(static_cast<size_t>(lr_std) * lc_std, 0.0);
    int desc_std[9];
    st.make_desc(n, n, desc_std);
    Cpdgemr2d(n, n, buf_lin.data(), 1, 1, desc_lin,
              buf_std.data(), 1, 1, desc_std, st.context());
    st.cache_L(std::move(buf_std), desc_std, n);
    st.cache_L_lin(std::move(buf_lin), desc_lin, n);
    L.resize(0, 0);
    return true;
}

inline bool cholesky_distributed(std::vector<double> C_dist, const int* desc,
                                 int n, EigenMatrix& L)
{
    auto& st = ScalapackState::instance();
    st.initialize();

    int local_desc[9];
    std::copy_n(desc, 9, local_desc);

    // nprocs == 1: degenerate 1x1 grid; factor in place and clone to both
    // caches.
    if (st.nprocs() == 1) {
        int info = 0;
        int one = 1;
        pdpotrf_("L", &n, C_dist.data(), &one, &one, local_desc, &info);
        if (info != 0) return false;
        std::vector<double> buf_lin = C_dist;
        st.cache_L(std::move(C_dist), local_desc, n);
        st.cache_L_lin(std::move(buf_lin), local_desc, n);
        L.resize(0, 0);
        return true;
    }

    // ELPA-style determinism: redistribute the standard-grid C onto the
    // linear (nprocs x 1) sub-context, factor there (pdpotrf reductions
    // traverse ranks in fixed numerical order), then redistribute L back
    // to the standard grid for downstream pdsyrk / inverse paths.
    int desc_lin[9];
    const int lr_lin = st.lin_local_rows(n);
    const int lc_lin = st.lin_local_cols(n);
    std::vector<double> buf_lin(
        static_cast<size_t>(lr_lin) * lc_lin, 0.0);
    st.make_lin_desc(n, n, desc_lin);
    Cpdgemr2d(n, n, C_dist.data(), 1, 1, local_desc,
              buf_lin.data(), 1, 1, desc_lin, st.context());

    int info = 0;
    int one = 1;
    pdpotrf_("L", &n, buf_lin.data(), &one, &one, desc_lin, &info);
    if (info != 0) return false;

    // Redistribute the deterministic L back to the standard grid.
    Cpdgemr2d(n, n, buf_lin.data(), 1, 1, desc_lin,
              C_dist.data(), 1, 1, local_desc, st.context());
    st.cache_L(std::move(C_dist), local_desc, n);
    st.cache_L_lin(std::move(buf_lin), desc_lin, n);
    L.resize(0, 0);
    return true;
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L,
                                     const EigenMatrix& B)
{
    auto& st = ScalapackState::instance();
    const int m = static_cast<int>(B.rows());
    const int ncols = static_cast<int>(B.cols());

    if (!st.has_cached_L() || st.cached_n() != m) {
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int desc_b[9], one = 1;
    std::vector<double> b_buf = st.scatter(B, m, ncols, desc_b);
    double alpha = 1.0;
    pdtrsm_("L", "L", "N", "N", &m, &ncols, &alpha,
            st.cached_L(), &one, &one, st.cached_L_desc(),
            b_buf.data(), &one, &one, desc_b);
    return st.gather(b_buf.data(), desc_b, m, ncols);
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    auto& st = ScalapackState::instance();
    const int m = static_cast<int>(B.rows());
    const int ncols = static_cast<int>(B.cols());

    if (!st.has_cached_L() || st.cached_n() != m) {
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int desc_b[9], one = 1;
    std::vector<double> b_buf = st.scatter(B, m, ncols, desc_b);
    double alpha = 1.0;
    // Solve L^T X = B  (Left, Lower, Trans, NonUnit)
    pdtrsm_("L", "L", "T", "N", &m, &ncols, &alpha,
            st.cached_L(), &one, &one, st.cached_L_desc(),
            b_buf.data(), &one, &one, desc_b);
    return st.gather(b_buf.data(), desc_b, m, ncols);
}

inline Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
    const EigenMatrix& L, const EigenMatrix& B)
{
    auto& st = ScalapackState::instance();
    const int m = static_cast<int>(B.rows());
    const int ncols = static_cast<int>(B.cols());

    if (!st.has_cached_L() || st.cached_n() != m) {
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int desc_b[9], one = 1;
    std::vector<double> b_buf = st.scatter(B, m, ncols, desc_b);
    double alpha = 1.0;
    pdtrsm_("L", "L", "N", "N", &m, &ncols, &alpha,
            st.cached_L(), &one, &one, st.cached_L_desc(),
            b_buf.data(), &one, &one, desc_b);

    const int local_rows = st.local_rows(m);
    const int local_cols = st.local_cols(ncols);
    Eigen::VectorXd local_sq = Eigen::VectorXd::Zero(ncols);
    for (int local_j = 0; local_j < local_cols; ++local_j) {
        const int global_j = st.global_index_for_local(
            local_j, st.block_size(), st.mycol(), st.npcol());
        if (global_j >= ncols) continue;

        double accum = 0.0;
        const size_t col_offset =
            static_cast<size_t>(local_j) * static_cast<size_t>(local_rows);
        for (int local_i = 0; local_i < local_rows; ++local_i) {
            const double value = b_buf[col_offset + static_cast<size_t>(local_i)];
            accum += value * value;
        }
        local_sq(global_j) = accum;
    }

    if (st.nprocs() == 1) return local_sq;

    Eigen::VectorXd global_sq = Eigen::VectorXd::Zero(ncols);
    MPI_Allreduce(local_sq.data(), global_sq.data(), ncols, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    return global_sq;
}

inline Eigen::VectorXd forward_solve_mat_colwise_squared_norm_distributed(
    const EigenMatrix& L, std::vector<double> b_buf,
    const int* desc_b, int m, int ncols)
{
    auto& st = ScalapackState::instance();

    if (!st.has_cached_L() || st.cached_n() != m) {
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int one = 1;
    double alpha = 1.0;
    int local_desc_b[9];
    std::copy_n(desc_b, 9, local_desc_b);
    pdtrsm_("L", "L", "N", "N", &m, &ncols, &alpha,
            st.cached_L(), &one, &one, st.cached_L_desc(),
            b_buf.data(), &one, &one, local_desc_b);

    const int local_rows = st.local_rows(m);
    const int local_cols = st.local_cols(ncols);
    Eigen::VectorXd local_sq = Eigen::VectorXd::Zero(ncols);
    for (int local_j = 0; local_j < local_cols; ++local_j) {
        const int global_j = st.global_index_for_local(
            local_j, st.block_size(), st.mycol(), st.npcol());
        if (global_j >= ncols) continue;

        double accum = 0.0;
        const size_t col_offset =
            static_cast<size_t>(local_j) * static_cast<size_t>(local_rows);
        for (int local_i = 0; local_i < local_rows; ++local_i) {
            const double value = b_buf[col_offset + static_cast<size_t>(local_i)];
            accum += value * value;
        }
        local_sq(global_j) = accum;
    }

    if (st.nprocs() == 1) return local_sq;

    Eigen::VectorXd global_sq = Eigen::VectorXd::Zero(ncols);
    MPI_Allreduce(local_sq.data(), global_sq.data(), ncols, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    return global_sq;
}

inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
    auto& st = ScalapackState::instance();
    const int m = static_cast<int>(b.size());

    // nprocs == 1: linear and standard contexts are both 1x1; use the
    // standard cache to avoid mismatched descriptors at the degenerate
    // grid.
    if (st.nprocs() == 1) {
        if (!st.has_cached_L() || st.cached_n() != m) {
            int desc[9];
            std::vector<double> Lbuf = st.scatter(L, m, m, desc);
            st.cache_L(std::move(Lbuf), desc, m);
        }
        int desc_b[9], ncols = 1, one = 1;
        std::vector<double> b_buf = st.scatter_colvector_root(b, m, desc_b);
        double alpha = 1.0;
        pdtrsm_("L", "L", "N", "N", &m, &ncols, &alpha,
                st.cached_L(), &one, &one, st.cached_L_desc(),
                b_buf.data(), &one, &one, desc_b);
        return st.gather_colvector_root(b_buf.data(), desc_b, m);
    }

    // Route through the linear (nprocs x 1) sub-context so pdtrsm's
    // back-substitution traverses ranks 0..nprocs-1 in numerical order.
    // Each rank owns disjoint row blocks of x; the inner sum
    //   x_i = (b_i - sum_{j<i} L_ij x_j) / L_ii
    // stays local within a rank's row partition (L_i* is fully on the
    // owner rank). Cross-rank dependencies travel only via Bcast of
    // already-resolved x_j blocks, never a SUM reduction. Result is
    // bit-identical across nprocs.
    if (!st.has_cached_L_lin() || st.cached_lin_n() != m) {
        int desc_lin[9];
        std::vector<double> Lbuf = st.scatter_lin(L, m, m, desc_lin);
        st.cache_L_lin(std::move(Lbuf), desc_lin, m);
    }

    int desc_b[9], ncols = 1, one = 1;
    std::vector<double> b_buf = st.scatter_lin_colvector_root(b, m, desc_b);
    double alpha = 1.0;
    pdtrsm_("L", "L", "N", "N", &m, &ncols, &alpha,
            st.cached_L_lin(), &one, &one, st.cached_L_lin_desc(),
            b_buf.data(), &one, &one, desc_b);
    return st.gather_lin_colvector_root(b_buf.data(), desc_b, m);
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
    auto& st = ScalapackState::instance();
    const int m = static_cast<int>(b.size());

    if (st.nprocs() == 1) {
        if (!st.has_cached_L() || st.cached_n() != m) {
            int desc[9];
            std::vector<double> Lbuf = st.scatter(L, m, m, desc);
            st.cache_L(std::move(Lbuf), desc, m);
        }
        int desc_b[9], ncols = 1, one = 1;
        std::vector<double> x_buf = st.scatter_colvector_root(b, m, desc_b);
        double alpha = 1.0;
        pdtrsm_("L", "L", "T", "N", &m, &ncols, &alpha,
                st.cached_L(), &one, &one, st.cached_L_desc(),
                x_buf.data(), &one, &one, desc_b);
        return st.gather_colvector_root(x_buf.data(), desc_b, m);
    }

    if (!st.has_cached_L_lin() || st.cached_lin_n() != m) {
        int desc_lin[9];
        std::vector<double> Lbuf = st.scatter_lin(L, m, m, desc_lin);
        st.cache_L_lin(std::move(Lbuf), desc_lin, m);
    }

    int desc_b[9], ncols = 1, one = 1;
    std::vector<double> x_buf = st.scatter_lin_colvector_root(b, m, desc_b);
    double alpha = 1.0;
    pdtrsm_("L", "L", "T", "N", &m, &ncols, &alpha,
            st.cached_L_lin(), &one, &one, st.cached_L_lin_desc(),
            x_buf.data(), &one, &one, desc_b);
    return st.gather_lin_colvector_root(x_buf.data(), desc_b, m);
}

inline double trace_cholesky_solve_scalapack(const EigenMatrix& L,
                                             const EigenMatrix& B)
{
    auto& st = ScalapackState::instance();
    const int m = static_cast<int>(B.rows());
    const int ncols = static_cast<int>(B.cols());

    if (!st.has_cached_L() || st.cached_n() != m) {
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    int desc_b[9], one = 1;
    std::vector<double> work = st.scatter(B, m, ncols, desc_b);
    double alpha = 1.0;
    // Evaluate trace(C^{-1} B) via the Cholesky factor C = L L^T without
    // materializing C^{-1}: first solve L X = B, then L^T Y = X, so Y = C^{-1} B.
    pdtrsm_("L", "L", "N", "N", &m, &ncols, &alpha,
            st.cached_L(), &one, &one, st.cached_L_desc(),
            work.data(), &one, &one, desc_b);
    pdtrsm_("L", "L", "T", "N", &m, &ncols, &alpha,
            st.cached_L(), &one, &one, st.cached_L_desc(),
            work.data(), &one, &one, desc_b);

    const int diag_n = std::min(m, ncols);
    const int local_rows = st.local_rows(m);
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
                            static_cast<size_t>(local_j) * local_rows];
    }

    if (st.nprocs() == 1) return local_trace;

    double global_trace = local_trace;
    ordered_sum_bcast(&global_trace, 1);
    return global_trace;
}

// Compute the rank-local contribution to trace(C^{-1} B) using the cached
// distributed Cholesky factor; no MPI reduction is performed. Callers that
// evaluate several B matrices in a row should accumulate the per-call local
// values into a vector and reduce them with a single ordered_sum_bcast, which
// trades 2 * n_calls MPI collectives for 2 without altering the per-call
// PDTRSM math (so the reduction-order sensitivity that sank e47e89b2 cannot
// reappear here).
inline double trace_cholesky_solve_scalapack_distributed_local(
    const EigenMatrix& L, const double* B_dist, const int* desc_b,
    int m, int ncols)
{
    auto& st = ScalapackState::instance();

    if (!st.has_cached_L() || st.cached_n() != m) {
        int desc[9];
        std::vector<double> Lbuf = st.scatter(L, m, m, desc);
        st.cache_L(std::move(Lbuf), desc, m);
    }

    const int local_rows = st.local_rows(m);
    const int local_cols = st.local_cols(ncols);
    std::vector<double> work(B_dist,
                             B_dist + static_cast<size_t>(local_rows) * local_cols);

    int one = 1;
    double alpha = 1.0;
    pdtrsm_("L", "L", "N", "N", &m, &ncols, &alpha,
            st.cached_L(), &one, &one, st.cached_L_desc(),
            work.data(), &one, &one, desc_b);
    pdtrsm_("L", "L", "T", "N", &m, &ncols, &alpha,
            st.cached_L(), &one, &one, st.cached_L_desc(),
            work.data(), &one, &one, desc_b);

    const int diag_n = std::min(m, ncols);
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
                            static_cast<size_t>(local_j) * local_rows];
    }

    return local_trace;
}

inline double trace_cholesky_solve_scalapack_distributed(
    const EigenMatrix& L, const double* B_dist, const int* desc_b,
    int m, int ncols)
{
    double local_trace =
        trace_cholesky_solve_scalapack_distributed_local(L, B_dist, desc_b,
                                                         m, ncols);
    auto& st = ScalapackState::instance();
    if (st.nprocs() == 1) return local_trace;
    double global_trace = local_trace;
    ordered_sum_bcast(&global_trace, 1);
    return global_trace;
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
    auto& st = ScalapackState::instance();
    const int n = (L.rows() > 0) ? static_cast<int>(L.rows()) : st.cached_n();

    if (st.has_cached_inv() && st.cached_inv_n() == n) {
        EigenMatrix invC =
            st.gather(st.cached_inv(), st.cached_inv_desc(), n, n, true);
        if (invC.size() != 0) {
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < j; ++i)
                    invC(i, j) = invC(j, i);
        }
        return invC;
    }

    std::vector<double> work;
    int desc[9];
    if (st.has_cached_L() && st.cached_n() == n) {
        int lr = st.local_rows(n), lc = st.local_cols(n);
        work.assign(st.cached_L(),
                    st.cached_L() + static_cast<size_t>(lr) * lc);
        std::copy_n(st.cached_L_desc(), 9, desc);
    } else {
        work = st.scatter(L, n, n, desc);
    }

    int info = 0, one = 1;
    pdpotri_("L", &n, work.data(), &one, &one, desc, &info);
    st.cache_inv(std::move(work), desc, n);

    EigenMatrix invC = st.gather(st.cached_inv(), st.cached_inv_desc(), n, n, true);
    if (invC.size() != 0) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < j; ++i)
                invC(i, j) = invC(j, i);
    }
    return invC;
}

inline void cache_cholesky_inverse(const EigenMatrix& L)
{
    auto& st = ScalapackState::instance();
    const int n = (L.rows() > 0) ? static_cast<int>(L.rows()) : st.cached_n();
    if (st.has_cached_inv() && st.cached_inv_n() == n) return;

    std::vector<double> work;
    int desc[9];
    if (st.has_cached_L() && st.cached_n() == n) {
        int lr = st.local_rows(n), lc = st.local_cols(n);
        work.assign(st.cached_L(),
                    st.cached_L() + static_cast<size_t>(lr) * lc);
        std::copy_n(st.cached_L_desc(), 9, desc);
    } else {
        work = st.scatter(L, n, n, desc);
    }

    int info = 0, one = 1;
    pdpotri_("L", &n, work.data(), &one, &one, desc, &info);
    st.cache_inv(std::move(work), desc, n);
}

inline EigenMatrix cholesky_inverse_root(const EigenMatrix& L)
{
    auto& st = ScalapackState::instance();
    const int n = (L.rows() > 0) ? static_cast<int>(L.rows()) : st.cached_n();

    std::vector<double> work;
    int desc[9];
    if (st.has_cached_L() && st.cached_n() == n) {
        int lr = st.local_rows(n), lc = st.local_cols(n);
        work.assign(st.cached_L(),
                    st.cached_L() + static_cast<size_t>(lr) * lc);
        std::copy_n(st.cached_L_desc(), 9, desc);
    } else {
        work = st.scatter(L, n, n, desc);
    }

    int info = 0, one = 1;
    pdpotri_("L", &n, work.data(), &one, &one, desc, &info);
    EigenMatrix invC = st.gather(work.data(), desc, n, n, false);
    if (invC.size() != 0) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < j; ++i)
                invC(i, j) = invC(j, i);
    }
    return invC;
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    auto& st = ScalapackState::instance();
    st.initialize();

    const auto sz = A.size();
    double sum = 0.0;
    const double* a = A.data();
    const double* b = B.data();
    for (Eigen::Index i = 0; i < sz; ++i)
        sum += a[i] * b[i];

    if (st.nprocs() == 1) return sum;

    double result = 0.0;
    if (st.is_root()) result = sum;
    MPI_Bcast(&result, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    return result;
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    auto& st = ScalapackState::instance();
    st.initialize();

    // Prefer the L the caller actually passed in: cholesky() now populates
    // the dense L on every rank, so the right-by-construction sum-of-logs
    // is the local diagonal traversal -- it also tolerates callers that
    // build L outside of cholesky() (the EigenBackend parity tests assemble
    // a hand-crafted diagonal L). Only fall back to the cached distributed
    // L if no dense L was provided (e.g. legacy SVGD oracle paths that
    // touch the cache directly).
    if (L.rows() > 0 && L.cols() > 0) {
        const int n = static_cast<int>(L.rows());
        double sum = 0.0;
        for (int i = 0; i < n; ++i)
            sum += std::log(L(i, i));
        return sum;
    }
    if (!st.has_cached_L()) return 0.0;

    const int n = st.cached_n();
    const int local_rows = st.local_rows(n);
    double local_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const int owner_row = (i / st.block_size()) % st.nprow();
        const int owner_col = (i / st.block_size()) % st.npcol();
        if (owner_row != st.myrow() || owner_col != st.mycol()) continue;

        const int local_i = st.local_index_for_global(i, st.block_size(),
                                                      st.myrow(), st.nprow());
        const int local_j = st.local_index_for_global(i, st.block_size(),
                                                      st.mycol(), st.npcol());
        local_sum += std::log(
            st.cached_L()[static_cast<size_t>(local_i) +
                           static_cast<size_t>(local_j) * local_rows]);
    }

    if (st.nprocs() == 1) return local_sum;

    double global_sum = local_sum;
    ordered_sum_bcast(&global_sum, 1);
    return global_sum;
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SCALAPACKBACKEND_H_
