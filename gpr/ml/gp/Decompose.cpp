// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Cholesky decomposition entrypoints for the training covariance.
// decomposeCovarianceMatrixScalapack drives the distributed pdpotrf
// path via build_distributed_covariance + cholesky_distributed;
// decomposeCovarianceMatrix is the dispatcher that selects between
// the ScaLAPACK distributed and Eigen serial paths.

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../GaussianProcessRegression.h"
#include "Helpers.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/ScalapackState.h"
#endif

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

namespace gpr {

namespace {

bool denseCholesky(const EigenMatrix& covariance, EigenMatrix& factor)
{
    Eigen::LLT<EigenMatrix> llt(covariance);
    if (llt.info() != Eigen::Success) return false;
    factor = llt.matrixL().toDenseMatrix();
    return true;
}

#ifdef GPR_LINALG_SCALAPACK
bool shouldUseDistributedCholesky(const linalg::ScalapackState& st,
                                  const Index_t n_obs)
{
    if (st.nprocs() <= 1) return true;

    const Index_t process_columns =
        static_cast<Index_t>(std::max(1, st.npcol()));
    const Index_t process_rows =
        static_cast<Index_t>(std::max(1, st.nprow()));
    const Index_t active_process_rows = std::min(n_obs, process_rows);
    const Index_t active_process_columns = std::min(n_obs, process_columns);
    const Index_t active_processes =
        active_process_rows * active_process_columns;

    if (active_processes < static_cast<Index_t>(st.nprocs())) return false;

    const Index_t min_tiles_per_process_column = 2;
    return n_obs >= min_tiles_per_process_column * process_columns;
}
#endif

}  // namespace

#ifdef GPR_LINALG_SCALAPACK
bool GaussianProcessRegression::decomposeCovarianceMatrixScalapack(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    auto& st = linalg::ScalapackState::instance();
    st.initialize(static_cast<int>(x_ind.maxCoeff()) + 1);
    st.invalidate_L();
    st.invalidate_inv();
    training_cholesky_is_distributed_ = false;

    const int n = static_cast<int>(x.rows());
    const Index_t tile_size = static_cast<Index_t>(st.block_size());
    if (tile_size <= 0 || n % tile_size != 0) {
        return false;
    }

    const Index_t n_obs = static_cast<Index_t>(n) / tile_size;
    if (!shouldUseDistributedCholesky(st, n_obs)) {
        return false;
    }

    const int local_rows = st.local_rows(n);
    const EigenMatrix x_tiled = permuteTrainingRows(x);
    const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
    const Eigen::VectorXd tile_ind = x_ind_tiled.head(tile_size);
    Eigen::VectorXd tile_uDdim;
    extractUniqueIndices(tile_ind, tile_uDdim);

    int desc[9];
    st.make_desc(n, n, desc);

    auto add_diagonal_shift = [&](std::vector<double>& cov_dist,
                                  const double shift) {
        if (shift == 0.0) return;
        for (Index_t obs = 0; obs < n_obs; ++obs) {
            const int start = static_cast<int>(obs * tile_size);
            if (!st.owns_global_entry(start, start)) continue;

            const int local_row_start = st.local_index_for_global(
                start, st.block_size(), st.myrow(), st.nprow());
            const int local_col_start = st.local_index_for_global(
                start, st.block_size(), st.mycol(), st.npcol());

            for (Index_t d = 0; d < tile_size; ++d) {
                cov_dist[static_cast<size_t>(local_row_start + d) +
                         static_cast<size_t>(local_col_start + d) *
                             local_rows] += shift;
            }
        }
    };

    auto diagonal_sum = [&](const std::vector<double>& cov_dist) {
        double local_sum = 0.0;
        for (Index_t obs = 0; obs < n_obs; ++obs) {
            const int start = static_cast<int>(obs * tile_size);
            if (!st.owns_global_entry(start, start)) continue;

            const int local_row_start = st.local_index_for_global(
                start, st.block_size(), st.myrow(), st.nprow());
            const int local_col_start = st.local_index_for_global(
                start, st.block_size(), st.mycol(), st.npcol());

            for (Index_t d = 0; d < tile_size; ++d) {
                local_sum += cov_dist[static_cast<size_t>(local_row_start + d) +
                                      static_cast<size_t>(local_col_start + d) *
                                          local_rows];
            }
        }

        if (st.nprocs() == 1) return local_sum;

        double global_sum = local_sum;
        linalg::ordered_sum_bcast(&global_sum, 1);
        return global_sum;
    };

    auto build_distributed_covariance = [&]() {
        std::vector<double> cov_dist(
            static_cast<size_t>(local_rows) * st.local_cols(n), 0.0);
        EigenMatrix tile_cov;
        EigenMatrix tile_temp;
        FieldMatrixd C_lik;

        for (Index_t obs_i = 0; obs_i < n_obs; ++obs_i) {
            const int row_start = static_cast<int>(obs_i * tile_size);
            const EigenMatrix x_tile_i =
                x_tiled.middleRows(row_start, tile_size);

            for (Index_t obs_j = 0; obs_j <= obs_i; ++obs_j) {
                const int col_start = static_cast<int>(obs_j * tile_size);
                if (!st.owns_global_entry(row_start, col_start)) continue;

                const EigenMatrix x_tile_j =
                    x_tiled.middleRows(col_start, tile_size);
                tile_cov.resize(tile_size, tile_size);
                tile_cov.setZero();

                applyCrossCovarianceFunction(
                    x_tile_i, x_tile_j, tile_ind, tile_uDdim, tile_ind,
                    tile_uDdim, *sexpat_cov_func, tile_temp, false);
                tile_cov.noalias() += tile_temp;
                applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind,
                                             tile_uDdim, tile_ind, tile_uDdim,
                                             *const_cov_fun, tile_temp, false);
                tile_cov.noalias() += tile_temp;

                if (obs_i == obs_j) {
                    lik_gaussian->evaluateTrainingCovarianceMatrix(x_tile_i,
                                                                   C_lik);
                    tile_cov += C_lik;
                }

                const int local_row_start = st.local_index_for_global(
                    row_start, st.block_size(), st.myrow(), st.nprow());
                const int local_col_start = st.local_index_for_global(
                    col_start, st.block_size(), st.mycol(), st.npcol());
                for (Index_t local_j = 0; local_j < tile_size; ++local_j) {
                    const size_t col_offset =
                        static_cast<size_t>(local_col_start + local_j) *
                        local_rows;
                    for (Index_t local_i = 0; local_i < tile_size; ++local_i) {
                        cov_dist[static_cast<size_t>(local_row_start +
                                                     local_i) +
                                 col_offset] = tile_cov(local_i, local_j);
                    }
                }
            }
        }

        return cov_dist;
    };

    const std::vector<double> base_covariance = build_distributed_covariance();

    auto attempt_factorization = [&](const double extra_jitter) {
        std::vector<double> trial = base_covariance;
        add_diagonal_shift(trial, jitter_sigma2 + extra_jitter);

        if (use_correction_) {
            const double K_sum = diagonal_sum(trial);
            const double denom =
                1.0 / correction_eps_ - static_cast<double>(n) * n;
            if (std::abs(denom) > 1e-30) {
                const double corr = K_sum * K_sum / denom;
                add_diagonal_shift(trial, corr);
            }
        }

        return linalg::cholesky_distributed(std::move(trial), desc, n, L);
    };

    if (attempt_factorization(0.0)) {
        C.resize(0, 0);
        is_training_cov_matrix_evaluated = true;
        training_cholesky_is_distributed_ = true;
        return true;
    }

    double rescue_jitter = std::max(jitter_sigma2, 1e-10);
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (attempt_factorization(rescue_jitter)) {
            C.resize(0, 0);
            is_training_cov_matrix_evaluated = true;
            training_cholesky_is_distributed_ = true;
            return true;
        }
        rescue_jitter *= 10.0;
    }

    C.resize(0, 0);
    is_training_cov_matrix_evaluated = true;
    training_cholesky_is_distributed_ = false;
    return false;
}
#endif

Eigen::VectorXd GaussianProcessRegression::incrementalCholeskySignature() const
{
    const Eigen::VectorXd sexpat_parameters =
        sexpat_cov_func ? sexpat_cov_func->combineParameters()
                        : Eigen::VectorXd{};
    const double const_sigma2 =
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
    const double likelihood_sigma2 =
        lik_gaussian ? lik_gaussian->getSigma2() : 0.0;

    Eigen::VectorXd signature(sexpat_parameters.size() + 5);
    if (sexpat_parameters.size() > 0)
        signature.head(sexpat_parameters.size()) = sexpat_parameters;
    Eigen::Index offset = sexpat_parameters.size();
    signature(offset++) = const_sigma2;
    signature(offset++) = likelihood_sigma2;
    signature(offset++) = jitter_sigma2;
    signature(offset++) = use_correction_ ? 1.0 : 0.0;
    signature(offset++) = correction_eps_;
    return signature;
}

void GaussianProcessRegression::updateIncrementalCholeskyCache(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& signature)
{
#ifdef GPR_LINALG_SCALAPACK
    auto& st = linalg::ScalapackState::instance();
    if (use_correction_ || !hasTrainingPermutation() ||
        x.rows() != x_ind.rows() || !st.has_cached_L() ||
        st.cached_n() != static_cast<int>(x.rows())) {
        incremental_cholesky_cache_valid_ = false;
        return;
    }

    incremental_cholesky_x_ = permuteTrainingRows(x);
    incremental_cholesky_x_ind_ = permuteTrainingVector(x_ind);
    incremental_cholesky_signature_ = signature;
    incremental_cholesky_cache_valid_ = true;
#else
    if (use_correction_ || !hasTrainingPermutation() || L.rows() != x.rows() ||
        L.cols() != x.rows() || x.rows() != x_ind.rows()) {
        incremental_cholesky_cache_valid_ = false;
        return;
    }

    incremental_cholesky_x_ = permuteTrainingRows(x);
    incremental_cholesky_x_ind_ = permuteTrainingVector(x_ind);
    incremental_cholesky_signature_ = signature;
    incremental_cholesky_cache_valid_ = true;
#endif
}

bool GaussianProcessRegression::tryIncrementalCholeskyAppend(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
#ifdef GPR_LINALG_SCALAPACK
    return tryIncrementalCholeskyAppendScalapack(x, x_ind);
#else
    if (use_correction_ || !incremental_cholesky_cache_valid_ ||
        !hasTrainingPermutation() ||
        x.rows() <= incremental_cholesky_x_.rows() ||
        x.rows() != x_ind.rows() ||
        x.cols() != incremental_cholesky_x_.cols() ||
        L.rows() != incremental_cholesky_x_.rows() ||
        L.cols() != incremental_cholesky_x_.rows()) {
        return false;
    }

    const Eigen::VectorXd signature = incrementalCholeskySignature();
    if (signature.size() != incremental_cholesky_signature_.size())
        return false;
    if (signature.size() > 0 &&
        (signature - incremental_cholesky_signature_).cwiseAbs().maxCoeff() >
            0.0)
        return false;

    const EigenMatrix x_tiled = permuteTrainingRows(x);
    const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
    const Eigen::Index cached_n = incremental_cholesky_x_.rows();
    if ((x_tiled.topRows(cached_n) - incremental_cholesky_x_)
            .cwiseAbs()
            .maxCoeff() > 0.0)
        return false;
    if ((x_ind_tiled.head(cached_n) - incremental_cholesky_x_ind_)
            .cwiseAbs()
            .maxCoeff() > 0.0)
        return false;

    EigenMatrix C_full;
    evaluateTrainingCovarianceMatrix(x, x_ind, C_full);
    C_full = gpr::permuteSymmetricMatrix(C_full, training_permutation_);
    if (jitter_sigma2 > 0.) C_full.diagonal().array() += jitter_sigma2;

    const Eigen::Index delta_n = C_full.rows() - cached_n;
    if (delta_n <= 0) return false;
    const EigenMatrix B = C_full.topRightCorner(cached_n, delta_n);
    const EigenMatrix D = C_full.bottomRightCorner(delta_n, delta_n);
    const EigenMatrix Y = L.triangularView<Eigen::Lower>().solve(B);
    EigenMatrix schur = D - Y.transpose() * Y;
    schur = (0.5 * (schur + schur.transpose())).eval();

    EigenMatrix L_delta;
    if (!linalg::cholesky(schur, L_delta)) return false;

    EigenMatrix L_next = EigenMatrix::Zero(C_full.rows(), C_full.cols());
    L_next.topLeftCorner(cached_n, cached_n) = L;
    L_next.bottomLeftCorner(delta_n, cached_n) = Y.transpose();
    L_next.bottomRightCorner(delta_n, delta_n) = L_delta;

    C = std::move(C_full);
    L = std::move(L_next);
    updateIncrementalCholeskyCache(x, x_ind, signature);
    ++incremental_cholesky_updates_for_testing_;
    return true;
#endif
}

#ifdef GPR_LINALG_SCALAPACK
// Bartels 2023 rank-block Cholesky append, distributed over the BLACS grid.
// Layout: K_new is n x n, partitioned as [[A, B], [B^T, D]] with A the cached
// cached_n x cached_n block, B the cached_n x delta_n top-right block and D the
// delta_n x delta_n bottom-right block. L_new = [[L, 0], [Y^T, L_delta]] with
// Y = L^{-1} B and L_delta = chol(D - Y^T Y). Reuses the existing cached L_dist
// in-place: embed cached L into the top-left, pdtrsm to overwrite B with Y,
// pdsyrk to form the Schur complement in the bottom-right, pdpotrf for L_delta,
// pdtran to transpose Y into the bottom-left.
bool GaussianProcessRegression::tryIncrementalCholeskyAppendScalapack(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    auto& st = linalg::ScalapackState::instance();
    if (use_correction_ || !incremental_cholesky_cache_valid_ ||
        !hasTrainingPermutation() ||
        x.rows() <= incremental_cholesky_x_.rows() ||
        x.rows() != x_ind.rows() ||
        x.cols() != incremental_cholesky_x_.cols() || !st.has_cached_L() ||
        st.cached_n() != incremental_cholesky_x_.rows()) {
        return false;
    }

    const Eigen::VectorXd signature = incrementalCholeskySignature();
    if (signature.size() != incremental_cholesky_signature_.size())
        return false;
    if (signature.size() > 0 &&
        (signature - incremental_cholesky_signature_).cwiseAbs().maxCoeff() >
            0.0)
        return false;

    const EigenMatrix x_tiled = permuteTrainingRows(x);
    const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
    const Eigen::Index cached_n = incremental_cholesky_x_.rows();
    if ((x_tiled.topRows(cached_n) - incremental_cholesky_x_)
            .cwiseAbs()
            .maxCoeff() > 0.0)
        return false;
    if ((x_ind_tiled.head(cached_n) - incremental_cholesky_x_ind_)
            .cwiseAbs()
            .maxCoeff() > 0.0)
        return false;

    const int n = static_cast<int>(x.rows());
    const int cached_n_int = static_cast<int>(cached_n);
    const int delta_n = n - cached_n_int;
    if (delta_n <= 0) return false;

    const Index_t tile_size = static_cast<Index_t>(st.block_size());
    if (tile_size <= 0 || n % tile_size != 0 || cached_n_int % tile_size != 0) {
        return false;
    }

    const int local_rows_n = st.local_rows(n);
    const int local_cols_n = st.local_cols(n);
    const int local_rows_cached = st.local_rows(cached_n_int);
    const int local_cols_cached = st.local_cols(cached_n_int);

    const Index_t n_obs = static_cast<Index_t>(n) / tile_size;
    const Eigen::VectorXd tile_ind = x_ind_tiled.head(tile_size);
    Eigen::VectorXd tile_uDdim;
    extractUniqueIndices(tile_ind, tile_uDdim);

    int desc[9];
    st.make_desc(n, n, desc);

    std::vector<double> K_dist(
        static_cast<size_t>(local_rows_n) * static_cast<size_t>(local_cols_n),
        0.0);

    // Assemble the full K_new in block-cyclic layout, mirroring
    // build_distributed_covariance from decomposeCovarianceMatrixScalapack but
    // restricted to tiles touching the new rows or columns. The cached top-left
    // block is overwritten in the next step with the cached L, so its
    // covariance values are not needed here.
    {
        EigenMatrix tile_cov;
        EigenMatrix tile_temp;
        FieldMatrixd C_lik;
        const Index_t cached_obs =
            static_cast<Index_t>(cached_n_int) / tile_size;

        for (Index_t obs_i = 0; obs_i < n_obs; ++obs_i) {
            const int row_start = static_cast<int>(obs_i * tile_size);
            const EigenMatrix x_tile_i =
                x_tiled.middleRows(row_start, tile_size);

            for (Index_t obs_j = 0; obs_j <= obs_i; ++obs_j) {
                if (obs_i < cached_obs && obs_j < cached_obs) continue;
                const int col_start = static_cast<int>(obs_j * tile_size);
                if (!st.owns_global_entry(row_start, col_start)) continue;

                const EigenMatrix x_tile_j =
                    x_tiled.middleRows(col_start, tile_size);
                tile_cov.resize(tile_size, tile_size);
                tile_cov.setZero();

                applyCrossCovarianceFunction(
                    x_tile_i, x_tile_j, tile_ind, tile_uDdim, tile_ind,
                    tile_uDdim, *sexpat_cov_func, tile_temp, false);
                tile_cov.noalias() += tile_temp;
                applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind,
                                             tile_uDdim, tile_ind, tile_uDdim,
                                             *const_cov_fun, tile_temp, false);
                tile_cov.noalias() += tile_temp;

                if (obs_i == obs_j) {
                    lik_gaussian->evaluateTrainingCovarianceMatrix(x_tile_i,
                                                                   C_lik);
                    tile_cov += C_lik;
                }

                const int local_row_start = st.local_index_for_global(
                    row_start, st.block_size(), st.myrow(), st.nprow());
                const int local_col_start = st.local_index_for_global(
                    col_start, st.block_size(), st.mycol(), st.npcol());
                for (Index_t local_j = 0; local_j < tile_size; ++local_j) {
                    const size_t col_offset =
                        static_cast<size_t>(local_col_start + local_j) *
                        static_cast<size_t>(local_rows_n);
                    for (Index_t local_i = 0; local_i < tile_size; ++local_i) {
                        K_dist[static_cast<size_t>(local_row_start + local_i) +
                               col_offset] = tile_cov(local_i, local_j);
                    }
                }
            }
        }
    }

    if (jitter_sigma2 > 0.0) {
        for (Index_t obs = 0; obs < n_obs; ++obs) {
            const int start = static_cast<int>(obs * tile_size);
            if (start < cached_n_int) continue;
            if (!st.owns_global_entry(start, start)) continue;
            const int local_row_start = st.local_index_for_global(
                start, st.block_size(), st.myrow(), st.nprow());
            const int local_col_start = st.local_index_for_global(
                start, st.block_size(), st.mycol(), st.npcol());
            for (Index_t d = 0; d < tile_size; ++d) {
                K_dist[static_cast<size_t>(local_row_start + d) +
                       static_cast<size_t>(local_col_start + d) *
                           static_cast<size_t>(local_rows_n)] += jitter_sigma2;
            }
        }
    }

    // Embed the cached L into the top-left of K_dist via local-index identity:
    // with the same block size and BLACS grid, every entry (gi, gj) with
    // gi, gj < cached_n maps to the same per-rank (local_row, local_col)
    // offset in both layouts; only the leading dimension differs.
    {
        const double* cached_L = st.cached_L();
        for (int lj = 0; lj < local_cols_cached; ++lj) {
            const size_t src_col_offset =
                static_cast<size_t>(lj) *
                static_cast<size_t>(local_rows_cached);
            const size_t dst_col_offset =
                static_cast<size_t>(lj) * static_cast<size_t>(local_rows_n);
            for (int li = 0; li < local_rows_cached; ++li) {
                K_dist[dst_col_offset + static_cast<size_t>(li)] =
                    cached_L[src_col_offset + static_cast<size_t>(li)];
            }
        }
    }

    int info = 0;
    const int one = 1;
    const int ja_B = cached_n_int + 1;

    // Y := L^{-1} B in place, overwriting K_dist top-right.
    {
        const double alpha = 1.0;
        pdtrsm_("L", "L", "N", "N", &cached_n_int, &delta_n, &alpha,
                K_dist.data(), &one, &one, desc, K_dist.data(), &one, &ja_B,
                desc);
    }

    // Schur := D - Y^T Y in place on K_dist bottom-right (lower triangle).
    {
        const double alpha = -1.0;
        const double beta = 1.0;
        pdsyrk_("L", "T", &delta_n, &cached_n_int, &alpha, K_dist.data(), &one,
                &ja_B, desc, &beta, K_dist.data(), &ja_B, &ja_B, desc);
    }

    // L_delta := chol(Schur) in place on K_dist bottom-right.
    pdpotrf_("L", &delta_n, K_dist.data(), &ja_B, &ja_B, desc, &info);
    if (info != 0) {
        st.invalidate_L();
        incremental_cholesky_cache_valid_ = false;
        training_cholesky_is_distributed_ = false;
        return false;
    }

    // Move Y^T into the bottom-left via in-place pdtran. The top-right block
    // (sub(A), cached_n x delta_n) and the bottom-left block (sub(C),
    // delta_n x cached_n) live in disjoint (global_row, global_col) ranges,
    // so their per-rank local entries never alias.
    {
        const double alpha = 1.0;
        const double beta = 0.0;
        pdtran_(&delta_n, &cached_n_int, &alpha, K_dist.data(), &one, &ja_B,
                desc, &beta, K_dist.data(), &ja_B, &one, desc);
    }

    // Zero the (now-stale) top-right upper triangle so that subsequent solves
    // that read sub(L) with uplo='L' see a clean lower-triangular L_new.
    // ScaLAPACK pdtrsm with uplo='L' only consults the lower triangle, but
    // pdtran wrote into the lower triangle of bot-left and the top-right block
    // still contains Y from the pdtrsm output; that block is now logically
    // upper-triangular of L_new (zero). We zero it on each rank that owns any
    // of its entries.
    for (int gj = cached_n_int; gj < n; ++gj) {
        for (int gi = 0; gi < cached_n_int; ++gi) {
            if (!st.owns_global_entry(gi, gj)) continue;
            const int li = st.local_index_for_global(gi, st.block_size(),
                                                     st.myrow(), st.nprow());
            const int lj = st.local_index_for_global(gj, st.block_size(),
                                                     st.mycol(), st.npcol());
            K_dist[static_cast<size_t>(li) +
                   static_cast<size_t>(lj) *
                       static_cast<size_t>(local_rows_n)] = 0.0;
        }
    }

    st.cache_L(std::move(K_dist), desc, n);
    incremental_cholesky_x_ = x_tiled;
    incremental_cholesky_x_ind_ = x_ind_tiled;
    incremental_cholesky_signature_ = signature;
    incremental_cholesky_cache_valid_ = true;
    C.resize(0, 0);
    is_training_cov_matrix_evaluated = true;
    training_cholesky_is_distributed_ = true;
    ++incremental_cholesky_updates_for_testing_;
    if (st.is_root() && log_rank_block_cholesky_) {
        std::fprintf(stderr,
                     "[i2fn] append cached_n=%d -> n=%d delta=%d count=%zu\n",
                     cached_n_int, n, delta_n,
                     incremental_cholesky_updates_for_testing_);
    }
    return true;
}
#endif

bool GaussianProcessRegression::decomposeCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
#ifdef GPR_LINALG_SCALAPACK
    prepareTrainingPermutation(x_ind);
    if (tryIncrementalCholeskyAppend(x, x_ind)) return true;

    auto dense_fallback = [&]() {
        auto& st = linalg::ScalapackState::instance();
        st.invalidate_L();
        st.invalidate_inv();
        training_cholesky_is_distributed_ = false;
        incremental_cholesky_cache_valid_ = false;

        evaluateTrainingCovarianceMatrix(x, x_ind, C,
                                         /*serial_per_rank=*/true);
        if (hasTrainingPermutation())
            C = gpr::permuteSymmetricMatrix(C, training_permutation_);
        if (jitter_sigma2 > 0.) {
            C.diagonal().array() += jitter_sigma2;
        }

        if (use_correction_) {
            double K_sum = C.diagonal().sum();
            Eigen::Index n = C.rows();
            double denom = 1.0 / correction_eps_ - static_cast<double>(n * n);
            if (std::abs(denom) > 1e-30) {
                double corr = K_sum * K_sum / denom;
                C.diagonal().array() += corr;
            }
        }

        if (denseCholesky(C, L)) return true;

        double rescue_jitter = std::max(jitter_sigma2, 1e-10);
        for (int attempt = 0; attempt < 5; ++attempt) {
            evaluateTrainingCovarianceMatrix(x, x_ind, C,
                                             /*serial_per_rank=*/true);
            if (hasTrainingPermutation())
                C = gpr::permuteSymmetricMatrix(C, training_permutation_);
            C.diagonal().array() += rescue_jitter;
            if (denseCholesky(C, L)) return true;
            rescue_jitter *= 10.0;
        }
        return false;
    };

    if (linalg::ScalapackState::instance().is_root() &&
        log_rank_block_cholesky_) {
        std::fprintf(stderr, "[i2fn] miss: full pdpotrf at n=%lld\n",
                     static_cast<long long>(x.rows()));
    }
    const Eigen::VectorXd cholesky_signature = incrementalCholeskySignature();
    if (decomposeCovarianceMatrixScalapack(x, x_ind)) {
        updateIncrementalCholeskyCache(x, x_ind, cholesky_signature);
        return true;
    }
    return dense_fallback();
#else
    prepareTrainingPermutation(x_ind);
    if (tryIncrementalCholeskyAppend(x, x_ind)) return true;

    const Eigen::VectorXd cholesky_signature = incrementalCholeskySignature();
    evaluateTrainingCovarianceMatrix(x, x_ind, C);
    if (hasTrainingPermutation())
        C = gpr::permuteSymmetricMatrix(C, training_permutation_);
    if (jitter_sigma2 > 0.) {
        C.diagonal().array() += jitter_sigma2;
    }

    // Catlearn-style corrected noise regularization
    if (use_correction_) {
        double K_sum = C.diagonal().sum();
        Eigen::Index n = C.rows();
        double denom = 1.0 / correction_eps_ - static_cast<double>(n * n);
        if (std::abs(denom) > 1e-30) {
            double corr = K_sum * K_sum / denom;
            C.diagonal().array() += corr;
        }
    }

    if (linalg::cholesky(C, L)) {
        updateIncrementalCholeskyCache(x, x_ind, cholesky_signature);
        return true;
    }

    // Cholesky failed: the covariance matrix is not positive definite.
    // This can happen at higher optimization levels (-O2/-O3) due to
    // floating-point rounding in the kernel evaluation. Retry with
    // progressively larger jitter as a numerical safeguard.
    double rescue_jitter = std::max(jitter_sigma2, 1e-10);
    for (int attempt = 0; attempt < 5; ++attempt) {
        evaluateTrainingCovarianceMatrix(x, x_ind, C);
        if (hasTrainingPermutation())
            C = gpr::permuteSymmetricMatrix(C, training_permutation_);
        C.diagonal().array() += rescue_jitter;
        if (linalg::cholesky(C, L)) {
            incremental_cholesky_cache_valid_ = false;
            return true;
        }
        rescue_jitter *= 10.0;
    }
    incremental_cholesky_cache_valid_ = false;
    return false;
#endif
}

}  // namespace gpr
