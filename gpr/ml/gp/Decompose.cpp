// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Cholesky decomposition entrypoints for the training covariance.
// decomposeCovarianceMatrixScalapack drives the distributed pdpotrf
// path via build_distributed_covariance + cholesky_distributed;
// decomposeCovarianceMatrix is the dispatcher that selects between
// the ScaLAPACK distributed and Eigen serial paths.

#include "../GaussianProcessRegression.h"

#include "../../auxiliary/AdditionalFunctionality.h"
#include "Helpers.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#include "../../linalg/Backend.h"
#include "../../linalg/ScalapackState.h"
#endif

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace gpr {

#ifdef GPR_LINALG_SCALAPACK
bool GaussianProcessRegression::assembleRegularisedDistributedCovariance(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    std::vector<double>& cov_dist_out, int* desc_out)
{
    auto& st = linalg::ScalapackState::instance();
    st.initialize(static_cast<int>(x_ind.maxCoeff()) + 1);

    const int n = static_cast<int>(x.rows());
    const Index_t tile_size = static_cast<Index_t>(st.block_size());
    if (tile_size <= 0 || n % tile_size != 0) return false;

    const Index_t n_obs = static_cast<Index_t>(n) / tile_size;
    const int local_rows = st.local_rows(n);
    const EigenMatrix x_tiled = permuteTrainingRows(x);
    const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
    const Eigen::VectorXd tile_ind = x_ind_tiled.head(tile_size);
    Eigen::VectorXd tile_uDdim;
    extractUniqueIndices(tile_ind, tile_uDdim);

    st.make_desc(n, n, desc_out);

    std::vector<double> cov_dist(static_cast<size_t>(local_rows) *
                                     st.local_cols(n),
                                 0.0);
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
            applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind,
                                         tile_uDdim, tile_ind, tile_uDdim,
                                         *sexpat_cov_func, tile_temp, false);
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

            const int local_row_start =
                st.local_index_for_global(row_start, st.block_size(),
                                          st.myrow(), st.nprow());
            const int local_col_start =
                st.local_index_for_global(col_start, st.block_size(),
                                          st.mycol(), st.npcol());
            for (Index_t local_j = 0; local_j < tile_size; ++local_j) {
                const size_t col_offset =
                    static_cast<size_t>(local_col_start + local_j) *
                    local_rows;
                for (Index_t local_i = 0; local_i < tile_size; ++local_i) {
                    cov_dist[static_cast<size_t>(local_row_start + local_i) +
                             col_offset] = tile_cov(local_i, local_j);
                }
            }
        }
    }

    // Diagonal regularisation: jitter_sigma2 + use_correction_ shift.
    auto add_diag = [&](double shift) {
        if (shift == 0.0) return;
        for (Index_t obs = 0; obs < n_obs; ++obs) {
            const int start = static_cast<int>(obs * tile_size);
            if (!st.owns_global_entry(start, start)) continue;
            const int lr = st.local_index_for_global(start, st.block_size(),
                                                     st.myrow(), st.nprow());
            const int lc = st.local_index_for_global(start, st.block_size(),
                                                     st.mycol(), st.npcol());
            for (Index_t d = 0; d < tile_size; ++d) {
                cov_dist[static_cast<size_t>(lr + d) +
                         static_cast<size_t>(lc + d) * local_rows] += shift;
            }
        }
    };
    add_diag(jitter_sigma2);
    if (use_correction_) {
        double local_diag = 0.0;
        for (Index_t obs = 0; obs < n_obs; ++obs) {
            const int start = static_cast<int>(obs * tile_size);
            if (!st.owns_global_entry(start, start)) continue;
            const int lr = st.local_index_for_global(start, st.block_size(),
                                                     st.myrow(), st.nprow());
            const int lc = st.local_index_for_global(start, st.block_size(),
                                                     st.mycol(), st.npcol());
            for (Index_t d = 0; d < tile_size; ++d) {
                local_diag += cov_dist[static_cast<size_t>(lr + d) +
                                       static_cast<size_t>(lc + d) * local_rows];
            }
        }
        double K_sum = local_diag;
        if (st.nprocs() > 1) linalg::ordered_sum_bcast(&K_sum, 1);
        const double denom = 1.0 / correction_eps_ -
                             static_cast<double>(n) * n;
        if (std::abs(denom) > 1e-30) {
            const double corr = K_sum * K_sum / denom;
            add_diag(corr);
        }
    }

    cov_dist_out = std::move(cov_dist);
    return true;
}

bool GaussianProcessRegression::decomposeCovarianceMatrixScalapack(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    auto& st = linalg::ScalapackState::instance();
    st.initialize(static_cast<int>(x_ind.maxCoeff()) + 1);
    st.invalidate_L();
    st.invalidate_inv();

    const int n = static_cast<int>(x.rows());
    const Index_t tile_size = static_cast<Index_t>(st.block_size());
    gpr::assertMsg(tile_size > 0 && n % tile_size == 0,
                   "ScaLAPACK tiled covariance assembly requires aligned blocks");

    const Index_t n_obs = static_cast<Index_t>(n) / tile_size;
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

            const int local_row_start =
                st.local_index_for_global(start, st.block_size(), st.myrow(),
                                          st.nprow());
            const int local_col_start =
                st.local_index_for_global(start, st.block_size(), st.mycol(),
                                          st.npcol());

            for (Index_t d = 0; d < tile_size; ++d) {
                cov_dist[static_cast<size_t>(local_row_start + d) +
                         static_cast<size_t>(local_col_start + d) * local_rows] +=
                    shift;
            }
        }
    };

    auto diagonal_sum = [&](const std::vector<double>& cov_dist) {
        double local_sum = 0.0;
        for (Index_t obs = 0; obs < n_obs; ++obs) {
            const int start = static_cast<int>(obs * tile_size);
            if (!st.owns_global_entry(start, start)) continue;

            const int local_row_start =
                st.local_index_for_global(start, st.block_size(), st.myrow(),
                                          st.nprow());
            const int local_col_start =
                st.local_index_for_global(start, st.block_size(), st.mycol(),
                                          st.npcol());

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
        std::vector<double> cov_dist(static_cast<size_t>(local_rows) *
                                         st.local_cols(n),
                                     0.0);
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

                applyCrossCovarianceFunction(x_tile_i, x_tile_j, tile_ind,
                                             tile_uDdim, tile_ind, tile_uDdim,
                                             *sexpat_cov_func, tile_temp, false);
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

                const int local_row_start =
                    st.local_index_for_global(row_start, st.block_size(),
                                              st.myrow(), st.nprow());
                const int local_col_start =
                    st.local_index_for_global(col_start, st.block_size(),
                                              st.mycol(), st.npcol());
                for (Index_t local_j = 0; local_j < tile_size; ++local_j) {
                    const size_t col_offset =
                        static_cast<size_t>(local_col_start + local_j) *
                        local_rows;
                    for (Index_t local_i = 0; local_i < tile_size; ++local_i) {
                        cov_dist[static_cast<size_t>(local_row_start + local_i) +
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
        return true;
    }

    double rescue_jitter = std::max(jitter_sigma2, 1e-10);
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (attempt_factorization(rescue_jitter)) {
            C.resize(0, 0);
            is_training_cov_matrix_evaluated = true;
            return true;
        }
        rescue_jitter *= 10.0;
    }

    C.resize(0, 0);
    is_training_cov_matrix_evaluated = true;
    return false;
}
#endif

bool GaussianProcessRegression::decomposeCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
#ifdef GPR_LINALG_SCALAPACK
    prepareTrainingPermutation(x_ind);
    return decomposeCovarianceMatrixScalapack(x, x_ind);
#else
    prepareTrainingPermutation(x_ind);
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

    if (linalg::cholesky(C, L)) return true;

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
        if (linalg::cholesky(C, L)) return true;
        rescue_jitter *= 10.0;
    }
    return false;
#endif
}


}  // namespace gpr
