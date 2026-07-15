// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Variance / variance-local / potential-local prediction. The MAP-path
// variance estimator and the rank-local prediction helpers used inside
// the Laplace K-grid loop and the SVGD per-particle predict loop.

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../GaussianProcessRegression.h"
#include "Helpers.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#endif

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

namespace gpr {
namespace {

bool subtractStableBasisProjectedCovariance(const StableBasisND& basis,
                                            const EigenMatrix& Kstar,
                                            const EigenMatrix& K_qq,
                                            const double total_sigma2,
                                            EigenMatrix& K_post)
{
    const Eigen::MatrixXd& psi = basis.leftSingularVectors();
    const Eigen::VectorXd& singular_values = basis.singularValues();
    if (psi.rows() != Kstar.rows() || psi.cols() != singular_values.size() ||
        K_qq.rows() != Kstar.cols() || K_qq.cols() != Kstar.cols())
        return false;

    // Invert the SAME regularized operator as every scalar mean and
    // variance path: the condition floor on sigma2 must apply here too,
    // or the chain covariance is a moment of a different, systematically
    // overconfident posterior whenever the floor is active.
    const double sigma2_eff = basis.conditionFlooredNoise(total_sigma2);
    const Eigen::ArrayXd inv_projected =
        (singular_values.array().square() + sigma2_eff).inverse();
    K_post = K_qq;
    for (Eigen::Index j = 0; j < Kstar.cols(); ++j) {
        const Eigen::VectorXd projected = psi.transpose() * Kstar.col(j);
        const Eigen::VectorXd sol =
            psi * (inv_projected.matrix().asDiagonal() * projected);
        if (sol.size() != Kstar.rows()) return false;
        K_post.col(j).noalias() -= Kstar.transpose() * sol;
    }
    K_post = 0.5 * (K_post + K_post.transpose()).eval();
    for (Eigen::Index i = 0; i < K_post.rows(); ++i) {
        const double roundoff = std::numeric_limits<double>::epsilon() *
                                std::max(1.0, std::abs(K_qq(i, i)));
        if (K_post(i, i) < 0.0 && std::abs(K_post(i, i)) <= roundoff)
            K_post(i, i) = 0.0;
    }
    return K_post.allFinite();
}

}  // namespace

void GaussianProcessRegression::calculateVariance(Observation& image1)
{
    if (canUseHssvdVariance()) {
        calculateVarianceHssvd(image1);
        return;
    }

    // NOTE: C is a truncated covariance!
    Index_t n = image1.R.rows();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix cov_matrix;
    EigenMatrix KK;
    Eigen::VectorXd V;
    Eigen::VectorXd VarEG_R;
    aux::AuxiliaryFunctionality aux_func;

    // R2 = [repmat(R,D+1,1),reshape(repmat(0:D,n,1),[],1)];
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

#ifndef GPR_LINALG_SCALAPACK
    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,n,1),[],1)]);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);
    KK = permuteTrainingRows(KK);
#endif

    // Cov = gp_trcov(gp,R2);
#ifdef GPR_LINALG_SCALAPACK
    evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, cov_matrix);
#else
    evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, cov_matrix);
#endif

    // V = diag(Cov); only the diagonal is used downstream in the variance
    // subtraction, so the ScaLAPACK path broadcasts n doubles instead of n^2.
#ifdef GPR_LINALG_SCALAPACK
    {
        int mpi_up = 0;
        int nprocs = 1;
        int myrank = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
            MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
        }
        const int n_mod = static_cast<int>(R_mod.rows());
        V.resize(n_mod);
        if (nprocs > 1) {
            if (myrank == 0) V = cov_matrix.diagonal();
            MPI_Bcast(V.data(), n_mod, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else {
            V = cov_matrix.diagonal();
        }
    }
#else
    V = cov_matrix.diagonal();
#endif

    const bool has_training_factor =
        R_matrix.rows() > 0 && R_indices.size() > 0;
    if (!has_training_factor) {
        VarEG_R = V;
    } else {
        // VarEG_R = diag(Cov) - sum((L\KK)'.*(L\KK)',2)
#ifdef GPR_LINALG_SCALAPACK
        // assembleCrossCovarianceDistributed assumes both x1_ind and x2_ind
        // come in observation-major: each block-cyclic tile is one observation
        // with repeating index pattern [0..D]. The training side is permuted
        // into that layout by prepareTrainingPermutation, but the query R_mod
        // from assembleMatrixOfRepetitiveCoordinates ships in dim-major (N_im
        // copies of dim 0, then dim 1, ...). Permute the query into obs-major
        // for the distributed assemble + solve, then map the variance vector
        // back to the caller layout.
        const Index_t n_q = static_cast<Index_t>(image1.R.rows());
        const Index_t D_q = static_cast<Index_t>(image1.R.cols());
        const Index_t mod_rows = (D_q + 1) * n_q;
        std::vector<Index_t> q_perm(mod_rows);
        for (Index_t k = 0; k < n_q; ++k)
            for (Index_t i = 0; i <= D_q; ++i)
                q_perm[k * (D_q + 1) + i] = i * n_q + k;

        EigenMatrix R_mod_perm(R_mod.rows(), R_mod.cols());
        Eigen::VectorXd R_mod_ind_perm(R_mod_ind.size());
        for (Index_t r = 0; r < mod_rows; ++r) {
            R_mod_perm.row(r) = R_mod.row(q_perm[r]);
            R_mod_ind_perm(r) = R_mod_ind(q_perm[r]);
        }
        Eigen::VectorXd V_perm(V.size());
        for (Index_t r = 0; r < mod_rows; ++r)
            V_perm(r) = V(q_perm[r]);

        EigenMatrix R_train =
            hasTrainingPermutation() ? permuteTrainingRows(R_matrix) : R_matrix;
        Eigen::VectorXd R_train_ind = hasTrainingPermutation()
                                          ? permuteTrainingVector(R_indices)
                                          : R_indices;
        int desc_kk[9];
        std::vector<double> KK_dist;
        assembleCrossCovarianceDistributed(R_train, R_mod_perm, R_train_ind,
                                           R_mod_ind_perm, KK_dist, desc_kk);
        Eigen::VectorXd VarEG_perm =
            V_perm - linalg::forward_solve_mat_colwise_squared_norm_distributed(
                         L, std::move(KK_dist), desc_kk,
                         static_cast<int>(R_train.rows()),
                         static_cast<int>(R_mod_perm.rows()));

        VarEG_R.resize(VarEG_perm.size());
        for (Index_t r = 0; r < mod_rows; ++r)
            VarEG_R(q_perm[r]) = VarEG_perm(r);
#else
        VarEG_R = V - linalg::forward_solve_mat_colwise_squared_norm(L, KK);
#endif
    }

    // VarE_R = VarEG_R(1:n,:);
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);

    // G_R = reshape(VarEG_R((n+1):end), n, D);
    Index_t D = image1.R.cols();
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

void GaussianProcessRegression::calculateObservationPosteriorCovariance(
    const EigenMatrix& positions, EigenMatrix& K_post,
    const bool allow_hssvd_local)
{
    const Eigen::Index n_query = positions.rows();
    const Eigen::Index dimensions = positions.cols();
    hssvd_last_local_posterior_config_count_for_testing_ = 0;
    hssvd_last_local_posterior_observation_count_for_testing_ = 0;
    hssvd_last_local_posterior_condition_for_testing_ = 0.0;
    if (n_query <= 0 || dimensions <= 0) {
        K_post.resize(0, 0);
        return;
    }

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix query_rows;
    Eigen::VectorXd query_indices;
    aux_func.assembleMatrixOfRepetitiveCoordinates(
        positions, query_rows, query_indices);

    EigenMatrix prior;
    evaluateCovarianceMatrix(query_rows, query_rows, query_indices,
                             query_indices, prior,
                             /*serial_per_rank=*/true);

    if (canUseHssvdVariance()) {
        const bool used_local =
            allow_hssvd_local &&
            calculateObservationPosteriorCovarianceHssvdLocal(
                positions, query_rows, query_indices, prior, K_post);
        if (!used_local) {
            EigenMatrix cross_covariance;
            if (!assembleHssvdDualFullCrossCovariance(
                    positions, cross_covariance, nullptr)) {
                evaluateCovarianceMatrix(R_matrix, query_rows, R_indices,
                                         query_indices, cross_covariance,
                                         /*serial_per_rank=*/true);
            }
            const double total_sigma2 =
                (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) +
                jitter_sigma2;
            if (cross_covariance.rows() != hssvd_basis_.numObs() ||
                cross_covariance.cols() != query_rows.rows() ||
                !subtractStableBasisProjectedCovariance(
                    hssvd_basis_, cross_covariance, prior, total_sigma2,
                    K_post)) {
                K_post = prior;
            }
        }
    } else if (!hasTrainingCholeskyFactor(R_matrix.rows())) {
        K_post = prior;
    } else {

#ifdef GPR_LINALG_SCALAPACK
    const Eigen::Index n_channels = query_rows.rows();
    auto& distributed_state = linalg::DistributedState::instance();
    const Eigen::Index tile_size = distributed_state.block_size();
    const Eigen::Index channels_per_observation = dimensions + 1;
    const Eigen::Index padding_multiple =
        std::lcm(tile_size, channels_per_observation);
    const Eigen::Index n_padded =
        padding_multiple > 0
            ? ((n_channels + padding_multiple - 1) / padding_multiple) *
                  padding_multiple
            : n_channels;
    std::vector<Index_t> query_permutation(
        static_cast<std::size_t>(n_channels));
    for (Eigen::Index image = 0; image < n_query; ++image) {
        for (Eigen::Index channel = 0; channel <= dimensions; ++channel) {
            const Eigen::Index observation_major =
                image * (dimensions + 1) + channel;
            query_permutation[static_cast<std::size_t>(observation_major)] =
                channel * n_query + image;
        }
    }

    EigenMatrix query_rows_permuted(n_padded, query_rows.cols());
    Eigen::VectorXd query_indices_permuted(n_padded);
    for (Eigen::Index row = 0; row < n_padded; ++row) {
        const Index_t source =
            row < n_channels
                ? query_permutation[static_cast<std::size_t>(row)]
                : (row % channels_per_observation) * n_query + n_query - 1;
        query_rows_permuted.row(row) = query_rows.row(source);
        query_indices_permuted(row) = query_indices(source);
    }

    EigenMatrix training_rows =
        hasTrainingPermutation() ? permuteTrainingRows(R_matrix) : R_matrix;
    Eigen::VectorXd training_indices =
        hasTrainingPermutation() ? permuteTrainingVector(R_indices) : R_indices;
    int descriptor[9];
    std::vector<double> cross_covariance;
    assembleCrossCovarianceDistributed(
        training_rows, query_rows_permuted, training_indices,
        query_indices_permuted, cross_covariance, descriptor);
    const EigenMatrix projected =
        linalg::forward_solve_mat_bilinear_distributed(
            L, std::move(cross_covariance), descriptor,
            static_cast<int>(training_rows.rows()),
            static_cast<int>(n_padded));
    EigenMatrix projected_derivative_major =
        EigenMatrix::Zero(n_channels, n_channels);
    for (Eigen::Index row = 0; row < n_channels; ++row) {
        const Index_t destination_row =
            query_permutation[static_cast<std::size_t>(row)];
        for (Eigen::Index column = 0; column < n_channels; ++column) {
            const Index_t destination_column =
                query_permutation[static_cast<std::size_t>(column)];
            projected_derivative_major(destination_row,
                                       destination_column) =
                projected(row, column);
        }
    }
    K_post = prior - projected_derivative_major;
#else
    EigenMatrix cross_covariance;
    evaluateCovarianceMatrix(R_matrix, query_rows, R_indices, query_indices,
                             cross_covariance);
    cross_covariance = permuteTrainingRows(cross_covariance);
    const EigenMatrix solved =
        linalg::forward_solve_mat(L, cross_covariance);
    K_post = prior - solved.transpose() * solved;
#endif
    }

    K_post = 0.5 * (K_post + K_post.transpose()).eval();
    for (Eigen::Index i = 0; i < K_post.rows(); ++i) {
        const double scale = std::max(1.0, std::abs(prior(i, i)));
        const double roundoff =
            std::numeric_limits<double>::epsilon() * scale;
        if (K_post(i, i) < 0.0 && std::abs(K_post(i, i)) <= roundoff) {
            K_post(i, i) = 0.0;
        }
    }
    K_post *= outputVarianceScaleSquared();
}

bool GaussianProcessRegression::
    calculateObservationPosteriorCovarianceHssvdLocal(
        const EigenMatrix& positions, const EigenMatrix& query_rows,
        const Eigen::VectorXd& query_indices, const EigenMatrix& prior,
        EigenMatrix& K_post)
{
    const Eigen::Index n_query = positions.rows();
    const Eigen::Index dimensions = positions.cols();
    if (!use_hssvd_backend_ || !hssvd_basis_valid_ || !hssvd_dual_kernel_ ||
        hssvd_local_posterior_active_set_size_ <= 0 || n_query <= 0 ||
        dimensions <= 0 || hssvd_train_qtil_.rows() <= 0 ||
        R_matrix.cols() != dimensions + 1) {
        return false;
    }

    const std::vector<int> selected = selectHssvdLocalActiveSetForPositions(
        positions, hssvd_local_posterior_active_set_size_);
    if (selected.empty()) return false;

    HssvdDualLocalModel local_model;
    if (!buildHssvdDualLocalModelFromSelection(selected, local_model) ||
        local_model.basis.rank() <= 0 ||
        local_model.basis.numObs() != local_model.train_x.rows()) {
        return false;
    }

    EigenMatrix cross_covariance;
    evaluateCovarianceMatrix(local_model.train_x, query_rows,
                             local_model.train_indices, query_indices,
                             cross_covariance,
                             /*serial_per_rank=*/true);
    const double total_sigma2 =
        (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2;
    if (cross_covariance.rows() != local_model.basis.numObs() ||
        cross_covariance.cols() != query_rows.rows() ||
        !subtractStableBasisProjectedCovariance(
            local_model.basis, cross_covariance, prior, total_sigma2, K_post)) {
        return false;
    }

    hssvd_last_local_posterior_config_count_for_testing_ =
        local_model.config_count;
    hssvd_last_local_posterior_observation_count_for_testing_ =
        local_model.observation_count;
    hssvd_last_local_posterior_condition_for_testing_ =
        local_model.condition_number;
    return true;
}

void GaussianProcessRegression::calculateChainPosteriorCovariance(
    const EigenMatrix& positions, EigenMatrix& K_post,
    const bool allow_hssvd_local)
{
    // Energy-channel-only posterior covariance between query rows:
    //   K_post(i, j) = k(q_i, q_j) - k(q_i, X)^T K^{-1} k(X, q_j)
    // = K_qq(i, j) - (L^{-1} KK)^T (L^{-1} KK)(i, j)
    // where L = chol(K_train + noise) and KK = K(X_train, q).
    //
    // The query side is energy-channel only: one row per chain image
    // with channel index 0. The training side keeps its existing
    // multi-channel layout (energy + per-dim gradient rows).
    //
    // When the HS-SVD backend owns the posterior, the covariance uses the
    // same stable-basis inverse as the scalar variance path. The Cholesky
    // branch matches the variance path's distributed contract:
    //   1) Build a tile-aligned (n_chain padded to block_size) query
    //      matrix R_q with all channel indices = 0.
    //   2) assembleCrossCovarianceDistributed(R_train, R_q, ...) gives
    //      KK_dist block-cyclic on the BLACS grid.
    //   3) Apply training permutation if any (obs-major contract).
    //   4) forward_solve_mat_bilinear_distributed performs the pdtrsm
    //      L^{-1} KK then gathers + computes Y^T Y locally.
    //   5) K_qq is the local prior kernel between query rows.
    //   6) Subtract and slice down to the real n_chain x n_chain block.
    //
    // No new factorisation; reuses the active posterior representation.
    const Eigen::Index n_chain = positions.rows();
    const Eigen::Index D_q = positions.cols();
    hssvd_last_local_posterior_config_count_for_testing_ = 0;
    hssvd_last_local_posterior_observation_count_for_testing_ = 0;
    hssvd_last_local_posterior_condition_for_testing_ = 0.0;
    if (n_chain <= 0) {
        K_post.resize(0, 0);
        return;
    }
    if (allow_hssvd_local &&
        calculateChainPosteriorCovarianceHssvdLocal(positions, K_post))
        return;
    if (calculateChainPosteriorCovarianceHssvd(positions, K_post)) return;

#ifdef GPR_LINALG_SCALAPACK
    auto& st = linalg::DistributedState::instance();
    const Index_t tile_size = static_cast<Index_t>(st.block_size());
    Index_t n_pad =
        (tile_size > 0)
            ? ((static_cast<Index_t>(n_chain) + tile_size - 1) / tile_size) *
                  tile_size
            : static_cast<Index_t>(n_chain);
#else
    const Index_t n_pad = static_cast<Index_t>(n_chain);
#endif

    // Build R_q (n_pad x (D+1)) with channel index 0 for every row.
    // Real chain rows go first; padding rows replicate the last real
    // position (kernel values from the dummy rows are sliced out).
    EigenMatrix R_q(static_cast<Eigen::Index>(n_pad), D_q + 1);
    R_q.setZero();
    for (Eigen::Index r = 0; r < n_pad; ++r) {
        const Eigen::Index src = (r < n_chain) ? r : (n_chain - 1);
        R_q.block(r, 0, 1, D_q) = positions.row(src);
    }
    Eigen::VectorXd R_q_ind = Eigen::VectorXd::Zero(n_pad);

    EigenMatrix M;
#ifdef GPR_LINALG_SCALAPACK
    // Permute training rows into obs-major as the variance path does.
    EigenMatrix R_train =
        hasTrainingPermutation() ? permuteTrainingRows(R_matrix) : R_matrix;
    Eigen::VectorXd R_train_ind =
        hasTrainingPermutation() ? permuteTrainingVector(R_indices) : R_indices;

    int desc_kk[9];
    std::vector<double> KK_dist;
    assembleCrossCovarianceDistributed(R_train, R_q, R_train_ind, R_q_ind,
                                       KK_dist, desc_kk);
    const int m_train = static_cast<int>(R_train.rows());
    M = linalg::forward_solve_mat_bilinear_distributed(
        L, std::move(KK_dist), desc_kk, m_train, static_cast<int>(n_pad));
#else
    EigenMatrix KK;
    evaluateCovarianceMatrix(R_matrix, R_q, R_indices, R_q_ind, KK);
    KK = permuteTrainingRows(KK);
    EigenMatrix Y = linalg::forward_solve_mat(L, KK);
    M = Y.transpose() * Y;
#endif

    // K_qq prior between the padded chain rows (local).
    EigenMatrix K_qq;
    evaluateCovarianceMatrix(R_q, R_q, R_q_ind, R_q_ind, K_qq,
                             /*serial_per_rank=*/true);

    EigenMatrix K_post_pad = K_qq - M;
    K_post = K_post_pad.block(0, 0, n_chain, n_chain);
}

bool GaussianProcessRegression::calculateChainPosteriorCovarianceHssvd(
    const EigenMatrix& positions, EigenMatrix& K_post)
{
    const Eigen::Index n_chain = positions.rows();
    const Eigen::Index D_q = positions.cols();
    if (!use_hssvd_backend_ || !hssvd_basis_valid_ || !hssvd_dual_kernel_ ||
        n_chain <= 0 || D_q <= 0 || R_matrix.rows() <= 0 ||
        R_indices.rows() != R_matrix.rows() || R_matrix.cols() != D_q + 1)
        return false;

    EigenMatrix R_q(n_chain, D_q + 1);
    R_q.leftCols(D_q) = positions;
    R_q.col(D_q).setZero();
    Eigen::VectorXd R_q_ind = Eigen::VectorXd::Zero(n_chain);

    EigenMatrix Kstar;
    evaluateCovarianceMatrix(R_matrix, R_q, R_indices, R_q_ind, Kstar,
                             /*serial_per_rank=*/true);
    if (Kstar.rows() != R_matrix.rows() || Kstar.cols() != n_chain)
        return false;

    EigenMatrix K_qq;
    evaluateCovarianceMatrix(R_q, R_q, R_q_ind, R_q_ind, K_qq,
                             /*serial_per_rank=*/true);
    if (K_qq.rows() != n_chain || K_qq.cols() != n_chain) return false;

    const double total_sigma2 =
        (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2;
    return subtractStableBasisProjectedCovariance(hssvd_basis_, Kstar, K_qq,
                                                  total_sigma2, K_post);
}

bool GaussianProcessRegression::calculateChainPosteriorCovarianceHssvdLocal(
    const EigenMatrix& positions, EigenMatrix& K_post)
{
    const Eigen::Index n_chain = positions.rows();
    const Eigen::Index D_q = positions.cols();
    if (!use_hssvd_backend_ || !hssvd_basis_valid_ || !hssvd_dual_kernel_ ||
        hssvd_local_posterior_active_set_size_ <= 0 || n_chain <= 0 ||
        D_q <= 0 || hssvd_train_qtil_.rows() <= 0 || R_matrix.cols() != D_q + 1)
        return false;

    const std::vector<int> selected = selectHssvdLocalActiveSetForPositions(
        positions, hssvd_local_posterior_active_set_size_);
    if (selected.empty()) return false;

    HssvdDualLocalModel local_model;
    if (!buildHssvdDualLocalModelFromSelection(selected, local_model))
        return false;
    if (local_model.basis.rank() <= 0 ||
        local_model.basis.numObs() != local_model.train_x.rows())
        return false;

    EigenMatrix R_q(n_chain, D_q + 1);
    R_q.leftCols(D_q) = positions;
    R_q.col(D_q).setZero();
    Eigen::VectorXd R_q_ind = Eigen::VectorXd::Zero(n_chain);

    EigenMatrix Kstar;
    evaluateCovarianceMatrix(local_model.train_x, R_q,
                             local_model.train_indices, R_q_ind, Kstar,
                             /*serial_per_rank=*/true);
    if (Kstar.rows() != local_model.train_x.rows() || Kstar.cols() != n_chain)
        return false;

    EigenMatrix K_qq;
    evaluateCovarianceMatrix(R_q, R_q, R_q_ind, R_q_ind, K_qq,
                             /*serial_per_rank=*/true);
    if (K_qq.rows() != n_chain || K_qq.cols() != n_chain) return false;

    const double total_sigma2 =
        (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2;
    // Cross-covariance columns are range vectors of the active-set kernel.
    // Applying the arbitrary-target noisy solve would amplify nullspace
    // assembly residue by 1/sigma2 and can break the Schur-complement PSD
    // identity. The covariance path therefore applies only the Psi-range
    // inverse; posterior means still use solveNoisy(y, sigma2).
    if (!subtractStableBasisProjectedCovariance(local_model.basis, Kstar, K_qq,
                                                total_sigma2, K_post))
        return false;

    hssvd_last_local_posterior_config_count_for_testing_ =
        local_model.config_count;
    hssvd_last_local_posterior_observation_count_for_testing_ =
        local_model.observation_count;
    hssvd_last_local_posterior_condition_for_testing_ =
        local_model.condition_number;
    return true;
}

void GaussianProcessRegression::calculatePotentialLocal(
    Observation& image1, const Eigen::VectorXd& alpha_local)
{
    // Local-only mean prediction: mu = KK^T * alpha_local.
    // Used inside the per-rank tile of the Laplace K-grid loop and
    // inside the per-particle SVGD predict loop, where each rank
    // holds a different theta_k -- so the cross-cov assembly must
    // run serial-per-rank to avoid the round-robin block distribution
    // and the trailing MPI_Allreduce that the default path fires.
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    Eigen::VectorXd uDdim, uDdim2;
    extractUniqueIndices(R_indices, uDdim);
    extractUniqueIndices(R_mod_ind, uDdim2);

    Eigen::VectorXd mu = Eigen::VectorXd::Zero(R_mod.rows());
    accumulateCrossCovarianceMatVecLocal(R_matrix, R_mod, R_indices, uDdim,
                                         R_mod_ind, uDdim2, *const_cov_fun,
                                         alpha_local, mu, /*do_reduce=*/false);
    {
        Eigen::VectorXd tmp = Eigen::VectorXd::Zero(R_mod.rows());
        accumulateCrossCovarianceMatVecLocal(
            R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
            *sexpat_cov_func, alpha_local, tmp, /*do_reduce=*/false);
        mu += tmp;
    }

    const Index_t n = image1.R.rows();
    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(mu.data(), n);
    image1.G.resize(n, D);
    image1.G =
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                       Eigen::ColMajor>>(mu.data() + n, n, D);
}

void GaussianProcessRegression::calculateVarianceLocal(
    Observation& image1, const EigenMatrix& L_local)
{
    // Local-only variance: V - sum((L_local \ KK)^2, 1)^T.
    // Both kernel assemblies run serial-per-rank since this helper is
    // called from per-particle / per-grid-point loops where each rank
    // holds a different theta and a collective would deadlock.
    const Index_t n = image1.R.rows();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix KK, cov_matrix;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK,
                             /*serial_per_rank=*/true);
    evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, cov_matrix,
                                     /*serial_per_rank=*/true);

    const Eigen::VectorXd V = cov_matrix.diagonal();
    const EigenMatrix W = L_local.triangularView<Eigen::Lower>().solve(KK);
    const Eigen::VectorXd VarEG_R = V - W.colwise().squaredNorm().transpose();

    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

}  // namespace gpr
