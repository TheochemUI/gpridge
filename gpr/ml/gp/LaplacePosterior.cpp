// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Laplace posterior cache + mixture predict / variance moments. The
// big block of methods that build the posterior state (geometry,
// covariance, factor weights), evaluate the moments under the cached
// state, and route the result back to the caller.

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../linalg/ExactSchur.h"
#include "../../prior/PotentialPriorMean.h"
#include "../GaussianProcessRegression.h"
#include "../LaplaceINLA.h"
#include "../laplace/ScopedKernelState.h"
#include "Helpers.h"
#include "LaplacePosteriorTypes.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#include "../../linalg/MpiCollectives.h"
#endif

#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>

namespace gpr {

using detail::addConstantCovarianceBlock;
using detail::reduce_laplace_factor_vectors_in_grid_order;
using detail::writePredictionVectorToObservation;

bool GaussianProcessRegression::ensureLaplacePosterior()
{
    const LaplacePosteriorStamp stamp = currentLaplacePosteriorStamp();
    if (!stamp.validForPosterior()) {
        laplace_posterior_.reset();
        return false;
    }

    if (laplace_posterior_ && laplace_posterior_->valid &&
        laplace_posterior_->signature.stamp.matches(stamp)) {
        return true;
    }

    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature(stamp);
    if (signature.theta_star.size() == 0 ||
        signature.R_matrix_snapshot.size() == 0 ||
        signature.y_train.size() == 0) {
        laplace_posterior_.reset();
        return false;
    }

    if (!pending_hyperparameter_posterior_.empty()) {
        LaplacePosteriorState candidate;
        if (buildHyperparameterPosterior(pending_hyperparameter_posterior_,
                                         signature, candidate)) {
            laplace_posterior_ =
                std::make_unique<LaplacePosteriorState>(std::move(candidate));
            pending_hyperparameter_posterior_ = {};
            return true;
        }
        // Failed local conditioning cannot redefine the source measure by
        // estimating hyperparameter weights from this recipient's rows.
        laplace_posterior_.reset();
        return false;
    }

    LaplaceINLA local_laplace;
    const bool saved_theta_includes_noise = theta_includes_likelihood_noise_;
    laplace::ScopedKernelState fit_guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
    const bool laplace_fit_ok = fitLaplaceFromScratch(local_laplace);
    fit_guard.restore();
    theta_includes_likelihood_noise_ = saved_theta_includes_noise;
    if (!laplace_fit_ok) {
        laplace_posterior_.reset();
        return false;
    }

    LaplacePosteriorState candidate;
    const auto factor_start = std::chrono::steady_clock::now();
    const bool factors_ok =
        buildLaplacePosteriorState(local_laplace, signature, candidate);
    if (report_level >= 1) {
        log_man << "[laplace-factors] points="
                << local_laplace.gridPoints().size()
                << " rows=" << signature.y_train.size() << " seconds="
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - factor_start)
                       .count()
                << " valid=" << factors_ok << "\n";
    }
    if (!factors_ok) {
        laplace_posterior_.reset();
        return false;
    }

    laplace_posterior_.reset(new LaplacePosteriorState(std::move(candidate)));
    return true;
}

bool GaussianProcessRegression::buildRankOwnedPosteriorFactor(
    const LaplacePosteriorSignature& signature, LaplacePosteriorFactor& factor,
    const LaplaceTrainingCovarianceGeometry* geometry)
{
    factor.valid = false;
    factor.weight = 0.0;
    factor.phi = std::numeric_limits<double>::infinity();
    factor.y_dot_alpha = 0.0;
    factor.alpha.resize(0);
    factor.L.resize(0, 0);

    if (!factor.owned || signature.y_train.size() == 0 ||
        factor.theta.size() == 0) {
        return false;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (!hasTrainingPermutation() && R_indices.size() > 0) {
        prepareTrainingPermutation(R_indices);
    }
#endif

    laplace::ScopedKernelState kernel_guard(*sexpat_cov_func, sigma2,
                                            lik_gaussian.get());
    kernel_guard.applyTheta(factor.theta);

    EigenMatrix C_local;
    if (geometry != nullptr && geometry->valid) {
        if (!assembleLaplaceTrainingCovarianceFromGeometry(
                *geometry, factor.theta, C_local)) {
            return false;
        }
    } else {
        evaluateTrainingCovarianceMatrix(R_matrix, R_indices, C_local,
                                         /*serial_per_rank=*/true);
    }
    // factor.L gives the component both its mean weights and its covariance,
    // so both condition on the likelihood variance plus the jitter, as the
    // MAP posterior at factor.theta does with either solver.
    if (jitter_sigma2 > 0.0) {
        C_local.diagonal().array() += jitter_sigma2;
    }

    double e_prior = 0.0;
    if (const_cov_fun) e_prior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) e_prior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) e_prior -= lik_gaussian->evaluateLogPrior();

    if (C_local.rows() != signature.y_train.size() ||
        C_local.cols() != signature.y_train.size() || !C_local.allFinite()) {
        return false;
    }
    Eigen::LLT<EigenMatrix> llt(C_local);
    if (llt.info() != Eigen::Success) return false;
    factor.L = llt.matrixL();
    const auto pivots = factor.L.diagonal();
    if (pivots.size() == 0 || !pivots.allFinite() ||
        !(pivots.array() > 0.0).all()) {
        return false;
    }
    const Eigen::VectorXd b_local =
        factor.L.triangularView<Eigen::Lower>().solve(signature.y_train);
    factor.alpha =
        factor.L.triangularView<Eigen::Lower>().adjoint().solve(b_local);
    factor.y_dot_alpha = signature.y_train.dot(factor.alpha);
    const double log_det = 2.0 * pivots.array().log().sum();
    factor.phi = 0.5 * (static_cast<double>(signature.y_train.size()) *
                            std::log(2.0 * M_PI) +
                        log_det + factor.y_dot_alpha) +
                 e_prior;
    if (!std::isfinite(log_det) || !std::isfinite(factor.phi) ||
        !std::isfinite(factor.y_dot_alpha)) {
        return false;
    }
    factor.valid = true;
    return true;
}

bool GaussianProcessRegression::buildLaplaceTrainingCovarianceGeometry(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    LaplaceTrainingCovarianceGeometry& geometry) const
{
    geometry = LaplaceTrainingCovarianceGeometry{};
    if (sexpat_cov_func == nullptr || x.rows() <= 0 ||
        x.rows() != x_ind.rows() || x.cols() < 2) {
        return false;
    }

    geometry.indices = x_ind;
    geometry.rows = x.rows();
    geometry.repetitive_block_size = getNumberOfRepetitiveIndices(x_ind);
    if (geometry.repetitive_block_size <= 0) return false;
    extractUniqueIndices(x_ind, geometry.unique_derivative_indices);

    Eigen::Map<const Eigen::ArrayXd> ind_array(x_ind.data(), x_ind.size());
    FieldMatrixd x_loc_0, x_loc_1, x_loc_2;
    FieldMatrixIdx dims1(1, 1), dims2(1, 1);
    x_loc_0.resize((Index_t)(ind_array == 0).count(), (Index_t)x.cols() + 1);
    x_loc_0.setZero();
    if (x_loc_0.rows() <= 0) return false;
    extractCoordinatesByIndex(x, x_ind, 0, x_loc_0);

    auto append_block =
        [&](const FieldMatrixd& left, const FieldMatrixd& right,
            const Index_t row_value, const Index_t col_value,
            const FieldMatrixIdx& left_dims, const FieldMatrixIdx& right_dims,
            const uint8_t derivative_options, const bool has_transpose_mirror,
            const Index_t mirror_row_value,
            const Index_t mirror_col_value) -> bool {
        LaplaceTrainingCovarianceGeometry::Block block;
        block.row_value = row_value;
        block.col_value = col_value;
        block.has_transpose_mirror = has_transpose_mirror;
        block.mirror_row_value = mirror_row_value;
        block.mirror_col_value = mirror_col_value;
        if (!sexpat_cov_func->buildCrossBlockGeometry(
                left, right, derivative_options, left_dims, right_dims,
                block.sexpat)) {
            return false;
        }
        geometry.blocks.push_back(std::move(block));
        return true;
    };

    if (!append_block(x_loc_0, x_loc_0, 0, 0, dims1, dims2, 0,
                      /*has_transpose_mirror=*/false, 0, 0)) {
        return false;
    }

    for (Index_t n = 0; n < geometry.unique_derivative_indices.size(); ++n) {
        const Index_t row_value =
            static_cast<Index_t>(geometry.unique_derivative_indices[n]);
        dims1(0, 0) = row_value;
        x_loc_1.resize((Index_t)(ind_array == row_value).count(),
                       (Index_t)x.cols() + 1);
        x_loc_1.setZero();
        extractCoordinatesByIndex(x, x_ind, row_value, x_loc_1);
        if (x_loc_1.rows() <= 0) return false;

        if (!append_block(x_loc_1, x_loc_0, row_value, 0, dims1, dims2,
                          OptionsForGradCalculation::D1,
                          /*has_transpose_mirror=*/true, 0, row_value)) {
            return false;
        }

        if (!append_block(
                x_loc_1, x_loc_1, row_value, row_value, dims1, dims1,
                OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
                    OptionsForGradCalculation::D12,
                /*has_transpose_mirror=*/false, row_value, row_value)) {
            return false;
        }

        for (Index_t m = n + 1; m < geometry.unique_derivative_indices.size();
             ++m) {
            const Index_t col_value =
                static_cast<Index_t>(geometry.unique_derivative_indices[m]);
            dims2(0, 0) = col_value;
            x_loc_2.resize((Index_t)(ind_array == col_value).count(),
                           (Index_t)x.cols() + 1);
            x_loc_2.setZero();
            extractCoordinatesByIndex(x, x_ind, col_value, x_loc_2);
            if (x_loc_2.rows() <= 0) return false;
            if (!append_block(
                    x_loc_1, x_loc_2, row_value, col_value, dims1, dims2,
                    OptionsForGradCalculation::D1 |
                        OptionsForGradCalculation::D2 |
                        OptionsForGradCalculation::D12,
                    /*has_transpose_mirror=*/true, col_value, row_value)) {
                return false;
            }
        }
    }

    geometry.valid = true;
    return true;
}

bool GaussianProcessRegression::assembleLaplaceTrainingCovarianceFromGeometry(
    const LaplaceTrainingCovarianceGeometry& geometry,
    const Eigen::VectorXd& theta, EigenMatrix& cov_matrix) const
{
    cov_matrix.resize(0, 0);
    if (!geometry.valid || sexpat_cov_func == nullptr || theta.size() < 2 ||
        geometry.rows <= 0 || geometry.indices.rows() != geometry.rows) {
        return false;
    }
    const detail::ObservationChannelLayout layout(geometry.indices);
    if (!layout.valid()) return false;

    cov_matrix.resize(geometry.rows, geometry.rows);
    cov_matrix.setZero();
    addConstantCovarianceBlock(const_cov_fun.get(), geometry.indices,
                               geometry.indices, cov_matrix);

    auto add_geometry_block =
        [&](const Index_t row_value, const Index_t col_value,
            const FieldMatrixd& field, const bool transpose_field) -> bool {
        const auto row_block = layout.block(row_value);
        const auto col_block = layout.block(col_value);
        const Eigen::Index row_start = row_block.start;
        const Eigen::Index row_count = row_block.count;
        const Eigen::Index col_start = col_block.start;
        const Eigen::Index col_count = col_block.count;
        if (row_count <= 0 || col_count <= 0 || row_start < 0 ||
            col_start < 0 || row_start > cov_matrix.rows() - row_count ||
            col_start > cov_matrix.cols() - col_count) {
            return false;
        }
        if (!transpose_field) {
            if (field.rows() < row_count || field.cols() < col_count) {
                return false;
            }
            cov_matrix.block(row_start, col_start, row_count, col_count)
                .noalias() += field.block(0, 0, row_count, col_count);
        } else {
            if (field.rows() < col_count || field.cols() < row_count) {
                return false;
            }
            cov_matrix.block(row_start, col_start, row_count, col_count)
                .noalias() +=
                field.block(0, 0, col_count, row_count).transpose();
        }
        return true;
    };

    FieldMatrixd block_covariance;
    for (const auto& block: geometry.blocks) {
        if (!sexpat_cov_func->evaluateCrossBlockGeometry(block.sexpat, theta,
                                                         block_covariance)) {
            return false;
        }
        if (!add_geometry_block(block.row_value, block.col_value,
                                block_covariance,
                                /*transpose_field=*/false)) {
            return false;
        }
        if (block.has_transpose_mirror) {
            if (!add_geometry_block(block.mirror_row_value,
                                    block.mirror_col_value, block_covariance,
                                    /*transpose_field=*/true)) {
                return false;
            }
        }
    }

    double noise = lik_gaussian != nullptr ? lik_gaussian->getSigma2() : 0.0;
    const Eigen::Index n_cov = covarianceParameterCount();
    if (theta_includes_likelihood_noise_ && n_cov > 0 && theta.size() > n_cov) {
        noise = std::exp(theta(theta.size() - 1));
    }
    if (noise != 0.0) cov_matrix.diagonal().array() += noise;
    return true;
}

bool GaussianProcessRegression::buildLaplacePosteriorState(
    const LaplaceINLA& local_laplace,
    const LaplacePosteriorSignature& signature, LaplacePosteriorState& state)
{
    const std::vector<Eigen::VectorXd>& theta_grid = local_laplace.gridPoints();
    const Eigen::VectorXd& w_grid = local_laplace.gridWeights();
    const int K = static_cast<int>(theta_grid.size());
    if (K == 0 || w_grid.size() != K || signature.y_train.size() == 0) {
        return false;
    }

    const Eigen::MatrixXd precision = local_laplace.precisionMatrix();
    if (precision.rows() != theta_grid.front().size() ||
        precision.cols() != theta_grid.front().size() ||
        !precision.allFinite()) {
        return false;
    }
    Eigen::MatrixXd precision_spd = precision;
    Eigen::LLT<Eigen::MatrixXd> precision_llt(precision_spd);
    if (precision_llt.info() != Eigen::Success) {
        double scale = 0.0;
        for (Eigen::Index i = 0; i < precision_spd.rows(); ++i) {
            scale = std::max(scale, std::abs(precision_spd(i, i)));
        }
        precision_spd.diagonal().array() += 1e-12 * (1.0 + scale);
        precision_llt.compute(precision_spd);
        if (precision_llt.info() != Eigen::Success ||
            !precision_spd.allFinite()) {
            return false;
        }
    }

    state = LaplacePosteriorState{};
    state.signature = signature;
    state.laplace = local_laplace;
    state.factors.resize(static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k) {
        state.factors[static_cast<std::size_t>(k)].theta = theta_grid[k];
        state.factors[static_cast<std::size_t>(k)].owner_rank =
            k % signature.mpi_size;
        state.factors[static_cast<std::size_t>(k)].owned =
            state.factors[static_cast<std::size_t>(k)].owner_rank ==
            signature.mpi_rank;
    }

    bool rank_owns_factor = false;
    for (const auto& factor: state.factors) {
        if (factor.owned) {
            rank_owns_factor = true;
            break;
        }
    }

    LaplaceTrainingCovarianceGeometry training_geometry;
    const LaplaceTrainingCovarianceGeometry* training_geometry_ptr = nullptr;
    if (rank_owns_factor && buildLaplaceTrainingCovarianceGeometry(
                                R_matrix, R_indices, training_geometry)) {
        training_geometry_ptr = &training_geometry;
    }

    std::vector<double> phi_buf(K, std::numeric_limits<double>::infinity());
    std::vector<int> valid_buf(K, 0);

    for (int k = signature.mpi_rank; k < K; k += signature.mpi_size) {
        auto& factor = state.factors[static_cast<std::size_t>(k)];
        if (!buildRankOwnedPosteriorFactor(signature, factor,
                                           training_geometry_ptr)) {
            continue;
        }
        phi_buf[static_cast<std::size_t>(k)] = factor.phi;
        valid_buf[static_cast<std::size_t>(k)] = 1;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (signature.mpi_size > 1) {
        MPI_Allreduce(MPI_IN_PLACE, phi_buf.data(), K, MPI_DOUBLE, MPI_MIN,
                      mpiContext().comm);
        MPI_Allreduce(MPI_IN_PLACE, valid_buf.data(), K, MPI_INT, MPI_MAX,
                      mpiContext().comm);
    }
#endif

    if (!valid_buf.front() || !std::isfinite(phi_buf.front())) {
        return false;
    }
    for (int k = 0; k < K; ++k) {
        if (!valid_buf[static_cast<std::size_t>(k)] ||
            !std::isfinite(phi_buf[static_cast<std::size_t>(k)])) {
            state.factors[static_cast<std::size_t>(k)].valid = false;
            state.factors[static_cast<std::size_t>(k)].weight = 0.0;
            continue;
        }
        state.factors[static_cast<std::size_t>(k)].phi =
            phi_buf[static_cast<std::size_t>(k)];
        state.factors[static_cast<std::size_t>(k)].valid = true;
    }

    const Eigen::VectorXd theta_star = theta_grid.front();
    const double phi_star = phi_buf.front();
    std::vector<double> delta_phi(K, std::numeric_limits<double>::infinity());
    double delta_min = std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; ++k) {
        if (!state.factors[static_cast<std::size_t>(k)].valid) continue;
        const Eigen::VectorXd dtheta = theta_grid[k] - theta_star;
        const double quad = 0.5 * dtheta.dot(precision_spd * dtheta);
        delta_phi[static_cast<std::size_t>(k)] =
            phi_buf[static_cast<std::size_t>(k)] - phi_star - quad;
        if (!std::isfinite(delta_phi[static_cast<std::size_t>(k)])) {
            return false;
        }
        delta_min = std::min(delta_min, delta_phi[static_cast<std::size_t>(k)]);
    }
    if (!std::isfinite(delta_min)) return false;

    double Z = 0.0;
    for (int k = 0; k < K; ++k) {
        if (!state.factors[static_cast<std::size_t>(k)].valid) continue;
        const double raw_weight = w_grid(k);
        if (!std::isfinite(raw_weight)) return false;
        if (!(raw_weight > 0.0)) {
            state.factors[static_cast<std::size_t>(k)].valid = false;
            state.factors[static_cast<std::size_t>(k)].weight = 0.0;
            continue;
        }
        const double weight =
            raw_weight *
            std::exp(-(delta_phi[static_cast<std::size_t>(k)] - delta_min));
        if (!std::isfinite(weight) || !(weight > 0.0)) {
            state.factors[static_cast<std::size_t>(k)].valid = false;
            state.factors[static_cast<std::size_t>(k)].weight = 0.0;
            continue;
        }
        state.factors[static_cast<std::size_t>(k)].weight = weight;
        Z += weight;
    }
    if (!std::isfinite(Z) || !(Z > 0.0)) return false;
    for (auto& factor: state.factors)
        factor.weight /= Z;

#ifdef GPR_LINALG_SCALAPACK
    if (signature.mpi_size > 1 &&
        signature.y_train.size() <= std::numeric_limits<int>::max()) {
        const int alpha_count = static_cast<int>(signature.y_train.size());
        for (auto& factor: state.factors) {
            if (!factor.valid) continue;
            if (factor.alpha.size() != signature.y_train.size()) {
                factor.alpha.resize(signature.y_train.size());
            }
            MPI_Bcast(factor.alpha.data(), alpha_count, MPI_DOUBLE,
                      factor.owner_rank, mpiContext().comm);
        }
    }
#endif

    state.valid = true;
    return true;
}

bool GaussianProcessRegression::buildUniformParticlePosteriorState(
    const std::vector<Eigen::VectorXd>& particles,
    const LaplacePosteriorSignature& signature, LaplacePosteriorState& state)
{
    const int K = static_cast<int>(particles.size());
    if (K == 0 || signature.y_train.size() == 0) return false;

    state = LaplacePosteriorState{};
    state.signature = signature;
    state.factors.resize(static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k) {
        auto& factor = state.factors[static_cast<std::size_t>(k)];
        factor.theta = particles[static_cast<std::size_t>(k)];
        factor.owner_rank = k % signature.mpi_size;
        factor.owned = factor.owner_rank == signature.mpi_rank;
    }

    LaplaceTrainingCovarianceGeometry training_geometry;
    const LaplaceTrainingCovarianceGeometry* geometry = nullptr;
    if (signature.mpi_rank < K && buildLaplaceTrainingCovarianceGeometry(
                                      R_matrix, R_indices, training_geometry))
        geometry = &training_geometry;

    std::vector<int> valid_buf(K, 0);
    for (int k = signature.mpi_rank; k < K; k += signature.mpi_size) {
        auto& factor = state.factors[static_cast<std::size_t>(k)];
        if (!buildRankOwnedPosteriorFactor(signature, factor, geometry))
            continue;
        valid_buf[static_cast<std::size_t>(k)] = 1;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (signature.mpi_size > 1) {
        MPI_Allreduce(MPI_IN_PLACE, valid_buf.data(), K, MPI_INT, MPI_MAX,
                      mpiContext().comm);
    }
#endif

    int n_valid = 0;
    for (int k = 0; k < K; ++k) {
        auto& factor = state.factors[static_cast<std::size_t>(k)];
        factor.valid = valid_buf[static_cast<std::size_t>(k)] != 0;
        if (factor.valid) ++n_valid;
    }
    if (n_valid == 0) return false;

    const double weight = 1.0 / static_cast<double>(n_valid);
    for (auto& factor: state.factors) {
        factor.weight = factor.valid ? weight : 0.0;
    }
    state.valid = true;
    return true;
}

bool GaussianProcessRegression::calculateRankOwnedMapPosteriorMoments(
    const Observation& query, Observation& mean_out, Observation* variance_out)
{
    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature();
    if (signature.theta_star.size() == 0 || signature.y_train.size() == 0) {
        return false;
    }

    LaplacePosteriorState state;
    state.signature = signature;
    state.factors.resize(1);
    auto& factor = state.factors.front();
    factor.theta = signature.theta_star;
    factor.owner_rank = 0;
    factor.owned = signature.mpi_rank == 0;

    int valid = 0;
    if (factor.owned && buildRankOwnedPosteriorFactor(signature, factor)) {
        valid = 1;
    }
#ifdef GPR_LINALG_SCALAPACK
    if (signature.mpi_size > 1) {
        MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MAX,
                      mpiContext().comm);
    }
#endif
    if (valid == 0) return false;

    factor.valid = true;
    factor.weight = 1.0;
    state.valid = true;
    return calculateLaplacePosteriorMoments(state, query, mean_out,
                                            variance_out);
}

bool GaussianProcessRegression::calculateLaplacePosteriorMean(
    const LaplacePosteriorState& state, const Observation& query,
    Observation& mean_out,
    std::vector<Eigen::VectorXd>* owned_factor_mean_vectors)
{
    if (!state.valid) return false;
    const Index_t N_im = query.R.rows();
    const Index_t D = query.R.cols();
    if (N_im <= 0 || D <= 0) return false;

    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(query.R, R_mod, R_mod_ind);

    Eigen::VectorXd uDdim, uDdim2;
    extractUniqueIndices(R_indices, uDdim);
    extractUniqueIndices(R_mod_ind, uDdim2);

    const detail::ObservationChannelLayout training_layout(R_indices);
    const detail::ObservationChannelLayout query_layout(R_mod_ind);
    if (!training_layout.valid() || !query_layout.valid() ||
        training_layout.channelCount() == 0 || query_layout.channelCount() == 0)
        return false;

    Eigen::VectorXd local_mean = Eigen::VectorXd::Zero(R_mod.rows());
    std::vector<Eigen::VectorXd> deterministic_factor_mean_vectors;
    std::vector<Eigen::VectorXd>* factor_mean_vectors =
        owned_factor_mean_vectors;
#ifdef GPR_LINALG_SCALAPACK
    const bool reduce_factor_means_in_grid_order = state.signature.mpi_size > 1;
    if (reduce_factor_means_in_grid_order && factor_mean_vectors == nullptr) {
        factor_mean_vectors = &deterministic_factor_mean_vectors;
    }
#endif
    if (factor_mean_vectors != nullptr) {
        factor_mean_vectors->assign(state.factors.size(),
                                    Eigen::VectorXd::Zero(R_mod.rows()));
    }

    const Eigen::Index alpha_size = R_matrix.rows();
    bool all_valid_alphas_available = alpha_size > 0;
    for (const auto& factor: state.factors) {
        if (factor.valid && factor.alpha.size() != alpha_size) {
            all_valid_alphas_available = false;
            break;
        }
    }
    const bool use_block_partition =
        factor_mean_vectors == nullptr &&
        !force_factor_owner_laplace_mean_for_testing_ &&
        all_valid_alphas_available;
    if (use_block_partition) {
        ++laplace_mean_block_partition_calls_for_testing_;
    }
    std::size_t mean_block_index = 0;
    auto rank_owns_mean_block = [&]() {
        if (!use_block_partition) return true;
        const bool owned =
            static_cast<int>(mean_block_index % state.signature.mpi_size) ==
            state.signature.mpi_rank;
        ++mean_block_index;
        return owned;
    };
    auto factor_contributes = [&](const LaplacePosteriorFactor& factor) {
        if (!factor.valid || !(factor.weight > 0.0)) return false;
        if (use_block_partition) return factor.alpha.size() == alpha_size;
        return factor.owned;
    };

    auto add_block_contribution =
        [&](const LaplacePosteriorFactor& factor, const std::size_t factor_idx,
            const Index_t row_val, const Index_t col_val,
            const FieldMatrixd& field, const bool transpose_field) -> bool {
        const auto row_block = training_layout.block(row_val);
        const auto col_block = query_layout.block(col_val);
        const Eigen::Index row_start = row_block.start;
        const Eigen::Index row_count = row_block.count;
        const Eigen::Index col_start = col_block.start;
        const Eigen::Index col_count = col_block.count;
        if (row_start < 0 || col_start < 0 || row_count < 0 || col_count < 0 ||
            row_start > factor.alpha.size() - row_count ||
            col_start > local_mean.size() - col_count) {
            return false;
        }
        if ((!transpose_field &&
             (field.rows() != row_count || field.cols() != col_count)) ||
            (transpose_field &&
             (field.rows() != col_count || field.cols() != row_count))) {
            return false;
        }

        const Eigen::Map<const Eigen::VectorXd> weight_block(
            factor.alpha.data() + row_start, row_count);
        Eigen::VectorXd contribution;
        if (transpose_field) {
            contribution = field * weight_block;
        } else {
            contribution = field.transpose() * weight_block;
        }
        local_mean.segment(col_start, col_count).noalias() +=
            factor.weight * contribution;
        if (factor_mean_vectors != nullptr) {
            (*factor_mean_vectors)[factor_idx]
                .segment(col_start, col_count)
                .noalias() += contribution;
        }
        return true;
    };

    Eigen::Map<const Eigen::ArrayXd> ind_Ddim_copy(R_indices.data(),
                                                   R_indices.size());
    Eigen::Map<const Eigen::ArrayXd> ind_Ddim2_copy(R_mod_ind.data(),
                                                    R_mod_ind.size());

    FieldMatrixd x1_loc_0, x2_loc_0, x1_loc_1, x2_loc_1;
    FieldMatrixd C_temp;
    FieldMatrixIdx dims1(1, 1), dims2(1, 1);

    x1_loc_0.resize((Index_t)(ind_Ddim_copy == 0).count(),
                    (Index_t)R_matrix.cols() + 1);
    x1_loc_0.setZero();
    x2_loc_0.resize((Index_t)(ind_Ddim2_copy == 0).count(),
                    (Index_t)R_mod.cols() + 1);
    x2_loc_0.setZero();
    extractCoordinatesByIndex(R_matrix, R_indices, 0, x1_loc_0);
    extractCoordinatesByIndex(R_mod, R_mod_ind, 0, x2_loc_0);

    int local_fail = 0;
    if (const_cov_fun && x1_loc_0.rows() > 0 && x2_loc_0.rows() > 0) {
        if (rank_owns_mean_block()) {
            const_cov_fun->calculateCovarianceMatrix(x1_loc_0, x2_loc_0,
                                                     C_temp);
            for (std::size_t k = 0; k < state.factors.size(); ++k) {
                const auto& factor = state.factors[k];
                if (!factor_contributes(factor)) continue;
                if (!add_block_contribution(factor, k, 0, 0, C_temp,
                                            /*transpose_field=*/false)) {
                    local_fail = 1;
                }
            }
        }
    }

    if (sexpat_cov_func) {
        if (use_alpha_k_laplace_mean_ &&
            full_cartesian_training_dimension_ == D) {
            if (R_matrix.cols() < D || R_matrix.rows() % (D + 1) != 0) {
                return false;
            }
            const Eigen::Index num_train_pts = R_matrix.rows() / (D + 1);
            if (num_train_pts <= 0 || num_train_pts > alpha_size) {
                return false;
            }

            const Coord x_train_pts =
                R_matrix.topRows(num_train_pts).leftCols(D);
            laplace::ScopedKernelState alpha_k_kernel_guard(
                *sexpat_cov_func, sigma2, lik_gaussian.get());

            auto add_alpha_k_factor_mean =
                [&](const LaplacePosteriorFactor& factor,
                    const std::size_t factor_idx) -> bool {
                if (factor.alpha.size() != alpha_size ||
                    factor.theta.size() < 2) {
                    return false;
                }

                alpha_k_kernel_guard.applyTheta(factor.theta);

                const Eigen::Map<const Eigen::VectorXd> alpha_E(
                    factor.alpha.data(), num_train_pts);
                Eigen::VectorXd mu_E_out = Eigen::VectorXd::Zero(N_im);
                Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                              Eigen::RowMajor>
                    mu_G_out =
                        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                      Eigen::RowMajor>::Zero(N_im, D);

                sexpat_cov_func->predictMeanAlphaK(x_train_pts, query.R,
                                                   alpha_E, factor.alpha,
                                                   mu_E_out, mu_G_out);

                Eigen::VectorXd alpha_k_factor_mean =
                    Eigen::VectorXd::Zero(R_mod.rows());
                if (D == std::numeric_limits<Index_t>::max() ||
                    N_im > (std::numeric_limits<Index_t>::max() / (D + 1)) ||
                    mu_E_out.size() != N_im || mu_G_out.rows() != N_im ||
                    mu_G_out.cols() != D ||
                    alpha_k_factor_mean.size() != N_im * (D + 1)) {
                    return false;
                }
                for (Index_t m = 0; m < N_im; ++m) {
                    alpha_k_factor_mean(m) += mu_E_out(m);
                }
                for (Index_t d = 0; d < D; ++d) {
                    for (Index_t m = 0; m < N_im; ++m) {
                        alpha_k_factor_mean(N_im + d * N_im + m) +=
                            mu_G_out(m, d);
                    }
                }

                local_mean.noalias() += factor.weight * alpha_k_factor_mean;
                if (factor_mean_vectors != nullptr) {
                    (*factor_mean_vectors)[factor_idx].noalias() +=
                        alpha_k_factor_mean;
                }
                return true;
            };

            // Distribute factors across MPI ranks round-robin. Without this
            // filter every rank computes the
            // same alpha_k_factor_mean for every factor, then
            // reduce_laplace_factor_vectors_in_grid_order /
            // ordered_sum_bcast (line ~875 below) SUMS them across
            // ranks -> nprocs-fold over-count of every per-factor
            // mean contribution. Round-robin gives each rank a
            // disjoint subset; non-owning ranks zero their slot so
            // the downstream sum-reduce assembles the correct full
            // value on every rank.
            const int laplace_mpi_size =
                static_cast<int>(state.signature.mpi_size);
            const int laplace_mpi_rank =
                static_cast<int>(state.signature.mpi_rank);
            for (std::size_t k = 0; k < state.factors.size(); ++k) {
                const auto& factor = state.factors[k];
                if (!factor_contributes(factor)) continue;
                const bool owns_factor =
                    laplace_mpi_size <= 1 ||
                    static_cast<int>(
                        k % static_cast<std::size_t>(laplace_mpi_size)) ==
                        laplace_mpi_rank;
                if (!owns_factor) {
                    if (factor_mean_vectors != nullptr) {
                        (*factor_mean_vectors)[k] =
                            Eigen::VectorXd::Zero(R_mod.rows());
                    }
                    continue;
                }
                if (!add_alpha_k_factor_mean(factor, k)) local_fail = 1;
            }
        } else {
            auto process_sexpat_block =
                [&](FieldMatrixd& x_left, FieldMatrixd& x_right,
                    const Index_t row_val, const Index_t col_val,
                    FieldMatrixIdx& dim_left, FieldMatrixIdx& dim_right,
                    const uint8_t derivative_options,
                    const bool transpose_field) -> bool {
                if (x_left.rows() == 0 || x_right.rows() == 0) return true;
                if (!rank_owns_mean_block()) return true;

                SexpatCF::CrossBlockGeometry block_geometry;
                if (!sexpat_cov_func->buildCrossBlockGeometry(
                        x_left, x_right, derivative_options, dim_left,
                        dim_right, block_geometry)) {
                    return false;
                }
                for (std::size_t k = 0; k < state.factors.size(); ++k) {
                    const auto& factor = state.factors[k];
                    if (!factor_contributes(factor)) continue;

                    const auto row_block = training_layout.block(row_val);
                    const auto col_block = query_layout.block(col_val);
                    const Eigen::Index row_start = row_block.start;
                    const Eigen::Index row_count = row_block.count;
                    const Eigen::Index col_start = col_block.start;
                    const Eigen::Index col_count = col_block.count;
                    if (row_start < 0 || col_start < 0 || row_count < 0 ||
                        col_count < 0 ||
                        row_start > factor.alpha.size() - row_count ||
                        col_start > local_mean.size() - col_count) {
                        return false;
                    }

                    const Eigen::Map<const Eigen::VectorXd> weight_block(
                        factor.alpha.data() + row_start, row_count);
                    Eigen::VectorXd contribution;
                    if (!sexpat_cov_func->applyCrossBlockGeometryToVector(
                            block_geometry, factor.theta, weight_block,
                            transpose_field, contribution)) {
                        return false;
                    }
                    local_mean.segment(col_start, col_count).noalias() +=
                        factor.weight * contribution;
                    if (factor_mean_vectors != nullptr) {
                        (*factor_mean_vectors)[k]
                            .segment(col_start, col_count)
                            .noalias() += contribution;
                    }
                }
                return true;
            };

            if (!process_sexpat_block(x1_loc_0, x2_loc_0, 0, 0, dims1, dims2, 0,
                                      /*transpose_field=*/false)) {
                local_fail = 1;
            }

            if ((ind_Ddim_copy == 0).count() > 0) {
                for (Index_t i = 0; i < uDdim2.size(); ++i) {
                    const Index_t pred_block = static_cast<Index_t>(uDdim2[i]);
                    dims2(0, 0) = pred_block;
                    x2_loc_1.resize(
                        (Index_t)(ind_Ddim2_copy == pred_block).count(),
                        (Index_t)R_mod.cols() + 1);
                    x2_loc_1.setZero();
                    extractCoordinatesByIndex(R_mod, R_mod_ind, pred_block,
                                              x2_loc_1);
                    if (!process_sexpat_block(x2_loc_1, x1_loc_0, 0, pred_block,
                                              dims2, dims1,
                                              OptionsForGradCalculation::D1,
                                              /*transpose_field=*/true)) {
                        local_fail = 1;
                    }
                }
            }

            if ((ind_Ddim2_copy == 0).count() > 0) {
                for (Index_t i = 0; i < uDdim.size(); ++i) {
                    const Index_t obs_block = static_cast<Index_t>(uDdim[i]);
                    dims1(0, 0) = obs_block;
                    x1_loc_1.resize(
                        (Index_t)(ind_Ddim_copy == obs_block).count(),
                        (Index_t)R_matrix.cols() + 1);
                    x1_loc_1.setZero();
                    extractCoordinatesByIndex(R_matrix, R_indices, obs_block,
                                              x1_loc_1);
                    if (!process_sexpat_block(x1_loc_1, x2_loc_0, obs_block, 0,
                                              dims1, dims2,
                                              OptionsForGradCalculation::D1,
                                              /*transpose_field=*/false)) {
                        local_fail = 1;
                    }
                }
            }

            for (Index_t i = 0; i < uDdim.size(); ++i) {
                const Index_t obs_block = static_cast<Index_t>(uDdim[i]);
                dims1(0, 0) = obs_block;
                x1_loc_1.resize((Index_t)(ind_Ddim_copy == obs_block).count(),
                                (Index_t)R_matrix.cols() + 1);
                x1_loc_1.setZero();
                extractCoordinatesByIndex(R_matrix, R_indices, obs_block,
                                          x1_loc_1);
                for (Index_t j = 0; j < uDdim2.size(); ++j) {
                    const Index_t pred_block = static_cast<Index_t>(uDdim2[j]);
                    dims2(0, 0) = pred_block;
                    x2_loc_1.resize(
                        (Index_t)(ind_Ddim2_copy == pred_block).count(),
                        (Index_t)R_mod.cols() + 1);
                    x2_loc_1.setZero();
                    extractCoordinatesByIndex(R_mod, R_mod_ind, pred_block,
                                              x2_loc_1);
                    if (!process_sexpat_block(
                            x1_loc_1, x2_loc_1, obs_block, pred_block, dims1,
                            dims2,
                            OptionsForGradCalculation::D1 |
                                OptionsForGradCalculation::D2 |
                                OptionsForGradCalculation::D12,
                            /*transpose_field=*/false)) {
                        local_fail = 1;
                    }
                }
            }
        }
    }

#ifdef GPR_LINALG_SCALAPACK
    if (state.signature.mpi_size > 1) {
        if (reduce_factor_means_in_grid_order) {
            if (factor_mean_vectors == nullptr ||
                !reduce_laplace_factor_vectors_in_grid_order(
                    *factor_mean_vectors, backend())) {
                local_fail = 1;
            } else {
                local_mean.setZero();
                for (std::size_t k = 0; k < state.factors.size(); ++k) {
                    const auto& factor =
                        state.factors[static_cast<std::size_t>(k)];
                    if (!factor.valid || !(factor.weight > 0.0)) continue;
                    local_mean.noalias() +=
                        factor.weight * (*factor_mean_vectors)[k];
                }
            }
        } else if (local_mean.size() > std::numeric_limits<int>::max()) {
            local_fail = 1;
        } else {
            backend().ordered_sum_bcast(local_mean.data(),
                                        static_cast<int>(local_mean.size()));
        }
        int fail_all = local_fail;
        MPI_Allreduce(MPI_IN_PLACE, &fail_all, 1, MPI_INT, MPI_MAX,
                      mpiContext().comm);
        local_fail = fail_all;
    }
#endif
    if (local_fail) return false;

    writePredictionVectorToObservation(query, local_mean, mean_out);
    return true;
}

bool GaussianProcessRegression::calculateLaplacePosteriorMoments(
    const LaplacePosteriorState& state, const Observation& query,
    Observation& mean_out, Observation* variance_out)
{
    if (!state.valid) return false;
    const int N_im = static_cast<int>(query.R.rows());
    const int D = static_cast<int>(query.R.cols());
    if (N_im <= 0 || D <= 0) return false;

    std::vector<Eigen::VectorXd> owned_factor_mean_vectors;
    const bool need_factor_means = variance_out != nullptr;
    if (!calculateLaplacePosteriorMean(
            state, query, mean_out,
            need_factor_means ? &owned_factor_mean_vectors : nullptr)) {
        return false;
    }

    if (variance_out != nullptr) {
        variance_out->R = query.R;
        variance_out->E = FieldMatrixd::Zero(1, N_im);
        variance_out->G = FieldMatrixd::Zero(N_im, D);
        std::vector<FieldMatrixd> factor_variance_E(
            state.factors.size(), FieldMatrixd::Zero(1, N_im));
        std::vector<FieldMatrixd> factor_variance_G(
            state.factors.size(), FieldMatrixd::Zero(N_im, D));

        laplace::ScopedKernelState kernel_guard(*sexpat_cov_func, sigma2,
                                                lik_gaussian.get());
        bool stable_variance_failed = false;
        bool prefactor_failed = false;
        for (std::size_t k = 0; k < state.factors.size(); ++k) {
            const auto& factor = state.factors[k];
            if (!factor.owned || !factor.valid || !(factor.weight > 0.0)) {
                continue;
            }
            kernel_guard.applyTheta(factor.theta);
            Observation scratch_mu = query;
            writePredictionVectorToObservation(
                query, owned_factor_mean_vectors[k], scratch_mu);

            Observation scratch_var = query;
            try {
                calculateVarianceLocal(scratch_var, factor.L);
            } catch (const linalg::StableVarianceError&) {
                // Leaving the loop here would skip the reductions below on
                // this rank alone. Mark the factor invalid, run them, and
                // raise on every rank after them.
                stable_variance_failed = true;
                factor_variance_E[k].setConstant(
                    std::numeric_limits<double>::quiet_NaN());
                factor_variance_G[k].setConstant(
                    std::numeric_limits<double>::quiet_NaN());
                continue;
            }
            const double variance_prefactor =
                localVariancePrefactorFromQuadratic(state.signature.y_train,
                                                    factor.y_dot_alpha);
            if (!std::isfinite(variance_prefactor) ||
                !(variance_prefactor > 0.0)) {
                prefactor_failed = true;
                continue;
            }
            scratch_var.E.array() *= variance_prefactor;
            scratch_var.G.array() *= variance_prefactor;

            const FieldMatrixd dE = scratch_mu.E - mean_out.E;
            const FieldMatrixd dG = scratch_mu.G - mean_out.G;
            factor_variance_E[k].noalias() =
                scratch_var.E + dE.cwiseProduct(dE);
            factor_variance_G[k].noalias() =
                scratch_var.G + dG.cwiseProduct(dG);
        }

        const bool reduced_E = reduce_laplace_factor_vectors_in_grid_order(
            factor_variance_E, backend());
        const bool reduced_G = reduce_laplace_factor_vectors_in_grid_order(
            factor_variance_G, backend());
        if (!reduced_E || !reduced_G) prefactor_failed = true;
#ifdef GPR_LINALG_SCALAPACK
        constexpr unsigned variance_bit = 1u, prefactor_bit = 2u;
        const unsigned failures =
            linalg::rank_flags((stable_variance_failed ? variance_bit : 0u) |
                                   (prefactor_failed ? prefactor_bit : 0u),
                               backend().mpi());
        stable_variance_failed = (failures & variance_bit) != 0;
        prefactor_failed = (failures & prefactor_bit) != 0;
#endif
        if (stable_variance_failed)
            throw linalg::StableVarianceError(
                "stable posterior variance: a Laplace factor produced a "
                "negative or non-finite variance");
        if (prefactor_failed) return false;
        for (std::size_t k = 0; k < state.factors.size(); ++k) {
            const auto& factor = state.factors[k];
            if (!factor.valid || !(factor.weight > 0.0)) continue;
            variance_out->E.noalias() += factor.weight * factor_variance_E[k];
            variance_out->G.noalias() += factor.weight * factor_variance_G[k];
        }
        if (!variance_out->E.allFinite() || !variance_out->G.allFinite())
            return false;
        const double energy_scale = variance_out->E.cwiseAbs().maxCoeff();
        const double gradient_scale = variance_out->G.cwiseAbs().maxCoeff();
        const double energy_tol = 1e-10 * (1.0 + energy_scale);
        const double gradient_tol = 1e-10 * (1.0 + gradient_scale);
        if (variance_out->E.minCoeff() < -energy_tol ||
            variance_out->G.minCoeff() < -gradient_tol)
            return false;
        variance_out->E = variance_out->E.cwiseMax(0.0);
        variance_out->G = variance_out->G.cwiseMax(0.0);
    }

    return true;
}

bool GaussianProcessRegression::scaleLaplaceFactorForTesting(std::size_t index,
                                                             double scale)
{
    if (!ensureLaplacePosterior() ||
        index >= laplace_posterior_->factors.size())
        return false;
    auto& factor = laplace_posterior_->factors[index];
    if (!factor.owned || !factor.valid) return false;
    factor.L *= scale;
    return true;
}

bool GaussianProcessRegression::calculateLaplaceObservationCovariance(
    const EigenMatrix& positions, EigenMatrix& covariance,
    const Eigen::VectorXd* weights)
{
    if ((uncertainty_mode_ != UncertaintyMode::EB &&
         uncertainty_mode_ != UncertaintyMode::LAPLACE) ||
        positions.rows() == 0 || !ensureLaplacePosterior())
        return false;
    const auto& state = *laplace_posterior_;
    Observation query;
    query.R = positions;
    Observation mean;
    std::vector<Eigen::VectorXd> factor_means;
    if (!calculateLaplacePosteriorMean(state, query, mean, &factor_means))
        return false;

    aux::AuxiliaryFunctionality layout;
    EigenMatrix query_rows;
    Eigen::VectorXd query_indices, mean_vector;
    layout.assembleMatrixOfRepetitiveCoordinates(positions, query_rows,
                                                 query_indices);
    layout.assembleVectorFromEnergyAndGradient(mean, mean_vector);
    if (weights &&
        (weights->size() != query_rows.rows() || !weights->allFinite()))
        return false;
    const Eigen::Index order = weights ? 1 : query_rows.rows();
    if (order > 0 && order > std::numeric_limits<int>::max() / order)
        return false;
    covariance = EigenMatrix::Zero(order, order);

    // Cov(Y | data) = E[Cov(Y | theta,data)] + Cov(E[Y | theta,data]).
    // Each rank owns complete conditional factors. A linear observation is
    // contracted before the triangular solve; no joint covariance is stored
    // per quadrature point.
    laplace::ScopedKernelState guard(*sexpat_cov_func, sigma2,
                                     lik_gaussian.get());
    bool stable_variance_failed = false;
    for (std::size_t k = 0; k < state.factors.size(); ++k) {
        const auto& factor = state.factors[k];
        if (!factor.owned || !factor.valid || !(factor.weight > 0.0)) continue;
        guard.applyTheta(factor.theta);
        EigenMatrix prior, cross;
        evaluateCovarianceMatrix(query_rows, query_rows, query_indices,
                                 query_indices, prior,
                                 /*serial_per_rank=*/true);
        evaluateCovarianceMatrix(R_matrix, query_rows, R_indices, query_indices,
                                 cross, /*serial_per_rank=*/true);
        const double prefactor = localVariancePrefactorFromQuadratic(
            state.signature.y_train, factor.y_dot_alpha);
        if (!std::isfinite(prefactor) || !(prefactor > 0.0) ||
            cross.rows() != factor.L.rows() ||
            factor_means[k].size() != mean_vector.size()) {
            covariance.setConstant(std::numeric_limits<double>::quiet_NaN());
            continue;
        }
        const Eigen::VectorXd delta = factor_means[k] - mean_vector;
        try {
            if (weights) {
                const Eigen::VectorXd projected =
                    factor.L.triangularView<Eigen::Lower>().solve(cross *
                                                                  *weights);
                const double conditional =
                    linalg::stablePosteriorVarianceEnabled()
                        ? linalg::borderedCholeskyActionVariance(
                              prior, *weights, projected, factor.L)
                        : weights->dot(prior * *weights) -
                              projected.squaredNorm();
                const double mean_shift = weights->dot(delta);
                covariance(0, 0) += factor.weight * (prefactor * conditional +
                                                     mean_shift * mean_shift);
            } else {
                const EigenMatrix projected =
                    factor.L.triangularView<Eigen::Lower>().solve(cross);
                EigenMatrix conditional =
                    prior - projected.transpose() * projected;
                if (linalg::stablePosteriorVarianceEnabled()) {
                    conditional.diagonal() = linalg::borderedCholeskyDiagonal(
                        prior.diagonal(), projected, factor.L);
                }
                covariance.noalias() +=
                    factor.weight *
                    (prefactor * conditional + delta * delta.transpose());
            }
        } catch (const linalg::StableVarianceError&) {
            // A rank that left this loop here would skip the collective
            // below and strand the others in it. Mark the sum invalid, finish
            // the collective, and raise on every rank after it.
            stable_variance_failed = true;
            covariance.setConstant(std::numeric_limits<double>::quiet_NaN());
        }
    }
    // The shared communicator assembles the rank-owned terms. Invalid local
    // moments propagate to every rank before the caller selects its fallback.
#ifdef GPR_LINALG_SCALAPACK
    backend().ordered_sum_bcast(covariance.data(),
                                static_cast<int>(covariance.size()));
    stable_variance_failed =
        linalg::any_rank(stable_variance_failed, backend().mpi());
#endif
    if (stable_variance_failed)
        throw linalg::StableVarianceError(
            "stable posterior variance: a Laplace factor produced a negative "
            "or non-finite variance");
    covariance *= y_scale_ * y_scale_;
    covariance = (0.5 * (covariance + covariance.transpose())).eval();
    if (!covariance.allFinite()) return false;
    if (covariance.rows() == 0) return true;
    const double diag_scale = covariance.diagonal().cwiseAbs().maxCoeff();
    const double diag_tol = 1e-10 * (1.0 + diag_scale);
    for (Eigen::Index i = 0; i < covariance.rows(); ++i) {
        if (covariance(i, i) < -diag_tol) return false;
        if (covariance(i, i) < 0.0) covariance(i, i) = 0.0;
    }
    return true;
}

bool GaussianProcessRegression::calculateLaplaceGridMoments(
    const LaplaceINLA& local_laplace, const Observation& query,
    Observation& mean_out, Observation* variance_out)
{
    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature();
    LaplacePosteriorState state;
    if (!buildLaplacePosteriorState(local_laplace, signature, state)) {
        return false;
    }
    return calculateLaplacePosteriorMoments(state, query, mean_out,
                                            variance_out);
}

void GaussianProcessRegression::calculateVarianceLaplace(Observation& image1)
{
    if (!ensureLaplacePosterior()) {
        calculateMapVarianceInTrainingUnits(image1);
        return;
    }

    Observation mean_out = image1;
    Observation variance_out = image1;
    if (!calculateLaplacePosteriorMoments(*laplace_posterior_, image1, mean_out,
                                          &variance_out)) {
        calculateMapVarianceInTrainingUnits(image1);
        return;
    }
    image1.E = variance_out.E;
    image1.G = variance_out.G;
}

bool GaussianProcessRegression::disableLaplaceFactorsForTesting()
{
    if (!ensureLaplacePosterior() || !laplace_posterior_) return false;
    for (auto& factor: laplace_posterior_->factors)
        factor.valid = false;
    return true;
}

GaussianProcessRegression::MixtureMeanHessianStatus
GaussianProcessRegression::calculateLaplaceMixtureMeanHessianVector(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector)
{
    hessian_vector.resize(0);
    const Eigen::Index dof = R.cols();
    if (uncertainty_mode_ != UncertaintyMode::LAPLACE ||
        atomic_environment_model_ || active_posterior_ ||
        sexpat_cov_func == nullptr || R.rows() != 1 ||
        direction.size() != dof || dof <= 0 || !R.allFinite() ||
        !direction.allFinite())
        return MixtureMeanHessianStatus::NotApplicable;
    if (!ensureLaplacePosterior() || !laplace_posterior_ ||
        !laplace_posterior_->valid)
        return calculateMapFallbackMeanHessianVector(R, direction,
                                                     hessian_vector);
    // The block assembly and the alpha-K contraction are the same mean.
    // Both are differentiated here; a factor that cannot be contracted
    // refuses instead of falling through to a difference.
    return contractFactorMixtureMeanHessian(*laplace_posterior_, R, direction,
                                            hessian_vector);
}

bool GaussianProcessRegression::kernelMixtureComponentHessian(
    const Eigen::VectorXd& alpha, const Eigen::VectorXd& position,
    const Eigen::VectorXd& direction, Eigen::VectorXd& action) const
{
    action.resize(0);
    const Eigen::Index dof = position.size();
    if (sexpat_cov_func == nullptr || direction.size() != dof || dof <= 0 ||
        !position.allFinite() || !direction.allFinite() || !alpha.allFinite())
        return false;
    const auto movable_atoms =
        sexpat_cov_func->getConfInfo().atoms_mov.type.size();
    if (movable_atoms > static_cast<std::size_t>(
                            std::numeric_limits<Eigen::Index>::max() / 3)) {
        return false;
    }
    const Eigen::Index molecular = 3 * static_cast<Eigen::Index>(movable_atoms);
    if (dof != molecular) return false;
    const detail::ObservationChannelLayout layout(R_indices);
    if (!layout.valid() || layout.rowsPerChannel() <= 0) return false;
    if (R_matrix.cols() < dof || alpha.size() != R_matrix.rows() ||
        !layout.repeatsCoordinates(R_matrix, dof))
        return false;
    const Eigen::Index n = layout.rowsPerChannel();
    const Coord training = R_matrix.topRows(n).leftCols(dof);
    const Eigen::VectorXd* weights = &alpha;
    Eigen::VectorXd embedded;
    if (!layout.completeCartesian(dof)) {
        embedded = Eigen::VectorXd::Zero(n * (dof + 1));
        Eigen::Index covered = 0;
        for (Eigen::Index channel = 0; channel <= dof; ++channel) {
            const auto block = layout.block(static_cast<Index_t>(channel));
            if (block.count == 0) continue;
            if (block.count != n || block.start < 0 ||
                block.start + n > alpha.size())
                return false;
            embedded.segment(channel * n, n) = alpha.segment(block.start, n);
            covered += n;
        }
        if (covered != alpha.size()) return false;
        weights = &embedded;
    } else if (alpha.size() != n * (dof + 1)) {
        return false;
    }
    return sexpat_cov_func->meanHessianVector(training, *weights, position,
                                              direction, action) &&
           action.size() == dof && action.allFinite();
}

bool GaussianProcessRegression::finishMixtureMeanHessian(
    Eigen::VectorXd sum, const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector) const
{
    if (!std::isfinite(y_scale_)) return false;
    sum *= y_scale_;
    hessian_vector = std::move(sum);
    if (potentialPriorMeanActive())
        hessian_vector += priors::applyPriorHessianPairs(
            potential_prior_mean_->hessianPairs(R.row(0)), direction);
    else if (ffPriorMeanActive())
        hessian_vector += priors::applyPriorHessianPairs(
            ff_prior_mean_->hessianPairs(R.row(0)), direction);
    else if (zblPriorMeanActive())
        hessian_vector += priors::applyPriorHessianPairs(
            zbl_prior_mean_->hessianPairs(R.row(0)), direction);
    if (secantQuadraticPriorActive())
        hessian_vector += secantQuadraticHessian() * direction;
    return hessian_vector.size() == direction.size() &&
           hessian_vector.allFinite();
}

GaussianProcessRegression::MixtureMeanHessianStatus
GaussianProcessRegression::contractFactorMixtureMeanHessian(
    const LaplacePosteriorState& state, const Coord& R,
    const Eigen::VectorXd& direction, Eigen::VectorXd& hessian_vector)
{
    hessian_vector.resize(0);
    const Eigen::Index dof = R.cols();
    if (!state.valid || sexpat_cov_func == nullptr || R.rows() != 1 ||
        direction.size() != dof || dof <= 0 || !R.allFinite() ||
        !direction.allFinite())
        return MixtureMeanHessianStatus::Refused;

    const Eigen::VectorXd position = R.row(0).transpose();
    laplace::ScopedKernelState guard(*sexpat_cov_func, sigma2,
                                     lik_gaussian.get());
    Eigen::VectorXd sum = Eigen::VectorXd::Zero(dof);
    int local_status = 0;
    const int mpi_size = state.signature.mpi_size;
    const int mpi_rank = state.signature.mpi_rank;
    for (std::size_t k = 0; k < state.factors.size(); ++k) {
        const auto& factor = state.factors[k];
        if (!factor.valid || !(factor.weight > 0.0)) continue;
        if (mpi_size > 1 && static_cast<int>(k % static_cast<std::size_t>(
                                                     mpi_size)) != mpi_rank)
            continue;
        if (factor.theta.size() < 2) {
            local_status = 2;
            break;
        }
        guard.applyTheta(factor.theta);
        Eigen::VectorXd action;
        if (!kernelMixtureComponentHessian(factor.alpha, position, direction,
                                           action)) {
            local_status = 2;
            break;
        }
        sum.noalias() += factor.weight * action;
        local_status = 1;
    }

    int status = local_status;
#ifdef GPR_LINALG_SCALAPACK
    if (mpi_size > 1) {
        MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MAX,
                      mpiContext().comm);
    }
#endif
    if (status != 1) return MixtureMeanHessianStatus::Refused;
#ifdef GPR_LINALG_SCALAPACK
    if (mpi_size > 1) {
        if (sum.size() > std::numeric_limits<int>::max())
            return MixtureMeanHessianStatus::Refused;
        backend().ordered_sum_bcast(sum.data(), static_cast<int>(sum.size()));
    }
#endif
    if (!finishMixtureMeanHessian(std::move(sum), R, direction, hessian_vector))
        return MixtureMeanHessianStatus::Refused;
    return MixtureMeanHessianStatus::Computed;
}

GaussianProcessRegression::MixtureMeanHessianStatus
GaussianProcessRegression::calculateMapFallbackMeanHessianVector(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector)
{
    hessian_vector.resize(0);
    // The stable-basis and random-feature means are not this contraction.
    // Each has an exact product later in the dispatcher. The descriptor
    // form of the pair kernel is the same mean, so it is contracted here
    // with the pair formula; its prepared product is not always available.
    const bool stable_basis =
        use_hssvd_backend_ && hssvd_basis_valid_ &&
        hssvd_basis_.numObs() == energy_and_gradient.size() &&
        hssvd_p_.size() > 0 && hssvd_mean_feat_.size() > 0;
    if (stable_basis || (rff_replaces_exact_ && rff_model_.isBuilt()))
        return MixtureMeanHessianStatus::NotApplicable;

    const auto& positions = full_fit_observations_.R;
#ifdef GPR_LINALG_KOKKOS
    materializeDeviceAlpha();
#endif
    const Eigen::VectorXd alpha = unpermuteTrainingVector(a);
    if (sexpat_cov_func == nullptr || positions.rows() <= 0 ||
        positions.cols() != R.cols() ||
        alpha.size() != positions.rows() * (R.cols() + 1) ||
        !alpha.allFinite() || !std::isfinite(y_scale_))
        return MixtureMeanHessianStatus::NotApplicable;

    Eigen::VectorXd action;
    if (!sexpat_cov_func->meanHessianVector(
            positions, alpha, R.row(0).transpose(), direction, action) ||
        action.size() != direction.size()) {
        // The kernel declined the formula. The Cartesian stencil is then
        // the derivative of this mean, as it is in MAP mode.
        return MixtureMeanHessianStatus::NotApplicable;
    }
    if (!finishMixtureMeanHessian(std::move(action), R, direction,
                                  hessian_vector))
        return MixtureMeanHessianStatus::Refused;
    return MixtureMeanHessianStatus::Computed;
}

}  // namespace gpr
