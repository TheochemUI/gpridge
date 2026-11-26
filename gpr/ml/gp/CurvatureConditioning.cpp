// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "../CurvatureConditioning.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../covariance_functions/KernelOperator.h"
#include "../GaussianProcessRegression.h"
#include "../ObservationAcquisition.h"
#include "Helpers.h"

namespace gpr {

Eigen::VectorXd applyStableBasisStatisticalInverse(const StableBasisND& basis,
                                                   const Eigen::VectorXd& rhs,
                                                   double noise);

bool GaussianProcessRegression::solveBaseCovarianceColumns(
    const Eigen::MatrixXd& rhs, Eigen::MatrixXd& solution)
{
    if (rhs.rows() != R_matrix.rows() || rhs.cols() <= 0 || !rhs.allFinite())
        return false;
    ensurePosteriorFactorForPrediction();
    const bool spectral = canUseHssvdVariance();
    solution.resize(rhs.rows(), rhs.cols());
    if (spectral) {
        const double total_noise = totalPosteriorNoiseVariance();
        for (Eigen::Index col = 0; col < rhs.cols(); ++col) {
            const Eigen::VectorXd solved = applyStableBasisStatisticalInverse(
                hssvd_basis_, rhs.col(col), total_noise);
            if (solved.size() != rhs.rows() || !solved.allFinite())
                return false;
            solution.col(col) = solved;
        }
        return solution.allFinite();
    }
    if (!hasTrainingCholeskyFactor(R_matrix.rows())) return false;
    for (Eigen::Index col = 0; col < rhs.cols(); ++col) {
        const Eigen::VectorXd solved = unpermuteTrainingVector(
            trainingSolver().solve(permuteTrainingVector(rhs.col(col))));
        if (solved.size() != rhs.rows() || !solved.allFinite()) return false;
        solution.col(col) = solved;
    }
    return solution.allFinite();
}

bool GaussianProcessRegression::hasCurvatureObservations() const noexcept
{
    return curvature_conditioning_ != nullptr &&
           curvature_conditioning_->base_factor_epoch == factor_epoch_ &&
           curvatureConditioningSupported();
}

double GaussianProcessRegression::curvatureConditioningConditionNumber()
    const noexcept
{
    return hasCurvatureObservations()
               ? curvature_conditioning_->condition_number
               : 0.0;
}

void GaussianProcessRegression::clearCurvatureObservations()
{
    curvature_conditioning_.reset();
    variance_solve_cache_.clear();
}

void GaussianProcessRegression::invalidateCurvatureConditioning() noexcept
{
    if (!curvature_conditioning_) return;
    curvature_conditioning_.reset();
    variance_solve_cache_.clear();
}

bool GaussianProcessRegression::curvatureConditioningSupported() const noexcept
{
    // The Schur update is taken against the exact MAP [E; G] posterior. A
    // mixture or random-feature mean (layered or replacing), and an HS-SVD
    // local active-set mean Hessian, differentiate a different mean than the
    // one conditioned.
    return !atomic_environment_model_ && !active_posterior_ &&
           sexpat_cov_func && !sexpat_cov_func->usesManifoldChart() &&
           !sexpat_cov_func->usesGeodesicHeatKernel() &&
           uncertainty_mode_ == UncertaintyMode::MAP && !rff_model_.isBuilt() &&
           !(use_hssvd_backend_ && hssvd_local_active_set_size_ > 0);
}

bool GaussianProcessRegression::conditionOnCurvatureObservations(
    const std::vector<CurvatureObservation>& observations)
{
    clearCurvatureObservations();
    if (observations.empty()) return true;
    if (!curvatureConditioningSupported()) return false;

    const auto& train_R = full_fit_observations_.R;
    const Eigen::Index n_train = train_R.rows();
    const Eigen::Index dof = train_R.cols();
    if (n_train <= 0 || dof <= 0 || R_matrix.rows() != n_train * (dof + 1) ||
        !(std::isfinite(y_scale_) && y_scale_ > 0.0))
        return false;

    Eigen::Index total_channels = 0;
    for (const auto& obs: observations) {
        if (obs.R.rows() != 1 || obs.R.cols() != dof || !obs.R.allFinite() ||
            obs.direction.size() != dof || !obs.direction.allFinite() ||
            obs.value.size() != obs.channelCount() || !obs.value.allFinite() ||
            !std::isfinite(obs.noise_variance) || obs.noise_variance < 0.0)
            return false;
        if (obs.direction.squaredNorm() == 0.0 &&
            obs.value.squaredNorm() != 0.0)
            return false;
        total_channels += obs.channelCount();
    }
    if (total_channels <= 0) return false;

    auto state = std::make_shared<CurvatureConditionedState>();
    state->base_factor_epoch = factor_epoch_;
    state->observations = observations;
    state->y_scale = y_scale_;
    state->obs_jets.reserve(observations.size());
    state->obs_kinds.reserve(observations.size());
    for (const auto& obs: observations) {
        state->obs_jets.push_back(evaluateSexpatDescriptorJet(
            obs.R, &obs.direction, *sexpat_cov_func));
        state->obs_kinds.push_back(obs.kind);
    }
    state->train_eg_jets.reserve(static_cast<std::size_t>(n_train));
    for (Eigen::Index i = 0; i < n_train; ++i) {
        state->train_eg_jets.push_back(evaluateSexpatDescriptorJet(
            train_R.row(i), nullptr, *sexpat_cov_func));
    }

    const double sf2 = sexpat_cov_func->getMagnSigma2();
    state->K_eg_obs = assembleEgCurvatureCrossCovariance(
        state->train_eg_jets, state->obs_jets, state->obs_kinds, sf2);
    if (state->K_eg_obs.rows() != R_matrix.rows() ||
        state->K_eg_obs.cols() != total_channels ||
        !state->K_eg_obs.allFinite())
        return false;

    if (!solveBaseCovarianceColumns(state->K_eg_obs, state->W_eg)) return false;

    Eigen::MatrixXd K_obs_obs =
        assembleCurvatureCovariance(state->obs_jets, state->obs_kinds,
                                    state->obs_jets, state->obs_kinds, sf2);
    if (K_obs_obs.rows() != total_channels ||
        K_obs_obs.cols() != total_channels || !K_obs_obs.allFinite())
        return false;

    const double inv_scale = 1.0 / y_scale_;
    const double inv_scale2 = inv_scale * inv_scale;

    state->schur = K_obs_obs - state->K_eg_obs.transpose() * state->W_eg;
    state->schur = 0.5 * (state->schur + state->schur.transpose()).eval();
    Eigen::Index offset = 0;
    for (const auto& obs: observations) {
        const Eigen::Index count = obs.channelCount();
        const double sigma2_norm = obs.noise_variance * inv_scale2;
        for (Eigen::Index c = 0; c < count; ++c)
            state->schur(offset + c, offset + c) += sigma2_norm;
        offset += count;
    }

    state->llt.compute(state->schur);
    if (state->llt.info() != Eigen::Success) return false;

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(state->schur,
                                                       Eigen::EigenvaluesOnly);
    if (eig.info() == Eigen::Success && eig.eigenvalues().size() > 0 &&
        eig.eigenvalues()(0) > 0.0) {
        state->condition_number =
            eig.eigenvalues()(eig.eigenvalues().size() - 1) /
            eig.eigenvalues()(0);
    }

    // Compute innovation r_norm = (y_obs_phys - mu0_obs_phys) / y_scale.
    // Because curvature_conditioning_ was cleared above, prepareMeanHessian
    // evaluates the exact unconditioned base posterior mean HVP (including any
    // physical prior mean, which cancels with y_obs_phys).
    Eigen::VectorXd residual_norm(total_channels);
    offset = 0;
    for (const auto& obs: observations) {
        auto base_action = prepareMeanHessian(obs.R);
        Eigen::VectorXd base_hvp;
        if (!base_action || !base_action(obs.direction, base_hvp) ||
            base_hvp.size() != dof || !base_hvp.allFinite())
            return false;
        if (obs.kind == CurvatureObservationKind::ScalarCurvature) {
            const double base_curv = obs.direction.dot(base_hvp);
            residual_norm(offset) = (obs.value(0) - base_curv) * inv_scale;
            offset += 1;
        } else {
            residual_norm.segment(offset, dof) =
                (obs.value - base_hvp) * inv_scale;
            offset += dof;
        }
    }

    state->gamma = state->llt.solve(residual_norm);
    if (!state->gamma.allFinite()) return false;
    state->delta_alpha_eg.noalias() = -(state->W_eg * state->gamma);
    if (!state->delta_alpha_eg.allFinite()) return false;

    curvature_conditioning_ = std::move(state);
    variance_solve_cache_.clear();
    return true;
}

void GaussianProcessRegression::applyCurvatureConditioningToPotential(
    Observation& image)
{
    if (!hasCurvatureObservations() || image.R.rows() <= 0 ||
        image.R.cols() <= 0 || !sexpat_cov_func)
        return;
    const auto& state = *curvature_conditioning_;
    const Eigen::Index n_q = image.R.rows();
    const Eigen::Index dof = image.R.cols();
    if (dof != full_fit_observations_.R.cols()) return;

    // 1) Base training kernel contribution K_eg(X_query, X_train) *
    // delta_alpha_eg
    //    (evaluated through evaluateCovarianceMatrix so const_cov_fun matches
    //    C_eg).
    EigenMatrix R_query;
    Eigen::VectorXd R_query_ind;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        image.R, R_query, R_query_ind);
    EigenMatrix K_train_query;
    evaluateCovarianceMatrix(R_matrix, R_query, R_indices, R_query_ind,
                             K_train_query, /*serial_per_rank=*/true);
    Eigen::VectorXd delta_eg = K_train_query.transpose() * state.delta_alpha_eg;

    // 2) Curvature-observation cross-kernel contribution K_eg_obs(X_query, obs)
    // * gamma.
    std::vector<DescriptorJet> query_jets;
    query_jets.reserve(static_cast<std::size_t>(n_q));
    for (Eigen::Index q = 0; q < n_q; ++q) {
        query_jets.push_back(evaluateSexpatDescriptorJet(
            image.R.row(q), nullptr, *sexpat_cov_func));
    }
    const Eigen::MatrixXd K_query_obs = assembleEgCurvatureCrossCovariance(
        query_jets, state.obs_jets, state.obs_kinds,
        sexpat_cov_func->getMagnSigma2());
    delta_eg.noalias() += K_query_obs * state.gamma;
    delta_eg *= state.y_scale;

    if (image.E.rows() == 1 && image.E.cols() == n_q) {
        for (Eigen::Index q = 0; q < n_q; ++q)
            image.E(0, q) += delta_eg(q);
    } else if (image.E.rows() == n_q && image.E.cols() == 1) {
        for (Eigen::Index q = 0; q < n_q; ++q)
            image.E(q, 0) += delta_eg(q);
    }
    if (image.G.rows() == n_q && image.G.cols() == dof) {
        for (Eigen::Index d = 0; d < dof; ++d)
            for (Eigen::Index q = 0; q < n_q; ++q)
                image.G(q, d) += delta_eg((d + 1) * n_q + q);
    }
}

void GaussianProcessRegression::applyCurvatureConditioningToVariance(
    Observation& image)
{
    if (!hasCurvatureObservations() || image.R.rows() <= 0 ||
        image.R.cols() <= 0 || !sexpat_cov_func)
        return;
    const auto& state = *curvature_conditioning_;
    const Eigen::Index n_q = image.R.rows();
    const Eigen::Index dof = image.R.cols();
    if (dof != full_fit_observations_.R.cols()) return;

    EigenMatrix R_query;
    Eigen::VectorXd R_query_ind;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        image.R, R_query, R_query_ind);
    EigenMatrix K_train_query;
    evaluateCovarianceMatrix(R_matrix, R_query, R_indices, R_query_ind,
                             K_train_query, /*serial_per_rank=*/true);

    std::vector<DescriptorJet> query_jets;
    query_jets.reserve(static_cast<std::size_t>(n_q));
    for (Eigen::Index q = 0; q < n_q; ++q) {
        query_jets.push_back(evaluateSexpatDescriptorJet(
            image.R.row(q), nullptr, *sexpat_cov_func));
    }
    const Eigen::MatrixXd K_query_obs = assembleEgCurvatureCrossCovariance(
        query_jets, state.obs_jets, state.obs_kinds,
        sexpat_cov_func->getMagnSigma2());

    // Conditional cross-covariance C_0(obs, query) = K_query_obs^T - W_eg^T
    // K_train_query
    const Eigen::MatrixXd C0_obs_query =
        K_query_obs.transpose() - state.W_eg.transpose() * K_train_query;
    const Eigen::MatrixXd Z = state.llt.matrixL().solve(C0_obs_query);
    const double s2 =
        state.y_scale * state.y_scale * hssvd_variance_calibration_factor_;
    const Eigen::VectorXd reduction =
        s2 * Z.colwise().squaredNorm().transpose();

    if (image.E.rows() == 1 && image.E.cols() == n_q) {
        for (Eigen::Index q = 0; q < n_q; ++q)
            image.E(0, q) = std::max(0.0, image.E(0, q) - reduction(q));
    } else if (image.E.rows() == n_q && image.E.cols() == 1) {
        for (Eigen::Index q = 0; q < n_q; ++q)
            image.E(q, 0) = std::max(0.0, image.E(q, 0) - reduction(q));
    }
    if (image.G.rows() == n_q && image.G.cols() == dof) {
        for (Eigen::Index d = 0; d < dof; ++d)
            for (Eigen::Index q = 0; q < n_q; ++q)
                image.G(q, d) =
                    std::max(0.0, image.G(q, d) - reduction((d + 1) * n_q + q));
    }
}

bool GaussianProcessRegression::applyCurvatureConditioningToHessianVector(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector) const
{
    if (!hasCurvatureObservations()) return true;
    if (R.rows() != 1 || direction.size() != R.cols() || !sexpat_cov_func)
        return false;
    const auto& state = *curvature_conditioning_;
    const auto& train_R = full_fit_observations_.R;
    const Eigen::Index dof = R.cols();

    // Term 1: y_scale * H_kernel(X_train, delta_alpha_eg; R) * direction.
    auto primitive = std::make_shared<SexpatCF>(*sexpat_cov_func);
    primitive->clearDistanceCache();
    Sexpat op(std::move(primitive));
    Eigen::VectorXd eg_term;
    if (!op.meanHessianVector(train_R, state.y_scale * state.delta_alpha_eg,
                              R.row(0).transpose(), direction, eg_term) ||
        eg_term.size() != dof || !eg_term.allFinite())
        return false;

    // Term 2: y_scale * Cov(H(R)*direction, obs) * gamma.
    const DescriptorJet query_jet =
        evaluateSexpatDescriptorJet(R, &direction, *sexpat_cov_func);
    const Eigen::MatrixXd K_hvp_obs = assembleCurvatureCovariance(
        {query_jet}, {CurvatureObservationKind::HvpVector}, state.obs_jets,
        state.obs_kinds, sexpat_cov_func->getMagnSigma2());
    hessian_vector.noalias() += eg_term;
    hessian_vector.noalias() += state.y_scale * (K_hvp_obs * state.gamma);
    return hessian_vector.allFinite();
}

bool GaussianProcessRegression::applyCurvatureConditioningToHessianMatrix(
    const Coord& R, Eigen::MatrixXd& hessian) const
{
    if (!hasCurvatureObservations()) return true;
    const Eigen::Index dof = R.cols();
    if (R.rows() != 1 || hessian.rows() != dof || hessian.cols() != dof ||
        !sexpat_cov_func)
        return false;
    const auto& state = *curvature_conditioning_;
    const auto& train_R = full_fit_observations_.R;

    // Term 1: direct structured matrix assembly for delta_alpha_eg.
    auto primitive = std::make_shared<SexpatCF>(*sexpat_cov_func);
    primitive->clearDistanceCache();
    auto op = std::make_shared<Sexpat>(std::move(primitive));
    Eigen::MatrixXd eg_mat;
    auto mat_fn = makeKernelMeanHessianMatrix(
        op, train_R, state.y_scale * state.delta_alpha_eg);
    if (!mat_fn ||
        mat_fn(R.row(0).transpose(), eg_mat) !=
            KernelOperator::MeanHessianStatus::Computed ||
        eg_mat.rows() != dof || eg_mat.cols() != dof)
        return false;
    hessian += eg_mat;

    // Term 2: column-wise HVP cross covariance against curvature observations.
    const double sf2 = sexpat_cov_func->getMagnSigma2();
    for (Eigen::Index j = 0; j < dof; ++j) {
        const Eigen::VectorXd ej = Eigen::VectorXd::Unit(dof, j);
        const DescriptorJet qj =
            evaluateSexpatDescriptorJet(R, &ej, *sexpat_cov_func);
        const Eigen::MatrixXd K_hvp_obs = assembleCurvatureCovariance(
            {qj}, {CurvatureObservationKind::HvpVector}, state.obs_jets,
            state.obs_kinds, sf2);
        hessian.col(j).noalias() += state.y_scale * (K_hvp_obs * state.gamma);
    }
    hessian = 0.5 * (hessian + hessian.transpose()).eval();
    return hessian.allFinite();
}

double GaussianProcessRegression::calculateDirectionalCurvatureVariance(
    const Coord& R, const Eigen::VectorXd& direction)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (!curvatureConditioningSupported()) return nan;
    const auto& train_R = full_fit_observations_.R;
    const Eigen::Index n_train = train_R.rows();
    const Eigen::Index dof = train_R.cols();
    if (n_train <= 0 || dof <= 0 || R.rows() != 1 || R.cols() != dof ||
        !R.allFinite() || direction.size() != dof || !direction.allFinite() ||
        R_matrix.rows() != n_train * (dof + 1))
        return nan;

    const double sf2 = sexpat_cov_func->getMagnSigma2();
    const DescriptorJet target_jet =
        evaluateSexpatDescriptorJet(R, &direction, *sexpat_cov_func);
    std::vector<DescriptorJet> train_jets;
    if (hasCurvatureObservations()) {
        train_jets = curvature_conditioning_->train_eg_jets;
    } else {
        train_jets.reserve(static_cast<std::size_t>(n_train));
        for (Eigen::Index i = 0; i < n_train; ++i) {
            train_jets.push_back(evaluateSexpatDescriptorJet(
                train_R.row(i), nullptr, *sexpat_cov_func));
        }
    }

    const std::vector<DescriptorJet> target_jets = {target_jet};
    const std::vector<CurvatureObservationKind> target_kinds = {
        CurvatureObservationKind::ScalarCurvature};
    const Eigen::MatrixXd K_eg_t = assembleEgCurvatureCrossCovariance(
        train_jets, target_jets, target_kinds, sf2);
    Eigen::MatrixXd W_t;
    if (!solveBaseCovarianceColumns(K_eg_t, W_t)) return nan;

    const double prior_var = covCurvatureCurvature(target_jet, target_jet, sf2);
    double norm_var = prior_var - (K_eg_t.col(0).dot(W_t.col(0)));
    if (hasCurvatureObservations()) {
        const auto& state = *curvature_conditioning_;
        const Eigen::MatrixXd K_obs_t = assembleCurvatureCovariance(
            state.obs_jets, state.obs_kinds, target_jets, target_kinds, sf2);
        const Eigen::VectorXd c0 =
            K_obs_t.col(0) - state.W_eg.transpose() * K_eg_t.col(0);
        const Eigen::VectorXd z = state.llt.matrixL().solve(c0);
        norm_var -= z.squaredNorm();
    }
    if (!std::isfinite(norm_var)) return nan;
    const double physical_var = norm_var * outputVarianceScaleSquared();
    return std::max(0.0, physical_var);
}

bool GaussianProcessRegression::calculateHvpPosteriorCovariance(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::MatrixXd& covariance_out)
{
    covariance_out.resize(0, 0);
    if (!curvatureConditioningSupported()) return false;
    const auto& train_R = full_fit_observations_.R;
    const Eigen::Index n_train = train_R.rows();
    const Eigen::Index dof = train_R.cols();
    if (n_train <= 0 || dof <= 0 || R.rows() != 1 || R.cols() != dof ||
        !R.allFinite() || direction.size() != dof || !direction.allFinite() ||
        R_matrix.rows() != n_train * (dof + 1))
        return false;

    const double sf2 = sexpat_cov_func->getMagnSigma2();
    const DescriptorJet target_jet =
        evaluateSexpatDescriptorJet(R, &direction, *sexpat_cov_func);
    std::vector<DescriptorJet> train_jets;
    if (hasCurvatureObservations()) {
        train_jets = curvature_conditioning_->train_eg_jets;
    } else {
        train_jets.reserve(static_cast<std::size_t>(n_train));
        for (Eigen::Index i = 0; i < n_train; ++i) {
            train_jets.push_back(evaluateSexpatDescriptorJet(
                train_R.row(i), nullptr, *sexpat_cov_func));
        }
    }

    const std::vector<DescriptorJet> target_jets = {target_jet};
    const std::vector<CurvatureObservationKind> target_kinds = {
        CurvatureObservationKind::HvpVector};
    const Eigen::MatrixXd K_eg_t = assembleEgCurvatureCrossCovariance(
        train_jets, target_jets, target_kinds, sf2);
    Eigen::MatrixXd W_t;
    if (!solveBaseCovarianceColumns(K_eg_t, W_t)) return false;

    Eigen::MatrixXd cov =
        covHvpHvp(target_jet, target_jet, sf2) - K_eg_t.transpose() * W_t;
    if (hasCurvatureObservations()) {
        const auto& state = *curvature_conditioning_;
        const Eigen::MatrixXd K_obs_t = assembleCurvatureCovariance(
            state.obs_jets, state.obs_kinds, target_jets, target_kinds, sf2);
        const Eigen::MatrixXd C0 = K_obs_t - state.W_eg.transpose() * K_eg_t;
        const Eigen::MatrixXd Z = state.llt.matrixL().solve(C0);
        cov.noalias() -= Z.transpose() * Z;
    }
    cov = 0.5 * (cov + cov.transpose()).eval();
    cov *= outputVarianceScaleSquared();
    if (!cov.allFinite()) return false;
    covariance_out = std::move(cov);
    return true;
}

bool GaussianProcessRegression::scoreCurvatureLookaheadCandidates(
    const Coord& target_R, const Eigen::MatrixXd& target_directions,
    CurvatureObservationKind target_kind, const Coord& candidates,
    double candidate_noise_variance,
    std::vector<CurvatureAcquisitionScore>& scores_out, double curvature_weight,
    double gradient_weight)
{
    scores_out.clear();
    if (!curvatureConditioningSupported()) return false;

    const auto& train_R = full_fit_observations_.R;
    const Eigen::Index n_train = train_R.rows();
    const Eigen::Index dof = train_R.cols();
    const Eigen::Index n_dirs = target_directions.cols();
    const Eigen::Index n_cand = candidates.rows();
    if (n_train <= 0 || dof <= 0 || target_R.rows() != 1 ||
        target_R.cols() != dof || !target_R.allFinite() ||
        target_directions.rows() != dof || n_dirs <= 0 ||
        !target_directions.allFinite() || candidates.cols() != dof ||
        n_cand <= 0 || !candidates.allFinite() ||
        !std::isfinite(candidate_noise_variance) ||
        candidate_noise_variance < 0.0 || !std::isfinite(curvature_weight) ||
        curvature_weight < 0.0 || !std::isfinite(gradient_weight) ||
        gradient_weight < 0.0 || R_matrix.rows() != n_train * (dof + 1))
        return false;

    const double sf2 = sexpat_cov_func->getMagnSigma2();
    const double s2 = outputVarianceScaleSquared();
    const double noise_norm =
        physicalToTrainingNoiseVariance(candidate_noise_variance);
    const bool has_curv_obs = hasCurvatureObservations();

    // Precompute training descriptor jets once.
    std::vector<DescriptorJet> train_jets;
    if (has_curv_obs) {
        train_jets = curvature_conditioning_->train_eg_jets;
    } else {
        train_jets.reserve(static_cast<std::size_t>(n_train));
        for (Eigen::Index i = 0; i < n_train; ++i) {
            train_jets.push_back(evaluateSexpatDescriptorJet(
                train_R.row(i), nullptr, *sexpat_cov_func));
        }
    }

    // Build target curvature jets and base posterior projection ONCE.
    std::vector<DescriptorJet> target_jets;
    std::vector<CurvatureObservationKind> target_kinds;
    target_jets.reserve(static_cast<std::size_t>(n_dirs));
    target_kinds.reserve(static_cast<std::size_t>(n_dirs));
    for (Eigen::Index k = 0; k < n_dirs; ++k) {
        const Eigen::VectorXd dir = target_directions.col(k);
        target_jets.push_back(
            evaluateSexpatDescriptorJet(target_R, &dir, *sexpat_cov_func));
        target_kinds.push_back(target_kind);
    }

    const Eigen::MatrixXd K_eg_T = assembleEgCurvatureCrossCovariance(
        train_jets, target_jets, target_kinds, sf2);
    Eigen::MatrixXd W_T;
    if (!solveBaseCovarianceColumns(K_eg_T, W_T)) return false;

    const Eigen::MatrixXd K_T_T = assembleCurvatureCovariance(
        target_jets, target_kinds, target_jets, target_kinds, sf2);
    Eigen::MatrixXd Sigma_T = K_T_T - K_eg_T.transpose() * W_T;
    Eigen::MatrixXd Z_T;
    if (has_curv_obs) {
        const auto& state = *curvature_conditioning_;
        const Eigen::MatrixXd K_obs_T = assembleCurvatureCovariance(
            state.obs_jets, state.obs_kinds, target_jets, target_kinds, sf2);
        const Eigen::MatrixXd C0_obs_T =
            K_obs_T - state.W_eg.transpose() * K_eg_T;
        Z_T = state.llt.matrixL().solve(C0_obs_T);
        Sigma_T.noalias() -= Z_T.transpose() * Z_T;
    }
    const double target_curv_var_norm = std::max(0.0, Sigma_T.trace());

    // Optional target gradient block (for joint NeST-BO gradient + curvature).
    const bool include_gradient = gradient_weight > 0.0;
    EigenMatrix target_rows;
    Eigen::VectorXd target_indices;
    EigenMatrix K_eg_Gt;
    Eigen::MatrixXd W_Gt;
    Eigen::MatrixXd Z_Gt;
    double target_grad_var_norm = 0.0;
    aux::AuxiliaryFunctionality aux_fn;
    if (include_gradient) {
        aux_fn.assembleMatrixOfRepetitiveCoordinates(target_R, target_rows,
                                                     target_indices);
        EigenMatrix K_eg_target_full, K_target_prior;
        evaluateCovarianceMatrix(R_matrix, target_rows, R_indices,
                                 target_indices, K_eg_target_full, true);
        evaluateCovarianceMatrix(target_rows, target_rows, target_indices,
                                 target_indices, K_target_prior, true);
        K_eg_Gt = K_eg_target_full.rightCols(dof);
        if (!solveBaseCovarianceColumns(K_eg_Gt, W_Gt)) return false;
        Eigen::MatrixXd Sigma_Gt = K_target_prior.bottomRightCorner(dof, dof) -
                                   K_eg_Gt.transpose() * W_Gt;
        if (has_curv_obs) {
            const auto& state = *curvature_conditioning_;
            const DescriptorJet target_eg_jet = evaluateSexpatDescriptorJet(
                target_R, nullptr, *sexpat_cov_func);
            const Eigen::MatrixXd K_target_obs =
                assembleEgCurvatureCrossCovariance(
                    {target_eg_jet}, state.obs_jets, state.obs_kinds, sf2);
            const Eigen::MatrixXd C0_obs_Gt =
                K_target_obs.bottomRows(dof).transpose() -
                state.W_eg.transpose() * K_eg_Gt;
            Z_Gt = state.llt.matrixL().solve(C0_obs_Gt);
            Sigma_Gt.noalias() -= Z_Gt.transpose() * Z_Gt;
        }
        target_grad_var_norm = std::max(0.0, Sigma_Gt.trace());
    }

    scores_out.resize(static_cast<std::size_t>(n_cand));
    for (Eigen::Index m = 0; m < n_cand; ++m) {
        Coord cand_R(1, dof);
        cand_R.row(0) = candidates.row(m);

        EigenMatrix cand_rows;
        Eigen::VectorXd cand_indices;
        aux_fn.assembleMatrixOfRepetitiveCoordinates(cand_R, cand_rows,
                                                     cand_indices);
        EigenMatrix K_eg_cand, K_cand_prior;
        evaluateCovarianceMatrix(R_matrix, cand_rows, R_indices, cand_indices,
                                 K_eg_cand, true);
        evaluateCovarianceMatrix(cand_rows, cand_rows, cand_indices,
                                 cand_indices, K_cand_prior, true);

        Eigen::MatrixXd W_cand;
        if (!solveBaseCovarianceColumns(K_eg_cand, W_cand)) return false;
        Eigen::MatrixXd Sigma_cand =
            K_cand_prior - K_eg_cand.transpose() * W_cand;

        const DescriptorJet cand_jet =
            evaluateSexpatDescriptorJet(cand_R, nullptr, *sexpat_cov_func);
        const Eigen::MatrixXd K_cand_T = assembleEgCurvatureCrossCovariance(
            {cand_jet}, target_jets, target_kinds, sf2);
        Eigen::MatrixXd Sigma_T_cand =
            K_cand_T.transpose() - W_T.transpose() * K_eg_cand;

        Eigen::MatrixXd Z_cand;
        if (has_curv_obs) {
            const auto& state = *curvature_conditioning_;
            const Eigen::MatrixXd K_cand_obs =
                assembleEgCurvatureCrossCovariance({cand_jet}, state.obs_jets,
                                                   state.obs_kinds, sf2);
            const Eigen::MatrixXd C0_obs_cand =
                K_cand_obs.transpose() - state.W_eg.transpose() * K_eg_cand;
            Z_cand = state.llt.matrixL().solve(C0_obs_cand);
            Sigma_cand.noalias() -= Z_cand.transpose() * Z_cand;
            Sigma_T_cand.noalias() -= Z_T.transpose() * Z_cand;
        }

        const auto curv_red = jointObservationVarianceReduction(
            Sigma_cand, Sigma_T_cand, target_curv_var_norm, noise_norm);
        if (!curv_red.has_value()) return false;

        CurvatureAcquisitionScore score;
        score.curvature_variance_reduction = s2 * curv_red->variance_reduction;
        score.target_curvature_variance = s2 * target_curv_var_norm;

        if (include_gradient) {
            EigenMatrix K_target_cand;
            evaluateCovarianceMatrix(target_rows, cand_rows, target_indices,
                                     cand_indices, K_target_cand, true);
            Eigen::MatrixXd Sigma_Gt_cand =
                K_target_cand.bottomRows(dof) - W_Gt.transpose() * K_eg_cand;
            if (has_curv_obs)
                Sigma_Gt_cand.noalias() -= Z_Gt.transpose() * Z_cand;
            const auto grad_red = jointObservationVarianceReduction(
                Sigma_cand, Sigma_Gt_cand, target_grad_var_norm, noise_norm);
            if (!grad_red.has_value()) return false;
            score.gradient_variance_reduction =
                s2 * grad_red->variance_reduction;
            score.target_gradient_variance = s2 * target_grad_var_norm;
        }
        score.total_score =
            curvature_weight * score.curvature_variance_reduction +
            gradient_weight * score.gradient_variance_reduction;
        scores_out[static_cast<std::size_t>(m)] = score;
    }
    return true;
}

}  // namespace gpr
