// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Stein Variational Gradient Descent predict path. fitSVGDFromScratch
// builds a fresh particle posterior from a caller-owned LaplaceINLA fit;
// calculate{Potential,Variance}SVGD route the posterior through the
// uniform-particle Laplace mixture for predict and variance.

#include <Eigen/Core>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "../../covariance_functions/SexpatCF.h"
#include "../GaussianProcessRegression.h"
#include "../LaplaceINLA.h"
#include "../laplace/ScopedKernelState.h"
#include "../laplace/SteinVariational.h"
#include "LaplacePosteriorTypes.h"

namespace gpr {

bool GaussianProcessRegression::fitSVGDFromScratch(
    const LaplaceINLA& laplace, laplace::SteinVariational& out)
{
    // Initialise particles from the CCD pattern in z-space then map
    // through L_scale. theta_star + L_scale come from the caller-owned
    // LaplaceINLA fit (the dimer fits Laplace fresh once per call and
    // hands the resulting object here).
    const auto& theta_star = laplace.theta0();
    const auto& L_scale = laplace.lScale();
    if (sexpat_cov_func == nullptr || theta_star.size() == 0 ||
        L_scale.rows() == 0)
        return false;
    try {
        out.initFromCCD(theta_star, L_scale);
    } catch (const std::exception&) {
        return false;
    }

    // Capture training data + targets for the SVGD gradient oracle. The
    // oracle returns the log-posterior gradient (= -NLML gradient).
    // y_capture is moved into the closure so the lambda owns its
    // training-target snapshot for the duration of the fit -- the
    // closure outlives the local y_capture variable.
    //
    // Routing through evaluateEnergyAndGradientLocal (Eigen LLT, no
    // collectives) is mandatory: SteinVariational::fit distributes
    // particles round-robin across MPI ranks, so each grad_oracle call
    // happens on a different theta_k per rank. The distributed
    // evaluateEnergyAndGradient would call ScaLAPACK's pdpotrf as a
    // collective and either deadlock or feed mismatched matrices into
    // the same global call.
    Eigen::VectorXd y_capture = energy_and_gradient;
    const auto grad_oracle =
        [this, y_capture = std::move(y_capture)](
            const Eigen::VectorXd& theta) -> Eigen::VectorXd {
        double e_buf = 0.0;
        Eigen::VectorXd g_buf;
        EnergyAndGradient eg(e_buf, g_buf);
        evaluateEnergyAndGradientLocal(theta, R_matrix, R_indices, y_capture,
                                       eg);
        if (!std::isfinite(eg.energy) || eg.gradient.size() != theta.size() ||
            !eg.gradient.allFinite()) {
            return Eigen::VectorXd::Zero(theta.size());
        }
        // log-posterior gradient = -NLML gradient.
        return Eigen::VectorXd(-eg.gradient);
    };

    // Snapshot + restore kernel state across the SVGD fit -- the
    // gradient oracle mutates (magn, ls, sigma2) at each particle.
    laplace::ScopedKernelState guard(*sexpat_cov_func, sigma2,
                                     lik_gaussian.get());

    // RAII flip: gpr::sexpat_local_oracle_active = true for the
    // duration of the SVGD fit. Gates the OpenMP pragma in
    // SexpatCF::calculateGradOfCovMatrixWithDerivatives* so the per-pair
    // derivative kernel parallelises only on this rank-local gradient
    // compute, never inside the SCG/MAP distributed Cholesky path.
    SexpatLocalOracleScope omp_scope;

    try {
        const int t_done = out.fit(grad_oracle, svgd_config_, mpiContext());
        (void)t_done;
    } catch (const std::exception&) {
        return false;
    }
    if (!out.fitted()) return false;
    for (const auto& particle: out.particles()) {
        if (particle.size() == 0 || particle.data() == nullptr ||
            !particle.allFinite())
            return false;
    }
    return true;
}

void GaussianProcessRegression::calculatePotentialSVGD(Observation& image1)
{
    // The particle-fit oracle decomposes at other hyperparameters and
    // leaves that factor behind. Curvature for the next mixture is the
    // Hessian at the caller's theta, so rebuild that factor first.
    if (R_matrix.rows() > 0 && R_indices.size() == R_matrix.rows())
        is_decomposed_succesfully = decomposeForFittedTargets();
    // Predict using SVGD particles as a uniformly weighted mixture.
    LaplaceINLA local_laplace;
    if (!fitLaplaceFromScratch(local_laplace)) {
        Observation mean_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out, nullptr)) {
            image1.E = mean_out.E;
            image1.G = mean_out.G;
            ++num_of_potential_calls;
            return;
        }
        calculatePotential(image1);
        return;
    }
    laplace::SteinVariational local_svgd;
    if (!fitSVGDFromScratch(local_laplace, local_svgd)) {
        Observation mean_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out, nullptr)) {
            image1.E = mean_out.E;
            image1.G = mean_out.G;
            ++num_of_potential_calls;
            return;
        }
        calculatePotential(image1);
        return;
    }
    const auto& particles = local_svgd.particles();
    if (particles.empty() || R_matrix.size() == 0 ||
        energy_and_gradient.size() == 0) {
        Observation mean_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out, nullptr)) {
            image1.E = mean_out.E;
            image1.G = mean_out.G;
            ++num_of_potential_calls;
            return;
        }
        calculatePotential(image1);
        return;
    }
    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature();
    LaplacePosteriorState state;
    if (!buildUniformParticlePosteriorState(particles, signature, state)) {
        Observation mean_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out, nullptr)) {
            image1.E = mean_out.E;
            image1.G = mean_out.G;
            ++num_of_potential_calls;
            return;
        }
        calculatePotential(image1);
        return;
    }
    Observation mean_out = image1;
    if (!calculateLaplacePosteriorMoments(state, image1, mean_out, nullptr)) {
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out, nullptr)) {
            image1.E = mean_out.E;
            image1.G = mean_out.G;
            ++num_of_potential_calls;
            return;
        }
        calculatePotential(image1);
        return;
    }
    image1.E = mean_out.E;
    image1.G = mean_out.G;
    ++num_of_potential_calls;
}

void GaussianProcessRegression::calculateVarianceSVGD(Observation& image1)
{
    // Same rebuild as calculatePotentialSVGD: the particle oracle leaves
    // the factor at another theta, and this mixture needs the caller theta.
    if (R_matrix.rows() > 0 && R_indices.size() == R_matrix.rows())
        is_decomposed_succesfully = decomposeForFittedTargets();
    // Variance via the law of total variance over SVGD particles.
    LaplaceINLA local_laplace;
    if (!fitLaplaceFromScratch(local_laplace)) {
        Observation mean_out = image1;
        Observation variance_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  &variance_out)) {
            image1.E = variance_out.E;
            image1.G = variance_out.G;
            return;
        }
        calculateMapVarianceInTrainingUnits(image1);
        return;
    }
    laplace::SteinVariational local_svgd;
    if (!fitSVGDFromScratch(local_laplace, local_svgd)) {
        Observation mean_out = image1;
        Observation variance_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  &variance_out)) {
            image1.E = variance_out.E;
            image1.G = variance_out.G;
            return;
        }
        calculateMapVarianceInTrainingUnits(image1);
        return;
    }
    const auto& particles = local_svgd.particles();
    if (particles.empty() || R_matrix.size() == 0 ||
        energy_and_gradient.size() == 0) {
        Observation mean_out = image1;
        Observation variance_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  &variance_out)) {
            image1.E = variance_out.E;
            image1.G = variance_out.G;
            return;
        }
        calculateMapVarianceInTrainingUnits(image1);
        return;
    }
    const LaplacePosteriorSignature signature =
        currentLaplacePosteriorSignature();
    LaplacePosteriorState state;
    if (!buildUniformParticlePosteriorState(particles, signature, state)) {
        Observation mean_out = image1;
        Observation variance_out = image1;
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  &variance_out)) {
            image1.E = variance_out.E;
            image1.G = variance_out.G;
            return;
        }
        calculateMapVarianceInTrainingUnits(image1);
        return;
    }
    Observation mean_out = image1;
    Observation variance_out = image1;
    if (!calculateLaplacePosteriorMoments(state, image1, mean_out,
                                          &variance_out)) {
        if (usesRankOwnedMixturePosterior() &&
            calculateRankOwnedMapPosteriorMoments(image1, mean_out,
                                                  &variance_out)) {
            image1.E = variance_out.E;
            image1.G = variance_out.G;
            return;
        }
        calculateMapVarianceInTrainingUnits(image1);
        return;
    }
    image1.E = variance_out.E;
    image1.G = variance_out.G;
}

GaussianProcessRegression::MixtureMeanHessianStatus
GaussianProcessRegression::calculateSvgdMixtureMeanHessianVector(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector)
{
    hessian_vector.resize(0);
    const Eigen::Index dof = R.cols();
    if (uncertainty_mode_ != UncertaintyMode::SVGD ||
        atomic_environment_model_ || active_posterior_ ||
        sexpat_cov_func == nullptr || R.rows() != 1 ||
        direction.size() != dof || dof <= 0 || !R.allFinite() ||
        !direction.allFinite() || R_matrix.size() == 0 ||
        energy_and_gradient.size() == 0) {
        return MixtureMeanHessianStatus::NotApplicable;
    }

    // A failed fit uses the MAP mean, the same way calculatePotentialSVGD
    // does. That mean's own derivative is returned below. A built mixture
    // that cannot be contracted refuses instead of differencing it.
    {
        laplace::ScopedKernelState guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
        if (R_matrix.rows() > 0 && R_indices.size() == R_matrix.rows())
            is_decomposed_succesfully = decomposeForFittedTargets();
        LaplaceINLA local_laplace;
        laplace::SteinVariational local_svgd;
        if (fitLaplaceFromScratch(local_laplace) &&
            fitSVGDFromScratch(local_laplace, local_svgd)) {
            const auto& particles = local_svgd.particles();
            LaplacePosteriorState state;
            if (!particles.empty() &&
                buildUniformParticlePosteriorState(
                    particles, currentLaplacePosteriorSignature(), state)) {
                return contractFactorMixtureMeanHessian(state, R, direction,
                                                        hessian_vector);
            }
        }
    }
    return calculateMapFallbackMeanHessianVector(R, direction, hessian_vector);
}

}  // namespace gpr
