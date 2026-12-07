// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Random Fourier Feature predict-mean path. Three small methods on
// GaussianProcessRegression that delegate to the underlying RFFModel.

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../GaussianProcessRegression.h"
#include "../PhaseTimers.h"
#include "../RFFModel.h"

namespace gpr {

void GaussianProcessRegression::buildRFFModel(const Observation& training_data,
                                              int D_rff)
{
    // Layered RFF predict: build the random-feature model on the
    // SCG-trained kernel hyperparameters. Per-fit cost O(N D D_rff +
    // D_rff^3), per-predict cost O(D_rff D) -- constant in N. The
    // LAPLACE_SLICE arm's INLA-Delta variance is unchanged; only the
    // predict-mean cost path is replaced. Caller is expected to call
    // this after optimize() so magnSigma2 / lengthScale are set, and
    // before the first calculatePotentialRFF.
    // ChemGP-tuned BLR noise: noise_e = 1e-6, noise_g = 1e-4 (per
    // crates/chemgp-core/src/predict.rs build_pred_model defaults).
    // The C++ GPR's sigma2 / jitter_sigma2 are tuned for the exact-GP
    // Cholesky (typically sigma2 ~ 1e-7, jitter ~ 1e-6) which is too
    // tight for the RFF BLR -- the Bayesian posterior mean overfits
    // the random features and produces noisy gradient predictions
    // that the dimer's curvature finite-difference step turns into
    // NaN. Floor the noise at the ChemGP-validated values; if the
    // GP's own noise estimate is larger (rare), use that.
    // Defensive: if SCG drifted sigma2 / jitter_sigma2 to non-finite or
    // negative values, std::max(NaN, x) returns NaN under libstdc++ and
    // bakes the NaN into the BLR posterior. Substitute the floor before
    // taking max so the floor is the worst case. The floors live in
    // rffObservationNoise so the automatic selector uses the same ones.
    // The random-feature regression fits the residual about the prior
    // mean (ZBL, Morse, or the secant), exactly as the exact posterior
    // does. setHyperparameters stores the squared-exponential magnitude
    // in standardized coordinates (1 when it also refreshes the constant
    // kernel), so a fixed count uses the same standardized residual as
    // automatic selection. calculatePotentialRFF puts y_mean_, y_scale_,
    // and the physical prior back; calculateVarianceRFF multiplies by
    // y_scale_^2. Training on the physical residual with that kernel
    // leaves the predictive variance short by y_scale_^2.
    double rff_noise_e = 0.0;
    double rff_noise_g = 0.0;
    const Observation residual =
        rffStandardizedResidual(training_data, rff_noise_e, rff_noise_g);
    rff_standardized_targets_ = true;
    rff_model_.build(*sexpat_cov_func, atoms_config, residual, D_rff,
                     rff_noise_e, rff_noise_g);
    PhaseTimers::notePeak("rff_build");
    rff_features_ = D_rff;
}

void GaussianProcessRegression::calculatePotentialRFF(Observation& image1)
{
    // Pass-through: RFFModel writes the predict mean (energy +
    // gradient) into image1.E / image1.G via Bayesian linear
    // regression in the random-feature space. Bumps the GP's call
    // counter to keep diagnostic parity with the exact-GP predict.
    rff_model_.calculatePotential(image1);
    if (rff_standardized_targets_) rffUnstandardizePrediction(image1);
    addPriorMeanToObservation(image1);
    ++num_of_potential_calls;
}

void GaussianProcessRegression::calculateVarianceRFF(Observation& image1)
{
    // RFFModel writes the latent feature variance z^T A^{-1} z. The
    // LAPLACE_SLICE arm does not call this: its variance stays on
    // calculateVarianceLaplaceDelta. The replace arm reports this
    // variance, then applies the same likelihood convention as the
    // exact path.
    rff_model_.calculateVariance(image1);
    if (rff_standardized_targets_) {
        const double scale =
            (std::isfinite(y_scale_) && y_scale_ > 0.0) ? y_scale_ : 1.0;
        const double scale_sq = scale * scale;
        if (scale_sq != 1.0) {
            if (image1.E.size() > 0) image1.E *= scale_sq;
            if (image1.G.size() > 0) image1.G *= scale_sq;
        }
    }
    // z^T A^{-1} z is the latent feature posterior. Predictive is the
    // exact-path convention: add the likelihood variance of a new
    // observation, in physical units. The joint feature covariance stays
    // latent, so a marginal and that diagonal differ by this nugget.
    if (variance_convention_ != VarianceConvention::Predictive) return;
    const Eigen::Index n = image1.R.rows();
    const Eigen::Index d = image1.R.cols();
    if (n <= 0 || d <= 0 || lik_gaussian == nullptr) return;
    if (image1.E.rows() != 1 || image1.E.cols() != n || image1.G.rows() != n ||
        image1.G.cols() != d) {
        throw std::logic_error(
            "RFF predictive variance: observation layout is not the "
            "feature-model layout");
    }
    EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        image1.R, rows, indices);
    Eigen::VectorXd noise = likelihoodDiagonal(rows);
    const double scale2 = outputVarianceScaleSquared();
    if (noise.size() != n * (d + 1) || !std::isfinite(scale2) ||
        !(scale2 > 0.0)) {
        throw std::runtime_error(
            "RFF predictive variance needs a likelihood diagonal");
    }
    noise *= scale2;
    if (!noise.allFinite() || (noise.array() < 0.0).any()) {
        throw std::runtime_error("RFF predictive observation noise is invalid");
    }
    for (Eigen::Index i = 0; i < n; ++i) {
        image1.E(0, i) += noise(i);
        for (Eigen::Index channel = 0; channel < d; ++channel)
            image1.G(i, channel) += noise(n + channel * n + i);
    }
}

}  // namespace gpr
