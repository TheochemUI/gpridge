// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Random Fourier Feature predict-mean path. Three small methods on
// GaussianProcessRegression that delegate to the underlying RFFModel.

#include <algorithm>
#include <cmath>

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
    double rff_noise_e = 0.0;
    double rff_noise_g = 0.0;
    rffObservationNoise(rff_noise_e, rff_noise_g);
    // The random-feature regression fits the residual about the prior
    // mean (ZBL when active), exactly as the exact posterior does; the mean
    // is added back in calculatePotentialRFF. Without this the RFF model
    // could not be used under the ZBL prior mean at all. A fixed count
    // trains on physical residuals. Automatic selection uses the
    // standardized builder and sets rff_standardized_targets_.
    const Observation residual = rffResidualObservation(training_data);
    rff_standardized_targets_ = false;
    rff_model_.build(*sexpat_cov_func, atoms_config, residual, D_rff,
                     rff_noise_e, rff_noise_g);
    PhaseTimers::notePeak("rff_build");
    rff_features_ = D_rff;
    invalidateEvidencePosteriorVersion();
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
    // Pass-through: RFFModel writes the BLR predictive variance into
    // image1.E / image1.G. For the LAPLACE_SLICE + INLA-Delta arm the
    // dispatch routes variance through calculateVarianceLaplaceDelta
    // instead (calibrated hyperparameter posterior) and only uses the
    // RFF variance on the bare-GP arm. Kept for completeness so the
    // RFF path is self-contained.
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
}

}  // namespace gpr
