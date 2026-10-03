// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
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
    constexpr double kRFFNoiseEFloor = 1e-6;
    constexpr double kRFFNoiseGFloor = 1e-4;
    // Defensive: if SCG drifted sigma2 / jitter_sigma2 to non-finite or
    // negative values, std::max(NaN, x) returns NaN under libstdc++ and
    // bakes the NaN into the BLR posterior. Substitute the floor before
    // taking max so the floor is the worst case.
    const double sigma2_safe =
        (std::isfinite(sigma2) && sigma2 >= 0.0) ? sigma2 : kRFFNoiseEFloor;
    const double jitter_safe =
        (std::isfinite(jitter_sigma2) && jitter_sigma2 >= 0.0)
            ? jitter_sigma2
            : kRFFNoiseGFloor;
    const double rff_noise_e = std::max(sigma2_safe, kRFFNoiseEFloor);
    const double rff_noise_g = std::max(jitter_safe, kRFFNoiseGFloor);
    // The random-feature regression fits the residual about the prior
    // mean (ZBL when active), exactly as the exact posterior does; the mean
    // is added back in calculatePotentialRFF. Without this the RFF model
    // could not be used under the ZBL prior mean at all.
    Observation residual = training_data;
    if (zblPriorMeanActive()) {
        for (Eigen::Index r = 0; r < residual.R.rows(); ++r) {
            double e_mean = 0.0;
            Eigen::VectorXd g_mean;
            evaluatePriorMeanTargets(residual.R.row(r).transpose(), e_mean,
                                     g_mean);
            if (residual.E.rows() > r && residual.E.cols() > 0)
                residual.E(r, 0) -= e_mean;
            if (residual.G.rows() > r && residual.G.cols() == g_mean.size())
                residual.G.row(r) -= g_mean.transpose();
        }
    }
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
}

}  // namespace gpr
