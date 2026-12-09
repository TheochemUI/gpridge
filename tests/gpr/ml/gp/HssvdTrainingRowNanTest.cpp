// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The HS-SVD latent formula replaces a posterior entry only when the query
// coincides with a training geometry. A trailing NaN fails every `<`
// comparison, so an infinity-norm match used to accept that query and write
// the finite training-row variance. The Schur floor, which turns a NaN entry
// into +inf, then skipped the channel because it had been replaced.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "gpr/ml/GaussianProcessRegression.h"

namespace {

gpr::AtomsConfiguration h2Config()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type.setZero();
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs.setConstant(1);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

Eigen::RowVectorXd h2At(double distance)
{
    Eigen::RowVectorXd row(6);
    row << 0.0, 0.0, 0.0, distance, 0.0, 0.0;
    return row;
}

gpr::Observation harmonic()
{
    gpr::Observation obs;
    const std::vector<double> distances{0.6, 0.9, 1.3};
    const auto n = static_cast<Eigen::Index>(distances.size());
    obs.R.resize(n, 6);
    obs.E.resize(n, 1);
    obs.G.resize(n, 6);
    constexpr double spring = 4.0;
    constexpr double equilibrium = 0.74;
    for (Eigen::Index row = 0; row < n; ++row) {
        const double distance = distances[static_cast<std::size_t>(row)];
        obs.R.row(row) = h2At(distance);
        const double delta = distance - equilibrium;
        obs.E(row, 0) = 0.5 * spring * delta * delta;
        const double force = spring * delta;
        obs.G.row(row).setZero();
        obs.G(row, 0) = -force;
        obs.G(row, 3) = force;
    }
    return obs;
}

gpr::InputParameters finiteParameters()
{
    gpr::InputParameters params;
    params.magnSigma2.value = 1.0;
    params.sigma2.value = 1.0e-2;
    params.gp_sigma2.value = 1.0e-2;
    params.constSigma2.value = 0.0;
    params.jitter_sigma2.value = 0.0;
    params.prior_nu.value = 20.0;
    params.prior_s2.value = 1.0;
    return params;
}

double energyVariance(const gpr::Observation& query)
{
    EXPECT_GT(query.E.size(), 0);
    return query.E(0);
}

}  // namespace

TEST(HssvdTrainingGeometry, TrailingNaNIsNotTheTrainingRow)
{
    gpr::GaussianProcessRegression model;
    model.initialize(finiteParameters(), h2Config());
    model.setHssvdBackend(true);
    model.setDisableOutputNormalization(true);
    model.setUseZBLPriorMean(false);
    model.setJitterSigma2(0.0);
    model.updateModelWithFullData(harmonic());
    ASSERT_GT(model.hssvdBasisObservationCountForTesting(), 0);

    gpr::Observation trained;
    trained.R = h2At(0.9);
    model.calculateVariance(trained);
    const double training_variance = energyVariance(trained);
    ASSERT_TRUE(std::isfinite(training_variance));
    ASSERT_GT(training_variance, 0.0);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    gpr::Observation broken;
    broken.R = h2At(0.9);
    broken.R(0, 5) = nan;
    model.calculateVariance(broken);
    const double reported = energyVariance(broken);
    EXPECT_TRUE(std::isinf(reported) && reported > 0.0)
        << "trailing-NaN query variance " << reported
        << " training-row variance " << training_variance;
}
