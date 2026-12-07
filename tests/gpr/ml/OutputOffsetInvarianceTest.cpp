// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "gpr/ml/GaussianProcessRegression.h"

namespace {

gpr::AtomsConfiguration h2Configuration()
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

// E = offset + slope * (d - 0.85), with the bond along x. A translation
// moves both atoms together, so every inverse-distance feature is unchanged
// apart from the rounding of the stored coordinates.
gpr::Observation bondObservation(const std::vector<double>& distances,
                                 double energy_offset,
                                 const Eigen::Vector3d& translation,
                                 double slope)
{
    gpr::Observation obs;
    const auto n = static_cast<Eigen::Index>(distances.size());
    obs.R.resize(n, 6);
    obs.E.resize(n, 1);
    obs.G.resize(n, 6);
    for (Eigen::Index row = 0; row < n; ++row) {
        const double distance = distances[static_cast<std::size_t>(row)];
        obs.R(row, 0) = translation(0);
        obs.R(row, 1) = translation(1);
        obs.R(row, 2) = translation(2);
        obs.R(row, 3) = translation(0) + distance;
        obs.R(row, 4) = translation(1);
        obs.R(row, 5) = translation(2);
        obs.E(row, 0) = energy_offset + slope * (distance - 0.85);
        obs.G.row(row).setZero();
        obs.G(row, 0) = -slope;
        obs.G(row, 3) = slope;
    }
    return obs;
}

struct Prediction {
    double energy = 0.0;
    Eigen::VectorXd gradient;
    double energy_variance = 0.0;
    Eigen::VectorXd gradient_variance;
    double output_mean = 0.0;
    double output_scale = 0.0;
};

Prediction fitAndPredict(const gpr::Observation& training,
                         double query_distance,
                         const Eigen::Vector3d& translation)
{
    gpr::GaussianProcessRegression model;
    gpr::InputParameters params;
    params.sigma2.value = 1e-8;
    params.jitter_sigma2.value = 0.0;
    const gpr::AtomsConfiguration cfg = h2Configuration();
    model.initialize(params, cfg);
    model.setHssvdBackend(false);
    model.setUncertaintyMode(gpr::UncertaintyMode::MAP);
    model.setUseZBLPriorMean(false);
    model.setHyperparameters(training, cfg, true, true, true);
    model.updateModelWithFullData(training);
    EXPECT_TRUE(model.isDecomposedSuccessfully());

    gpr::Observation query;
    query.R = bondObservation({query_distance}, 0.0, translation, 0.0).R;
    model.calculatePotentialDispatched(query);
    Prediction prediction;
    prediction.energy = query.E(0, 0);
    prediction.gradient = query.G.row(0).transpose();
    model.calculateVarianceDispatched(query);
    prediction.energy_variance = query.E(0, 0);
    prediction.gradient_variance = query.G.row(0).transpose();
    prediction.output_mean = model.outputMean();
    prediction.output_scale = model.outputScale();
    return prediction;
}

// A stored value of size M has an ulp of about eps*M. Centring a sample
// whose constant part is the energy offset leaves each residual accurate
// to that ulp, and a Cartesian difference is accurate to an ulp of the
// coordinate offset. The output scale is the residual spread, so a mean
// moves by a few hundred of those ulps and a force or variance, which
// scale with the output scale, moves by that relative amount.
void expectShiftInvariant(const Prediction& reference,
                          const Prediction& shifted, double energy_offset,
                          double coordinate_offset)
{
    const double eps = std::numeric_limits<double>::epsilon();
    const double residual_ulp =
        eps * std::max(1.0, std::abs(energy_offset) + coordinate_offset);
    const double sigma = std::max(reference.output_scale, residual_ulp);
    const double scale_relative = residual_ulp / sigma;
    const double mean_tol =
        256.0 * residual_ulp * std::max(1.0, std::abs(reference.energy));

    EXPECT_NEAR(shifted.output_mean, reference.output_mean + energy_offset,
                256.0 * residual_ulp);
    EXPECT_NEAR(shifted.output_scale, reference.output_scale,
                64.0 * residual_ulp);
    EXPECT_NEAR(shifted.energy, reference.energy + energy_offset, mean_tol);
    ASSERT_EQ(shifted.gradient.size(), reference.gradient.size());
    for (Eigen::Index i = 0; i < reference.gradient.size(); ++i) {
        const double grad_tol =
            256.0 * scale_relative *
                std::max(std::abs(reference.gradient(i)), sigma) +
            64.0 * residual_ulp;
        EXPECT_NEAR(shifted.gradient(i), reference.gradient(i), grad_tol);
    }
    const double variance_tol =
        256.0 * scale_relative *
            std::max(reference.energy_variance, sigma * sigma) +
        64.0 * residual_ulp * sigma;
    EXPECT_NEAR(shifted.energy_variance, reference.energy_variance,
                variance_tol);
    ASSERT_EQ(shifted.gradient_variance.size(),
              reference.gradient_variance.size());
    for (Eigen::Index i = 0; i < reference.gradient_variance.size(); ++i) {
        const double component_tol =
            256.0 * scale_relative *
                std::max(std::abs(reference.gradient_variance(i)),
                         sigma * sigma) +
            64.0 * residual_ulp * sigma;
        EXPECT_NEAR(shifted.gradient_variance(i),
                    reference.gradient_variance(i), component_tol);
    }
}

}  // namespace

TEST(OutputOffsetInvariance, PredictionsIgnoreEnergyAndCoordinateOffsets)
{
    const std::vector<double> distances = {0.6, 0.7, 0.8, 0.9, 1.0, 1.1};
    const double slope = 1.0e-3;
    const Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    const gpr::Observation base =
        bondObservation(distances, 0.0, origin, slope);
    const Prediction near_ref = fitAndPredict(base, 0.75, origin);
    const Prediction far_ref = fitAndPredict(base, 4.0, origin);
    ASSERT_GT(near_ref.output_scale, 1.0e-4);
    ASSERT_LT(near_ref.output_scale, 1.0e-3);
    ASSERT_GT(far_ref.energy_variance, 0.0);
    ASSERT_GT(near_ref.gradient.norm(), 0.0);

    for (const double offset: {1.0e4, 1.0e5, 1.0e6}) {
        SCOPED_TRACE(offset);
        const gpr::Observation shifted =
            bondObservation(distances, offset, origin, slope);
        expectShiftInvariant(near_ref, fitAndPredict(shifted, 0.75, origin),
                             offset, 0.0);
        expectShiftInvariant(far_ref, fitAndPredict(shifted, 4.0, origin),
                             offset, 0.0);
    }

    const Eigen::Vector3d translation(1.0e5, -2.5e4, 3.5e4);
    const double coordinate_offset = translation.cwiseAbs().maxCoeff();
    const gpr::Observation moved =
        bondObservation(distances, 0.0, translation, slope);
    expectShiftInvariant(near_ref, fitAndPredict(moved, 0.75, translation), 0.0,
                         coordinate_offset);
    expectShiftInvariant(far_ref, fitAndPredict(moved, 4.0, translation), 0.0,
                         coordinate_offset);
}
