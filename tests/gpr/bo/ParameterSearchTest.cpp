// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <vector>

#include "gpr/bo/ExpectedImprovement.h"
#include "gpr/bo/ParameterSearch.h"
#include "gpr/bo/ScalarGaussianProcess.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/potentials/TersoffPotential.h"

namespace {

gpr::bo::ParameterSearchConfig quadraticConfig(
    gpr::bo::ParameterAcquisition acquisition)
{
    gpr::bo::ParameterSearchConfig config;
    config.initial_evaluations = 8;
    config.acquisition_evaluations = 18;
    config.candidate_count = 128;
    config.length_scale = 0.25;
    config.stop_loss = 1e-8;
    config.acquisition = acquisition;
    return config;
}

double quadratic(const Eigen::VectorXd& theta)
{
    const double dx = theta[0] - 0.3;
    const double dy = theta[1] - 0.7;
    return dx * dx + dy * dy;
}

}  // namespace

TEST(ExpectedImprovement, MatchesTheMaximizerAtEqualMean)
{
    const double score = gpr::bo::expectedImprovementScore(0.0, 0.0, 1.0);
    EXPECT_NEAR(score, 1.0 / std::sqrt(2.0 * M_PI), 1e-12);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::expectedImprovementScore(0.2, -0.4, 0.5),
                     gpr::bo::expectedImprovementScore(0.2, -0.4, 0.5));
    EXPECT_DOUBLE_EQ(gpr::bo::expectedImprovementForMinimum(1.0, 0.25, 0.5),
                     gpr::bo::expectedImprovementScore(-1.0, -0.25, 0.5));
    EXPECT_DOUBLE_EQ(gpr::bo::expectedImprovementScore(0.0, 0.0, 0.0), 0.0);
}

TEST(ScalarGaussianProcess, InterpolatesNoiselessObservations)
{
    Eigen::MatrixXd inputs(2, 1);
    inputs << 0.0, 1.0;
    Eigen::VectorXd outputs(2);
    outputs << 0.0, 1.0;
    gpr::bo::ScalarGaussianProcess process;
    process.setLengthScales(Eigen::VectorXd::Constant(1, 1.0));
    process.setSignalVariance(1.0);
    process.setNoiseVariance(1e-12);
    process.setObservations(inputs, outputs);
    ASSERT_TRUE(process.fit());

    double mean = 0.0;
    double deviation = 0.0;
    Eigen::VectorXd query(1);
    query << 0.0;
    process.predict(query, mean, deviation);
    EXPECT_NEAR(mean, 0.0, 1e-6);
    EXPECT_LT(deviation, 1e-4);
    query << 1.0;
    process.predict(query, mean, deviation);
    EXPECT_NEAR(mean, 1.0, 1e-6);
}

TEST(ParameterSearch, RecoversAQuadraticWithExpectedImprovement)
{
    const std::vector<gpr::bo::ParameterBound> bounds = {
        {0.0, 1.0, false},
        {0.0, 1.0, false},
    };
    const gpr::bo::ParameterSearchResult result = gpr::bo::minimize(
        quadratic, bounds,
        quadraticConfig(gpr::bo::ParameterAcquisition::ExpectedImprovement));
    EXPECT_NEAR(result.parameters[0], 0.3, 0.02);
    EXPECT_NEAR(result.parameters[1], 0.7, 0.02);
    EXPECT_LT(result.loss, 1e-3);
}

TEST(ParameterSearch, RecoversAQuadraticWithLowerConfidenceBound)
{
    const std::vector<gpr::bo::ParameterBound> bounds = {
        {0.0, 1.0, false},
        {0.0, 1.0, false},
    };
    const gpr::bo::ParameterSearchResult result = gpr::bo::minimize(
        quadratic, bounds,
        quadraticConfig(gpr::bo::ParameterAcquisition::LowerConfidenceBound));
    EXPECT_NEAR(result.parameters[0], 0.3, 0.05);
    EXPECT_NEAR(result.parameters[1], 0.7, 0.05);
}

TEST(ParameterSearch, RecoversMunetohSiliconOxygenPairScales)
{
    using gpr::potentials::munetohTersoffParameters;
    using gpr::potentials::TersoffAtoms;
    using gpr::potentials::TersoffElement;
    using gpr::potentials::tersoffEnergy;
    using gpr::potentials::tersoffForces;

    const auto reference = munetohTersoffParameters();
    std::vector<TersoffAtoms> geometries;
    for (double distance: {1.45, 1.60, 1.75, 1.90}) {
        TersoffAtoms atoms;
        atoms.elements = {TersoffElement::Silicon, TersoffElement::Oxygen};
        atoms.positions = {0.0, 0.0, 0.0, distance, 0.0, 0.0};
        geometries.push_back(atoms);
    }
    std::vector<double> reference_energy;
    std::vector<std::vector<double>> reference_forces;
    for (const TersoffAtoms& atoms: geometries) {
        reference_energy.push_back(tersoffEnergy(reference, atoms));
        reference_forces.push_back(tersoffForces(reference, atoms));
    }

    auto loss = [&](const Eigen::VectorXd& theta) {
        auto parameters = reference;
        parameters.silicon_oxygen.A = theta[0];
        parameters.silicon_oxygen.lambda1 = theta[1];
        double total = 0.0;
        for (std::size_t i = 0; i < geometries.size(); ++i) {
            const double energy = tersoffEnergy(parameters, geometries[i]);
            const double energy_error = energy - reference_energy[i];
            total += energy_error * energy_error;
            const std::vector<double> forces =
                tersoffForces(parameters, geometries[i]);
            for (std::size_t c = 0; c < forces.size(); ++c) {
                const double force_error = forces[c] - reference_forces[i][c];
                total += force_error * force_error;
            }
        }
        return total;
    };

    gpr::bo::ParameterSearchConfig config;
    config.initial_evaluations = 8;
    config.acquisition_evaluations = 24;
    config.candidate_count = 160;
    config.length_scale = 0.30;
    config.stop_loss = 1e-6;
    const std::vector<gpr::bo::ParameterBound> bounds = {
        {400.0, 8000.0, true},
        {1.5, 6.0, false},
    };
    const gpr::bo::ParameterSearchResult result =
        gpr::bo::minimize(loss, bounds, config);
    EXPECT_NEAR(result.parameters[0], reference.silicon_oxygen.A,
                0.01 * reference.silicon_oxygen.A);
    EXPECT_NEAR(result.parameters[1], reference.silicon_oxygen.lambda1,
                0.01 * reference.silicon_oxygen.lambda1);
}
