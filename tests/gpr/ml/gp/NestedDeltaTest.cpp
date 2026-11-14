// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <random>

#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/gp/NestedDelta.h"

namespace {

Eigen::MatrixXd gradKernel(const Eigen::MatrixXd& positions, double length,
                           double magnitude)
{
    const int images = static_cast<int>(positions.rows());
    const int dof = static_cast<int>(positions.cols());
    const int channels = dof + 1;
    const int n = images * channels;
    const double inv_length2 = 1.0 / (length * length);
    Eigen::MatrixXd kernel = Eigen::MatrixXd::Zero(n, n);
    auto index = [&](int image, int channel) {
        return image * channels + channel;
    };
    for (int i = 0; i < images; ++i) {
        for (int j = 0; j < images; ++j) {
            const Eigen::VectorXd difference =
                positions.row(i) - positions.row(j);
            const double base =
                magnitude * std::exp(-0.5 * inv_length2 * difference.squaredNorm());
            kernel(index(i, 0), index(j, 0)) = base;
            for (int a = 0; a < dof; ++a) {
                const double slope = inv_length2 * difference(a) * base;
                kernel(index(i, 0), index(j, 1 + a)) = slope;
                kernel(index(i, 1 + a), index(j, 0)) = -slope;
            }
            for (int a = 0; a < dof; ++a) {
                for (int b = 0; b < dof; ++b) {
                    const double curve =
                        base * inv_length2 *
                        ((a == b ? 1.0 : 0.0) -
                         inv_length2 * difference(a) * difference(b));
                    kernel(index(i, 1 + a), index(j, 1 + b)) = curve;
                }
            }
        }
    }
    kernel.diagonal().array() += 1e-2;
    return 0.5 * (kernel + kernel.transpose());
}

gpr::AtomsConfiguration threeAtomConfiguration()
{
    gpr::AtomsConfiguration configuration;
    configuration.atoms_mov.positions.resize(1, 9);
    configuration.atoms_mov.positions << 0.0, 0.0, 0.0, 1.1, 0.2, 0.0, 0.3, 1.4,
        0.5;
    configuration.atoms_mov.type.resize(1, 3);
    configuration.atoms_mov.type << 0, 0, 1;
    configuration.atomicNrs.resize(1, 3);
    configuration.atomicNrs.setConstant(1);
    configuration.atoms_froz_active.positions.resize(1, 6);
    configuration.atoms_froz_active.positions << 2.4, -0.3, 0.9, -1.2, 1.0, 1.6;
    configuration.atoms_froz_active.type.resize(1, 2);
    configuration.atoms_froz_active.type << 2, 2;
    configuration.pairtype.resize(3, 3);
    configuration.pairtype << 0, 1, 2, 1, 3, 4, 2, 4, 5;
    configuration.n_pt = 6;
    return configuration;
}

void configureModel(gpr::GaussianProcessRegression& model,
                    const gpr::AtomsConfiguration& configuration, double length)
{
    gpr::InputParameters parameters;
    parameters.report_level.value = 0;
    model.initialize(parameters, configuration);
    model.setDisableOutputNormalization(true);
    model.setHssvdBackend(false);
    model.setUseZBLPriorMean(false);
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    model.setParameters(setup);
    model.getLikGaussian().setSigma2(1.0e-4);
    model.getConstantCovarianceFunction().setConstSigma2(0.0);
    auto& kernel = model.getSexpAtCovarianceFunction();
    kernel.getLengthScaleRef().resize(1, configuration.n_pt);
    kernel.getLengthScaleRef().setConstant(length);
    kernel.setMagnSigma2(0.8);
    kernel.setConfInfo(configuration);
}

gpr::Observation chainObservation(const gpr::AtomsConfiguration& configuration,
                                 int images, double spacing, unsigned seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, 0.01);
    gpr::Observation observation;
    observation.R.resize(images, 9);
    observation.E.resize(1, images);
    observation.G.resize(images, 9);
    for (int image = 0; image < images; ++image) {
        observation.R.row(image) = configuration.atoms_mov.positions.row(0);
        observation.R(image, 0) += spacing * image;
        for (int coordinate = 1; coordinate < 9; ++coordinate)
            observation.R(image, coordinate) += noise(rng);
        observation.E(0, image) = 0.1 * image;
        observation.G.row(image).setConstant(0.01 * (image + 1));
    }
    return observation;
}

}  // namespace

TEST(NestedDelta, DifferenceUpdateMatchesDenseSolve)
{
    Eigen::MatrixXd positions(6, 2);
    for (int image = 0; image < 6; ++image) {
        positions(image, 0) = 0.4 * image;
        positions(image, 1) = 0.1 * image * image;
    }
    Eigen::MatrixXd moved = positions;
    moved(2, 0) += 0.15;
    moved(4, 1) -= 0.2;
    const Eigen::MatrixXd old_kernel = gradKernel(positions, 0.8, 1.4);
    const Eigen::MatrixXd new_kernel = gradKernel(moved, 0.8, 1.4);
    Eigen::LLT<Eigen::MatrixXd> old_factor(old_kernel);
    ASSERT_EQ(old_factor.info(), Eigen::Success);
    Eigen::MatrixXd lower = old_factor.matrixL();
    const int channels = 3;
    std::vector<int> rows;
    for (int image: {2, 4})
        for (int channel = 0; channel < channels; ++channel)
            rows.push_back(image * channels + channel);
    ASSERT_TRUE(gpr::nested::differenceUpdateLower(lower, old_kernel, new_kernel,
                                                   rows));
    Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(new_kernel.rows(), -0.5, 1.2);
    const Eigen::VectorXd dense =
        Eigen::LLT<Eigen::MatrixXd>(new_kernel).solve(rhs);
    const Eigen::VectorXd updated =
        lower.triangularView<Eigen::Lower>().transpose().solve(
            lower.triangularView<Eigen::Lower>().solve(rhs));
    EXPECT_LE((updated - dense).norm(), 1e-12 * (1.0 + dense.norm()));
    EXPECT_LE(gpr::nested::factorColumnResidual(lower, new_kernel), 1e-8);
}

TEST(NestedDelta, BandedCorrectionMatchesDenseSolve)
{
    Eigen::MatrixXd positions(8, 1);
    for (int image = 0; image < 8; ++image) positions(image, 0) = 4.0 * image;
    const Eigen::MatrixXd kernel = gradKernel(positions, 0.15, 1.0);
    EXPECT_GE(gpr::nested::blockBandMass(kernel, 2, 1), 1.0 - 1e-12);
    Eigen::VectorXd rhs = Eigen::VectorXd::Random(kernel.rows());
    const auto banded =
        gpr::nested::solveBandedCorrected(kernel, rhs, 2, 1, 1e-10);
    ASSERT_TRUE(banded.converged);
    const Eigen::VectorXd dense = Eigen::LLT<Eigen::MatrixXd>(kernel).solve(rhs);
    EXPECT_LE((banded.x - dense).norm(), 1e-10 * (1.0 + dense.norm()));
}

TEST(NestedDelta, DriftAndPerturbationMatchFullRecompute)
{
    Eigen::MatrixXd positions(5, 2);
    for (int image = 0; image < 5; ++image) {
        positions(image, 0) = 0.3 * image;
        positions(image, 1) = 0.05 * image;
    }
    const double length = 0.7;
    const Eigen::MatrixXd kernel = gradKernel(positions, length, 1.0);
    const double dlength = 1e-6;
    const Eigen::MatrixXd shifted = gradKernel(positions, length + dlength, 1.0);
    const Eigen::MatrixXd derivative = (shifted - kernel) / dlength;
    const Eigen::VectorXd step = Eigen::VectorXd::Constant(1, dlength);
    const Eigen::MatrixXd predicted =
        gpr::nested::perturbCovariance(kernel, {derivative}, step);
    ASSERT_EQ(predicted.rows(), kernel.rows());
    EXPECT_LE((predicted - shifted).norm(), 1e-12 * (1.0 + shifted.norm()));
    Eigen::LLT<Eigen::MatrixXd> factor(kernel);
    ASSERT_EQ(factor.info(), Eigen::Success);
    Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(kernel.rows(), 0.2, -0.4);
    const auto drift = gpr::nested::solveDrift(shifted, factor.matrixL(), rhs);
    ASSERT_TRUE(drift.converged);
    const Eigen::VectorXd dense = Eigen::LLT<Eigen::MatrixXd>(shifted).solve(rhs);
    EXPECT_LE((drift.x - dense).norm(), 1e-12 * (1.0 + dense.norm()));
}

TEST(NestedDeltaGp, CachedPathsMatchFullRecompute)
{
    const auto configuration = threeAtomConfiguration();
    gpr::Observation observation = chainObservation(configuration, 4, 0.35, 7);
    gpr::GaussianProcessRegression cached;
    gpr::GaussianProcessRegression fresh;
    configureModel(cached, configuration, 0.6);
    configureModel(fresh, configuration, 0.6);
    cached.setNestedDeltaEnabled(true);
    fresh.setNestedDeltaEnabled(false);
    cached.updateModelWithFullData(observation);
    fresh.updateModelWithFullData(observation);
    observation.R(1, 0) += 0.2;
    observation.G(1, 0) += 0.05;
    cached.updateModelWithFullData(observation);
    fresh.updateModelWithFullData(observation);
    EXPECT_EQ(fresh.nestedDeltaCounters().moved, 0u);
    EXPECT_GT(cached.nestedDeltaCounters().tiles, 0u);

    gpr::Observation query;
    query.R = observation.R.topRows(3);
    cached.calculatePotential(query);
    gpr::Observation reference;
    reference.R = query.R;
    fresh.calculatePotential(reference);
    ASSERT_EQ(query.E.size(), reference.E.size());
    const Eigen::RowVectorXd mean = query.E;
    const Eigen::MatrixXd gradient = query.G;
    EXPECT_LE((query.E - reference.E).norm(), 1e-12 * (1.0 + reference.E.norm()));
    EXPECT_LE((query.G - reference.G).norm(), 1e-12 * (1.0 + reference.G.norm()));
    cached.calculateVariance(query);
    fresh.calculateVariance(reference);
    EXPECT_LE((query.E - reference.E).norm(), 1e-12 * (1.0 + reference.E.norm()));
    EXPECT_LE((query.G - reference.G).norm(), 1e-12 * (1.0 + reference.G.norm()));

    const auto predicts = cached.nestedDeltaCounters().predict;
    gpr::Observation again;
    again.R = query.R;
    cached.calculatePotential(again);
    EXPECT_GT(cached.nestedDeltaCounters().predict, predicts);
    EXPECT_LE((again.E - mean).norm(), 0.0);
    EXPECT_LE((again.G - gradient).norm(), 0.0);
    query.R(2, 1) += 0.05;
    const auto before_partial = cached.nestedDeltaCounters().predict;
    cached.calculatePotential(query);
    EXPECT_GT(cached.nestedDeltaCounters().predict, before_partial);

    const auto identical = cached.nestedDeltaCounters().identical;
    cached.updateModelWithFullData(observation);
    EXPECT_GT(cached.nestedDeltaCounters().identical, identical);

    ASSERT_TRUE(cached.adoptBandPosteriorForDimer());
    EXPECT_GT(cached.nestedDeltaCounters().adoptions, 0u);
}

TEST(NestedDeltaGp, BandedPosteriorAgreesWithDenseSolve)
{
    const auto configuration = threeAtomConfiguration();
    gpr::Observation observation = chainObservation(configuration, 4, 5.0, 11);
    gpr::GaussianProcessRegression banded;
    gpr::GaussianProcessRegression dense;
    configureModel(banded, configuration, 0.05);
    configureModel(dense, configuration, 0.05);
    banded.setNestedDeltaEnabled(true);
    dense.setNestedDeltaEnabled(false);
    banded.updateModelWithFullData(observation);
    dense.updateModelWithFullData(observation);
    const auto mass = banded.nestedBandMass();
    const auto counters = banded.nestedDeltaCounters();
    if (1.0 - mass.stored_k1 <= 1e-12) {
        EXPECT_GT(counters.banded, 0u);
    } else {
        EXPECT_GT(counters.dense, 0u);
    }
    gpr::Observation query;
    query.R = observation.R;
    banded.calculatePotential(query);
    gpr::Observation reference;
    reference.R = query.R;
    dense.calculatePotential(reference);
    EXPECT_LE((query.E - reference.E).norm(), 1e-10 * (1.0 + reference.E.norm()));
    EXPECT_LE((query.G - reference.G).norm(), 1e-10 * (1.0 + reference.G.norm()));
    banded.calculateVariance(query);
    dense.calculateVariance(reference);
    EXPECT_LE((query.E - reference.E).norm(), 1e-10 * (1.0 + reference.E.norm()));
    EXPECT_LE((query.G - reference.G).norm(), 1e-10 * (1.0 + reference.G.norm()));
}
