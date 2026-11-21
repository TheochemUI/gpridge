// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gpr/covariance_functions/KernelAlgebra.h"
#include "gpr/covariance_functions/KernelOperator.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/prior/PriorAlgebra.h"

namespace {

gpr::AtomsConfiguration argonDimerConfig()
{
    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 6);
    cfg.positions << 0.0, 0.0, 0.0, 3.8, 0.0, 0.0;
    cfg.is_frozen.resize(1, 2);
    cfg.is_frozen << MOVING_ATOM, MOVING_ATOM;
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs << 18, 18;
    cfg.id.resize(1, 2);
    cfg.id << 0, 1;
    cfg.type.resize(1, 2);
    cfg.type << 0, 0;
    cfg.atoms_mov.positions = cfg.positions;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type << 0, 0;
    cfg.atoms_froz_active.type.resize(1, 0);
    cfg.atoms_froz_active.positions.resize(1, 0);
    cfg.atoms_froz_inactive.type.resize(1, 0);
    cfg.atoms_froz_inactive.positions.resize(1, 0);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype << 0;
    cfg.n_pt = 1;
    return cfg;
}

gpr::InputParameters quietGpParameters()
{
    gpr::InputParameters params;
    params.report_level.value = 0;
    params.sigma2.value = 1e-8;
    params.jitter_sigma2.value = 1e-8;
    params.magnSigma2.value = 1.0;
    params.constSigma2.value = 0.0;
    return params;
}

// Bond profile E(r) = -0.5 (r - 1.3)^2 + 0.8 (r - 1.3)^4 along x of atom 2.
gpr::Observation bondObservations()
{
    const std::vector<double> bond = {0.85, 1.02, 1.30, 1.58, 1.75};
    gpr::Observation obs;
    obs.R = Eigen::MatrixXd::Zero(5, 6);
    obs.E.resize(5, 1);
    obs.G = Eigen::MatrixXd::Zero(5, 6);
    for (Eigen::Index i = 0; i < 5; ++i) {
        const double r = bond[static_cast<std::size_t>(i)];
        const double u = r - 1.30;
        const double de_dr = -u + 3.2 * u * u * u;
        obs.R(i, 3) = r;
        obs.E(i, 0) = -0.5 * u * u + 0.8 * u * u * u * u;
        obs.G(i, 0) = -de_dr;
        obs.G(i, 3) = de_dr;
    }
    return obs;
}

Eigen::MatrixXd threePoints()
{
    Eigen::MatrixXd x(3, 2);
    x << 0.3, -0.2, -0.1, 0.4, 0.7, 0.1;
    return x;
}

constexpr double kBareEnergyPin = -0.076570586738029328;
constexpr double kBareGradientPin = 0.12872425701947737;
constexpr double kKernelEnergyPin = -0.059678320403806745;
constexpr double kKernelGradientPin = 0.25623599207593606;
// SCG stops at 1e-4 in objective and parameter displacement. This remains
// three orders tighter while allowing the last accepted step to vary with
// BLAS reduction order.
constexpr double kScgPredictionTolerance = 1e-7;

double maxAbs(const Eigen::MatrixXd& m)
{
    return m.cwiseAbs().maxCoeff();
}

}  // namespace

// operator+(PriorExpr, KernelExpr) sums onto an existing prior kernel. With
// constants 2 and 5 both groupings give 7; an overwrite would give 5.
TEST(PriorApply, KernelSummandsComposeAssociatively)
{
    const Eigen::MatrixXd x = threePoints();
    const auto two = gpr::Kernel::constant(2.0, 2);
    const auto five = gpr::Kernel::constant(5.0, 2);
    const auto nested = (gpr::Prior::zero() + two) + five;
    const auto grouped = gpr::Prior::zero() + (two + five);
    EXPECT_EQ(nested.kernel().get()->covarianceBlock(x, x, -1, -1)(0, 1), 7.0);
    EXPECT_EQ(grouped.kernel().get()->covarianceBlock(x, x, -1, -1)(0, 1), 7.0);

    // Non-constant summands: every joint block of ((p + se) + m52) + lin is
    // the sum of the three separate blocks.
    const Eigen::Vector2d lengths(0.8, 1.1);
    const auto se =
        gpr::Kernel::squaredExponential(gpr::Ard::anisotropic(lengths, 1.3));
    const auto m52 = gpr::Kernel::matern52(gpr::Ard::anisotropic(lengths, 0.7));
    const auto lin = gpr::Kernel::linear(0.4, 2);
    const auto composed = ((gpr::Prior::constantMean(-1.0) + se) + m52) + lin;
    const auto regrouped = gpr::Prior::constantMean(-1.0) + (se + (m52 + lin));
    for (Eigen::Index lc = -1; lc < 2; ++lc) {
        for (Eigen::Index rc = -1; rc < 2; ++rc) {
            const Eigen::MatrixXd expected =
                se.get()->covarianceBlock(x, x, lc, rc) +
                m52.get()->covarianceBlock(x, x, lc, rc) +
                lin.get()->covarianceBlock(x, x, lc, rc);
            const double tolerance = 4.0 *
                                     std::numeric_limits<double>::epsilon() *
                                     std::max(1.0, maxAbs(expected));
            EXPECT_LE(
                maxAbs(composed.kernel().get()->covarianceBlock(x, x, lc, rc) -
                       expected),
                tolerance)
                << "channels " << lc << ", " << rc;
            EXPECT_LE(
                maxAbs(regrouped.kernel().get()->covarianceBlock(x, x, lc, rc) -
                       expected),
                tolerance)
                << "channels " << lc << ", " << rc;
        }
    }
}

// The attached kernel is a summand of the covariance the GP assembles.
TEST(PriorApply, PriorKernelIsASummandOfTheGpCovariance)
{
    const auto cfg = argonDimerConfig();
    gpr::GaussianProcessRegression gp;
    gp.initialize(quietGpParameters(), cfg);

    const auto prior_kernel =
        gpr::Kernel::linear(0.35, 6) +
        gpr::Kernel::squaredExponential(gpr::Ard::isotropic(0.9, 0.2));
    (gpr::Prior::zero() + prior_kernel).apply(gp);
    const auto& cov = gp.getSexpAtCovarianceFunction();
    ASSERT_TRUE(cov.usesAdditiveKernel());
    ASSERT_TRUE(cov.usesFixedSummand());

    const Eigen::MatrixXd x = bondObservations().R;
    const Eigen::MatrixXd base =
        gpr::Sexpat(cov).jointEnergyGradientCovariance(x);
    const Eigen::MatrixXd summand =
        prior_kernel.get()->jointEnergyGradientCovariance(x);
    const Eigen::MatrixXd assembled =
        cov.assembledOperator()->jointEnergyGradientCovariance(x);
    ASSERT_GT(maxAbs(summand), 0.1);
    EXPECT_LE(
        maxAbs(assembled - (base + summand)),
        8.0 * std::numeric_limits<double>::epsilon() * maxAbs(base + summand));
}

// Training and prediction see the prior kernel: the linear summand changes
// the extrapolated posterior. Pins are the values this fixture produces.
TEST(PriorApply, PriorKernelChangesThePosteriorPrediction)
{
    const auto cfg = argonDimerConfig();
    const gpr::Observation obs = bondObservations();

    const auto predict = [&](const gpr::PriorExpr& prior, double& energy,
                             double& force) {
        gpr::GaussianProcessRegression gp;
        gp.initialize(quietGpParameters(), cfg);
        prior.apply(gp);
        gp.optimize(obs);
        gpr::Observation query;
        query.R = Eigen::MatrixXd::Zero(1, 6);
        query.R(0, 3) = 2.1;
        gp.calculatePotentialDispatched(query);
        energy = query.E(0, 0);
        force = query.G(0, 3);
    };

    double bare_energy = 0.0;
    double bare_gradient = 0.0;
    predict(gpr::Prior::constantMean(-0.2), bare_energy, bare_gradient);
    double energy = 0.0;
    double gradient = 0.0;
    predict(gpr::Prior::constantMean(-0.2) + gpr::Kernel::linear(0.5, 6),
            energy, gradient);

    EXPECT_GT(std::abs(energy - bare_energy), 1e-3);
    EXPECT_NEAR(bare_energy, kBareEnergyPin, kScgPredictionTolerance);
    EXPECT_NEAR(bare_gradient, kBareGradientPin, kScgPredictionTolerance);
    EXPECT_NEAR(energy, kKernelEnergyPin, kScgPredictionTolerance);
    EXPECT_NEAR(gradient, kKernelGradientPin, kScgPredictionTolerance);
}

TEST(PriorApply, RestoringOutputScaleRescalesThePriorKernel)
{
    const auto cfg = argonDimerConfig();
    gpr::GaussianProcessRegression gp;
    gp.initialize(quietGpParameters(), cfg);
    gp.setPriorKernel(gpr::Kernel::constant(10.0, 6).get());

    const Eigen::MatrixXd point = bondObservations().R.topRows(1);
    const auto priorCovariance = [&]() {
        return gp.getSexpAtCovarianceFunction()
            .fixedSummandOperator()
            ->covarianceBlock(point, point, -1, -1)(0, 0);
    };
    EXPECT_DOUBLE_EQ(priorCovariance(), 10.0);

    gp.restoreOutputTransform(0.0, 2.0, false);
    EXPECT_DOUBLE_EQ(priorCovariance(), 2.5);
}

// apply(gp) replaces the previous prior, and "off" clears it.
TEST(PriorApply, ApplyAndOffClearEarlierPriorState)
{
    const auto cfg = argonDimerConfig();
    gpr::GaussianProcessRegression gp;
    gp.initialize(quietGpParameters(), cfg);
    const auto& cov = gp.getSexpAtCovarianceFunction();

    gpr::Prior::constantMean(-9.0).apply(gp);
    ASSERT_TRUE(gp.surfacePriorMean());
    gpr::Prior::zero().apply(gp);
    EXPECT_FALSE(gp.surfacePriorMean());

    (gpr::Prior::constantMean(-9.0) + gpr::Kernel::linear(0.5, 6)).apply(gp);
    ASSERT_TRUE(gp.surfacePriorMean());
    ASSERT_TRUE(gp.priorKernel());
    ASSERT_TRUE(cov.usesAdditiveKernel());
    gpr::Prior::constantMean(-3.0).apply(gp);
    EXPECT_TRUE(gp.surfacePriorMean());
    EXPECT_FALSE(gp.priorKernel());
    EXPECT_FALSE(cov.usesFixedSummand());

    (gpr::Prior::constantMean(-9.0) + gpr::Kernel::linear(0.5, 6)).apply(gp);
    gpr::applyPriorMerge("off", gp);
    EXPECT_FALSE(gp.surfacePriorMean());
    EXPECT_FALSE(gp.priorKernel());
    EXPECT_FALSE(cov.usesAdditiveKernel());

    gpr::Prior::hierarchical(Eigen::VectorXd::Constant(1, -0.5), 0.3).apply(gp);
    ASSERT_TRUE(cov.hasHierarchicalPrior());
    gpr::applyPriorMerge("", gp);
    EXPECT_FALSE(cov.hasHierarchicalPrior());

    // Multi-model merges have no single-GP meaning and leave the state alone.
    gpr::Prior::constantMean(-3.0).apply(gp);
    for (const char* name: {"poe", "gpoe", "bcm", "rbcm"}) {
        EXPECT_THROW(gpr::applyPriorMerge(name, gp), gpr::UnsupportedPriorError)
            << name;
    }
    EXPECT_THROW(gpr::Prior::bayesianCommittee().apply(gp),
                 gpr::UnsupportedPriorError);
    EXPECT_THROW(gpr::Prior::productOfExperts().apply(gp),
                 gpr::UnsupportedPriorError);
    EXPECT_THROW(gpr::Prior::carryPosterior().apply(gp),
                 gpr::UnsupportedPriorError);
    const auto se = gpr::Kernel::squaredExponential(gpr::Ard::isotropic(1.0));
    EXPECT_THROW(gpr::Prior::multifidelity(0.5, se, se).apply(gp),
                 gpr::UnsupportedPriorError);
    for (const char* name: {"multifidelity", "multifidelity-lj",
                            "multifidelity:lj", "unknown-merge"}) {
        EXPECT_THROW(gpr::applyPriorMerge(name, gp), std::invalid_argument)
            << name;
    }
    EXPECT_TRUE(gp.surfacePriorMean());

    // The kernel input is the moving-atom Cartesian vector, 6 here.
    EXPECT_THROW((gpr::Prior::zero() + gpr::Kernel::linear(0.5, 4)).apply(gp),
                 std::invalid_argument);
    EXPECT_TRUE(gp.surfacePriorMean());
}
