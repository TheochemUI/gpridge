// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <limits>

#include "gpr/derivatives/DerivativeProvider.h"

namespace {

using gpr::derivatives::Matrix;
using gpr::derivatives::Vector;

constexpr double kRoundoffSafety = 64.0;

TEST(DerivativeProvider, AnalyticAndForceDifferenceAgree)
{
    Matrix expected(3, 3);
    expected << 3.0, -0.5, 0.25, -0.5, 2.0, 0.75, 0.25, 0.75, 4.0;
    const Vector offset = (Vector(3) << 0.2, -0.4, 0.1).finished();
    const auto analytic = gpr::derivatives::makeAnalyticDerivativeProvider(
        [expected](const Vector&) {
            return [expected](const Vector& direction, Vector& action) {
                action = expected * direction;
                return true;
            };
        });
    const auto finite_difference =
        gpr::derivatives::makeFiniteDifferenceForceProvider(
            [expected, offset](const Vector& position, Vector& force) {
                force = -(expected * position + offset);
                return true;
            });

    ASSERT_TRUE(analytic);
    ASSERT_TRUE(finite_difference);
    const Vector position = (Vector(3) << 0.4, -1.2, 2.5).finished();
    Matrix analytic_hessian, finite_difference_hessian;
    ASSERT_TRUE(analytic.hessian(position, analytic_hessian));
    ASSERT_TRUE(finite_difference.hessian(position, finite_difference_hessian));

    const double relative_step =
        gpr::derivatives::FiniteDifferenceOptions{}.relativeStep;
    const double tolerance = kRoundoffSafety *
                             std::numeric_limits<double>::epsilon() *
                             std::max(1.0, expected.norm()) / relative_step;
    EXPECT_LE((analytic_hessian - expected).norm(), tolerance);
    EXPECT_LE((finite_difference_hessian - expected).norm(), tolerance);

    const Vector direction = (Vector(3) << -0.25, 0.5, 1.5).finished();
    Vector analytic_action, finite_difference_action;
    ASSERT_TRUE(analytic.hessianVector(position, direction, analytic_action));
    ASSERT_TRUE(finite_difference.hessianVector(position, direction,
                                                finite_difference_action));
    EXPECT_LE((analytic_action - expected * direction).norm(), tolerance);
    EXPECT_LE((finite_difference_action - expected * direction).norm(),
              tolerance * direction.norm());
}

TEST(DerivativeProvider, RejectsInvalidInputsAndFailedForces)
{
    const auto provider = gpr::derivatives::makeFiniteDifferenceForceProvider(
        [](const Vector& position, Vector& force) {
            if (position.maxCoeff() > 2.0) return false;
            force = -position;
            return true;
        });
    ASSERT_TRUE(provider);
    const Vector position = Vector::Ones(2);
    Vector action;
    Matrix hessian;
    EXPECT_FALSE(provider.hessianVector(position, Vector::Ones(3), action));
    EXPECT_EQ(action.size(), 0);
    Vector invalid = position;
    invalid(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(provider.hessian(invalid, hessian));
    EXPECT_EQ(hessian.size(), 0);

    gpr::derivatives::FiniteDifferenceOptions invalid_options;
    invalid_options.relativeStep = 0.0;
    EXPECT_FALSE(gpr::derivatives::makeFiniteDifferenceForceProvider(
        [](const Vector& point, Vector& force) {
            force = -point;
            return true;
        },
        invalid_options));
}

TEST(DerivativeProvider, EnzymeBridgeReportsItsStubState)
{
    EXPECT_FALSE(gpr::derivatives::kEnzymeDerivativeProviderAvailable);
    const auto provider = gpr::derivatives::makeEnzymeDerivativeProvider(
        [](const Vector& point, Vector& force) {
            force = -point;
            return true;
        });
    EXPECT_FALSE(provider);
#ifndef GPR_ENZYME_TOOLCHAIN_DETECTED
    EXPECT_FALSE(gpr::derivatives::kEnzymeToolchainDetected);
#endif
}

}  // namespace
