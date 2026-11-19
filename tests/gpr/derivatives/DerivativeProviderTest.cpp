// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "gpr/derivatives/DerivativeProvider.h"

namespace {

using gpr::derivatives::Matrix;
using gpr::derivatives::Vector;

constexpr double kRoundoffSafety = 64.0;

TEST(DerivativeProvider, AnalyticAndForceDifferenceAgree)
{
    Matrix expected(3, 3);
    expected << 3.0, -0.5, 0.25, -0.5, 2.0, 0.75, 0.25, 0.75, 4.0;
    const Vector base_offset = (Vector(3) << 0.2, -0.4, 0.1).finished();
    const gpr::derivatives::FiniteDifferenceOptions fine_options;
    gpr::derivatives::FiniteDifferenceOptions coarse_options = fine_options;
    coarse_options.relativeStep *= 2.0;
    const double eps = std::numeric_limits<double>::epsilon();

    for (const double force_scale: {1.0, 1.0 / fine_options.relativeStep}) {
        const Vector offset = force_scale * base_offset;
        const auto force_fn = [expected, offset](const Vector& point,
                                                 Vector& force) {
            force = -(expected * point + offset);
            return true;
        };
        const auto analytic = gpr::derivatives::makeAnalyticDerivativeProvider(
            [expected](const Vector&) {
                return [expected](const Vector& direction, Vector& action) {
                    action = expected * direction;
                    return true;
                };
            });
        const auto finite_difference =
            gpr::derivatives::makeFiniteDifferenceForceProvider(force_fn,
                                                                fine_options);
        const auto coarse_difference =
            gpr::derivatives::makeFiniteDifferenceForceProvider(force_fn,
                                                                coarse_options);

        ASSERT_TRUE(analytic);
        ASSERT_TRUE(finite_difference);
        ASSERT_TRUE(coarse_difference);
        const Vector position = (Vector(3) << 0.4, -1.2, 2.5).finished();
        Matrix analytic_hessian, finite_difference_hessian, coarse_hessian;
        ASSERT_TRUE(analytic.hessian(position, analytic_hessian));
        ASSERT_TRUE(
            finite_difference.hessian(position, finite_difference_hessian));
        ASSERT_TRUE(coarse_difference.hessian(position, coarse_hessian));

        Vector force_at_position;
        ASSERT_TRUE(force_fn(position, force_at_position));
        double min_step = gpr::derivatives::finiteDifferenceCoordinateStep(
            position, 0, fine_options);
        for (Eigen::Index col = 1; col < position.size(); ++col) {
            min_step = std::min(
                min_step, gpr::derivatives::finiteDifferenceCoordinateStep(
                              position, col, fine_options));
        }
        const double analytic_tolerance =
            kRoundoffSafety * eps * expected.stableNorm();
        const double hessian_richardson =
            (finite_difference_hessian - coarse_hessian).stableNorm() / 3.0;
        const double hessian_roundoff =
            eps * force_at_position.stableNorm() / min_step;
        const double hessian_tolerance =
            kRoundoffSafety * (hessian_richardson + hessian_roundoff);
        EXPECT_LE((analytic_hessian - expected).stableNorm(),
                  analytic_tolerance);
        EXPECT_LE((finite_difference_hessian - expected).stableNorm(),
                  hessian_tolerance);

        const Vector direction = (Vector(3) << -0.25, 0.5, 1.5).finished();
        Vector analytic_action, finite_difference_action, coarse_action;
        ASSERT_TRUE(
            analytic.hessianVector(position, direction, analytic_action));
        ASSERT_TRUE(finite_difference.hessianVector(position, direction,
                                                    finite_difference_action));
        ASSERT_TRUE(coarse_difference.hessianVector(position, direction,
                                                    coarse_action));
        const double direction_step =
            gpr::derivatives::finiteDifferenceDirectionStep(position,
                                                            fine_options);
        const double action_richardson =
            (finite_difference_action - coarse_action).stableNorm() / 3.0;
        const double action_roundoff =
            (eps * force_at_position.stableNorm() / direction_step) *
            direction.stableNorm();
        const double action_tolerance =
            kRoundoffSafety * (action_richardson + action_roundoff);
        EXPECT_LE((analytic_action - expected * direction).stableNorm(),
                  analytic_tolerance * direction.stableNorm());
        EXPECT_LE(
            (finite_difference_action - expected * direction).stableNorm(),
            action_tolerance);
    }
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

TEST(DerivativeProvider, ScaledDirectionNormAndZeroDirectionContract)
{
    Matrix expected(3, 3);
    expected << 3.0, -0.5, 0.25, -0.5, 2.0, 0.75, 0.25, 0.75, 4.0;
    const Vector offset = (Vector(3) << 0.2, -0.4, 0.1).finished();
    const auto finite_difference =
        gpr::derivatives::makeFiniteDifferenceForceProvider(
            [expected, offset](const Vector& position, Vector& force) {
                force = -(expected * position + offset);
                return true;
            });
    ASSERT_TRUE(finite_difference);

    const Vector position = (Vector(3) << 0.4, -1.2, 2.5).finished();
    const Vector force_at_position = -(expected * position + offset);
    const double step =
        gpr::derivatives::FiniteDifferenceOptions{}.relativeStep *
        position.cwiseAbs().maxCoeff();
    const double unit_tolerance = kRoundoffSafety *
                                  std::numeric_limits<double>::epsilon() *
                                  force_at_position.stableNorm() / step;

    const double tiny_scale = std::numeric_limits<double>::min();
    const Vector tiny_direction =
        tiny_scale * (Vector(3) << 1.0, -2.0, 2.0).finished();
    Vector tiny_action;
    EXPECT_TRUE(
        finite_difference.hessianVector(position, tiny_direction, tiny_action));
    if (tiny_action.size() == position.size()) {
        EXPECT_LE((tiny_action - expected * tiny_direction).stableNorm(),
                  unit_tolerance * tiny_direction.stableNorm());
    }

    const double large_scale =
        std::sqrt(std::numeric_limits<double>::max()) /
        gpr::derivatives::FiniteDifferenceOptions{}.relativeStep;
    const Vector large_direction =
        large_scale * (Vector(3) << 1.0, -2.0, 2.0).finished();
    Vector large_action;
    EXPECT_TRUE(finite_difference.hessianVector(position, large_direction,
                                                large_action));
    if (large_action.size() == position.size()) {
        EXPECT_LE((large_action - expected * large_direction).stableNorm(),
                  unit_tolerance * large_direction.stableNorm());
    }

    Vector rejected = Vector::Ones(3);
    EXPECT_FALSE(
        finite_difference.hessianVector(position, Vector::Zero(3), rejected));
    EXPECT_EQ(rejected.size(), 0);

    const Vector norm_overflow =
        Vector::Constant(3, std::numeric_limits<double>::max());
    rejected = Vector::Ones(3);
    EXPECT_FALSE(
        finite_difference.hessianVector(position, norm_overflow, rejected));
    EXPECT_EQ(rejected.size(), 0);

    Vector infinite_direction = Vector::Ones(3);
    infinite_direction(1) = std::numeric_limits<double>::infinity();
    rejected = Vector::Ones(3);
    EXPECT_FALSE(finite_difference.hessianVector(position, infinite_direction,
                                                 rejected));
    EXPECT_EQ(rejected.size(), 0);
}

TEST(DerivativeProvider, CatchesCallbackExceptionsAtBoundary)
{
    const Vector position = Vector::Ones(2);
    const Vector direction = (Vector(2) << 1.0, -0.5).finished();

    const auto throwing_force =
        gpr::derivatives::makeFiniteDifferenceForceProvider(
            [](const Vector&, Vector&) -> bool {
                throw std::runtime_error("scf did not converge");
            });
    ASSERT_TRUE(throwing_force);

    Matrix hessian = Matrix::Ones(2, 2);
    std::string reason;
    bool hessian_ok = true;
    EXPECT_NO_THROW(hessian_ok =
                        throwing_force.hessian(position, hessian, &reason));
    EXPECT_FALSE(hessian_ok);
    EXPECT_EQ(hessian.size(), 0);
    EXPECT_NE(reason.find("scf did not converge"), std::string::npos);

    Vector action = Vector::Ones(2);
    reason.clear();
    bool action_ok = true;
    EXPECT_NO_THROW(action_ok = throwing_force.hessianVector(
                        position, direction, action, &reason));
    EXPECT_FALSE(action_ok);
    EXPECT_EQ(action.size(), 0);
    EXPECT_NE(reason.find("scf did not converge"), std::string::npos);

    const auto throwing_prepare =
        gpr::derivatives::makeAnalyticDerivativeProvider(
            [](const Vector&) -> gpr::derivatives::HessianAction {
                throw std::domain_error("outside chart");
            });
    hessian = Matrix::Ones(2, 2);
    reason.clear();
    hessian_ok = true;
    EXPECT_NO_THROW(hessian_ok =
                        throwing_prepare.hessian(position, hessian, &reason));
    EXPECT_FALSE(hessian_ok);
    EXPECT_EQ(hessian.size(), 0);
    EXPECT_NE(reason.find("outside chart"), std::string::npos);

    const auto throwing_non_std =
        gpr::derivatives::makeAnalyticDerivativeProvider([](const Vector&) {
            return [](const Vector&, Vector&) -> bool { throw 7; };
        });
    action = Vector::Ones(2);
    reason.clear();
    action_ok = true;
    EXPECT_NO_THROW(action_ok = throwing_non_std.hessianVector(
                        position, direction, action, &reason));
    EXPECT_FALSE(action_ok);
    EXPECT_EQ(action.size(), 0);
    EXPECT_FALSE(reason.empty());

    gpr::derivatives::DerivativeProvider empty_provider;
    EXPECT_FALSE(empty_provider.hessian(position, hessian, &reason));
    EXPECT_FALSE(reason.empty());

    const auto valid_provider =
        gpr::derivatives::makeAnalyticDerivativeProvider([](const Vector&) {
            return [](const Vector& input, Vector& output) {
                output = input;
                return true;
            };
        });
    ASSERT_TRUE(
        valid_provider.hessianVector(position, direction, action, &reason));
    EXPECT_TRUE(reason.empty());
}

TEST(DerivativeProvider, SmallUnitCoordinatesUseOwnScaleWithEpsFloor)
{
    const double eps = std::numeric_limits<double>::epsilon();
    const double unit_scale = std::pow(eps, 2.0 / 3.0);
    const Vector wave = (Vector(2) << 1.0, -0.5).finished();
    const auto force = [unit_scale, wave](const Vector& position,
                                          Vector& value) {
        const double phase = wave.dot(position) / unit_scale;
        value = unit_scale * std::sin(phase) * wave;
        return value.allFinite();
    };
    const auto exact_hessian = [unit_scale, wave](const Vector& position) {
        const double phase = wave.dot(position) / unit_scale;
        return Matrix(-std::cos(phase) * (wave * wave.transpose()));
    };

    gpr::derivatives::FiniteDifferenceOptions fine_options;
    EXPECT_LE(fine_options.coordinateScale, eps);
    gpr::derivatives::FiniteDifferenceOptions coarse_options = fine_options;
    coarse_options.relativeStep *= 2.0;

    const auto fine_provider =
        gpr::derivatives::makeFiniteDifferenceForceProvider(force,
                                                            fine_options);
    const auto coarse_provider =
        gpr::derivatives::makeFiniteDifferenceForceProvider(force,
                                                            coarse_options);
    ASSERT_TRUE(fine_provider);
    ASSERT_TRUE(coarse_provider);

    const Vector direction = (Vector(2) << 0.75, 1.25).finished();
    for (const Vector& point:
         {Vector(unit_scale * (Vector(2) << 0.4, -0.7).finished()),
          Vector(unit_scale * (Vector(2) << 0.0, -0.7).finished())}) {
        Matrix fine_hessian, coarse_hessian;
        ASSERT_TRUE(fine_provider.hessian(point, fine_hessian));
        ASSERT_TRUE(coarse_provider.hessian(point, coarse_hessian));

        Vector force_at_point;
        ASSERT_TRUE(force(point, force_at_point));
        const double point_scale = point.cwiseAbs().maxCoeff();
        double min_step = fine_options.relativeStep * point_scale;
        for (Eigen::Index col = 0; col < point.size(); ++col) {
            const double coord = std::abs(point(col));
            if (coord > eps * point_scale) {
                min_step =
                    std::min(min_step, fine_options.relativeStep * coord);
            }
        }
        const double richardson =
            (fine_hessian - coarse_hessian).stableNorm() / 3.0;
        const double roundoff = eps * force_at_point.stableNorm() / min_step;
        const double tolerance = kRoundoffSafety * (richardson + roundoff);
        const Matrix expected = exact_hessian(point);
        EXPECT_LE((fine_hessian - expected).stableNorm(), tolerance);

        Vector fine_action, coarse_action;
        ASSERT_TRUE(fine_provider.hessianVector(point, direction, fine_action));
        ASSERT_TRUE(
            coarse_provider.hessianVector(point, direction, coarse_action));
        const double action_richardson =
            (fine_action - coarse_action).stableNorm() / 3.0;
        const double action_roundoff =
            eps * force_at_point.stableNorm() * direction.stableNorm() /
            (fine_options.relativeStep * point_scale);
        const double action_tolerance =
            kRoundoffSafety * (action_richardson + action_roundoff);
        EXPECT_LE((fine_action - expected * direction).stableNorm(),
                  action_tolerance);
    }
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
