// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "gpr_optim/DerivativeProvider.h"

namespace {

using gpr::derivatives::Matrix;
using gpr::derivatives::Vector;

constexpr double kRoundoffSafety = 64.0;

class NullWhatException final : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override
    {
        return nullptr;
    }
};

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
            gpr::derivatives::finiteDifferenceDirectionStep(position, direction,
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
    ASSERT_TRUE(
        finite_difference.hessianVector(position, tiny_direction, tiny_action));
    EXPECT_LE((tiny_action - expected * tiny_direction).stableNorm(),
              unit_tolerance * tiny_direction.stableNorm());

    const double large_scale =
        std::sqrt(std::numeric_limits<double>::max()) /
        gpr::derivatives::FiniteDifferenceOptions{}.relativeStep;
    const Vector large_direction =
        large_scale * (Vector(3) << 1.0, -2.0, 2.0).finished();
    Vector large_action;
    ASSERT_TRUE(finite_difference.hessianVector(position, large_direction,
                                                large_action));
    EXPECT_LE((large_action - expected * large_direction).stableNorm(),
              unit_tolerance * large_direction.stableNorm());

    Vector rejected = Vector::Ones(3);
    EXPECT_FALSE(
        finite_difference.hessianVector(position, Vector::Zero(3), rejected));
    EXPECT_EQ(rejected.size(), 0);

    const auto analytic = gpr::derivatives::makeAnalyticDerivativeProvider(
        [expected](const Vector&) {
            return [expected](const Vector& input, Vector& output) {
                output = expected * input;
                return true;
            };
        });
    std::string reason;
    rejected = Vector::Ones(3);
    EXPECT_FALSE(
        analytic.hessianVector(position, Vector::Zero(3), rejected, &reason));
    EXPECT_EQ(rejected.size(), 0);
    EXPECT_EQ(reason, "direction must be non-zero");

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

    const auto throwing_empty_message =
        gpr::derivatives::makeAnalyticDerivativeProvider(
            [](const Vector&) -> gpr::derivatives::HessianAction {
                throw std::runtime_error("");
            });
    hessian = Matrix::Ones(2, 2);
    reason = "stale reason";
    hessian_ok = true;
    EXPECT_NO_THROW(hessian_ok = throwing_empty_message.hessian(
                        position, hessian, &reason));
    EXPECT_FALSE(hessian_ok);
    EXPECT_EQ(hessian.size(), 0);
    EXPECT_EQ(reason, "derivative evaluation failed");

    const auto throwing_null_message =
        gpr::derivatives::makeAnalyticDerivativeProvider(
            [](const Vector&) -> gpr::derivatives::HessianAction {
                throw NullWhatException{};
            });
    hessian = Matrix::Ones(2, 2);
    reason = "stale reason";
    hessian_ok = true;
    EXPECT_NO_THROW(
        hessian_ok = throwing_null_message.hessian(position, hessian, &reason));
    EXPECT_FALSE(hessian_ok);
    EXPECT_EQ(hessian.size(), 0);
    EXPECT_EQ(reason, "derivative evaluation failed");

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

double affineCentralDifferenceHessianBound(
    const Matrix& expected, const Vector& offset, const Vector& point,
    const gpr::derivatives::FiniteDifferenceOptions& options)
{
    const double u = 0.5 * std::numeric_limits<double>::epsilon();
    const double d = static_cast<double>(expected.rows());
    const double gamma_d = (d * u) / (1.0 - d * u);
    const Matrix abs_expected = expected.cwiseAbs();
    double squared_bound = 0.0;
    for (Eigen::Index col = 0; col < point.size(); ++col) {
        const double step = gpr::derivatives::finiteDifferenceCoordinateStep(
            point, col, options);
        Vector plus = point;
        Vector minus = point;
        plus(col) += step;
        minus(col) -= step;
        const double separation = plus(col) - minus(col);
        const Vector r_plus =
            u * (expected * plus + offset).cwiseAbs() +
            (1.0 + u) * gamma_d * (abs_expected * plus.cwiseAbs());
        const Vector r_minus =
            u * (expected * minus + offset).cwiseAbs() +
            (1.0 + u) * gamma_d * (abs_expected * minus.cwiseAbs());
        const Vector col_bound =
            ((1.0 + u) * (1.0 + u) / separation) * (r_plus + r_minus) +
            ((1.0 + u) * (1.0 + u) * (1.0 + u) - 1.0) * abs_expected.col(col);
        squared_bound += col_bound.squaredNorm();
    }
    return (1.0 + 4.0 * u) * std::sqrt(squared_bound);
}

double affineCentralDifferenceActionBound(
    const Matrix& expected, const Vector& offset, const Vector& point,
    const Vector& direction,
    const gpr::derivatives::FiniteDifferenceOptions& options)
{
    const double u = 0.5 * std::numeric_limits<double>::epsilon();
    const double d = static_cast<double>(expected.rows());
    const double gamma_d = (d * u) / (1.0 - d * u);
    const Matrix abs_expected = expected.cwiseAbs();
    const double direction_norm = direction.stableNorm();
    const Vector unit = direction / direction_norm;
    const double step = gpr::derivatives::finiteDifferenceDirectionStep(
        point, direction, options);
    const Vector plus = point + step * unit;
    const Vector minus = point - step * unit;
    const double separation = (plus - minus).dot(unit);
    const Vector r_plus =
        u * (expected * plus + offset).cwiseAbs() +
        (1.0 + u) * gamma_d * (abs_expected * plus.cwiseAbs());
    const Vector r_minus =
        u * (expected * minus + offset).cwiseAbs() +
        (1.0 + u) * gamma_d * (abs_expected * minus.cwiseAbs());
    const Vector pos_round =
        u * (abs_expected * (point.cwiseAbs() + step * unit.cwiseAbs()));
    const Vector bound =
        direction_norm * (((1.0 + u) * (1.0 + u) / separation) *
                              (r_plus + r_minus + 2.0 * pos_round) +
                          ((d + 3.0) * u) * (abs_expected * unit.cwiseAbs()));
    return (1.0 + 4.0 * u) * bound.stableNorm();
}

TEST(DerivativeProvider, AffineForceStepsStayBoundedAcrossCoordinateMagnitudes)
{
    Matrix expected(2, 2);
    expected << 3.0, -0.5, -0.5, 2.0;
    const Vector offset = (Vector(2) << 0.7, -0.4).finished();
    const auto force = [expected, offset](const Vector& position,
                                          Vector& value) {
        value = -(expected * position + offset);
        return value.allFinite();
    };

    const gpr::derivatives::FiniteDifferenceOptions options;
    EXPECT_DOUBLE_EQ(options.coordinateScale, 1.0);
    EXPECT_EQ(options.coordinateScales.size(), 0);
    const auto provider =
        gpr::derivatives::makeFiniteDifferenceForceProvider(force, options);
    ASSERT_TRUE(provider);

    const Vector shape = (Vector(2) << 1.0, -0.6).finished();
    const Vector direction = (Vector(2) << 0.75, -1.25).finished();

    for (const double magnitude: {0.0, 1e-16, 1e-12, 1e-8, 1.0, 1e3}) {
        SCOPED_TRACE(magnitude);
        const Vector point = magnitude * shape;
        for (Eigen::Index col = 0; col < point.size(); ++col) {
            EXPECT_DOUBLE_EQ(
                gpr::derivatives::finiteDifferenceCoordinateStep(point, col,
                                                                 options),
                options.relativeStep * std::max(1.0, std::abs(point(col))));
        }

        Matrix hessian;
        ASSERT_TRUE(provider.hessian(point, hessian));
        const double hessian_bound = affineCentralDifferenceHessianBound(
            expected, offset, point, options);
        EXPECT_LE((hessian - expected).stableNorm(), hessian_bound);

        Vector action;
        ASSERT_TRUE(provider.hessianVector(point, direction, action));
        const double action_bound = affineCentralDifferenceActionBound(
            expected, offset, point, direction, options);
        EXPECT_LE((action - expected * direction).stableNorm(), action_bound);
    }
}

TEST(DerivativeProvider, PerCoordinateCharacteristicScalesConfigureFloor)
{
    Matrix expected(2, 2);
    expected << 3.0, -0.5, -0.5, 2.0;
    const Vector scales = (Vector(2) << 1e-8, 2.5e-8).finished();
    const Vector offset = (Vector(2) << 0.7e-8, -0.4e-8).finished();
    const auto force = [expected, offset](const Vector& position,
                                          Vector& value) {
        value = -(expected * position + offset);
        return value.allFinite();
    };

    gpr::derivatives::FiniteDifferenceOptions options;
    options.coordinateScales = scales;
    const auto provider =
        gpr::derivatives::makeFiniteDifferenceForceProvider(force, options);
    ASSERT_TRUE(provider);

    const Vector point = (Vector(2) << 1e-12, -5e-8).finished();
    const Vector direction = (Vector(2) << 0.75, -1.25).finished();
    EXPECT_DOUBLE_EQ(
        gpr::derivatives::finiteDifferenceCoordinateStep(point, 0, options),
        options.relativeStep * scales(0));
    EXPECT_DOUBLE_EQ(
        gpr::derivatives::finiteDifferenceCoordinateStep(point, 1, options),
        options.relativeStep * std::abs(point(1)));
    EXPECT_DOUBLE_EQ(gpr::derivatives::finiteDifferenceDirectionStep(
                         point, direction, options),
                     options.relativeStep /
                         ((direction / direction.stableNorm())
                              .cwiseAbs()
                              .cwiseQuotient(point.cwiseAbs().cwiseMax(scales))
                              .maxCoeff()));

    Matrix hessian;
    ASSERT_TRUE(provider.hessian(point, hessian));
    EXPECT_LE(
        (hessian - expected).stableNorm(),
        affineCentralDifferenceHessianBound(expected, offset, point, options));

    Vector action;
    ASSERT_TRUE(provider.hessianVector(point, direction, action));
    EXPECT_LE((action - expected * direction).stableNorm(),
              affineCentralDifferenceActionBound(expected, offset, point,
                                                 direction, options));

    Matrix bad_hessian = Matrix::Ones(3, 3);
    std::string reason;
    EXPECT_FALSE(provider.hessian(Vector::Ones(3), bad_hessian, &reason));
    EXPECT_EQ(bad_hessian.size(), 0);
    EXPECT_EQ(reason, "coordinateScales must match the position dimension");
    Vector bad_action = Vector::Ones(3);
    EXPECT_FALSE(provider.hessianVector(Vector::Ones(3), Vector::Ones(3),
                                        bad_action, &reason));
    EXPECT_EQ(bad_action.size(), 0);
    EXPECT_EQ(reason, "coordinateScales must match the position dimension");

    gpr::derivatives::FiniteDifferenceOptions invalid_scales;
    invalid_scales.coordinateScales = (Vector(2) << 1.0, 0.0).finished();
    EXPECT_FALSE(gpr::derivatives::makeFiniteDifferenceForceProvider(
        force, invalid_scales));
}

TEST(DerivativeProvider, DirectionStepUsesOnlyCoordinatesMovedByDirection)
{
    constexpr double small_scale = 1e-3;
    gpr::derivatives::FiniteDifferenceOptions options;
    options.coordinateScales = (Vector(2) << small_scale, 1e3).finished();
    const auto provider = gpr::derivatives::makeFiniteDifferenceForceProvider(
        [small_scale](const Vector& point, Vector& force) {
            force = Vector::Zero(2);
            force(0) = small_scale * std::sin(point(0) / small_scale);
            return true;
        },
        options);
    ASSERT_TRUE(provider);

    const Vector point = Vector::Zero(2);
    const Vector direction = Vector::Unit(2, 0);
    EXPECT_DOUBLE_EQ(gpr::derivatives::finiteDifferenceDirectionStep(
                         point, direction, options),
                     options.relativeStep * small_scale);

    Vector action;
    ASSERT_TRUE(provider.hessianVector(point, direction, action));
    EXPECT_NEAR(action(0), -1.0, 1e-11);
    EXPECT_DOUBLE_EQ(action(1), 0.0);
}

TEST(DerivativeProvider, CoordinateStepRejectsInvalidIndicesAndScales)
{
    const Vector point = Vector::Zero(2);
    gpr::derivatives::FiniteDifferenceOptions mismatched_scales;
    mismatched_scales.coordinateScales = Vector::Ones(1);

    EXPECT_THROW(gpr::derivatives::finiteDifferenceCoordinateStep(
                     point, 0, mismatched_scales),
                 std::invalid_argument);
    EXPECT_THROW(gpr::derivatives::finiteDifferenceDirectionStep(
                     Vector{}, Vector{}, mismatched_scales),
                 std::invalid_argument);
    EXPECT_THROW(gpr::derivatives::finiteDifferenceDirectionStep(
                     point, Vector::Ones(2), mismatched_scales),
                 std::invalid_argument);
    EXPECT_THROW(gpr::derivatives::coordinateCharacteristicScale(-1),
                 std::out_of_range);
    EXPECT_THROW(
        gpr::derivatives::coordinateCharacteristicScale(1, mismatched_scales),
        std::out_of_range);
    EXPECT_THROW(gpr::derivatives::finiteDifferenceCoordinateStep(point, -1),
                 std::out_of_range);
    EXPECT_THROW(gpr::derivatives::finiteDifferenceCoordinateStep(point, 2),
                 std::out_of_range);
}

TEST(DerivativeProvider, StepHelpersRejectInvalidNumericInputs)
{
    const Vector point = Vector::Zero(2);
    for (const double invalid:
         {0.0, -1.0, std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::quiet_NaN()}) {
        gpr::derivatives::FiniteDifferenceOptions options;
        options.relativeStep = invalid;
        EXPECT_THROW(
            gpr::derivatives::finiteDifferenceCoordinateStep(point, 0, options),
            std::invalid_argument);
        EXPECT_THROW(gpr::derivatives::finiteDifferenceDirectionStep(
                         point, Vector::Ones(2), options),
                     std::invalid_argument);

        options = {};
        options.coordinateScale = invalid;
        EXPECT_THROW(
            gpr::derivatives::coordinateCharacteristicScale(0, options),
            std::invalid_argument);
        EXPECT_THROW(
            gpr::derivatives::finiteDifferenceCoordinateStep(point, 0, options),
            std::invalid_argument);
        EXPECT_THROW(gpr::derivatives::finiteDifferenceDirectionStep(
                         point, Vector::Ones(2), options),
                     std::invalid_argument);

        options = {};
        options.coordinateScales = Vector::Ones(2);
        options.coordinateScales(0) = invalid;
        EXPECT_THROW(
            gpr::derivatives::coordinateCharacteristicScale(0, options),
            std::invalid_argument);
        EXPECT_THROW(
            gpr::derivatives::finiteDifferenceCoordinateStep(point, 0, options),
            std::invalid_argument);
        EXPECT_THROW(gpr::derivatives::finiteDifferenceDirectionStep(
                         point, Vector::Ones(2), options),
                     std::invalid_argument);
    }

    Vector invalid_point = point;
    invalid_point(0) = std::numeric_limits<double>::infinity();
    EXPECT_THROW(
        gpr::derivatives::finiteDifferenceCoordinateStep(invalid_point, 0),
        std::invalid_argument);
    EXPECT_THROW(gpr::derivatives::finiteDifferenceDirectionStep(
                     invalid_point, Vector::Ones(2)),
                 std::invalid_argument);
    invalid_point(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(
        gpr::derivatives::finiteDifferenceCoordinateStep(invalid_point, 0),
        std::invalid_argument);
    EXPECT_THROW(gpr::derivatives::finiteDifferenceDirectionStep(
                     invalid_point, Vector::Ones(2)),
                 std::invalid_argument);
}

TEST(DerivativeProvider, NonThrowingStepHelpersReportValidationFailures)
{
    const Vector point = Vector::Zero(2);
    const Vector direction = Vector::Ones(2);
    double result = 17.0;
    std::string reason = "stale";

    gpr::derivatives::FiniteDifferenceOptions invalid_options;
    invalid_options.coordinateScale = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(gpr::derivatives::coordinateCharacteristicScale(
        0, result, invalid_options, &reason));
    EXPECT_DOUBLE_EQ(result, 0.0);
    EXPECT_EQ(reason, "coordinateScale must be finite and positive");

    invalid_options = {};
    invalid_options.relativeStep = -1.0;
    result = 17.0;
    reason = "stale";
    EXPECT_FALSE(gpr::derivatives::finiteDifferenceCoordinateStep(
        point, 0, result, invalid_options, &reason));
    EXPECT_DOUBLE_EQ(result, 0.0);
    EXPECT_EQ(reason, "relativeStep must be finite and positive");

    Vector non_finite_point = point;
    non_finite_point(0) = std::numeric_limits<double>::infinity();
    result = 17.0;
    reason = "stale";
    EXPECT_FALSE(gpr::derivatives::finiteDifferenceCoordinateStep(
        non_finite_point, 0, result, {}, &reason));
    EXPECT_DOUBLE_EQ(result, 0.0);
    EXPECT_EQ(reason, "position must be finite");

    invalid_options = {};
    invalid_options.coordinateScales = (Vector(2) << 1.0, -1.0).finished();
    result = 17.0;
    reason = "stale";
    EXPECT_FALSE(gpr::derivatives::finiteDifferenceDirectionStep(
        point, direction, result, invalid_options, &reason));
    EXPECT_DOUBLE_EQ(result, 0.0);
    EXPECT_EQ(reason, "coordinateScales entries must be finite and positive");

    non_finite_point(0) = std::numeric_limits<double>::quiet_NaN();
    result = 17.0;
    reason = "stale";
    EXPECT_FALSE(gpr::derivatives::finiteDifferenceDirectionStep(
        non_finite_point, direction, result, {}, &reason));
    EXPECT_DOUBLE_EQ(result, 0.0);
    EXPECT_EQ(reason, "position must be finite");

    result = 0.0;
    reason = "stale";
    EXPECT_TRUE(gpr::derivatives::finiteDifferenceDirectionStep(
        point, direction, result, {}, &reason));
    EXPECT_GT(result, 0.0);
    EXPECT_TRUE(reason.empty());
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
