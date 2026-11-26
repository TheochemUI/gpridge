// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <chrono>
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
    const double step = gpr::derivatives::finiteDifferenceDirectionStep(
        position, (Vector(3) << 1.0, -2.0, 2.0).finished());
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

// Single-inducing-point anisotropic Gaussian well E(x) = -exp(-q(x)),
// q = (1/2) sum_i (x_i - c_i)^2 / l_i^2, with unequal lengthscales l_i. With
// w_i = (x_i - c_i) / l_i^2 the closed forms are
//   F = -grad E = -exp(-q) w,   H = exp(-q) (diag(1 / l_i^2) - w w^T).
// The off-diagonal entries -exp(-q) w_i w_j are the cross terms.
struct AnisotropicGaussianWell {
    Vector length;
    Vector center;

    [[nodiscard]] Vector weights(const Vector& x) const
    {
        return (x - center).cwiseQuotient(length.cwiseProduct(length));
    }

    [[nodiscard]] double envelope(const Vector& x) const
    {
        return std::exp(-0.5 *
                        (x - center).cwiseQuotient(length).squaredNorm());
    }

    [[nodiscard]] Vector force(const Vector& x) const
    {
        return -envelope(x) * weights(x);
    }

    [[nodiscard]] Matrix hessian(const Vector& x) const
    {
        const Vector w = weights(x);
        Matrix h = -w * w.transpose();
        h.diagonal() += length.cwiseProduct(length).cwiseInverse();
        return envelope(x) * h;
    }
};

// A priori absolute bound on || A(x, v) - H(x) v ||_2 for the centered
// directional stencil A = -(F(x + s u) - F(x - s u)) / sep * ||v||, with
// u = v / ||v||, plus and minus the representable points x +- s u and
// sep = (plus - minus) . u. Three terms are summed:
//   1. truncation, estimated by Richardson: the error of a centered stencil
//      is O(s^2), so the step 2s has 4 times the error of s and
//      ||A(s) - A(2s)|| / 3 is the leading error of A(s);
//   2. force-evaluation roundoff, eps ||F(x)|| ||v|| / s;
//   3. coordinate rounding. plus - minus is not sep u: plus_i and minus_i are
//      rounded to the grid of x_i +- s u_i, so plus - minus = sep u + r with
//      |r_i| <= (eps / 2) (|plus_i| + |minus_i| + 2 s |u_i|), the last part
//      being the rounding of the product s u_i. The stencil differences F
//      across plus - minus, so it measures H (sep u + r) / sep and the part r
//      off the direction leaks into the action. It is bounded by
//      ||H||_F ||r||_2 ||v|| / sep. The grid is set by the largest |x_i|
//      (here 0.5, spacing 1.1e-16) while a small characteristic scale on the
//      other coordinate makes s only 1e6 to 1e7 grid spacings, so the leak is
//      O(1e-8) to O(1e-7) relative and is the dominant error in that regime.
// The sum is multiplied by kMixedStencilSafety. The force is evaluated with
// one exp and a few products and quotients, at most about 4 ulp (8 u) of
// relative error per component, while term 2 assumes 2 u; the factor 4
// covers that gap and the O(s) correction to the Richardson estimate. The
// factor is not a free slack: with it the bound exceeds the observed error
// by a factor of 4 to 45 in the cases below.
constexpr double kMixedStencilSafety = 4.0;

double mixedDirectionActionTolerance(
    const Matrix& hessian, const Vector& force_at_x, const Vector& x,
    const Vector& direction, double richardson,
    const gpr::derivatives::FiniteDifferenceOptions& options)
{
    const double eps = std::numeric_limits<double>::epsilon();
    const double direction_norm = direction.stableNorm();
    const Vector unit = direction / direction_norm;
    const double step =
        gpr::derivatives::finiteDifferenceDirectionStep(x, direction, options);
    const Vector plus = x + step * unit;
    const Vector minus = x - step * unit;
    const double separation = (plus - minus).dot(unit);
    const Vector rounding =
        0.5 * eps *
        (plus.cwiseAbs() + minus.cwiseAbs() + 2.0 * step * unit.cwiseAbs());
    const double force_floor =
        eps * force_at_x.stableNorm() * direction_norm / step;
    const double coordinate_rounding = hessian.stableNorm() *
                                       rounding.stableNorm() * direction_norm /
                                       separation;
    return kMixedStencilSafety *
           (richardson + force_floor + coordinate_rounding);
}

TEST(DerivativeProvider, MixedDirectionAnisotropicHessianVectorKeepsCrossTerms)
{
    const AnisotropicGaussianWell well{
        (Vector(2) << 0.02, 0.5).finished(),
        (Vector(2) << 0.0163, -0.3).finished(),
    };
    const auto force = [well](const Vector& position, Vector& value) {
        value = well.force(position);
        return value.allFinite();
    };
    const Vector x = (Vector(2) << 3e-5, 0.5).finished();
    const Matrix hessian = well.hessian(x);
    const Vector force_at_x = well.force(x);

    // Default scales give s ~ 1e-5. Characteristic scales far below |x| on
    // the small coordinate shrink the base step to ~3e-10, which the
    // rounding floor of finiteDifferenceDirectionStep raises to ~4e-9, while
    // x_1 = 0.5 keeps its grid: the coordinate-rounding-dominated regime.
    gpr::derivatives::FiniteDifferenceOptions chart_options;
    chart_options.coordinateScales = (Vector(2) << 1e-5, 1e-5).finished();
    const gpr::derivatives::FiniteDifferenceOptions default_options;

    // Mixed-direction (1, 1), once as written (norm sqrt(2), which exercises
    // the norm rescaling of the provider) and once normalised.
    const Vector raw_direction = Vector::Ones(2);
    const Vector unit_direction = raw_direction / raw_direction.stableNorm();

    for (const auto& options: {default_options, chart_options}) {
        for (const Vector& direction: {raw_direction, unit_direction}) {
            SCOPED_TRACE(direction.norm());
            auto coarse_options = options;
            coarse_options.relativeStep *= 2.0;
            const auto fine =
                gpr::derivatives::makeFiniteDifferenceForceProvider(force,
                                                                    options);
            const auto coarse =
                gpr::derivatives::makeFiniteDifferenceForceProvider(
                    force, coarse_options);
            ASSERT_TRUE(fine);
            ASSERT_TRUE(coarse);

            Vector fine_action, coarse_action;
            ASSERT_TRUE(fine.hessianVector(x, direction, fine_action));
            ASSERT_TRUE(coarse.hessianVector(x, direction, coarse_action));
            const Vector reference = hessian * direction;
            const double richardson =
                (fine_action - coarse_action).stableNorm() / 3.0;
            const double tolerance = mixedDirectionActionTolerance(
                hessian, force_at_x, x, direction, richardson, options);
            const double error = (fine_action - reference).stableNorm();
            EXPECT_LE(error, tolerance);

            // The coarse stencil takes exactly twice the step, so the two
            // actions differ and the Richardson term estimates the error of
            // the fine stencil within an order of magnitude.
            EXPECT_DOUBLE_EQ(
                gpr::derivatives::finiteDifferenceDirectionStep(x, direction,
                                                                coarse_options),
                2.0 * gpr::derivatives::finiteDifferenceDirectionStep(
                          x, direction, options));
            EXPECT_GT(richardson, 0.0);
            EXPECT_GT(richardson, 0.1 * error);
            EXPECT_LT(richardson, 10.0 * error);

            // Dropping the cross terms changes H v by far more than the
            // tolerance, so the comparison above cannot pass without them.
            Matrix diagonal_only = Matrix::Zero(2, 2);
            diagonal_only.diagonal() = hessian.diagonal();
            const double cross_term_size =
                (hessian * direction - diagonal_only * direction).stableNorm();
            EXPECT_GT(cross_term_size, 1e3 * tolerance);
            EXPECT_GT(cross_term_size, 0.1 * reference.stableNorm());
        }
    }
}

TEST(DerivativeProvider,
     RoundoffToleranceFollowsDirectionalStepAtLargeCoordinate)
{
    Matrix expected(3, 3);
    expected << 3.0, -0.5, 0.25, -0.5, 2.0, 0.75, 0.25, 0.75, 4.0;
    const Vector offset = (Vector(3) << 0.2, -0.4, 0.1).finished();
    const Vector position = (Vector(3) << 1e4, 0.3, -0.2).finished();
    const double eps = std::numeric_limits<double>::epsilon();

    // Worst-case roundoff: the force carries a relative error eps whose sign
    // flips between the two stencil points, so the difference is off by
    // 2 eps ||F|| and the action by eps ||F|| ||v|| / h, the floor the
    // tolerance has to follow.
    const auto finite_difference =
        gpr::derivatives::makeFiniteDifferenceForceProvider(
            [=](const Vector& point, Vector& force) {
                force = -(expected * point + offset);
                force *= point(0) > position(0) ? 1.0 + eps : 1.0 - eps;
                return true;
            });
    ASSERT_TRUE(finite_difference);

    const Vector direction = (Vector(3) << 1.0, -2.0, 2.0).finished();
    const Vector force_at_position = -(expected * position + offset);
    const auto tolerance_for_step = [&](double step) {
        return kRoundoffSafety * eps * force_at_position.stableNorm() / step *
               direction.stableNorm();
    };

    Vector action;
    ASSERT_TRUE(finite_difference.hessianVector(position, direction, action));
    const double error = (action - expected * direction).stableNorm();
    const double step =
        gpr::derivatives::finiteDifferenceDirectionStep(position, direction);
    EXPECT_LE(error, tolerance_for_step(step));

    // The direction moves x_1 and x_2 by 2/3 and x_0 (|x_0| = 1e4) by 1/3, so
    // the infinity-norm step h_0 max|x_i| overstates the step actually taken
    // and the floor derived from it is too small for the observed error.
    const double infinity_norm_step =
        gpr::derivatives::FiniteDifferenceOptions{}.relativeStep *
        position.cwiseAbs().maxCoeff();
    EXPECT_GT(infinity_norm_step, 100.0 * step);
    EXPECT_GT(error, tolerance_for_step(infinity_norm_step));
}

TEST(DerivativeProvider, DirectionStepStaysRepresentableAtLargeCoordinate)
{
    Matrix hessian(2, 2);
    hessian << 1e6, 0.5, 0.5, 2.0;
    const Vector center = (Vector(2) << 1e8 + 0.5, 0.3).finished();
    const auto force = [hessian, center](const Vector& position,
                                         Vector& value) {
        value = -hessian * (position - center);
        return true;
    };
    const gpr::derivatives::FiniteDifferenceOptions options;
    auto coarse_options = options;
    coarse_options.relativeStep *= 2.0;
    const auto fine =
        gpr::derivatives::makeFiniteDifferenceForceProvider(force, options);
    const auto coarse = gpr::derivatives::makeFiniteDifferenceForceProvider(
        force, coarse_options);
    ASSERT_TRUE(fine);
    ASSERT_TRUE(coarse);

    // x_0 = 1e8 has spacing 1.5e-8, and the direction weight 1e-3 on it moves
    // x_0 by 6e-9 when the step is sized by x_1 alone: x_0 + h u_0 rounds back
    // to x_0 and the stencil measures H e_1 / u_1 instead of H v.
    const Vector x = (Vector(2) << 1e8, 1.0).finished();
    const Vector direction = (Vector(2) << 1e-3, 1.0).finished();
    const Vector unit = direction / direction.stableNorm();
    const double step =
        gpr::derivatives::finiteDifferenceDirectionStep(x, direction, options);
    const Vector plus = x + step * unit;
    const double moved = plus(0) - x(0);
    const double half_spacing = 0.5 * (std::nextafter(x(0), 2.0 * x(0)) - x(0));
    EXPECT_GT(moved, 0.0);
    EXPECT_LE(std::abs(moved - step * unit(0)), half_spacing);

    Vector fine_action, coarse_action;
    ASSERT_TRUE(fine.hessianVector(x, direction, fine_action));
    ASSERT_TRUE(coarse.hessianVector(x, direction, coarse_action));
    const Vector reference = hessian * direction;
    Vector force_at_x;
    ASSERT_TRUE(force(x, force_at_x));

    // The force is linear, so the stencil has no truncation error and the
    // Richardson term is only the difference of the two roundings. The
    // coarse stencil takes exactly twice the step and gives another action.
    EXPECT_DOUBLE_EQ(gpr::derivatives::finiteDifferenceDirectionStep(
                         x, direction, coarse_options),
                     2.0 * step);
    const double richardson = (fine_action - coarse_action).stableNorm() / 3.0;
    EXPECT_GT(richardson, 0.0);

    const double tolerance = mixedDirectionActionTolerance(
        hessian, force_at_x, x, direction, richardson, options);
    const double error = (fine_action - reference).stableNorm();
    EXPECT_LE(error, tolerance);
    // The stencil that dropped x_0 was off by 99.95 percent. The rounding of
    // x_0 is now the only leak: it moves by h u_0 = 1.8e-6 on a grid of 1.5e-8
    // and H is stiff along it, so the a priori bound is 2.5 percent.
    EXPECT_LE(error, 1e-2 * reference.stableNorm());
    EXPECT_LE(tolerance, 3e-2 * reference.stableNorm());
}

// The error model of finiteDifferenceDirectionStep is
//   E(h) = (h M)^2 + eps ||x||_2 / (2 h),
// the truncation error plus the rounding error of the displacement. The
// stencil is formed from fl(x +- h u), which differ from x +- h u by at most
// (eps / 2) |x_i| per coordinate, so the displacement 2 h u of norm 2 h has
// an error of norm at most eps ||x||_2. With
//   E'(h) = 2 h M^2 - eps ||x||_2 / (2 h^2)
// the stationary point solves 4 M^2 h^3 = eps ||x||_2, so
//   h_r = cbrt(eps ||x||_2 / (4 M^2)),
// and E''(h_r) = 6 M^2 > 0 makes it the minimum. The constants below come from
// solving E'(h) = 0 with sympy and evaluating it in exact arithmetic at the
// inputs of each test.
double directionErrorModel(double step, double inverse_scale,
                           double position_norm)
{
    return std::pow(step * inverse_scale, 2) +
           std::numeric_limits<double>::epsilon() * position_norm /
               (2.0 * step);
}

double directionErrorModelDerivative(double step, double inverse_scale,
                                     double position_norm)
{
    return 2.0 * step * inverse_scale * inverse_scale -
           std::numeric_limits<double>::epsilon() * position_norm /
               (2.0 * step * step);
}

double directionInverseScale(const Vector& x, const Vector& direction,
                             const Vector& scales)
{
    const Vector unit = direction / direction.stableNorm();
    return (unit.cwiseAbs().array() / x.cwiseAbs().cwiseMax(scales).array())
        .maxCoeff();
}

TEST(DerivativeProvider, DirectionStepIsTheMinimumOfTruncationPlusRounding)
{
    const Vector x = (Vector(2) << 1e8, 1.0).finished();
    const Vector direction = (Vector(2) << 1e-3, 1.0).finished();
    gpr::derivatives::FiniteDifferenceOptions options;
    const double step =
        gpr::derivatives::finiteDifferenceDirectionStep(x, direction, options);

    // The base step h_0 / M is 6.06e-6. The rounding term of ||x||_2 = 1e8
    // moves the step to the minimum 1.77e-3 of E.
    constexpr double optimum = 0.0017706262133821643;
    EXPECT_NEAR(step, optimum, 1e-14 * optimum);

    const double inverse_scale =
        directionInverseScale(x, direction, Vector::Ones(2));
    const double position_norm = x.stableNorm();
    const double model_at_step =
        directionErrorModel(step, inverse_scale, position_norm);
    const double model_at_optimum =
        directionErrorModel(optimum, inverse_scale, position_norm);
    EXPECT_NEAR(model_at_step / model_at_optimum, 1.0, 1e-12);
    EXPECT_LE(std::abs(directionErrorModelDerivative(step, inverse_scale,
                                                     position_norm)),
              1e-9 * 2.0 * step * inverse_scale * inverse_scale);

    // The step is proportional to relativeStep, so the stencils at h and 2 h
    // of a Richardson comparison do differ.
    options.relativeStep *= 2.0;
    EXPECT_DOUBLE_EQ(
        gpr::derivatives::finiteDifferenceDirectionStep(x, direction, options),
        2.0 * step);
}

TEST(DerivativeProvider, DirectionStepKeepsBaseStepBelowRoundingOptimum)
{
    gpr::derivatives::FiniteDifferenceOptions options;
    options.coordinateScales = (Vector(2) << 1e-8, 2.5e-8).finished();
    const Vector x = (Vector(2) << 1e-12, -5e-8).finished();
    const Vector direction = (Vector(2) << 0.75, -1.25).finished();
    const double inverse_scale =
        directionInverseScale(x, direction, options.coordinateScales);
    const double base_step = options.relativeStep / inverse_scale;
    const double step =
        gpr::derivatives::finiteDifferenceDirectionStep(x, direction, options);

    // The minimum of E is 1.0159e-13, below the base step 1.1770e-13, so the
    // base step stands. A coefficient 2 in place of 4 under the cube root
    // gives 1.3473e-13 for x_1, a step 14.47 percent too large.
    constexpr double optimum = 1.0159263281487339e-13;
    EXPECT_NEAR(
        optimum,
        std::cbrt(std::numeric_limits<double>::epsilon() * x.stableNorm() /
                  (4.0 * inverse_scale * inverse_scale)),
        1e-14 * optimum);
    EXPECT_LT(optimum, base_step);
    EXPECT_DOUBLE_EQ(step, base_step);
    EXPECT_NEAR(step, 1.1769687871110783e-13, 1e-14 * step);

    options.relativeStep *= 2.0;
    EXPECT_DOUBLE_EQ(
        gpr::derivatives::finiteDifferenceDirectionStep(x, direction, options),
        2.0 * step);
}

TEST(DerivativeProvider, DirectionStepIsContinuousInTheDirectionWeights)
{
    const double root_epsilon =
        std::sqrt(std::numeric_limits<double>::epsilon());
    const gpr::derivatives::FiniteDifferenceOptions options;
    for (const Vector& x: {(Vector(2) << 1e8, 1.0).finished(),
                           (Vector(2) << 1.1, 1.0).finished()}) {
        SCOPED_TRACE(x(0));
        const auto step_for = [&](double weight) {
            return gpr::derivatives::finiteDifferenceDirectionStep(
                x, (Vector(2) << weight, 1.0).finished(), options);
        };
        // The weight of x_0 in the direction crosses sqrt(epsilon), where a
        // per-component floor jumped, and falls to zero. The weight moves M
        // only through the normalisation, so the step is constant to rounding
        // and bounded by its value at weight zero.
        const double at_zero = step_for(0.0);
        ASSERT_TRUE(std::isfinite(at_zero));
        EXPECT_GT(at_zero, 0.0);
        for (const double weight:
             {1e-300, 1e-30, 1e-20, 1e-12, 1e-9, root_epsilon * (1.0 - 1e-6),
              root_epsilon, root_epsilon * (1.0 + 1e-6), 1e-6, 1e-4}) {
            SCOPED_TRACE(weight);
            EXPECT_NEAR(step_for(weight), at_zero, 1e-6 * at_zero);
        }
        EXPECT_NEAR(step_for(root_epsilon * (1.0 - 1e-6)),
                    step_for(root_epsilon * (1.0 + 1e-6)), 1e-12 * at_zero);
    }
}

// Three-atom Lennard-Jones cluster of the derivative-provider how-to, with
// sigma = epsilon = 1 and the force and energy Hessian written by hand.
constexpr int kClusterAtoms = 3;

double clusterPairCoefficient(double r2)
{
    const double s6 = std::pow(1.0 / r2, 3);
    return 24.0 * (2.0 * s6 * s6 - s6) / r2;
}

bool clusterForce(const Vector& x, Vector& f)
{
    f = Vector::Zero(x.size());
    for (int i = 0; i < kClusterAtoms; ++i)
        for (int j = i + 1; j < kClusterAtoms; ++j) {
            const Eigen::Vector3d d = x.segment<3>(3 * i) - x.segment<3>(3 * j);
            f.segment<3>(3 * i) += clusterPairCoefficient(d.squaredNorm()) * d;
            f.segment<3>(3 * j) -= clusterPairCoefficient(d.squaredNorm()) * d;
        }
    return true;
}

Matrix clusterEnergyHessian(const Vector& x)
{
    Matrix hessian = Matrix::Zero(x.size(), x.size());
    for (int i = 0; i < kClusterAtoms; ++i)
        for (int j = i + 1; j < kClusterAtoms; ++j) {
            const Eigen::Vector3d d = x.segment<3>(3 * i) - x.segment<3>(3 * j);
            const double r2 = d.squaredNorm();
            const double s6 = std::pow(1.0 / r2, 3);
            const double radial_second =
                (672.0 * s6 * s6 - 192.0 * s6) / (r2 * r2);
            const Eigen::Matrix3d block =
                -clusterPairCoefficient(r2) * Eigen::Matrix3d::Identity() +
                radial_second * d * d.transpose();
            hessian.block<3, 3>(3 * i, 3 * i) += block;
            hessian.block<3, 3>(3 * j, 3 * j) += block;
            hessian.block<3, 3>(3 * i, 3 * j) -= block;
            hessian.block<3, 3>(3 * j, 3 * i) -= block;
        }
    return hessian;
}

TEST(DerivativeProvider, ClusterProductStaysAccurateForSmallDirectionComponent)
{
    Vector x(9);
    x << 0.0, 0.0, 0.0, 1.1, 0.0, 0.1, 0.5, 1.0, -0.1;
    const Matrix hessian = clusterEnergyHessian(x);
    const auto differenced =
        gpr::derivatives::makeFiniteDifferenceForceProvider(clusterForce);
    ASSERT_TRUE(differenced);

    // The direction of the how-to with the component on x_3 = 1.1 reduced from
    // 0.3 to 5e-8. A step that divides the rounding term of x_3 by that weight
    // grows about 300 times and the product loses its accuracy.
    for (const double small_component: {0.3, 5e-8, 0.0}) {
        SCOPED_TRACE(small_component);
        Vector direction(9);
        direction << 1.0, -2.0, 0.5, small_component, 0.7, -1.0, 0.0, 1.0, 2.0;
        const Vector reference = hessian * direction;
        Vector action;
        ASSERT_TRUE(differenced.hessianVector(x, direction, action));
        EXPECT_LE((action - reference).norm() / reference.norm(), 1e-7);
    }
}

TEST(DerivativeProvider, DirectionStepValidatesCoordinateScalesOncePerCall)
{
    constexpr Eigen::Index dimension = 1 << 14;
    gpr::derivatives::FiniteDifferenceOptions options;
    options.coordinateScales = Vector::Constant(dimension, 2.0);
    const Vector position = Vector::Constant(dimension, 0.5);
    const Vector direction = Vector::Ones(dimension);

    const auto fastest = [](const auto& work) {
        double best = std::numeric_limits<double>::infinity();
        for (int repeat = 0; repeat < 7; ++repeat) {
            const auto start = std::chrono::steady_clock::now();
            work();
            const std::chrono::duration<double> elapsed =
                std::chrono::steady_clock::now() - start;
            best = std::min(best, elapsed.count());
        }
        return best;
    };
    volatile double sink = 0.0;
    // One validation of the scales is one pass over them; the call may make a
    // small constant number of passes, not one per coordinate.
    const double one_pass = fastest([&] {
        sink = sink + (options.coordinateScales.allFinite() &&
                       (options.coordinateScales.array() > 0.0).all());
    });
    const double call = fastest([&] {
        sink = sink + gpr::derivatives::finiteDifferenceDirectionStep(
                          position, direction, options);
    });
    EXPECT_LT(call, 256.0 * one_pass)
        << "a call costs " << call / one_pass << " validation passes";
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

    const Vector point = (Vector(2) << 1e-12, -3e-8).finished();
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
