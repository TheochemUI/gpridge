// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file StationaryKernel.h
 * @brief Stationary scalar covariance: a radial function of a squared distance.
 *
 * The distance chooses how two parameter vectors are compared. The radial
 * function chooses the shape along that distance. A squared exponential on
 * one Euclidean metric is one pair, not the kernel type.
 */

#ifndef GPR_BO_STATIONARY_KERNEL_H_
#define GPR_BO_STATIONARY_KERNEL_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/numerics/PortableMath.h"

namespace gpr {
namespace bo {

/// Squared Euclidean distance with one length scale, or one per coordinate.
class ScaledEuclideanDistance {
public:
    explicit ScaledEuclideanDistance(Eigen::VectorXd length_scales)
        : length_scales_(std::move(length_scales))
    {
        if (length_scales_.size() == 0) {
            throw std::invalid_argument("length scales are empty");
        }
        for (Eigen::Index i = 0; i < length_scales_.size(); ++i) {
            if (!(length_scales_[i] > 0.0) ||
                !std::isfinite(length_scales_[i])) {
                throw std::invalid_argument("length scale must be positive");
            }
        }
    }

    /**
     * @brief Distance with unordered coordinates.
     *
     * A coordinate whose categorical entry is true holds a label. Two
     * rows are then zero apart on that coordinate when the labels are
     * equal and one length-scale unit apart otherwise, so the term is
     * (a != b) / l^2. That is the squared Euclidean distance of a one-hot
     * encoding up to a factor two in l^2, so a radial kernel of it stays
     * positive definite. categorical has one entry per length scale.
     */
    ScaledEuclideanDistance(Eigen::VectorXd length_scales,
                            std::vector<bool> categorical)
        : ScaledEuclideanDistance(std::move(length_scales))
    {
        categorical_ = std::move(categorical);
        if (!categorical_.empty() &&
            static_cast<Eigen::Index>(categorical_.size()) !=
                length_scales_.size()) {
            throw std::invalid_argument(
                "categorical flags do not match the length scales");
        }
    }

    /// One stored scale applies to every coordinate. Otherwise the count
    /// matches the vector.
    template <typename Left, typename Right>
    double squared(const Left& left, const Right& right) const
    {
        const Eigen::Index count = left.size();
        if (right.size() != count) {
            throw std::invalid_argument("distance operands differ");
        }
        if (length_scales_.size() != 1 && length_scales_.size() != count) {
            throw std::invalid_argument(
                "length scales do not match the vector");
        }
        double radius = 0.0;
        for (Eigen::Index dim = 0; dim < count; ++dim) {
            const double scale = length_scales_.size() == 1
                                     ? length_scales_[0]
                                     : length_scales_[dim];
            const double delta =
                !categorical_.empty() &&
                        categorical_[static_cast<std::size_t>(dim)]
                    ? (left.coeff(dim) != right.coeff(dim) ? 1.0 : 0.0)
                    : left.coeff(dim) - right.coeff(dim);
            const double scaled = delta / scale;
            radius += scaled * scaled;
        }
        return radius;
    }

    /// @brief Unordered-coordinate flags. Empty: every coordinate is
    /// ordered.
    [[nodiscard]] const std::vector<bool>& categorical() const noexcept
    {
        return categorical_;
    }

    /// @brief The stored length scales: one, or one per coordinate.
    [[nodiscard]] const Eigen::VectorXd& lengthScales() const noexcept
    {
        return length_scales_;
    }

private:
    Eigen::VectorXd length_scales_;
    std::vector<bool> categorical_;
};

/// k(r^2) = variance * exp(-r^2 / 2). The value at zero is the variance.
class SquaredExponential {
public:
    explicit SquaredExponential(double variance = 1.0) : variance_(variance)
    {
        if (!(variance_ > 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
    }

    double operator()(double squared_distance) const
    {
        return variance_ * std::exp(-0.5 * squared_distance);
    }

    /// Right-hand derivatives of operator() with respect to its argument.
    [[nodiscard]] double derivative(double squared_distance) const
    {
        return -0.5 * (*this)(squared_distance);
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
        return 0.25 * (*this)(squared_distance);
    }

    [[nodiscard]] double variance() const noexcept
    {
        return variance_;
    }

private:
    double variance_;
};

/// Matern 3/2 of the Euclidean radius, k(0) = variance.
class Matern32 {
public:
    explicit Matern32(double variance = 1.0) : variance_(variance)
    {
        if (!(variance_ > 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
    }

    double operator()(double squared_distance) const
    {
        const double radius = std::sqrt(std::max(0.0, squared_distance));
        const double scaled = std::sqrt(3.0) * radius;
        const double decay = std::exp(-scaled);
        // (1 + scaled) is Inf once the distance overflows, and Inf * 0 is NaN.
        if (decay == 0.0) return 0.0;
        return variance_ * (1.0 + scaled) * decay;
    }

    [[nodiscard]] double derivative(double squared_distance) const
    {
        requireNonnegative(squared_distance);
        return -1.5 * variance_ * std::exp(-std::sqrt(3.0 * squared_distance));
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
        requireNonnegative(squared_distance);
        if (squared_distance == 0.0) {
            return std::numeric_limits<double>::infinity();
        }
        return 0.75 * std::sqrt(3.0 / squared_distance) * variance_ *
               std::exp(-std::sqrt(3.0 * squared_distance));
    }

    [[nodiscard]] double variance() const noexcept
    {
        return variance_;
    }

private:
    void requireNonnegative(double squared_distance) const
    {
        if (!(squared_distance >= 0.0) || !std::isfinite(squared_distance)) {
            throw std::invalid_argument(
                "matern derivative needs a nonnegative squared distance");
        }
    }

    double variance_;
};

/// Matern 5/2 of the Euclidean radius, k(0) = variance.
class Matern52 {
public:
    explicit Matern52(double variance = 1.0) : variance_(variance)
    {
        if (!(variance_ > 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
    }

    double operator()(double squared_distance) const
    {
        const double radius = std::sqrt(std::max(0.0, squared_distance));
        const double root_five = std::sqrt(5.0);
        const double decay = std::exp(-root_five * radius);
        // The polynomial overflows to Inf while the exponential is already 0.
        if (decay == 0.0) return 0.0;
        const double polynomial =
            1.0 + root_five * radius + (5.0 / 3.0) * squared_distance;
        return variance_ * polynomial * decay;
    }

    /// Right-hand derivative on a nonnegative squared distance. At zero the
    /// value is the limit, not a clamp of operator().
    [[nodiscard]] double derivative(double squared_distance) const
    {
        requireNonnegative(squared_distance);
        const double radius = std::sqrt(squared_distance);
        const double root_five = std::sqrt(5.0);
        return variance_ * (-5.0 / 6.0) * (1.0 + root_five * radius) *
               std::exp(-root_five * radius);
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
        requireNonnegative(squared_distance);
        const double radius = std::sqrt(squared_distance);
        return variance_ * (25.0 / 12.0) * std::exp(-std::sqrt(5.0) * radius);
    }

    [[nodiscard]] double variance() const noexcept
    {
        return variance_;
    }

private:
    void requireNonnegative(double squared_distance) const
    {
        if (!(squared_distance >= 0.0) || !std::isfinite(squared_distance)) {
            throw std::invalid_argument(
                "matern derivative needs a nonnegative squared distance");
        }
    }

    double variance_;
};

/// @brief Rational quadratic radial function k(q) = variance * (1 + q / (2
/// alpha))^{-alpha}.
///
/// A scale mixture of squared-exponential kernels over inverse length scales
/// distributed as Gamma(alpha, alpha). Approaches SquaredExponential as
/// alpha -> infinity. Well suited to rational analytic PDE solution maps
/// A(theta)^{-1} f(theta) that exhibit multi-scale curvature near singular
/// boundaries.
class RationalQuadratic {
public:
    explicit RationalQuadratic(double variance = 1.0, double alpha = 1.0)
        : variance_(variance), alpha_(alpha)
    {
        if (!(variance_ > 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
        if (!(alpha_ > 0.0) || !std::isfinite(alpha_)) {
            throw std::invalid_argument(
                "rational quadratic alpha must be positive");
        }
    }

    double operator()(double squared_distance) const
    {
        const double q = std::max(0.0, squared_distance);
        return variance_ * std::pow(1.0 + q / (2.0 * alpha_), -alpha_);
    }

    [[nodiscard]] double derivative(double squared_distance) const
    {
        requireNonnegative(squared_distance);
        return -0.5 * variance_ *
               std::pow(1.0 + squared_distance / (2.0 * alpha_),
                        -(alpha_ + 1.0));
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
        requireNonnegative(squared_distance);
        return 0.25 * variance_ * ((alpha_ + 1.0) / alpha_) *
               std::pow(1.0 + squared_distance / (2.0 * alpha_),
                        -(alpha_ + 2.0));
    }

    [[nodiscard]] double variance() const noexcept
    {
        return variance_;
    }
    [[nodiscard]] double alpha() const noexcept
    {
        return alpha_;
    }

private:
    void requireNonnegative(double squared_distance) const
    {
        if (!(squared_distance >= 0.0) || !std::isfinite(squared_distance)) {
            throw std::invalid_argument(
                "rational quadratic derivative needs a nonnegative squared "
                "distance");
        }
    }

    double variance_;
    double alpha_;
};

/// @brief Compactly supported C^2 Wendland radial kernel (positive definite on
/// R^d, d <= 3).
///
/// k(r^2) = variance * (1 - r)_+^4 * (1 + 4 r). Yields sparse Gram matrices on
/// spatially localized grids and meshes.
class WendlandC2 {
public:
    explicit WendlandC2(double variance = 1.0) : variance_(variance)
    {
        if (!(variance_ > 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
    }

    double operator()(double squared_distance) const
    {
        const double r = std::sqrt(std::max(0.0, squared_distance));
        if (r >= 1.0) return 0.0;
        const double t = 1.0 - r;
        const double t2 = t * t;
        return variance_ * t2 * t2 * (1.0 + 4.0 * r);
    }

    [[nodiscard]] double derivative(double squared_distance) const
    {
        requireNonnegative(squared_distance);
        const double r = std::sqrt(squared_distance);
        if (r >= 1.0) return 0.0;
        const double t = 1.0 - r;
        return -10.0 * variance_ * t * t * t;
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
        requireNonnegative(squared_distance);
        if (squared_distance == 0.0) {
            return std::numeric_limits<double>::infinity();
        }
        const double r = std::sqrt(squared_distance);
        if (r >= 1.0) return 0.0;
        const double t = 1.0 - r;
        return 15.0 * variance_ * t * t / r;
    }

    [[nodiscard]] double variance() const noexcept
    {
        return variance_;
    }

private:
    void requireNonnegative(double squared_distance) const
    {
        if (!(squared_distance >= 0.0) || !std::isfinite(squared_distance)) {
            throw std::invalid_argument(
                "wendland derivative needs a nonnegative squared distance");
        }
    }

    double variance_;
};

/// @brief Compactly supported C^4 Wendland radial kernel (positive definite on
/// R^d, d <= 3).
///
/// k(r^2) = variance * (1 - r)_+^6 * (1 + 6 r + (35/3) r^2), with finite
/// first and second derivatives with respect to q = r^2 at q = 0.
class WendlandC4 {
public:
    explicit WendlandC4(double variance = 1.0) : variance_(variance)
    {
        if (!(variance_ > 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
    }

    double operator()(double squared_distance) const
    {
        const double r = std::sqrt(std::max(0.0, squared_distance));
        if (r >= 1.0) return 0.0;
        const double t = 1.0 - r;
        const double t2 = t * t;
        const double t6 = t2 * t2 * t2;
        return variance_ * t6 * (1.0 + 6.0 * r + (35.0 / 3.0) * r * r);
    }

    [[nodiscard]] double derivative(double squared_distance) const
    {
        requireNonnegative(squared_distance);
        const double r = std::sqrt(squared_distance);
        if (r >= 1.0) return 0.0;
        const double t = 1.0 - r;
        const double t2 = t * t;
        return -(28.0 / 3.0) * variance_ * t2 * t2 * t * (1.0 + 5.0 * r);
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
        requireNonnegative(squared_distance);
        const double r = std::sqrt(squared_distance);
        if (r >= 1.0) return 0.0;
        const double t = 1.0 - r;
        const double t2 = t * t;
        return 140.0 * variance_ * t2 * t2;
    }

    [[nodiscard]] double variance() const noexcept
    {
        return variance_;
    }

private:
    void requireNonnegative(double squared_distance) const
    {
        if (!(squared_distance >= 0.0) || !std::isfinite(squared_distance)) {
            throw std::invalid_argument(
                "wendland derivative needs a nonnegative squared distance");
        }
    }

    double variance_;
};

/// @brief Radial shape of a stationary kernel, selected at run time.
enum class RadialKind {
    SquaredExponential,
    Matern32,
    Matern52,
};

/**
 * @brief One of SquaredExponential, Matern32 and Matern52 behind a tag.
 *
 * It has the members of those classes, so it is a radial function of a
 * StationaryKernel whose shape is chosen by a caller at run time, as the C
 * API does.
 */
class RadialShape {
public:
    explicit RadialShape(RadialKind kind, double variance = 1.0)
        : kind_(kind), variance_(variance)
    {
        if (!(variance_ > 0.0) || !std::isfinite(variance_)) {
            throw std::invalid_argument("signal variance must be positive");
        }
        if (kind_ != RadialKind::SquaredExponential &&
            kind_ != RadialKind::Matern32 && kind_ != RadialKind::Matern52) {
            throw std::invalid_argument("radial kind is unknown");
        }
    }

    double operator()(double squared_distance) const
    {
        switch (kind_) {
            case RadialKind::Matern32:
                return Matern32(variance_)(squared_distance);
            case RadialKind::Matern52:
                return Matern52(variance_)(squared_distance);
            case RadialKind::SquaredExponential:
                break;
        }
        return SquaredExponential(variance_)(squared_distance);
    }

    /// Right-hand derivative of operator() with respect to its argument.
    [[nodiscard]] double derivative(double squared_distance) const
    {
        switch (kind_) {
            case RadialKind::Matern32:
                return Matern32(variance_).derivative(squared_distance);
            case RadialKind::Matern52:
                return Matern52(variance_).derivative(squared_distance);
            case RadialKind::SquaredExponential:
                break;
        }
        return SquaredExponential(variance_).derivative(squared_distance);
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
        switch (kind_) {
            case RadialKind::Matern32:
                return Matern32(variance_).secondDerivative(squared_distance);
            case RadialKind::Matern52:
                return Matern52(variance_).secondDerivative(squared_distance);
            case RadialKind::SquaredExponential:
                break;
        }
        return SquaredExponential(variance_).secondDerivative(squared_distance);
    }

    [[nodiscard]] double variance() const noexcept
    {
        return variance_;
    }

    [[nodiscard]] RadialKind kind() const noexcept
    {
        return kind_;
    }

private:
    RadialKind kind_;
    double variance_;
};

namespace detail {

inline void requireIntegralBounds(double lower, double upper,
                                  double lengthscale)
{
    if (!std::isfinite(lower) || !std::isfinite(upper) || lower > upper) {
        throw std::invalid_argument("kernel integral bounds are invalid");
    }
    if (!(lengthscale > 0.0) || !std::isfinite(lengthscale)) {
        throw std::invalid_argument(
            "kernel integral length scale must be positive");
    }
}

inline double stableErfDifference(double lower, double upper,
                                  double interval_width)
{
    if (lower <= 0.0 && upper >= 0.0) {
        return numerics::erf(upper) + numerics::erf(-lower);
    }
    const double near = lower > 0.0 ? lower : -upper;
    const double width = interval_width;
    const double far = near + width;
    if (width * (2.0 * near + width) < std::log(2.0)) {
        constexpr long double nodes[] = {
            0.0950125098376374401853193L, 0.281603550779258913230461L,
            0.458016777657227386342420L,  0.617876244402643748446672L,
            0.755404408355003033895101L,  0.865631202387831743880468L,
            0.944575023073232576077988L,  0.989400934991649932596154L,
        };
        constexpr long double weights[] = {
            0.189450610455068496285397L,  0.182603415044923588866764L,
            0.169156519395002538189312L,  0.149595988816576732081501L,
            0.124628971255533872052476L,  0.0951585116824927848099251L,
            0.0622535239386478928628438L, 0.0271524594117540948517806L,
        };
        const long double midpoint =
            static_cast<long double>(near) + 0.5L * width;
        const long double half_width = 0.5L * width;
        long double integral = 0.0L;
        for (std::size_t index = 0; index < std::size(nodes); ++index) {
            const long double offset = half_width * nodes[index];
            integral += weights[index] *
                        (std::exp(-2.0L * midpoint * offset - offset * offset) +
                         std::exp(2.0L * midpoint * offset - offset * offset));
        }
        integral *= half_width;
        return static_cast<double>(2.0L / std::sqrt(std::acos(-1.0L)) *
                                   std::exp(-midpoint * midpoint) * integral);
    }
    return numerics::erfc(near) - numerics::erfc(far);
}

inline double matern32Primitive(double value)
{
    const double scaled = std::sqrt(3.0) * std::abs(value);
    const double threshold =
        std::pow(51840.0 * std::numeric_limits<double>::epsilon(), 1.0 / 8.0);
    double primitive = 0.0;
    if (scaled < threshold) {
        const double polynomial =
            1.0 +
            scaled * scaled *
                (-1.0 / 6.0 +
                 scaled *
                     (1.0 / 12.0 +
                      scaled *
                          (-1.0 / 40.0 +
                           scaled * (1.0 / 180.0 +
                                     scaled * (-1.0 / 1008.0 +
                                               scaled * (1.0 / 6720.0))))));
        primitive = scaled * polynomial;
    } else {
        primitive = -scaled - (2.0 + scaled) * std::expm1(-scaled);
        // (2 + scaled) collapses onto scaled past 2^54, and +Inf is NaN.
        // The limit of this branch, before dividing by sqrt(3), is 2.
        if (!std::isfinite(primitive) || !(primitive > 0.0)) {
            primitive = 2.0;
        }
    }
    return std::copysign(primitive / std::sqrt(3.0), value);
}

inline double matern52Primitive(double value)
{
    const double scaled = std::sqrt(5.0) * std::abs(value);
    const double threshold =
        std::pow(31104.0 * std::numeric_limits<double>::epsilon(), 1.0 / 8.0);
    double primitive = 0.0;
    if (scaled < threshold) {
        const double scaled2 = scaled * scaled;
        const double polynomial =
            3.0 +
            scaled2 *
                (-1.0 / 6.0 +
                 scaled2 *
                     (1.0 / 40.0 +
                      scaled *
                          (-1.0 / 90.0 +
                           scaled * (1.0 / 336.0 +
                                     scaled * (-1.0 / 1680.0 +
                                               scaled * (1.0 / 10368.0))))));
        primitive = scaled * polynomial;
    } else {
        primitive =
            -(5.0 * scaled + scaled * scaled) -
            (8.0 + 5.0 * scaled + scaled * scaled) * std::expm1(-scaled);
        // Past about 2^27 the form collapses to 0, then to 16, 32, ...
        // +Inf is NaN. The limit of this branch, before dividing by
        // 3 * sqrt(5), is 8. One ulp above 8 is kept.
        if (!std::isfinite(primitive) || !(primitive > 0.0) ||
            primitive > 8.0 * (1.0 + 1.0e-8)) {
            primitive = 8.0;
        }
    }
    return std::copysign(primitive / (3.0 * std::sqrt(5.0)), value);
}

}  // namespace detail

inline double kernelMean1D(const SquaredExponential& radial, double point,
                           double lower, double upper, double lengthscale)
{
    detail::requireIntegralBounds(lower, upper, lengthscale);
    if (!std::isfinite(point)) {
        throw std::invalid_argument("kernel integral point must be finite");
    }
    const double root_two_length = std::sqrt(2.0) * lengthscale;
    if (std::isfinite(root_two_length)) {
        const double alpha = (lower - point) / root_two_length;
        const double beta = (upper - point) / root_two_length;
        return radial.variance() * lengthscale *
               std::sqrt(std::acos(-1.0) / 2.0) *
               detail::stableErfDifference(alpha, beta,
                                           (upper - lower) / root_two_length);
    }
    // sqrt(2) * lengthscale overflowed, so the quotient above is Inf * 0.
    const double width = upper - lower;
    if (!std::isfinite(width)) {
        return std::numeric_limits<double>::infinity();
    }
    const double sqrt_two = std::sqrt(2.0);
    const double span = width / lengthscale / sqrt_two;
    const double alpha = (lower - point) / lengthscale / sqrt_two;
    const double beta = (upper - point) / lengthscale / sqrt_two;
    const double mass =
        !(span > 0.0) ? 0.0 : detail::stableErfDifference(alpha, beta, span);
    if (!(mass > 0.0)) {
        double gap = 0.0;
        if (point < lower) {
            gap = lower - point;
        } else if (point > upper) {
            gap = point - upper;
        }
        const double scaled_gap = gap / lengthscale;
        const double squared = scaled_gap * scaled_gap;
        const double kernel =
            std::isfinite(squared) ? std::exp(-0.5 * squared) : 0.0;
        return radial.variance() * kernel * width;
    }
    return radial.variance() * std::sqrt(std::acos(-1.0) / 2.0) *
           (lengthscale * mass);
}

inline double kernelMean1D(const Matern32& radial, double point, double lower,
                           double upper, double lengthscale)
{
    detail::requireIntegralBounds(lower, upper, lengthscale);
    if (!std::isfinite(point)) {
        throw std::invalid_argument("kernel integral point must be finite");
    }
    return radial.variance() * lengthscale *
           (detail::matern32Primitive((point - lower) / lengthscale) +
            detail::matern32Primitive((upper - point) / lengthscale));
}

inline double kernelMean1D(const Matern52& radial, double point, double lower,
                           double upper, double lengthscale)
{
    detail::requireIntegralBounds(lower, upper, lengthscale);
    if (!std::isfinite(point)) {
        throw std::invalid_argument("kernel integral point must be finite");
    }
    return radial.variance() * lengthscale *
           (detail::matern52Primitive((point - lower) / lengthscale) +
            detail::matern52Primitive((upper - point) / lengthscale));
}

inline double kernelDoubleIntegral1D(const SquaredExponential& radial,
                                     double lower, double upper,
                                     double lengthscale)
{
    detail::requireIntegralBounds(lower, upper, lengthscale);
    const double scaled_width = (upper - lower) / lengthscale;
    const double threshold =
        std::pow(253440.0 * std::numeric_limits<double>::epsilon(), 1.0 / 10.0);
    double unit = 0.0;
    if (scaled_width < threshold) {
        const double squared = scaled_width * scaled_width;
        unit = squared *
               (1.0 + squared * (-1.0 / 12.0 +
                                 squared * (1.0 / 120.0 +
                                            squared * (-1.0 / 1344.0 +
                                                       squared / 17280.0))));
    } else {
        const double half_sq = 0.5 * scaled_width * scaled_width;
        if (!std::isfinite(half_sq)) {
            // lengthscale^2 underflows and the scaled width overflows, so
            // the product below is Inf * 0. The exp term has vanished.
            return radial.variance() * (2.0 * (upper - lower) * lengthscale *
                                            std::sqrt(std::acos(-1.0) / 2.0) -
                                        2.0 * lengthscale * lengthscale);
        }
        unit = 2.0 * (scaled_width * std::sqrt(std::acos(-1.0) / 2.0) *
                          numerics::erf(scaled_width / std::sqrt(2.0)) +
                      std::expm1(-half_sq));
    }
    return radial.variance() * lengthscale * lengthscale * unit;
}

inline double kernelDoubleIntegral1D(const Matern32& radial, double lower,
                                     double upper, double lengthscale)
{
    detail::requireIntegralBounds(lower, upper, lengthscale);
    const double scaled = std::sqrt(3.0) * (upper - lower) / lengthscale;
    const double threshold =
        std::pow(30240.0 * std::numeric_limits<double>::epsilon(), 1.0 / 7.0);
    double unit = 0.0;
    if (scaled < threshold) {
        const double squared = scaled * scaled;
        unit = squared *
               (1.0 / 3.0 +
                squared * (-1.0 / 36.0 +
                           scaled * (1.0 / 90.0 +
                                     scaled * (-1.0 / 360.0 +
                                               scaled * (1.0 / 1890.0 -
                                                         scaled / 12096.0)))));
    } else {
        unit =
            (2.0 / 3.0) * (3.0 * scaled + (scaled + 3.0) * std::expm1(-scaled));
    }
    const double integrated =
        radial.variance() * lengthscale * lengthscale * unit;
    // A huge scaled width makes unit overflow and lengthscale^2 underflow,
    // so the product is NaN or a hard zero. The exp term has vanished.
    if (!std::isfinite(integrated) ||
        ((upper > lower) && !(scaled < threshold) && !(integrated > 0.0))) {
        return radial.variance() *
               ((4.0 / 3.0) * std::sqrt(3.0) * (upper - lower) * lengthscale -
                2.0 * lengthscale * lengthscale);
    }
    return integrated;
}

inline double kernelDoubleIntegral1D(const Matern52& radial, double lower,
                                     double upper, double lengthscale)
{
    detail::requireIntegralBounds(lower, upper, lengthscale);
    const double scaled = std::sqrt(5.0) * (upper - lower) / lengthscale;
    const double threshold =
        std::pow(22680.0 * std::numeric_limits<double>::epsilon(), 1.0 / 7.0);
    double unit = 0.0;
    if (scaled < threshold) {
        const double squared = scaled * scaled;
        unit =
            squared *
            (1.0 / 5.0 +
             squared * (-1.0 / 180.0 +
                        squared * (1.0 / 1800.0 +
                                   scaled * (-1.0 / 4725.0 +
                                             scaled * (1.0 / 20160.0 -
                                                       scaled / 113400.0)))));
    } else {
        const bool saturated =
            !std::isfinite(scaled) ||
            (std::exp(-scaled) == 0.0 &&
             !(scaled * scaled < 1.0 / std::numeric_limits<double>::epsilon()));
        if (saturated) {
            // scaled^2 no longer fits in a double mantissa, so the
            // polynomial in scaled is thousands of ulps off, then zero.
            return radial.variance() * ((16.0 / 15.0) * std::sqrt(5.0) *
                                            (upper - lower) * lengthscale -
                                        2.0 * lengthscale * lengthscale);
        }
        unit = (2.0 / 15.0) *
               (scaled * scaled + 15.0 * scaled +
                (scaled * scaled + 7.0 * scaled + 15.0) * std::expm1(-scaled));
    }
    const double integrated =
        radial.variance() * lengthscale * lengthscale * unit;
    if (!std::isfinite(integrated) ||
        ((upper > lower) && !(scaled < threshold) && !(integrated > 0.0))) {
        return radial.variance() *
               ((16.0 / 15.0) * std::sqrt(5.0) * (upper - lower) * lengthscale -
                2.0 * lengthscale * lengthscale);
    }
    return integrated;
}

template <class Radial>
double kernelMean1DLogLengthDerivative(const Radial& radial, double point,
                                       double lower, double upper,
                                       double lengthscale)
{
    const double left = (point - lower) / lengthscale;
    const double right = (upper - point) / lengthscale;
    auto endpoint = [&](double signed_width) {
        if (!std::isfinite(signed_width)) return 0.0;
        const double squared = signed_width * signed_width;
        // An overflowing square is far past where these radials decay to 0.
        // Evaluating radial(Inf) is Inf * 0 for Matern polynomials.
        if (!std::isfinite(squared)) return 0.0;
        const double density = radial(squared) / radial.variance();
        if (!std::isfinite(density)) return 0.0;
        return signed_width * density;
    };
    return kernelMean1D(radial, point, lower, upper, lengthscale) -
           radial.variance() * lengthscale * (endpoint(left) + endpoint(right));
}

template <class Radial>
double kernelDoubleIntegral1DLogLengthDerivative(const Radial& radial,
                                                 double lower, double upper,
                                                 double lengthscale)
{
    detail::requireIntegralBounds(lower, upper, lengthscale);
    const double scaled_width = (upper - lower) / lengthscale;
    const double mean = kernelMean1D(radial, lower, lower, upper, lengthscale);
    const double integral =
        kernelDoubleIntegral1D(radial, lower, upper, lengthscale);
    const double primitive = mean / (radial.variance() * lengthscale);
    const double correction = radial.variance() * lengthscale * lengthscale *
                              scaled_width * primitive;
    // correction equals (upper - lower) * mean. The long product underflows
    // or becomes NaN when lengthscale^2 does.
    if (!std::isfinite(correction) || !std::isfinite(scaled_width) ||
        !std::isfinite(primitive) || lengthscale * lengthscale == 0.0) {
        return 2.0 * (integral - (upper - lower) * mean);
    }
    return 2.0 * (integral - correction);
}

/// c * f. The scale is finite and may be negative. The leaf keeps its variance.
template <typename Radial>
class ScaledRadial {
public:
    ScaledRadial(double scale, Radial radial)
        : scale_(scale), radial_(std::move(radial))
    {
        if (!std::isfinite(scale_)) {
            throw std::invalid_argument("radial scale must be finite");
        }
    }

    double operator()(double squared_distance) const
    {
        return scale_ * radial_(squared_distance);
    }

    [[nodiscard]] double derivative(double squared_distance) const
    {
        // A zero scale is an identically zero radial, including where the
        // leaf derivative is infinite (Matern 3/2 and Wendland C2 at 0).
        if (scale_ == 0.0) return 0.0;
        return scale_ * radial_.derivative(squared_distance);
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
        if (scale_ == 0.0) return 0.0;
        return scale_ * radial_.secondDerivative(squared_distance);
    }

private:
    double scale_;
    Radial radial_;
};

/// f + g on one squared distance.
template <typename Left, typename Right>
class SumRadial {
public:
    SumRadial(Left left, Right right)
        : left_(std::move(left)), right_(std::move(right))
    {
    }

    double operator()(double squared_distance) const
    {
        return left_(squared_distance) + right_(squared_distance);
    }

    [[nodiscard]] double derivative(double squared_distance) const
    {
        return left_.derivative(squared_distance) +
               right_.derivative(squared_distance);
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
        return left_.secondDerivative(squared_distance) +
               right_.secondDerivative(squared_distance);
    }

private:
    Left left_;
    Right right_;
};

/// f * g on one squared distance.
template <typename Left, typename Right>
class ProductRadial {
public:
    ProductRadial(Left left, Right right)
        : left_(std::move(left)), right_(std::move(right))
    {
    }

    double operator()(double squared_distance) const
    {
        return left_(squared_distance) * right_(squared_distance);
    }

    [[nodiscard]] double derivative(double squared_distance) const
    {
        return left_.derivative(squared_distance) * right_(squared_distance) +
               left_(squared_distance) * right_.derivative(squared_distance);
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
        const double left = left_(squared_distance);
        const double right = right_(squared_distance);
        return left_.secondDerivative(squared_distance) * right +
               2.0 * left_.derivative(squared_distance) *
                   right_.derivative(squared_distance) +
               left * right_.secondDerivative(squared_distance);
    }

private:
    Left left_;
    Right right_;
};

template <typename Radial>
ScaledRadial<Radial> scaledRadial(double scale, Radial radial)
{
    return ScaledRadial<Radial>(scale, std::move(radial));
}

template <typename Left, typename Right>
SumRadial<Left, Right> sumRadial(Left left, Right right)
{
    return SumRadial<Left, Right>(std::move(left), std::move(right));
}

template <typename Left, typename Right>
ProductRadial<Left, Right> productRadial(Left left, Right right)
{
    return ProductRadial<Left, Right>(std::move(left), std::move(right));
}

/// squared(left, right) is the squared separation of two parameter rows.
template <typename Distance>
concept SquaredDistance =
    requires(const Distance& distance, const Eigen::VectorXd& left,
             const Eigen::VectorXd& right) {
        {
            distance.squared(left, right)
        } -> std::convertible_to<double>;
    };

/// operator()(double) is the covariance of one squared distance.
template <typename Radial>
concept RadialFunction = requires(const Radial& radial, double squared) {
    {
        radial(squared)
    } -> std::convertible_to<double>;
};

/// Covariance k(d(x, x')). Distance::squared and Radial::operator()(double).
template <typename Distance, typename Radial>
    requires SquaredDistance<Distance> && RadialFunction<Radial>
class StationaryKernel {
public:
    StationaryKernel(Distance distance, Radial radial)
        : distance_(std::move(distance)), radial_(std::move(radial))
    {
    }

    template <typename Left, typename Right>
    double covariance(const Left& left, const Right& right) const
    {
        return radial_(distance_.squared(left, right));
    }

private:
    Distance distance_;
    Radial radial_;
};

template <typename Distance, typename Radial>
    requires SquaredDistance<Distance> && RadialFunction<Radial>
StationaryKernel<Distance, Radial> stationaryKernel(Distance distance,
                                                    Radial radial)
{
    return StationaryKernel<Distance, Radial>(std::move(distance),
                                              std::move(radial));
}

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_STATIONARY_KERNEL_H_
