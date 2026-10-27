// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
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
#include <stdexcept>
#include <utility>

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
            const double scaled = (left.coeff(dim) - right.coeff(dim)) / scale;
            radius += scaled * scaled;
        }
        return radius;
    }

private:
    Eigen::VectorXd length_scales_;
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
        const double polynomial =
            1.0 + root_five * radius + (5.0 / 3.0) * squared_distance;
        return variance_ * polynomial * std::exp(-root_five * radius);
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
        return scale_ * radial_.derivative(squared_distance);
    }

    [[nodiscard]] double secondDerivative(double squared_distance) const
    {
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
