// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_SPECIESENVIRONMENTKERNEL_H_
#define GPR_SPECIESENVIRONMENTKERNEL_H_

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "KernelOperator.h"

namespace gpr {

/// Species-resolved descriptors of one configuration. Each row of values is
/// an atomic environment. Its Jacobian has Cartesian components in rows and
/// descriptor features in columns; frozen atoms can contribute environments
/// without introducing independent Cartesian degrees of freedom.
struct AtomicEnvironments {
    std::vector<int> atomic_numbers;
    Eigen::MatrixXd values;
    std::vector<Eigen::MatrixXd> jacobians;
};

/// Sum of atomic squared-exponential covariances within each central element.
/// Neighbor species belong to separate descriptor features. Energy-gradient
/// and gradient-gradient blocks differentiate the same scalar energy kernel.
class SpeciesEnvironmentKernel : public KernelOperator {
public:
    using LengthScales = std::map<int, double>;
    using Descriptor =
        std::function<AtomicEnvironments(const Eigen::VectorXd&)>;

    [[nodiscard]] bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const override;

    SpeciesEnvironmentKernel(Descriptor descriptor, LengthScales length_scales,
                             double magnitude_variance = 1.0)
        : descriptor_(std::move(descriptor)),
          length_scales_(std::move(length_scales)),
          magnitude_variance_(magnitude_variance)
    {
        if (!descriptor_)
            throw std::invalid_argument("atomic descriptor is required");
        validateParameters(length_scales_, magnitude_variance_);
    }

    /// One configuration pair in [E; Cartesian gradients] order. The default
    /// length scale is one for elements absent from the supplied map.
    [[nodiscard]] static Eigen::MatrixXd energyGradientBlock(
        const AtomicEnvironments& left, const AtomicEnvironments& right,
        const LengthScales& length_scales, double magnitude_variance,
        int log_length_species = 0)
    {
        const Eigen::Index dl = validateEnvironments(left);
        const Eigen::Index dr = validateEnvironments(right);
        if (left.values.cols() != right.values.cols())
            throw std::invalid_argument(
                "atomic descriptor feature dimensions differ");
        validateParameters(length_scales, magnitude_variance);
        Eigen::MatrixXd result = Eigen::MatrixXd::Zero(1 + dl, 1 + dr);
        if (magnitude_variance == 0.0) return result;
        for (Eigen::Index a = 0; a < left.values.rows(); ++a) {
            const int species = left.atomic_numbers[a];
            if (log_length_species != 0 && species != log_length_species)
                continue;
            const auto found = length_scales.find(species);
            const double length =
                found == length_scales.end() ? 1.0 : found->second;
            const double inverse_variance = 1.0 / (length * length);
            for (Eigen::Index b = 0; b < right.values.rows(); ++b) {
                if (species != right.atomic_numbers[b]) continue;
                const Eigen::VectorXd difference =
                    (left.values.row(a) - right.values.row(b)).transpose();
                const double k =
                    magnitude_variance * std::exp(-0.5 * inverse_variance *
                                                  difference.squaredNorm());
                const auto& ja = left.jacobians[a];
                const auto& jb = right.jacobians[b];
                const Eigen::VectorXd l = ja * difference;
                const Eigen::VectorXd r = jb * difference;
                const bool derivative = log_length_species != 0;
                const double distance =
                    inverse_variance * difference.squaredNorm();
                const double energy_weight = derivative ? distance : 1.0;
                const double gradient_weight =
                    derivative ? distance - 2.0 : 1.0;
                const double product_weight = derivative ? distance - 4.0 : 1.0;
                result(0, 0) += energy_weight * k;
                result.block(1, 0, dl, 1).noalias() -=
                    gradient_weight * k * inverse_variance * l;
                result.block(0, 1, 1, dr).noalias() +=
                    gradient_weight * k * inverse_variance * r.transpose();
                result.bottomRightCorner(dl, dr).noalias() +=
                    k * inverse_variance *
                    (gradient_weight * ja * jb.transpose() -
                     product_weight * inverse_variance * l * r.transpose());
            }
        }
        return result;
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override
    {
        if (left_channel < -1 || left_channel >= left_positions.cols() ||
            right_channel < -1 || right_channel >= right_positions.cols())
            throw std::invalid_argument("atomic covariance channel is invalid");
        const auto left = evaluate(left_positions);
        const auto right = evaluate(right_positions);
        Eigen::MatrixXd result(left_positions.rows(), right_positions.rows());
        for (Eigen::Index i = 0; i < result.rows(); ++i)
            for (Eigen::Index j = 0; j < result.cols(); ++j)
                result(i, j) = energyGradientBlock(
                    left[i], right[j], length_scales_, magnitude_variance_)(
                    left_channel + 1, right_channel + 1);
        return result;
    }

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const override
    {
        return assemble(evaluate(left_positions), evaluate(right_positions),
                        left_positions.cols(), right_positions.cols());
    }

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const override
    {
        const auto environments = evaluate(positions);
        return assemble(environments, environments, positions.cols(),
                        positions.cols());
    }

    /// Inverse Cartesian step scale induced by the fitted environment metric.
    [[nodiscard]] double directionalInverseLength(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const
    {
        const auto environment = descriptor_(positions);
        if (validateEnvironments(environment) != direction.size() ||
            !direction.allFinite())
            throw std::invalid_argument("invalid environment-kernel direction");
        double inverse_length = 0.0;
        for (Eigen::Index atom = 0; atom < environment.values.rows(); ++atom) {
            const auto found =
                length_scales_.find(environment.atomic_numbers[atom]);
            const double length =
                found == length_scales_.end() ? 1.0 : found->second;
            inverse_length = std::max(
                inverse_length,
                (environment.jacobians[atom].transpose() * direction).norm() /
                    length);
        }
        return inverse_length;
    }

    /// Fit-scoped descriptor rows can be reused across hyperparameter trials.
    /// A positive species requests the analytic derivative with respect to
    /// its log length; zero returns the covariance itself.
    [[nodiscard]] static Eigen::MatrixXd jointFromEnvironments(
        const std::vector<AtomicEnvironments>& environments,
        const LengthScales& length_scales, double magnitude_variance,
        int log_length_species = 0)
    {
        if (environments.empty()) return Eigen::MatrixXd();
        const Eigen::Index dimensions =
            validateEnvironments(environments.front());
        const Eigen::Index count = environments.size();
        Eigen::MatrixXd result(count * (dimensions + 1),
                               count * (dimensions + 1));
        for (Eigen::Index i = 0; i < count; ++i) {
            if (validateEnvironments(environments[i]) != dimensions)
                throw std::invalid_argument(
                    "environment rows have different coordinate counts");
            for (Eigen::Index j = 0; j <= i; ++j) {
                const Eigen::MatrixXd block = energyGradientBlock(
                    environments[i], environments[j], length_scales,
                    magnitude_variance, log_length_species);
                for (Eigen::Index a = 0; a <= dimensions; ++a)
                    for (Eigen::Index b = 0; b <= dimensions; ++b) {
                        result(a * count + i, b * count + j) = block(a, b);
                        result(b * count + j, a * count + i) = block(a, b);
                    }
            }
        }
        return result;
    }

private:
    static void validateParameters(const LengthScales& scales, double magnitude)
    {
        if (!std::isfinite(magnitude) || magnitude < 0.0)
            throw std::invalid_argument(
                "atomic covariance weight must be finite and nonnegative");
        for (const auto& [species, length]: scales)
            if (species <= 0 || !std::isfinite(length) || length <= 0.0 ||
                !std::isfinite(1.0 / (length * length)))
                throw std::invalid_argument(
                    "atomic length scales must be finite and positive");
    }

    static Eigen::Index validateEnvironments(
        const AtomicEnvironments& environments)
    {
        const Eigen::Index count = environments.values.rows();
        if (count <= 0 || environments.values.cols() <= 0 ||
            static_cast<Eigen::Index>(environments.atomic_numbers.size()) !=
                count ||
            static_cast<Eigen::Index>(environments.jacobians.size()) != count ||
            !environments.values.allFinite())
            throw std::invalid_argument(
                "atomic environments have invalid dimensions or values");
        const Eigen::Index dimensions = environments.jacobians.front().rows();
        for (Eigen::Index atom = 0; atom < count; ++atom) {
            const auto& jacobian = environments.jacobians[atom];
            if (environments.atomic_numbers[atom] <= 0 ||
                jacobian.rows() != dimensions ||
                jacobian.cols() != environments.values.cols() ||
                !jacobian.allFinite())
                throw std::invalid_argument(
                    "atomic environment species or Jacobian is invalid");
        }
        return dimensions;
    }

    [[nodiscard]] std::vector<AtomicEnvironments> evaluate(
        const Eigen::MatrixXd& positions) const
    {
        if (positions.cols() <= 0 || !positions.allFinite())
            throw std::invalid_argument(
                "atomic covariance positions are invalid");
        std::vector<AtomicEnvironments> result;
        result.reserve(positions.rows());
        for (Eigen::Index i = 0; i < positions.rows(); ++i) {
            auto environment = descriptor_(positions.row(i).transpose());
            if (validateEnvironments(environment) != positions.cols())
                throw std::invalid_argument(
                    "atomic descriptor Jacobian has incompatible Cartesian "
                    "dimensions");
            result.push_back(std::move(environment));
        }
        return result;
    }

    [[nodiscard]] Eigen::MatrixXd assemble(
        const std::vector<AtomicEnvironments>& left,
        const std::vector<AtomicEnvironments>& right, Eigen::Index dl,
        Eigen::Index dr) const
    {
        const Eigen::Index nl = left.size(), nr = right.size();
        Eigen::MatrixXd result(nl * (1 + dl), nr * (1 + dr));
        for (Eigen::Index i = 0; i < nl; ++i) {
            for (Eigen::Index j = 0; j < nr; ++j) {
                const auto block = energyGradientBlock(
                    left[i], right[j], length_scales_, magnitude_variance_);
                for (Eigen::Index a = 0; a <= dl; ++a)
                    for (Eigen::Index b = 0; b <= dr; ++b)
                        result(a * nl + i, b * nr + j) = block(a, b);
            }
        }
        return result;
    }

    Descriptor descriptor_;
    LengthScales length_scales_;
    double magnitude_variance_;
};

}  // namespace gpr

#endif  // GPR_SPECIESENVIRONMENTKERNEL_H_
