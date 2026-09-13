// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands

#include "SpeciesEnvironmentKernel.h"

namespace gpr {

Eigen::MatrixXd SpeciesEnvironmentKernel::energyGradientBlock(
    const AtomicEnvironments& left, const AtomicEnvironments& right,
    const LengthScales& length_scales, double magnitude_variance,
    int log_length_species)
{
    const Eigen::Index dl = validateEnvironments(left);
    const Eigen::Index dr = validateEnvironments(right);
    if (left.values.cols() != right.values.cols())
        throw std::invalid_argument(
            "atomic descriptor feature dimensions differ");
    validateParameters(length_scales, magnitude_variance);
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(1 + dl, 1 + dr);
    if (magnitude_variance == 0.0) return result;
    Eigen::MatrixXd weighted_right(dr, right.values.cols());
    for (Eigen::Index a = 0; a < left.values.rows(); ++a) {
        const int species = left.atomic_numbers[a];
        if (log_length_species != 0 && species != log_length_species) continue;
        const auto found = length_scales.find(species);
        const double length =
            found == length_scales.end() ? 1.0 : found->second;
        const double inverse_variance = 1.0 / (length * length);
        const auto& ja = left.jacobians[a];
        weighted_right.setZero();
        for (Eigen::Index b = 0; b < right.values.rows(); ++b) {
            if (species != right.atomic_numbers[b]) continue;
            const Eigen::VectorXd difference =
                (left.values.row(a) - right.values.row(b)).transpose();
            const double k =
                magnitude_variance *
                std::exp(-0.5 * inverse_variance * difference.squaredNorm());
            const auto& jb = right.jacobians[b];
            const Eigen::VectorXd l = ja * difference;
            const Eigen::VectorXd r = jb * difference;
            const bool derivative = log_length_species != 0;
            const double distance = inverse_variance * difference.squaredNorm();
            const double energy_weight = derivative ? distance : 1.0;
            const double gradient_weight = derivative ? distance - 2.0 : 1.0;
            const double product_weight = derivative ? distance - 4.0 : 1.0;
            result(0, 0) += energy_weight * k;
            result.block(1, 0, dl, 1).noalias() -=
                gradient_weight * k * inverse_variance * l;
            result.block(0, 1, 1, dr).noalias() +=
                gradient_weight * k * inverse_variance * r.transpose();
            weighted_right.noalias() +=
                (k * inverse_variance * gradient_weight) * jb;
            result.bottomRightCorner(dl, dr).noalias() -=
                k * inverse_variance *
                (product_weight * inverse_variance * l * r.transpose());
        }
        // Jacobian products are linear in the right-center weights. Their
        // weighted sum requires one matrix product per left environment.
        result.bottomRightCorner(dl, dr).noalias() +=
            ja * weighted_right.transpose();
    }
    return result;
}

Eigen::MatrixXd SpeciesEnvironmentKernel::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    if (left_channel < -1 || left_channel >= left_positions.cols() ||
        right_channel < -1 || right_channel >= right_positions.cols())
        throw std::invalid_argument("atomic covariance channel is invalid");
    const auto left = evaluate(left_positions);
    const auto right = evaluate(right_positions);
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Zero(left_positions.rows(), right_positions.rows());
    for (Eigen::Index i = 0; i < result.rows(); ++i) {
        for (Eigen::Index j = 0; j < result.cols(); ++j) {
            if (left[i].values.cols() != right[j].values.cols())
                throw std::invalid_argument(
                    "atomic descriptor feature dimensions differ");
            for (Eigen::Index a = 0; a < left[i].values.rows(); ++a) {
                const int species = left[i].atomic_numbers[a];
                const auto found = length_scales_.find(species);
                const double length =
                    found == length_scales_.end() ? 1.0 : found->second;
                const double inverse_variance = 1.0 / (length * length);
                for (Eigen::Index b = 0; b < right[j].values.rows(); ++b) {
                    if (species != right[j].atomic_numbers[b]) continue;
                    const Eigen::VectorXd difference =
                        (left[i].values.row(a) - right[j].values.row(b))
                            .transpose();
                    const double k = magnitude_variance_ *
                                     std::exp(-0.5 * inverse_variance *
                                              difference.squaredNorm());
                    // A selected channel contracts only its Jacobian row;
                    // energy covariance requires no Jacobian product.
                    if (left_channel < 0 && right_channel < 0) {
                        result(i, j) += k;
                        continue;
                    }
                    const auto& ja = left[i].jacobians[a];
                    const auto& jb = right[j].jacobians[b];
                    const double l = left_channel < 0
                                         ? 0.0
                                         : ja.row(left_channel).dot(difference);
                    const double r =
                        right_channel < 0
                            ? 0.0
                            : jb.row(right_channel).dot(difference);
                    if (left_channel < 0)
                        result(i, j) += k * inverse_variance * r;
                    else if (right_channel < 0)
                        result(i, j) -= k * inverse_variance * l;
                    else
                        result(i, j) +=
                            k * inverse_variance *
                            (ja.row(left_channel).dot(jb.row(right_channel)) -
                             inverse_variance * l * r);
                }
            }
        }
    }
    return result;
}

}  // namespace gpr
