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
        if (log_length_species != 0 && species != log_length_species)
            continue;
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
                magnitude_variance * std::exp(-0.5 * inverse_variance *
                                              difference.squaredNorm());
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

}  // namespace gpr
