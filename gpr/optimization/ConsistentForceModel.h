// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#ifndef GPR_OPTIMIZATION_CONSISTENT_FORCE_MODEL_H_
#define GPR_OPTIMIZATION_CONSISTENT_FORCE_MODEL_H_

#include <Eigen/Core>
#include <stdexcept>

namespace gpr::optim {

/// Anchor a local force-merit model to its measured reference gradient.
/// Both predictions must come from the same posterior. Their difference
/// retains its curvature while cancelling a constant gradient bias.
inline Eigen::RowVectorXd consistentGradientPrediction(
    const Eigen::Ref<const Eigen::RowVectorXd>& measured_reference,
    const Eigen::Ref<const Eigen::RowVectorXd>& predicted_reference,
    const Eigen::Ref<const Eigen::RowVectorXd>& predicted_trial)
{
    if (measured_reference.size() == 0 ||
        measured_reference.size() != predicted_reference.size() ||
        measured_reference.size() != predicted_trial.size() ||
        !measured_reference.allFinite() || !predicted_reference.allFinite() ||
        !predicted_trial.allFinite()) {
        throw std::invalid_argument(
            "consistent gradient prediction requires matching finite "
            "gradients");
    }
    // Subtract the predictions first so a zero step returns the measurement.
    const Eigen::RowVectorXd predicted_change =
        predicted_trial - predicted_reference;
    return measured_reference + predicted_change;
}

}  // namespace gpr::optim

#endif  // GPR_OPTIMIZATION_CONSISTENT_FORCE_MODEL_H_
