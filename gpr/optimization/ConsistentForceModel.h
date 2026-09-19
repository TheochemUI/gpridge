// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#ifndef GPR_OPTIMIZATION_CONSISTENT_FORCE_MODEL_H_
#define GPR_OPTIMIZATION_CONSISTENT_FORCE_MODEL_H_

#include <Eigen/Core>
#include <algorithm>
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

/// Agreement of measured and predicted gradient changes, in [-1, 1].
/// Dimer steps can increase the force norm, so model validity is independent
/// of a monotone force merit. Zero changes carry no radius information.
inline double gradientChangeAgreement(
    const Eigen::Ref<const Eigen::RowVectorXd>& measured_change,
    const Eigen::Ref<const Eigen::RowVectorXd>& predicted_change)
{
    if (measured_change.size() == 0 ||
        measured_change.size() != predicted_change.size() ||
        !measured_change.allFinite() || !predicted_change.allFinite()) {
        throw std::invalid_argument(
            "gradient change agreement requires matching finite gradients");
    }
    const double scale = std::max(measured_change.cwiseAbs().maxCoeff(),
                                  predicted_change.cwiseAbs().maxCoeff());
    if (scale == 0.0) return 0.5;
    // Scale before taking norms to avoid overflow or underflow in squares.
    const Eigen::RowVectorXd measured = measured_change / scale;
    const Eigen::RowVectorXd predicted = predicted_change / scale;
    const double error = (measured - predicted).norm();
    const double magnitude = std::max(measured.norm(), predicted.norm());
    return std::clamp(1.0 - error / magnitude, -1.0, 1.0);
}

/// The agreement a measured trial hands the trust radius. When the
/// measurement contradicted the posterior (its error exceeded the reported
/// force spread) the TREGO agreement of the force changes decides. When it
/// did not, two force changes inside the reported spread cannot disagree:
/// the radius is not shrunk, and grows when the trial used it (10_ene: the
/// radius halved twelve times to 6e-5 A at 0.09 eV/A while every trial
/// stayed inside the reported spread).
inline double measuredTrialTrustAgreement(double rho, bool calibrated,
                                          double displacement, double radius,
                                          double rho_grow)
{
    if (!calibrated) return rho;
    if (radius > 0.0 && displacement >= 0.9 * radius) return 1.0;
    return std::max(rho, rho_grow);
}
}  // namespace gpr::optim

#endif  // GPR_OPTIMIZATION_CONSISTENT_FORCE_MODEL_H_
