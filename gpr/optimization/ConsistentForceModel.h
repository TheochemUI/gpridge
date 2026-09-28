// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#ifndef GPR_OPTIMIZATION_CONSISTENT_FORCE_MODEL_H_
#define GPR_OPTIMIZATION_CONSISTENT_FORCE_MODEL_H_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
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

/// A trial contradicts predicted force descent when its measured norm grows.
/// Accurate force increases remain admissible. Scale before comparing so the
/// decision also covers force units whose squared norm overflows or underflows.
inline bool measuredTrialContradictsForceDescent(double reference,
                                                 double predicted,
                                                 double measured) noexcept
{
    if (!std::isfinite(reference) || !std::isfinite(predicted) ||
        !std::isfinite(measured) || reference < 0.0 || predicted < 0.0 ||
        measured < 0.0)
        return false;
    const double scale = std::max({reference, predicted, measured});
    if (scale == 0.0) return false;
    reference /= scale;
    predicted /= scale;
    measured /= scale;
    constexpr double roundoff = 32.0 * std::numeric_limits<double>::epsilon();
    return reference - predicted > roundoff && measured - reference > roundoff;
}

/// Marginal variances of a noisy gradient difference at two query points.
/// Joint channels contain two energies followed by two values per gradient
/// coordinate. Correlated latent errors cancel through the cross covariance;
/// independent likelihood errors contribute twice their physical variance.
inline Eigen::RowVectorXd gradientChangeVariance(
    const Eigen::MatrixXd& covariance, Eigen::Index dimension,
    double likelihood_variance)
{
    if (dimension <= 0 || covariance.rows() != 2 * (dimension + 1) ||
        covariance.cols() != covariance.rows() || !covariance.allFinite() ||
        !std::isfinite(likelihood_variance) || likelihood_variance < 0.0)
        throw std::invalid_argument("invalid gradient-change covariance");
    Eigen::RowVectorXd variance(dimension);
    const double eps = std::numeric_limits<double>::epsilon();
    const double gamma3 = 3.0 * eps / (1.0 - 3.0 * eps);
    for (Eigen::Index k = 0; k < dimension; ++k) {
        const Eigen::Index a = 2 + 2 * k, b = a + 1;
        const double diagonal = covariance(a, a) + covariance(b, b);
        const double cross = covariance(a, b) + covariance(b, a);
        const double latent = diagonal - cross;
        const double magnitude =
            std::abs(covariance(a, a)) + std::abs(covariance(b, b)) +
            std::abs(covariance(a, b)) + std::abs(covariance(b, a));
        if (latent < -gamma3 * magnitude)
            throw std::domain_error("negative gradient-change variance");
        variance(k) = std::max(0.0, latent) + 2.0 * likelihood_variance;
    }
    return variance;
}

/// Statistical agreement certifies a force-change model only when the error
/// also resolves the physical force scale on which the step acts. Likelihood
/// regularization cannot enlarge that scale as a root is approached.
inline bool measuredForceChangeCalibrated(double error, double variance,
                                          double force_scale) noexcept
{
    return std::isfinite(error) && error >= 0.0 && std::isfinite(variance) &&
           variance >= 0.0 && std::isfinite(force_scale) && force_scale > 0.0 &&
           error <= std::min(std::sqrt(variance), force_scale);
}

/// Radius agreement for a measured gradient-change model. A discrepancy
/// resolved beyond its predictive spread uses rho. An unresolved discrepancy
/// does not justify contraction; a trial at the boundary enlarges the domain
/// in which the search can resolve a change. Final force acceptance is
/// separate.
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
