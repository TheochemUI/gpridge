// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <cmath>
#include <iosfwd>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/optimization/SecantHessian.h"

namespace gpr::optim {

/// Counters printed beside the force-call summary. Every field stays zero
/// while the secant options are off.
struct SecantCurvatureCounts {
    int pairs_accepted = 0;
    int pairs_rejected = 0;
    int hvp_calls = 0;
    int consistency_rejections = 0;
    int quadratic_mean_uses = 0;
};

inline void writeSecantCurvatureCounts(std::ostream& out,
                                       const SecantCurvatureCounts& counts)
{
    out << "Secant pairs accepted: " << counts.pairs_accepted << "\n";
    out << "Secant pairs rejected: " << counts.pairs_rejected << "\n";
    out << "Secant HVP calls: " << counts.hvp_calls << "\n";
    out << "Secant Hessian-consistency rejections: "
        << counts.consistency_rejections << "\n";
    out << "Secant quadratic-mean uses: " << counts.quadratic_mean_uses << "\n";
}

/// A true-force measurement is counted by whoever measured it. An owner that
/// receives the measurement afterwards still feeds its Hessian with it, and
/// passes AlreadyCounted so the ledger holds the pair once.
enum class SecantAccounting { Count, AlreadyCounted };

/// Record one true-force geometry. A nonzero displacement that the selected
/// update refuses is a rejected pair; the first geometry is neither. The
/// energy joins the reference only with the geometry it was measured at.
inline void recordSecantObservation(
    SecantHessian& secant, const Eigen::VectorXd& position,
    const Eigen::VectorXd& gradient, double energy,
    SecantCurvatureCounts& counts,
    SecantAccounting accounting = SecantAccounting::Count)
{
    const bool had_reference =
        secant.referencePosition().size() == position.size();
    const bool moved =
        had_reference &&
        (secant.referencePosition() - position).squaredNorm() > 0.0;
    const bool accepted = secant.observe(position, gradient, energy);
    if (accounting == SecantAccounting::AlreadyCounted) return;
    if (accepted)
        ++counts.pairs_accepted;
    else if (moved)
        ++counts.pairs_rejected;
}

/// Lowest eigenvector of an accepted secant Hessian when its eigenvalue is a
/// resolved negative curvature and the eigenvector lies in the span of the
/// measured steps: the Hessian carries curvature outside that span only as an
/// artefact of its update. Empty when the secant resolves no such mode.
inline std::optional<Eigen::VectorXd> secantResolvedNegativeMode(
    const SecantHessian& secant)
{
    if (!secant.available()) return std::nullopt;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
        secant.hessian());
    if (spectrum.info() != Eigen::Success ||
        !spectrum.eigenvalues().allFinite() ||
        !spectrum.eigenvectors().allFinite())
        throw std::runtime_error("secant curvature seed eigensolve failed");
    const double scale = spectrum.eigenvalues().cwiseAbs().maxCoeff();
    const double tolerance =
        scale * std::sqrt(std::numeric_limits<double>::epsilon());
    if (!(spectrum.eigenvalues()(0) < -tolerance)) return std::nullopt;
    Eigen::VectorXd mode = spectrum.eigenvectors().col(0);
    const double norm = mode.norm();
    if (!(norm > 0.0) || !std::isfinite(norm))
        throw std::runtime_error("secant curvature seed mode is degenerate");
    mode /= norm;
    const Eigen::MatrixXd& basis = secant.measuredSteps();
    if (basis.rows() != mode.size() || basis.cols() == 0) return std::nullopt;
    const double outside = (mode - basis * (basis.transpose() * mode)).norm();
    if (!(outside <= std::sqrt(std::numeric_limits<double>::epsilon())))
        return std::nullopt;
    return mode;
}

/// Unit direction to seed a saddle search with: the resolved negative mode,
/// sign-aligned with `align`, or else `align` itself, normalised, so the
/// caller keeps its current direction. Empty means `align` is not a usable
/// direction either, and the caller keeps what it has.
inline Eigen::VectorXd secantLowestMode(const SecantHessian& secant,
                                        const Eigen::VectorXd& align)
{
    Eigen::VectorXd current;
    const double current_norm = align.norm();
    if (align.size() > 0 && align.allFinite() && current_norm > 0.0 &&
        std::isfinite(current_norm))
        current = align / current_norm;
    if (current.size() != secant.hessian().rows()) return current;
    std::optional<Eigen::VectorXd> mode = secantResolvedNegativeMode(secant);
    if (!mode) return current;
    if (mode->dot(current) < 0.0) *mode *= -1.0;
    return *mode;
}

/// Inverse curvature 1 / (u^T H u) along the latest accepted step, when
/// that curvature is positive. Empty means the secant does not define a
/// descent scale.
inline std::optional<double> secantPositiveInverseScale(
    const SecantHessian& secant)
{
    if (!secant.available()) return std::nullopt;
    const Eigen::VectorXd& step = secant.lastDirection();
    const double ss = step.squaredNorm();
    if (!(ss > 0.0) || !step.allFinite()) return std::nullopt;
    const double curvature = step.dot(secant.hessian() * step) / ss;
    if (!(curvature > 0.0) || !std::isfinite(curvature)) return std::nullopt;
    return 1.0 / curvature;
}

/// Replace `model` on the range of `secant_hessian` with that Hessian's
/// action and leave the orthogonal complement unchanged. Eigenvalues inside
/// the symmetric eigensolver's resolution carry no direction to seed.
inline void seedHessianOnSecantRange(Eigen::MatrixXd& model,
                                     const Eigen::MatrixXd& secant_hessian)
{
    if (model.rows() == 0 || model.rows() != model.cols() ||
        secant_hessian.rows() != model.rows() ||
        secant_hessian.cols() != model.cols() || !model.allFinite() ||
        !secant_hessian.allFinite())
        throw std::invalid_argument(
            "secant curvature seed requires matching finite Hessians");
    const Eigen::MatrixXd symmetric =
        0.5 * (secant_hessian + secant_hessian.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(symmetric);
    if (spectrum.info() != Eigen::Success ||
        !spectrum.eigenvalues().allFinite() ||
        !spectrum.eigenvectors().allFinite())
        throw std::runtime_error("secant curvature seed eigensolve failed");
    const double scale = spectrum.eigenvalues().cwiseAbs().maxCoeff();
    const double tolerance = std::max(1.0, scale) *
                             std::sqrt(std::numeric_limits<double>::epsilon());
    Eigen::MatrixXd span(model.rows(), 0);
    Eigen::VectorXd values(0);
    for (Eigen::Index k = 0; k < spectrum.eigenvalues().size(); ++k) {
        if (!(std::abs(spectrum.eigenvalues()(k)) > tolerance)) continue;
        const Eigen::Index column = span.cols();
        span.conservativeResize(model.rows(), column + 1);
        values.conservativeResize(column + 1);
        span.col(column) = spectrum.eigenvectors().col(k);
        values(column) = spectrum.eigenvalues()(k);
    }
    if (span.cols() == 0)
        throw std::runtime_error(
            "secant curvature seed has no resolved curvature");
    const Eigen::MatrixXd complement =
        Eigen::MatrixXd::Identity(model.rows(), model.cols()) -
        span * span.transpose();
    model = complement * model * complement +
            span * values.asDiagonal() * span.transpose();
    model = 0.5 * (model + model.transpose());
}

/// One true-force geometry, kept so a quadratic mean can be refitted to the
/// residual of a prior that is configured after the measurement.
struct SecantForceSample {
    Eigen::VectorXd position;
    Eigen::VectorXd gradient;
    double energy = 0.0;
};

/// Fit q to (E - m, F - grad m). `prior` writes the exact prior energy and
/// Cartesian gradient at a geometry. The returned secant is the production
/// residual quadratic.
template <class Prior>
[[nodiscard]] SecantHessian secantFittedToResidual(
    SecantHessianMethod method, const std::vector<SecantForceSample>& samples,
    Prior&& prior)
{
    SecantHessian secant(method);
    SecantCurvatureCounts counts;
    for (const SecantForceSample& sample: samples) {
        double prior_energy = 0.0;
        Eigen::VectorXd prior_gradient;
        prior(sample.position, prior_energy, prior_gradient);
        if (!std::isfinite(prior_energy) ||
            prior_gradient.size() != sample.gradient.size() ||
            !prior_gradient.allFinite())
            throw std::runtime_error(
                "secant quadratic mean requires a finite prior gradient");
        recordSecantObservation(secant, sample.position,
                                sample.gradient - prior_gradient,
                                sample.energy - prior_energy, counts);
    }
    return secant;
}

}  // namespace gpr::optim
