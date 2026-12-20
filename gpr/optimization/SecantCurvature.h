// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Cholesky>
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

/// Why a secant did or did not supply a direction. A refusal is an ordinary
/// outcome: the caller keeps what it has and says which refusal it met.
enum class SecantSeedStatus {
    Seeded,
    NoAcceptedPair,
    DimensionMismatch,
    NoResolvedCurvature,
    NoCurrentDirection,
    NotPositiveDefinite
};

[[nodiscard]] inline const char* secantSeedStatusName(
    SecantSeedStatus status) noexcept
{
    switch (status) {
        case SecantSeedStatus::Seeded:
            return "seeded";
        case SecantSeedStatus::NoAcceptedPair:
            return "no accepted pair";
        case SecantSeedStatus::DimensionMismatch:
            return "secant and model dimensions differ";
        case SecantSeedStatus::NoResolvedCurvature:
            return "no resolved curvature";
        case SecantSeedStatus::NoCurrentDirection:
            return "no usable current direction";
        case SecantSeedStatus::NotPositiveDefinite:
            return "not positive definite";
    }
    return "unknown";
}

/// Lowest Ritz vector of the secant Hessian on the measured-step span when
/// its Ritz value is a resolved negative curvature. Curvature outside that
/// span is not measured; in particular, a one-step Bofill update from zero
/// can create a spurious negative eigenvalue on a convex surface. Empty when
/// the secant has no accepted pair or the projection resolves no negative
/// mode.
inline std::optional<Eigen::VectorXd> secantResolvedNegativeMode(
    const SecantHessian& secant)
{
    if (!secant.available()) return std::nullopt;
    const Eigen::MatrixXd& basis = secant.measuredSteps();
    if (basis.rows() != secant.hessian().rows() || basis.cols() == 0)
        return std::nullopt;
    const Eigen::MatrixXd projected =
        basis.transpose() * secant.hessian() * basis;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
        0.5 * (projected + projected.transpose()));
    if (spectrum.info() != Eigen::Success ||
        !spectrum.eigenvalues().allFinite() ||
        !spectrum.eigenvectors().allFinite())
        throw std::runtime_error("secant curvature seed eigensolve failed");
    const double scale = spectrum.eigenvalues().cwiseAbs().maxCoeff();
    const double tolerance =
        scale * std::sqrt(std::numeric_limits<double>::epsilon());
    if (!(spectrum.eigenvalues()(0) < -tolerance)) return std::nullopt;
    Eigen::VectorXd mode = basis * spectrum.eigenvectors().col(0);
    const double norm = mode.norm();
    if (!(norm > 0.0) || !std::isfinite(norm))
        throw std::runtime_error("secant curvature seed mode is degenerate");
    mode /= norm;
    return mode;
}

/// A direction to seed a saddle search with, and the reason when it is not the
/// secant's.
struct SecantSeed {
    SecantSeedStatus status = SecantSeedStatus::NoAcceptedPair;
    /// The unit seed: the resolved negative mode sign-aligned with the current
    /// direction when `status` is Seeded, otherwise the normalised current
    /// direction, which is empty when it is unusable.
    Eigen::VectorXd direction;
};

[[nodiscard]] inline SecantSeed secantSeedDirection(
    const SecantHessian& secant, const Eigen::VectorXd& current_direction)
{
    SecantSeed seed;
    const double norm = current_direction.norm();
    const bool usable = current_direction.size() > 0 &&
                        current_direction.allFinite() && norm > 0.0 &&
                        std::isfinite(norm);
    if (usable) seed.direction = current_direction / norm;
    if (!secant.available()) {
        seed.status = SecantSeedStatus::NoAcceptedPair;
        return seed;
    }
    if (!usable) {
        seed.status = SecantSeedStatus::NoCurrentDirection;
        return seed;
    }
    if (seed.direction.size() != secant.hessian().rows()) {
        seed.status = SecantSeedStatus::DimensionMismatch;
        return seed;
    }
    std::optional<Eigen::VectorXd> mode = secantResolvedNegativeMode(secant);
    if (!mode) {
        seed.status = SecantSeedStatus::NoResolvedCurvature;
        return seed;
    }
    if (mode->dot(seed.direction) < 0.0) *mode *= -1.0;
    seed.direction = std::move(*mode);
    seed.status = SecantSeedStatus::Seeded;
    return seed;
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

/// Factor of a secant Hessian that a minimization Newton step may solve
/// with. Every eigenvalue has to exceed the square root of epsilon times the
/// largest magnitude, so the test has no units. Any other Hessian is refused
/// with its status and no factor.
struct SecantNewtonFactor {
    SecantSeedStatus status = SecantSeedStatus::NoAcceptedPair;
    Eigen::LLT<Eigen::MatrixXd> factor;
};

[[nodiscard]] inline SecantNewtonFactor secantNewtonFactor(
    const SecantHessian& secant)
{
    SecantNewtonFactor out;
    if (!secant.available()) return out;
    const Eigen::MatrixXd symmetric =
        0.5 * (secant.hessian() + secant.hessian().transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
        symmetric, Eigen::EigenvaluesOnly);
    if (spectrum.info() != Eigen::Success ||
        !spectrum.eigenvalues().allFinite()) {
        out.status = SecantSeedStatus::NotPositiveDefinite;
        return out;
    }
    const double scale = spectrum.eigenvalues().cwiseAbs().maxCoeff();
    if (!(scale > 0.0)) {
        out.status = SecantSeedStatus::NoResolvedCurvature;
        return out;
    }
    if (!(spectrum.eigenvalues().minCoeff() >
          scale * std::sqrt(std::numeric_limits<double>::epsilon()))) {
        out.status = SecantSeedStatus::NotPositiveDefinite;
        return out;
    }
    out.factor.compute(symmetric);
    out.status = out.factor.info() == Eigen::Success
                     ? SecantSeedStatus::Seeded
                     : SecantSeedStatus::NotPositiveDefinite;
    return out;
}

/// Which part of a secant Hessian may replace the model. WholeHessian takes
/// every resolved eigenvector of the secant Hessian, including curvature
/// outside the measured steps; the Hessian-driven walks rely on that. A
/// MeasuredSteps seed takes only the Ritz pairs of the Hessian projected onto
/// the measured steps, so a one-step update's unmeasured curvature never
/// reaches the model.
enum class SecantSeedSupport { WholeHessian, MeasuredSteps };

namespace detail {

/// Replace `model` on the resolved eigenvectors of `ritz`, which lives in the
/// coordinates of `basis` (the identity when `basis` is null), and leave the
/// orthogonal complement unchanged.
[[nodiscard]] inline SecantSeedStatus seedModelOnRitzSpan(
    Eigen::MatrixXd& model, const Eigen::MatrixXd& ritz,
    const Eigen::MatrixXd* basis)
{
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(ritz);
    if (spectrum.info() != Eigen::Success ||
        !spectrum.eigenvalues().allFinite() ||
        !spectrum.eigenvectors().allFinite())
        throw std::runtime_error("secant curvature seed eigensolve failed");
    const double scale = spectrum.eigenvalues().cwiseAbs().maxCoeff();
    const double tolerance =
        scale * std::sqrt(std::numeric_limits<double>::epsilon());
    Eigen::MatrixXd span(model.rows(), 0);
    Eigen::VectorXd values(0);
    for (Eigen::Index k = 0; k < spectrum.eigenvalues().size(); ++k) {
        if (!(std::abs(spectrum.eigenvalues()(k)) > tolerance)) continue;
        const Eigen::Index column = span.cols();
        span.conservativeResize(model.rows(), column + 1);
        values.conservativeResize(column + 1);
        span.col(column) =
            basis != nullptr
                ? Eigen::VectorXd(*basis * spectrum.eigenvectors().col(k))
                : Eigen::VectorXd(spectrum.eigenvectors().col(k));
        values(column) = spectrum.eigenvalues()(k);
    }
    if (span.cols() == 0) return SecantSeedStatus::NoResolvedCurvature;
    const Eigen::MatrixXd complement =
        Eigen::MatrixXd::Identity(model.rows(), model.cols()) -
        span * span.transpose();
    model = complement * model * complement +
            span * values.asDiagonal() * span.transpose();
    model = 0.5 * (model + model.transpose());
    return SecantSeedStatus::Seeded;
}

}  // namespace detail

/// Replace `model` on the range of `secant_hessian` with that Hessian's
/// action and leave the orthogonal complement unchanged. An eigenvalue is in
/// the range when its magnitude exceeds the square root of epsilon times the
/// largest magnitude, so the criterion has no units. A secant with no such
/// eigenvalue carries no curvature to seed, and `model` stays as it is.
[[nodiscard]] inline SecantSeedStatus seedHessianOnSecantRange(
    Eigen::MatrixXd& model, const Eigen::MatrixXd& secant_hessian)
{
    if (model.rows() == 0 || model.rows() != model.cols() ||
        secant_hessian.rows() != model.rows() ||
        secant_hessian.cols() != model.cols() || !model.allFinite() ||
        !secant_hessian.allFinite())
        throw std::invalid_argument(
            "secant curvature seed requires matching finite Hessians");
    const Eigen::MatrixXd symmetric =
        0.5 * (secant_hessian + secant_hessian.transpose());
    return detail::seedModelOnRitzSpan(model, symmetric, nullptr);
}

/// As above, but only on the Ritz pairs of `secant_hessian` projected onto the
/// span of `measured_steps`. Curvature outside that span is not evidence for
/// modifying the model. The tolerance is relative to the largest projected
/// magnitude. `measured_steps` must be expressed in the coordinates of
/// `model` and `secant_hessian`.
[[nodiscard]] inline SecantSeedStatus seedHessianOnMeasuredStepRange(
    Eigen::MatrixXd& model, const Eigen::MatrixXd& secant_hessian,
    const Eigen::MatrixXd& measured_steps)
{
    if (model.rows() == 0 || model.rows() != model.cols() ||
        secant_hessian.rows() != model.rows() ||
        secant_hessian.cols() != model.cols() || !model.allFinite() ||
        !secant_hessian.allFinite() || measured_steps.rows() != model.rows() ||
        !measured_steps.allFinite())
        throw std::invalid_argument(
            "secant curvature seed requires matching finite Hessians and "
            "steps");
    if (measured_steps.cols() == 0)
        return SecantSeedStatus::NoResolvedCurvature;
    const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> step_qr(measured_steps);
    const Eigen::Index rank = step_qr.rank();
    if (rank == 0) return SecantSeedStatus::NoResolvedCurvature;
    const Eigen::MatrixXd basis =
        step_qr.householderQ() * Eigen::MatrixXd::Identity(model.rows(), rank);
    const Eigen::MatrixXd symmetric =
        0.5 * (secant_hessian + secant_hessian.transpose());
    const Eigen::MatrixXd projected = basis.transpose() * symmetric * basis;
    return detail::seedModelOnRitzSpan(
        model, 0.5 * (projected + projected.transpose()), &basis);
}

/// Seed `model` from `secant`, whose Hessian is first weighted entry by entry
/// by `weight` (the mass weighting the model lives in). Refuses, leaving
/// `model` unchanged, when the secant has no accepted pair or was measured in
/// another dimension.
///
/// `support` picks the part of the weighted Hessian that is taken. A
/// MeasuredSteps seed projects onto the measured steps in the weighted
/// coordinates: `weight` is the outer product w w^T of the coordinate scale w
/// (M^{-1/2} for a mass weighting), so a Cartesian step s becomes s / w. The
/// two agree only when w is constant. In that mode the diagonal of `weight`
/// must be positive and finite, otherwise std::invalid_argument is thrown.
[[nodiscard]] inline SecantSeedStatus seedHessianFromSecant(
    Eigen::MatrixXd& model, const SecantHessian& secant,
    const Eigen::MatrixXd& weight,
    SecantSeedSupport support = SecantSeedSupport::WholeHessian)
{
    if (!secant.available()) return SecantSeedStatus::NoAcceptedPair;
    if (secant.hessian().rows() != model.rows() ||
        weight.rows() != model.rows() || weight.cols() != model.cols())
        return SecantSeedStatus::DimensionMismatch;
    const Eigen::MatrixXd weighted = secant.hessian().cwiseProduct(weight);
    if (support == SecantSeedSupport::WholeHessian)
        return seedHessianOnSecantRange(model, weighted);
    const Eigen::VectorXd diagonal = weight.diagonal();
    if (!(diagonal.array() > 0.0).all() || !diagonal.allFinite())
        throw std::invalid_argument(
            "measured-step secant seed requires a positive coordinate weight");
    if (secant.measuredSteps().cols() == 0)
        return SecantSeedStatus::NoResolvedCurvature;
    if (secant.measuredSteps().rows() != model.rows())
        return SecantSeedStatus::DimensionMismatch;
    const Eigen::MatrixXd steps =
        (secant.measuredSteps().array().colwise() / diagonal.array().sqrt())
            .matrix();
    return seedHessianOnMeasuredStepRange(model, weighted, steps);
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
