// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>

namespace gpr::optim {

/// Spectrum within an orthonormal measured basis. These eigenvalues certify
/// the measured subspace. The posterior spectrum carries the complement.
struct MeasuredCurvatureSpectrum {
    bool valid = false;
    Eigen::VectorXd curvatures;
    Eigen::MatrixXd modes;
    double resolution = std::numeric_limits<double>::infinity();
    /// Upper bound for the largest curvature of a refined two-mode pair,
    /// conditional on its componentwise empirical stencil-error envelope.
    double negative_pair_upper_bound = std::numeric_limits<double>::infinity();
};

/// Richardson Hessian actions and their signed truncation estimates in the
/// supplied orthonormal directions. These are measurements, not GP products.
struct RefinedCurvatureActions {
    Eigen::MatrixXd basis;
    Eigen::MatrixXd action;
    Eigen::MatrixXd error;
    Eigen::MatrixXd coarse_mean_gradient;
    Eigen::MatrixXd fine_mean_gradient;
};

/// Schedule a new pair measurement when the Ritz value resolves the change
/// between a rejected coarse proposal and its refined upper bound. This is
/// a probe-ordering estimate; only fresh refined actions certify a sign.
struct NegativeRitzPairRefinement {
    double threshold = 0.0;

    bool shouldRefine(const MeasuredCurvatureSpectrum& measured,
                      Eigen::Index dimension) const
    {
        constexpr Eigen::Index pair_calls = 8;
        return measured.valid && measured.curvatures.size() >= 2 &&
               pair_calls < 2 * (dimension - measured.curvatures.size()) &&
               measured.curvatures(1) < threshold;
    }

    void rejected(const MeasuredCurvatureSpectrum& measured,
                  const MeasuredCurvatureSpectrum& refined)
    {
        // A failed refinement supplies the gap a new Ritz value must cross.
        // Keeping the smaller threshold prevents unchanged pairs from being
        // measured repeatedly as the physical subspace grows.
        const double gap = std::max(0.0, refined.negative_pair_upper_bound);
        threshold = std::min(
            threshold, measured.curvatures(1) - gap - measured.resolution);
    }
};

/// Lower bound on the positive codimension-one restriction, conditional on
/// the complete stencil and refined weak directions' empirical error bounds.
/// Nonpositive results do not certify the index.
inline double refinedIndexOnePositiveLowerBound(
    const MeasuredCurvatureSpectrum& complete, Eigen::Index dimension,
    const RefinedCurvatureActions& refined)
{
    const double refused = -std::numeric_limits<double>::infinity();
    const Eigen::Index weak = refined.basis.cols();
    if (!complete.valid || dimension < 2 || weak < 1 || weak >= dimension ||
        complete.curvatures.size() != dimension ||
        complete.modes.cols() != dimension ||
        complete.modes.rows() < dimension ||
        refined.basis.rows() != complete.modes.rows() ||
        refined.action.rows() != refined.basis.rows() ||
        refined.action.cols() != weak ||
        refined.error.rows() != refined.basis.rows() ||
        refined.error.cols() != weak || !complete.curvatures.allFinite() ||
        !complete.modes.allFinite() || !refined.basis.allFinite() ||
        !refined.action.allFinite() || !refined.error.allFinite() ||
        !std::isfinite(complete.resolution) || complete.resolution < 0.0 ||
        !(complete.curvatures(0) < -complete.resolution))
        return refused;
    // The refined columns are the weak modes of the complete measured
    // spectrum. Any unresolved direction outside this block prevents a
    // positive lower bound for the untouched complement.
    if (!(refined.basis.array() == complete.modes.middleCols(1, weak).array())
             .all())
        return refused;
    const Eigen::Index tail = dimension - weak - 1;
    if (tail > 0 &&
        !(complete.curvatures.tail(tail).array() > complete.resolution).all())
        return refused;
    const double orthogonality_error =
        (complete.modes.transpose() * complete.modes -
         Eigen::MatrixXd::Identity(dimension, dimension))
            .norm();
    if (orthogonality_error > std::sqrt(std::numeric_limits<double>::epsilon()))
        return refused;

    const Eigen::MatrixXd projected =
        refined.basis.transpose() * refined.action;
    const Eigen::MatrixXd symmetric = 0.5 * (projected + projected.transpose());
    const Eigen::MatrixXd truncation =
        refined.basis.transpose() * refined.error;
    const Eigen::MatrixXd errors =
        0.5 * (truncation.cwiseAbs() + truncation.transpose().cwiseAbs()) +
        (0.5 * (projected - projected.transpose())).cwiseAbs();
    Eigen::MatrixXd nominal =
        Eigen::MatrixXd::Zero(dimension - 1, dimension - 1);
    Eigen::MatrixXd envelope = nominal;
    nominal.topLeftCorner(weak, weak) = symmetric;
    envelope.topLeftCorner(weak, weak) = errors;
    if (tail > 0) {
        const auto complement = complete.modes.rightCols(tail);
        const Eigen::MatrixXd coupling =
            complement.transpose() * refined.action;
        const Eigen::MatrixXd coupling_error =
            (complement.transpose() * refined.error).cwiseAbs();
        nominal.bottomLeftCorner(tail, weak) = coupling;
        nominal.topRightCorner(weak, tail) = coupling.transpose();
        envelope.bottomLeftCorner(tail, weak) = coupling_error;
        envelope.topRightCorner(weak, tail) = coupling_error.transpose();
        nominal.diagonal().tail(tail) =
            complete.curvatures.tail(tail).array() - complete.resolution;
    }
    Eigen::MatrixXd comparison = -nominal.cwiseAbs() - envelope;
    comparison.diagonal() = nominal.diagonal() - envelope.diagonal();
    // For any physical vector, this matrix bounds the positive restriction's
    // quadratic form at its absolute coordinates. The tail bound is in the
    // Loewner order; refined cross terms retain their componentwise errors.
    if (!comparison.allFinite()) return refused;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(
        comparison, Eigen::EigenvaluesOnly);
    if (spectrum.info() != Eigen::Success) return refused;
    const double roundoff =
        (orthogonality_error +
         64.0 * std::numeric_limits<double>::epsilon() * dimension) *
        (comparison.norm() + refined.action.norm() + refined.error.norm() +
         complete.curvatures.norm());
    const double comparison_lower = spectrum.eigenvalues()(0) - roundoff;
    if (comparison_lower > 0.0) return comparison_lower;

    // Sign cycles can make the magnitude comparison indefinite even when
    // the measured restriction is positive. When each entry of D is bounded
    // by the corresponding envelope entry, Frobenius Cauchy-Schwarz gives
    // abs(v^T D v) <= ||envelope||_F ||v||^2. The untouched
    // tail adds a positive-semidefinite remainder to nominal, so Weyl's
    // bound retains the measured signs without weakening the error bounds.
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> signed_spectrum(
        nominal, Eigen::EigenvaluesOnly);
    if (signed_spectrum.info() != Eigen::Success) return comparison_lower;
    const double signed_lower =
        signed_spectrum.eigenvalues()(0) - envelope.norm() - roundoff;
    return std::max(comparison_lower, signed_lower);
}

/// Symmetrize measured Hessian actions and retain their common empirical
/// resolution. Asymmetry and roundoff do not bound symmetric truncation error.
inline MeasuredCurvatureSpectrum analyzeMeasuredCurvature(
    const Eigen::MatrixXd& basis, const Eigen::MatrixXd& action)
{
    MeasuredCurvatureSpectrum out;
    if (basis.cols() == 0 || basis.rows() != action.rows() ||
        basis.cols() != action.cols() || !basis.allFinite() ||
        !action.allFinite())
        return out;
    const Eigen::MatrixXd projected = basis.transpose() * action;
    const Eigen::MatrixXd reduced = 0.5 * (projected + projected.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(reduced);
    if (spectrum.info() != Eigen::Success ||
        !spectrum.eigenvalues().allFinite())
        return out;
    out.curvatures = spectrum.eigenvalues();
    out.modes = basis * spectrum.eigenvectors();
    out.resolution = std::max(
        (0.5 * (projected - projected.transpose())).norm(),
        std::numeric_limits<double>::epsilon() * basis.cols() * reduced.norm());
    out.valid = out.modes.allFinite() && std::isfinite(out.resolution);
    return out;
}

/// Cartesian Hessian of a complete measured expansion that resolves no
/// negative curvature. The basis must span the supplied physical space, so
/// the excluded rigid directions carry zero curvature. Empty when the
/// expansion is incomplete or invalid, or when its lowest curvature lies
/// below minus its own resolution.
inline Eigen::MatrixXd measuredIndexZeroHessian(const Eigen::MatrixXd& basis,
                                                const Eigen::MatrixXd& physical,
                                                const Eigen::MatrixXd& action)
{
    if (physical.cols() == 0 || basis.rows() != physical.rows() ||
        basis.cols() != physical.cols())
        return {};
    const MeasuredCurvatureSpectrum spectrum =
        analyzeMeasuredCurvature(basis, action);
    if (!spectrum.valid || !(spectrum.curvatures(0) >= -spectrum.resolution))
        return {};
    return spectrum.modes * spectrum.curvatures.asDiagonal() *
           spectrum.modes.transpose();
}

/// Independent part of a measured lowest-mode action at a fixed midpoint.
/// Two projection passes keep stiff directions out of the retained basis;
/// a residual within projection roundoff supplies no new measured column.
inline Eigen::VectorXd measuredModeExpansion(const Eigen::MatrixXd& basis,
                                             const Eigen::MatrixXd& physical,
                                             const Eigen::VectorXd& action)
{
    if (basis.rows() != physical.rows() || action.size() != basis.rows() ||
        basis.cols() >= physical.cols() || !basis.allFinite() ||
        !physical.allFinite() || !action.allFinite())
        return {};
    Eigen::VectorXd direction = physical * (physical.transpose() * action);
    const double scale = direction.stableNorm();
    for (int pass = 0; pass < 2; ++pass)
        direction -= basis * (basis.transpose() * direction).eval();
    const double norm = direction.stableNorm();
    const double roundoff =
        64.0 * std::numeric_limits<double>::epsilon() * basis.rows() * scale;
    if (!(norm > roundoff) || !std::isfinite(norm)) return {};
    return direction / norm;
}

/// Positive least-squares scale of a prior's measured Hessian actions.
/// Orthogonal changes of physical basis and curvature units preserve this
/// fit. A zero or oppositely correlated prior supplies no positive scale.
/// Leave-one-direction-out prediction must improve on the unscaled prior.
/// This calibrates probe proposals; measured actions determine the index.
inline double measuredCurvaturePriorScale(const Eigen::MatrixXd& prior,
                                          const Eigen::MatrixXd& basis,
                                          const Eigen::MatrixXd& action)
{
    if (prior.rows() == 0 || prior.rows() != prior.cols() ||
        basis.rows() != prior.rows() || basis.cols() < 2 ||
        action.rows() != basis.rows() || action.cols() != basis.cols() ||
        !prior.allFinite() || !basis.allFinite() || !action.allFinite())
        return 1.0;
    Eigen::MatrixXd predicted = (0.5 * prior + 0.5 * prior.transpose()) * basis;
    if (!predicted.allFinite()) return 1.0;
    const double magnitude =
        std::max(predicted.cwiseAbs().maxCoeff(), action.cwiseAbs().maxCoeff());
    if (!(magnitude > 0.0)) return 1.0;
    predicted /= magnitude;
    const Eigen::MatrixXd measured = action / magnitude;
    const double denominator = predicted.squaredNorm();
    if (!(denominator > 0.0)) return 1.0;
    const double scale = predicted.cwiseProduct(measured).sum() / denominator;
    if (!(scale > 0.0) || !std::isfinite(scale) ||
        (scale > 1.0 && prior.cwiseAbs().maxCoeff() >
                            std::numeric_limits<double>::max() / scale))
        return 1.0;
    const Eigen::VectorXd column_norms =
        predicted.colwise().squaredNorm().transpose();
    const Eigen::VectorXd column_products =
        predicted.cwiseProduct(measured).colwise().sum().transpose();
    const double numerator = column_products.sum();
    double predicted_error = 0.0;
    const double roundoff =
        64.0 * std::numeric_limits<double>::epsilon() * predicted.size();
    for (Eigen::Index j = 0; j < basis.cols(); ++j) {
        const double remaining = denominator - column_norms(j);
        if (!(remaining > roundoff * denominator)) return 1.0;
        const double held_out_scale =
            (numerator - column_products(j)) / remaining;
        if (!(held_out_scale > 0.0) || !std::isfinite(held_out_scale))
            return 1.0;
        predicted_error +=
            (measured.col(j) - held_out_scale * predicted.col(j)).squaredNorm();
    }
    const double unscaled_error = (measured - predicted).squaredNorm();
    if (!(predicted_error + roundoff * (predicted_error + unscaled_error) <
          unscaled_error))
        return 1.0;
    return scale;
}

/// Least-change symmetric completion of measured columns over a prior.
/// An orthonormal basis fixes its measured block and cross terms; the
/// unmeasured block keeps the prior. Incompatible columns are symmetrized
/// within the measured block. This operator supplies proposals, not signs.
inline Eigen::MatrixXd completeMeasuredHessian(const Eigen::MatrixXd& prior,
                                               const Eigen::MatrixXd& basis,
                                               const Eigen::MatrixXd& action)
{
    if (prior.rows() == 0 || prior.rows() != prior.cols() ||
        basis.rows() != prior.rows() || action.rows() != basis.rows() ||
        action.cols() != basis.cols() || !prior.allFinite() ||
        !basis.allFinite() || !action.allFinite())
        return {};
    const double tolerance =
        std::sqrt(std::numeric_limits<double>::epsilon() * prior.rows());
    if ((basis.transpose() * basis -
         Eigen::MatrixXd::Identity(basis.cols(), basis.cols()))
            .norm() > tolerance)
        return {};
    const Eigen::MatrixXd symmetric = 0.5 * (prior + prior.transpose());
    const Eigen::MatrixXd residual = action - symmetric * basis;
    const Eigen::MatrixXd measured = basis.transpose() * residual;
    Eigen::MatrixXd completed =
        symmetric + residual * basis.transpose() + basis * residual.transpose();
    completed -=
        basis * (0.5 * (measured + measured.transpose())) * basis.transpose();
    completed = (0.5 * (completed + completed.transpose())).eval();
    return completed.allFinite() ? completed : Eigen::MatrixXd{};
}

/// Cartesian curvature of a displacement whose harmonic wavenumber is
/// `wavenumber` (cm^-1): (2 pi c nu)^2 u^T M u / u^T u, in eV/A^2 for masses
/// in amu. A softer direction is below that frequency resolution whatever
/// its sign. Zero when no masses are given or the sizes disagree.
inline double curvatureAtWavenumber(double wavenumber,
                                    const Eigen::VectorXd& direction,
                                    const Eigen::VectorXd& atomic_masses)
{
    if (!(wavenumber > 0.0) || atomic_masses.size() == 0 ||
        direction.size() != 3 * atomic_masses.size())
        return 0.0;
    const double norm = direction.squaredNorm();
    if (!(norm > 0.0) || !std::isfinite(norm)) return 0.0;
    double mass = 0.0;
    for (Eigen::Index atom = 0; atom < atomic_masses.size(); ++atom)
        mass +=
            atomic_masses(atom) * direction.segment<3>(3 * atom).squaredNorm();
    // (2 pi c)^2 amu in eV/A^2 per cm^-2.
    constexpr double units = 3.6773913171220107e-06;
    return units * wavenumber * wavenumber * mass / norm;
}

/// One mode of a measured completion: where a curvature model that
/// reproduces every measured column places that curvature.
struct CompletedSecondMode {
    bool valid = false;
    /// Curvature of the proposed unit direction in the completion.
    double curvature = std::numeric_limits<double>::infinity();
    /// Its unit direction.
    Eigen::VectorXd mode;
    /// Normalized part of the eigenvector outside the measured span; empty
    /// when the mode lies in the span, where the measured Ritz values
    /// already carry its sign.
    Eigen::VectorXd unmeasured;
};

/// The direction a completion proposes for measurement: its k-th lowest
/// mode (the second by default). `completed` is a symmetric completion of
/// the columns measured along the orthonormal `basis`. This supplies a
/// proposal, not a sign.
inline CompletedSecondMode completedSecondMode(const Eigen::MatrixXd& completed,
                                               const Eigen::MatrixXd& basis,
                                               Eigen::Index k = 1)
{
    CompletedSecondMode out;
    if (k < 0 || completed.rows() <= k ||
        completed.rows() != completed.cols() ||
        basis.rows() != completed.rows() || !completed.allFinite() ||
        !basis.allFinite())
        return out;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(completed);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
        return out;
    out.curvature = solver.eigenvalues()(k);
    out.mode = solver.eigenvectors().col(k);
    Eigen::VectorXd residual = out.mode;
    for (int pass = 0; pass < 2; ++pass)
        residual -= basis * (basis.transpose() * residual).eval();
    const double norm = residual.norm();
    if (norm > std::sqrt(std::numeric_limits<double>::epsilon() *
                         static_cast<double>(residual.size())))
        out.unmeasured = residual / norm;
    out.valid = true;
    return out;
}

/// Eliminate a measured negative direction by congruence before choosing
/// another probe. For H = [a b^T; b D], a < 0, the remaining inertia is
/// that of D - b b^T/a. Lifting its mode y to [-b^T y/a; y] preserves
/// the sign of its quadratic form. This orders measurements only; the
/// measured Ritz pair and the final oracle stencil decide the index.
inline CompletedSecondMode completedAdditionalNegativeMode(
    const Eigen::MatrixXd& completed, const Eigen::MatrixXd& basis,
    const Eigen::VectorXd& negative_mode)
{
    CompletedSecondMode out;
    const Eigen::Index dimension = completed.rows();
    if (dimension < 2 || completed.cols() != dimension ||
        basis.rows() != dimension || negative_mode.size() != dimension ||
        !completed.allFinite() || !basis.allFinite() ||
        !negative_mode.allFinite())
        return out;
    const double norm = negative_mode.stableNorm();
    const double scale = completed.cwiseAbs().maxCoeff();
    if (!(norm > 0.0) || !std::isfinite(norm) || !(scale > 0.0)) return out;
    const Eigen::VectorXd axis = negative_mode / norm;
    const Eigen::MatrixXd symmetric =
        (0.5 * (completed / scale) + 0.5 * (completed.transpose() / scale));
    const Eigen::VectorXd action = symmetric * axis;
    const double pivot = axis.dot(action);
    const double floor = 64.0 * std::numeric_limits<double>::epsilon() *
                         dimension * symmetric.norm();
    if (!(pivot < -floor)) return out;
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(axis);
    const Eigen::MatrixXd orthogonal =
        qr.householderQ() * Eigen::MatrixXd::Identity(dimension, dimension);
    const Eigen::MatrixXd complement = orthogonal.rightCols(dimension - 1);
    const Eigen::VectorXd coupling = complement.transpose() * action;
    Eigen::MatrixXd schur = complement.transpose() * symmetric * complement;
    schur.noalias() -= (coupling / pivot) * coupling.transpose();
    schur = (0.5 * (schur + schur.transpose())).eval();
    if (!schur.allFinite()) return out;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(schur);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
        return out;
    const Eigen::VectorXd transverse = solver.eigenvectors().col(0);
    Eigen::VectorXd lifted =
        complement * transverse - axis * (coupling.dot(transverse) / pivot);
    const double lifted_norm = lifted.stableNorm();
    if (!(lifted_norm > 0.0) || !std::isfinite(lifted_norm)) return out;
    out.mode = lifted / lifted_norm;
    out.curvature = out.mode.dot(symmetric * out.mode) * scale;
    if (!std::isfinite(out.curvature)) return CompletedSecondMode{};
    Eigen::VectorXd residual = out.mode;
    for (int pass = 0; pass < 2; ++pass)
        residual -= basis * (basis.transpose() * residual).eval();
    const double outside = residual.stableNorm();
    if (outside > std::sqrt(std::numeric_limits<double>::epsilon() * dimension))
        out.unmeasured = residual / outside;
    out.valid = true;
    return out;
}

/// Expand toward the second mode of a measured completion when a prior is
/// available, then the second Ritz residual. An invariant subspace needs an
/// independent seed; the physical basis guarantees complement coverage.
inline Eigen::VectorXd nextMeasuredCurvatureDirection(
    const Eigen::MatrixXd& basis, const Eigen::MatrixXd& action,
    const MeasuredCurvatureSpectrum& spectrum, const Eigen::MatrixXd& physical,
    const Eigen::MatrixXd& preferred,
    const Eigen::MatrixXd& prior = Eigen::MatrixXd{})
{
    if (!spectrum.valid || spectrum.modes.cols() < 2 ||
        basis.rows() != action.rows() || basis.cols() != action.cols() ||
        physical.rows() != basis.rows() || physical.cols() <= basis.cols())
        return {};
    const double independence =
        std::sqrt(std::numeric_limits<double>::epsilon() * basis.rows());
    const auto orthogonal = [&](Eigen::VectorXd direction) -> Eigen::VectorXd {
        if (direction.size() != basis.rows() || !direction.allFinite())
            return {};
        direction = (physical * (physical.transpose() * direction)).eval();
        for (int pass = 0; pass < 2; ++pass)
            direction -= basis * (basis.transpose() * direction).eval();
        return direction;
    };
    if (prior.rows() == basis.rows() && prior.cols() == basis.rows()) {
        const Eigen::MatrixXd completed = completeMeasuredHessian(
            physical.transpose() * prior * physical,
            physical.transpose() * basis, physical.transpose() * action);
        if (completed.rows() == physical.cols()) {
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> proposed(
                completed);
            if (proposed.info() == Eigen::Success) {
                for (Eigen::Index mode = 1;
                     mode < proposed.eigenvectors().cols(); ++mode) {
                    const Eigen::VectorXd direction = orthogonal(
                        physical * proposed.eigenvectors().col(mode));
                    if (direction.size() && direction.norm() > independence)
                        return direction.normalized();
                }
            }
        }
    }
    Eigen::VectorXd residual =
        orthogonal(action * (basis.transpose() * spectrum.modes.col(1)));
    const double residual_floor =
        std::max(spectrum.resolution, independence * action.norm());
    if (residual.size() && residual.norm() > residual_floor)
        return residual.normalized();
    for (const auto* candidates: {&preferred, &physical}) {
        if (candidates->rows() != basis.rows()) continue;
        for (Eigen::Index column = 0; column < candidates->cols(); ++column) {
            Eigen::VectorXd direction = orthogonal(candidates->col(column));
            if (direction.size() && direction.norm() > independence)
                return direction.normalized();
        }
    }
    return {};
}

/// Outcome of a search for a second negative mode beyond a measured block.
struct SecondModeSearch {
    bool valid = false;
    /// The second Ritz curvature lies below minus the error of the block:
    /// by Courant-Fischer the whole Hessian has a second negative mode.
    bool negative = false;
    /// Second Ritz curvature of the measured block.
    double second = std::numeric_limits<double>::infinity();
    /// Second curvature of the model completed with the measured block, at
    /// or below the measured one by Cauchy interlacing.
    double predicted = std::numeric_limits<double>::infinity();
    /// Directions measured by the search.
    Eigen::Index measured = 0;
    /// The measured block with the directions of the search appended.
    Eigen::MatrixXd basis;
    Eigen::MatrixXd action;
};

/// Measure the directions in which a curvature model can hide a second
/// negative mode, until one is found, the completed model expects the
/// measured second curvature to stand, or `limit` directions are spent.
/// `basis` and `action` hold the block measured so far and `error` the error
/// of its curvatures. Each direction is what the second mode of the completed
/// model has outside the measured span: Davidson's correction of the second
/// Ritz vector, doi:10.1016/0021-9991(75)90065-0, with the model as the
/// operator between unmeasured directions. Finite differences as actions
/// make it the characterization of a stationary point of
/// doi:10.1063/1.4871660. A model that hides a mode predicts it too high, and
/// the first directions only lean toward it, so the prediction cannot end the
/// search before three are measured. `measure` returns the Hessian action of a
/// unit direction, or an empty vector when it cannot, which leaves the search
/// invalid.
template <typename Measure>
SecondModeSearch searchSecondNegativeMode(const Eigen::MatrixXd& model,
                                          const Eigen::MatrixXd& physical,
                                          const Eigen::MatrixXd& basis,
                                          const Eigen::MatrixXd& action,
                                          double error, Eigen::Index limit,
                                          Measure&& measure)
{
    constexpr Eigen::Index least = 3;
    // The measured second curvature stands while the completed model keeps
    // more than this part of it.
    constexpr double standing = 0.5;
    SecondModeSearch out;
    out.basis = basis;
    out.action = action;
    if (model.rows() != physical.rows() || model.cols() != physical.rows())
        return out;
    const Eigen::MatrixXd reduced = physical.transpose() * model * physical;
    const double resolved = std::isfinite(error)
                                ? std::max(error, 0.0)
                                : std::numeric_limits<double>::infinity();
    for (;;) {
        const MeasuredCurvatureSpectrum ritz =
            analyzeMeasuredCurvature(out.basis, out.action);
        if (!ritz.valid || ritz.curvatures.size() < 2) return out;
        out.second = ritz.curvatures(1);
        out.negative = out.second < -resolved;
        const Eigen::MatrixXd span = physical.transpose() * out.basis;
        const CompletedSecondMode expected = completedSecondMode(
            completeMeasuredHessian(reduced, span,
                                    physical.transpose() * out.action),
            span);
        if (!expected.valid) return out;
        out.predicted = expected.curvature;
        const bool stands =
            out.second > 0.0 && out.predicted > standing * out.second;
        if (out.negative || out.measured >= limit ||
            (stands && out.measured >= least))
            break;
        const Eigen::VectorXd direction = nextMeasuredCurvatureDirection(
            out.basis, out.action, ritz, physical, Eigen::MatrixXd{}, model);
        if (direction.size() == 0) break;
        const Eigen::VectorXd column = measure(direction);
        if (column.size() != model.rows() || !column.allFinite()) return out;
        const Eigen::Index filled = out.basis.cols();
        out.basis.conservativeResize(Eigen::NoChange, filled + 1);
        out.action.conservativeResize(Eigen::NoChange, filled + 1);
        out.basis.col(filled) = direction;
        out.action.col(filled) = column;
        ++out.measured;
    }
    out.valid = true;
    return out;
}

/// Expand by independent physical directions that can share an oracle batch.
/// The leading column follows the completed prior or second Ritz residual.
/// Further residuals and physical seeds fill its orthogonal complement.
inline Eigen::MatrixXd nextMeasuredCurvatureDirections(
    const Eigen::MatrixXd& basis, const Eigen::MatrixXd& action,
    const MeasuredCurvatureSpectrum& spectrum, const Eigen::MatrixXd& physical,
    const Eigen::MatrixXd& preferred, Eigen::Index count,
    const Eigen::MatrixXd& prior = Eigen::MatrixXd{})
{
    const Eigen::VectorXd first = nextMeasuredCurvatureDirection(
        basis, action, spectrum, physical, preferred, prior);
    if (count <= 0 || first.size() != basis.rows()) return {};
    count = std::min(count, physical.cols() - basis.cols());
    Eigen::MatrixXd directions(basis.rows(), count);
    directions.col(0) = first;
    Eigen::Index filled = 1;
    const double independence =
        std::sqrt(std::numeric_limits<double>::epsilon() * basis.rows());
    const auto append = [&](Eigen::VectorXd candidate) {
        if (filled == count || candidate.size() != basis.rows() ||
            !candidate.allFinite())
            return;
        candidate = (physical * (physical.transpose() * candidate)).eval();
        for (int pass = 0; pass < 2; ++pass) {
            candidate -= basis * (basis.transpose() * candidate).eval();
            candidate -=
                directions.leftCols(filled) *
                (directions.leftCols(filled).transpose() * candidate).eval();
        }
        const double norm = candidate.norm();
        if (norm > independence) directions.col(filled++) = candidate / norm;
    };
    for (Eigen::Index mode = 0; mode < spectrum.modes.cols() && filled < count;
         ++mode) {
        const Eigen::VectorXd residual =
            action * (basis.transpose() * spectrum.modes.col(mode));
        // Numerical remnants of an invariant Ritz vector must not outrank
        // an independent physical seed.
        const double floor =
            std::max(spectrum.resolution, independence * action.norm());
        Eigen::VectorXd orthogonal =
            physical * (physical.transpose() * residual);
        orthogonal -= basis * (basis.transpose() * orthogonal).eval();
        if (orthogonal.norm() > floor) append(residual);
    }
    for (const auto* candidates: {&preferred, &physical}) {
        if (candidates->rows() != basis.rows()) continue;
        for (Eigen::Index column = 0;
             column < candidates->cols() && filled < count; ++column)
            append(candidates->col(column));
    }
    return directions.leftCols(filled);
}

/// Refine a measured subspace using central stencils at h and 2h. The
/// projected leading truncation correction supplies an empirical resolution;
/// it is not a bound on arbitrary higher derivatives of the potential.
inline MeasuredCurvatureSpectrum analyzeRefinedMeasuredCurvature(
    const Eigen::MatrixXd& basis, const Eigen::MatrixXd& at_h,
    const Eigen::MatrixXd& at_2h)
{
    if (at_h.rows() != at_2h.rows() || at_h.cols() != at_2h.cols() ||
        !at_h.allFinite() || !at_2h.allFinite())
        return {};
    const Eigen::MatrixXd refined_action = (4.0 * at_h - at_2h) / 3.0;
    auto out = analyzeMeasuredCurvature(basis, refined_action);
    if (!out.valid) return out;
    const Eigen::MatrixXd truncation =
        basis.transpose() * ((at_2h - at_h) / 3.0);
    out.resolution = std::max(out.resolution, truncation.norm());
    out.valid = std::isfinite(out.resolution);
    if (out.valid && basis.cols() == 2) {
        const Eigen::Matrix2d projected = basis.transpose() * refined_action;
        const Eigen::Matrix2d symmetric =
            0.5 * (projected + projected.transpose());
        const Eigen::Matrix2d errors =
            0.5 * (truncation.cwiseAbs() + truncation.transpose().cwiseAbs()) +
            (0.5 * (projected - projected.transpose())).cwiseAbs();
        // For every symmetric entry error inside this envelope, its
        // quadratic form at v is bounded above by the majorant at abs(v).
        // This retains large errors on stiff modes instead of assigning
        // them to the weak mode through a common matrix norm.
        const double first = symmetric(0, 0) + errors(0, 0);
        const double second = symmetric(1, 1) + errors(1, 1);
        const double high = std::max(first, second);
        const double half_gap = 0.5 * high - 0.5 * std::min(first, second);
        const double coupling = std::abs(symmetric(0, 1)) + errors(0, 1);
        const double denominator = std::hypot(half_gap, coupling) + half_gap;
        const double roundoff =
            64.0 * std::numeric_limits<double>::epsilon() *
            (symmetric.cwiseAbs().sum() + errors.cwiseAbs().sum());
        const double upper =
            high +
            (denominator > 0.0 ? coupling * (coupling / denominator) : 0.0) +
            roundoff;
        if (std::isfinite(upper)) out.negative_pair_upper_bound = upper;
    }
    return out;
}

/// Measure central actions at h and h/2 in one owned batch. The evaluator
/// accepts row-wise Cartesian positions, returns their energy gradients, and
/// owns distribution and retention of every true observation.
template <typename Evaluate>
MeasuredCurvatureSpectrum refineMeasuredCurvature(
    const Eigen::VectorXd& center, const Eigen::MatrixXd& basis, double step,
    Evaluate&& evaluate, RefinedCurvatureActions* actions = nullptr)
{
    if (actions) *actions = {};
    if (center.size() == 0 || basis.rows() != center.size() ||
        basis.cols() == 0 || !center.allFinite() || !basis.allFinite() ||
        !(step > 0.0) || !std::isfinite(step))
        return {};
    Eigen::MatrixXd positions(4 * basis.cols(), center.size());
    for (Eigen::Index j = 0; j < basis.cols(); ++j) {
        const Eigen::VectorXd offset = step * basis.col(j);
        positions.row(4 * j) = (center + offset).transpose();
        positions.row(4 * j + 1) = (center - offset).transpose();
        positions.row(4 * j + 2) = (center + 0.5 * offset).transpose();
        positions.row(4 * j + 3) = (center - 0.5 * offset).transpose();
    }
    const Eigen::MatrixXd gradients = evaluate(positions);
    if (gradients.rows() != positions.rows() ||
        gradients.cols() != positions.cols() || !gradients.allFinite())
        return {};
    Eigen::MatrixXd coarse(basis.rows(), basis.cols()),
        fine(basis.rows(), basis.cols());
    for (Eigen::Index j = 0; j < basis.cols(); ++j) {
        coarse.col(j) =
            (gradients.row(4 * j) - gradients.row(4 * j + 1)).transpose() /
            (2.0 * step);
        fine.col(j) =
            (gradients.row(4 * j + 2) - gradients.row(4 * j + 3)).transpose() /
            step;
    }
    if (actions) {
        actions->basis = basis;
        actions->action = (4.0 * fine - coarse) / 3.0;
        actions->error = (coarse - fine) / 3.0;
        actions->coarse_mean_gradient.resize(basis.rows(), basis.cols());
        actions->fine_mean_gradient.resize(basis.rows(), basis.cols());
        for (Eigen::Index j = 0; j < basis.cols(); ++j) {
            actions->coarse_mean_gradient.col(j) =
                (0.5 * (gradients.row(4 * j) + gradients.row(4 * j + 1)))
                    .transpose();
            actions->fine_mean_gradient.col(j) =
                (0.5 * (gradients.row(4 * j + 2) + gradients.row(4 * j + 3)))
                    .transpose();
        }
    }
    return analyzeRefinedMeasuredCurvature(basis, fine, coarse);
}

/// Refine every unresolved positive mode while retaining the measured lower
/// bound on the rest of the complete physical space. The evaluator owns
/// every acquisition, including repeated positions and their multiplicities.
template <typename Evaluate>
double refinePositiveCurvatureComplement(
    const MeasuredCurvatureSpectrum& complete, Eigen::Index dimension,
    const Eigen::VectorXd& center, double step, Evaluate&& evaluate)
{
    const double refused = -std::numeric_limits<double>::infinity();
    if (!complete.valid || dimension < 2 ||
        complete.curvatures.size() != dimension ||
        complete.modes.cols() != dimension ||
        !(complete.curvatures(0) < -complete.resolution))
        return refused;
    Eigen::Index weak = 0;
    while (weak + 1 < dimension &&
           complete.curvatures(weak + 1) <= complete.resolution)
        ++weak;
    if (weak == 0) return complete.curvatures(1) - complete.resolution;
    RefinedCurvatureActions refined;
    const auto spectrum = refineMeasuredCurvature(
        center, complete.modes.middleCols(1, weak), step, evaluate, &refined);
    if (!spectrum.valid) return refused;
    return refinedIndexOnePositiveLowerBound(complete, dimension, refined);
}

}  // namespace gpr::optim
