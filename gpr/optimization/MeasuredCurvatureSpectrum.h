// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>

namespace gpr::optim {

/// Spectrum within an orthonormal measured basis. A complete physical basis
/// is required to infer the full saddle index from these eigenvalues.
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
};

/// Lower bound on the positive codimension-one restriction, conditional on
/// the complete stencil and refined weak directions' empirical error bounds.
/// Nonpositive results do not certify the index.
inline double refinedIndexOnePositiveLowerBound(
    const MeasuredCurvatureSpectrum&, Eigen::Index,
    const RefinedCurvatureActions&)
{
    return -std::numeric_limits<double>::infinity();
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

/// Expand the measured space along the second Ritz residual. An invariant
/// subspace needs an independent seed: preferred modes order that search,
/// and the physical basis guarantees coverage of the remaining complement.
inline Eigen::VectorXd nextMeasuredCurvatureDirection(
    const Eigen::MatrixXd& basis, const Eigen::MatrixXd& action,
    const MeasuredCurvatureSpectrum& spectrum, const Eigen::MatrixXd& physical,
    const Eigen::MatrixXd& preferred)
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
        // quadratic form at v is bounded above by the majorant at |v|.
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
            high + (denominator > 0.0 ? coupling * (coupling / denominator)
                                      : 0.0) +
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
    Evaluate&& evaluate)
{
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
    return analyzeRefinedMeasuredCurvature(basis, fine, coarse);
}

}  // namespace gpr::optim
