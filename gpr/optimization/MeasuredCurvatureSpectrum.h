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
};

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
    auto out = analyzeMeasuredCurvature(basis, (4.0 * at_h - at_2h) / 3.0);
    if (!out.valid) return out;
    const Eigen::MatrixXd truncation =
        basis.transpose() * ((at_2h - at_h) / 3.0);
    out.resolution = std::max(out.resolution, truncation.norm());
    out.valid = std::isfinite(out.resolution);
    return out;
}

}  // namespace gpr::optim
