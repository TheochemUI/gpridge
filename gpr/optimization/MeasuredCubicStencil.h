// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

#include "MeasuredCurvatureSpectrum.h"
#include "StationaryCurvature.h"

namespace gpr::optim {

struct MeasuredDirectionalCubic {
    bool valid = false;
    double coefficient = 0.0;
    double error = std::numeric_limits<double>::infinity();
};

/// The complete cubic within a refined two-dimensional plane. Even gradient
/// residuals at h and h/2 identify its four symmetric coefficients. Richardson
/// extrapolation removes the leading fifth-energy-derivative term. The error
/// is an empirical stencil estimate plus roundoff, not a global Taylor bound.
inline MeasuredDirectionalCubic refinedDirectionalCubic(
    const RefinedCurvatureActions& stencil,
    const Eigen::VectorXd& center_gradient, const Eigen::VectorXd& mode,
    double step)
{
    MeasuredDirectionalCubic out;
    const auto& basis = stencil.basis;
    const auto& coarse_mean = stencil.coarse_mean_gradient;
    const auto& fine_mean = stencil.fine_mean_gradient;
    if (basis.cols() != 2 || basis.rows() != center_gradient.size() ||
        mode.size() != basis.rows() || coarse_mean.rows() != basis.rows() ||
        fine_mean.rows() != basis.rows() || coarse_mean.cols() != 2 ||
        fine_mean.cols() != 2 || !basis.allFinite() ||
        !center_gradient.allFinite() || !mode.allFinite() ||
        !coarse_mean.allFinite() || !fine_mean.allFinite() || !(step > 0.0) ||
        !std::isfinite(step))
        return out;
    const double eps = std::numeric_limits<double>::epsilon();
    const Eigen::Vector2d overlaps = basis.transpose() * mode;
    if ((basis.transpose() * basis - Eigen::Matrix2d::Identity()).norm() >
            std::sqrt(eps) ||
        (mode - basis * overlaps).norm() >
            std::sqrt(eps) * std::max(1.0, mode.norm()))
        return out;
    out.error = 0.0;
    for (Eigen::Index j = 0; j < 2; ++j) {
        const Eigen::VectorXd coarse =
            (2.0 / (step * step)) * (coarse_mean.col(j) - center_gradient);
        const Eigen::VectorXd fine =
            (8.0 / (step * step)) * (fine_mean.col(j) - center_gradient);
        const Eigen::VectorXd refined = (4.0 * fine - coarse) / 3.0;
        const Eigen::VectorXd roundoff =
            (64.0 * eps / (step * step)) *
            (coarse_mean.col(j).cwiseAbs() + fine_mean.col(j).cwiseAbs() +
             2.0 * center_gradient.cwiseAbs());
        const Eigen::VectorXd error =
            ((coarse - fine) / 3.0).cwiseAbs() + roundoff;
        const double overlap = overlaps(j);
        out.coefficient += measuredCubicColumnContribution(
            overlap, mode.dot(refined), basis.col(j).dot(refined));
        out.error +=
            overlap * overlap *
            (3.0 * mode.cwiseAbs().dot(error) +
             2.0 * std::abs(overlap) * basis.col(j).cwiseAbs().dot(error));
    }
    out.valid = std::isfinite(out.coefficient) && std::isfinite(out.error);
    return out;
}

}  // namespace gpr::optim
