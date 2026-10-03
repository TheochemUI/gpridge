// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
#pragma once

#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <utility>

namespace gpr::optim {

/// Minimize ||g + H s||^2 within a Euclidean trust radius on a supplied
/// orthonormal Hessian spectrum. The normal equations give
/// s_i = -lambda_i g_i / (lambda_i^2 + shift), with shift >= 0.
/// This is a local force-root proposal; the measured saddle index decides
/// whether a converged root belongs to the saddle search.
inline Eigen::VectorXd spectralResidualStep(const Eigen::VectorXd& eigenvalues,
                                            const Eigen::MatrixXd& modes,
                                            const Eigen::VectorXd& gradient,
                                            double radius)
{
    if (eigenvalues.size() == 0 || modes.cols() != eigenvalues.size() ||
        modes.rows() != gradient.size() || !eigenvalues.allFinite() ||
        !modes.allFinite() || !gradient.allFinite() || !(radius > 0.0) ||
        !std::isfinite(radius))
        return {};
    const double scale = eigenvalues.cwiseAbs().maxCoeff();
    if (!(scale > 0.0)) return {};
    const Eigen::VectorXd values = eigenvalues / scale;
    const Eigen::VectorXd projected = (modes.transpose() * gradient) / scale;
    if (!projected.allFinite()) return {};
    const Eigen::VectorXd numerator = -values.cwiseProduct(projected);
    const auto coefficients = [&](double shift) -> Eigen::VectorXd {
        Eigen::VectorXd result = Eigen::VectorXd::Zero(values.size());
        for (Eigen::Index i = 0; i < values.size(); ++i) {
            if (values(i) == 0.0) continue;
            // The unshifted quotient avoids squaring a small eigenvalue.
            result(i) = shift == 0.0
                            ? -projected(i) / values(i)
                            : numerator(i) / (values(i) * values(i) + shift);
        }
        return result;
    };
    Eigen::VectorXd step = coefficients(0.0);
    if (!(step.stableNorm() <= radius)) {
        double lower = 0.0;
        double upper = numerator.stableNorm() / radius;
        if (!(upper > 0.0) || !std::isfinite(upper)) return {};
        // This upper bound gives ||s|| <= ||numerator|| / upper = radius.
        // Retain the feasible side of the monotone secular equation.
        step = coefficients(upper);
        for (;;) {
            const double middle = lower + 0.5 * (upper - lower);
            if (!(middle > lower && middle < upper)) break;
            Eigen::VectorXd trial = coefficients(middle);
            const double norm = trial.stableNorm();
            if (norm > radius) {
                lower = middle;
            } else {
                upper = middle;
                step = std::move(trial);
                if (radius - norm <=
                    8.0 * std::numeric_limits<double>::epsilon() * radius)
                    break;
            }
        }
    }
    Eigen::VectorXd cartesian = modes * step;
    if (!cartesian.allFinite() || !(cartesian.stableNorm() > 0.0)) return {};
    return cartesian;
}

}  // namespace gpr::optim
