// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#ifndef GPR_OPTIMIZATION_SPECTRAL_TRUST_REGION_H_
#define GPR_OPTIMIZATION_SPECTRAL_TRUST_REGION_H_

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace gpr {
namespace optim {

/// The trust-region step of a first-order saddle search on a quadratic
/// model given by its spectrum.
struct SpectralTrustRegionStep {
    bool valid = false;
    Eigen::VectorXd step;
    double sigma = 0.0;
    double length = 0.0;
    /// Transverse modes with nonpositive curvature the step left out.
    Eigen::Index flat = 0;
    /// Squared residual carried by the left-out modes and by the modes
    /// the step acted on.
    double flat_residual_sq = 0.0;
    double kept_residual_sq = 0.0;
    /// The left-out mode carrying the most residual, or -1.
    Eigen::Index request = -1;
    /// The step descends along a measured negative transverse direction.
    bool descends_measured = false;
};

/// The exact trust-region minimizer (More and Sorensen 1983) of the
/// modified quadratic model m(s) = -F.s + s^T M s / 2 with
/// M = sum_k mu_k q_k q_k^T on the eigenbasis ~modes~ (columns) with
/// ~curvatures~, the selected curvature reversed (Banerjee 1985; Baker
/// 1986). A transverse mode with nonpositive curvature has no minimizer
/// and is left out unless a direction in ~measured_negative~ (Cartesian
/// direction, measured curvature) covers it by majority overlap, in which
/// case its measured curvature enters and the step descends along it to
/// the boundary. The Levenberg shift is solved on the secular equation so
/// the step lies within ~radius~.
inline SpectralTrustRegionStep spectralTrustRegionStep(
    const Eigen::VectorXd& curvatures, const Eigen::MatrixXd& modes,
    Eigen::Index mode_index, const Eigen::VectorXd& force, double radius,
    const std::vector<std::pair<Eigen::VectorXd, double>>& measured_negative)
{
    SpectralTrustRegionStep out;
    const Eigen::Index m = curvatures.size();
    if (m == 0 || modes.cols() != m || modes.rows() != force.size() ||
        mode_index < 0 || mode_index >= m || !(radius > 0.0) ||
        !std::isfinite(radius) || !force.allFinite() ||
        !(curvatures(mode_index) < 0.0))
        return out;
    Eigen::VectorXd mu = curvatures;
    mu(mode_index) = -mu(mode_index);
    Eigen::VectorXd c = modes.transpose() * force;
    c(mode_index) = -c(mode_index);
    if (!c.allFinite()) return out;
    double requested_residual = -1.0;
    for (Eigen::Index k = 0; k < m; ++k) {
        if (k == mode_index || mu(k) > 0.0) {
            out.kept_residual_sq += c(k) * c(k);
            continue;
        }
        bool measured = false;
        for (const auto& [direction, measured_curvature]: measured_negative) {
            if (direction.size() != modes.rows()) continue;
            const double overlap = direction.dot(modes.col(k));
            if (overlap * overlap > 0.5 * direction.squaredNorm()) {
                mu(k) = measured_curvature;
                measured = true;
                break;
            }
        }
        if (measured) {
            out.kept_residual_sq += c(k) * c(k);
            if (c(k) != 0.0) out.descends_measured = true;
            continue;
        }
        out.flat_residual_sq += c(k) * c(k);
        if (std::abs(c(k)) > requested_residual) {
            out.request = k;
            requested_residual = std::abs(c(k));
        }
        c(k) = 0.0;
        mu(k) = 0.0;
        ++out.flat;
    }
    Eigen::Index minimum_mode;
    const double mu_min = mu.minCoeff(&minimum_mode);
    const double sigma_floor = std::max(0.0, -mu_min);
    auto step_norm = [&](double sigma) {
        double sum = 0.0;
        for (Eigen::Index k = 0; k < m; ++k) {
            const double d = mu(k) + sigma;
            if (!(d > 0.0)) {
                if (c(k) != 0.0) return std::numeric_limits<double>::infinity();
                continue;
            }
            sum += (c(k) / d) * (c(k) / d);
        }
        return std::sqrt(sum);
    };
    double sigma = sigma_floor;
    double length = step_norm(sigma);
    if (!(length <= radius)) {
        // Newton on 1/|s(sigma)| - 1/radius, monotone and nearly linear
        // in sigma; bisection safeguards the bracket.
        double lower = sigma_floor;
        double upper = sigma_floor + c.norm() / radius;
        while (step_norm(upper) > radius)
            upper = 2.0 * upper + c.norm() / radius;
        sigma = upper;
        for (int iteration = 0; iteration < 200; ++iteration) {
            const double s_norm = step_norm(sigma);
            if (std::isfinite(s_norm) && s_norm > 0.0) {
                double derivative = 0.0;
                for (Eigen::Index k = 0; k < m; ++k) {
                    const double d = mu(k) + sigma;
                    if (d > 0.0) derivative += (c(k) * c(k)) / (d * d * d);
                }
                derivative /= (s_norm * s_norm * s_norm);
                const double phi = 1.0 / s_norm - 1.0 / radius;
                if (std::abs(phi) * radius <= 1.0e-10) break;
                if (s_norm > radius)
                    lower = sigma;
                else
                    upper = sigma;
                double next = sigma - phi / derivative;
                if (!(next > lower) || !(next < upper) || !std::isfinite(next))
                    next = 0.5 * (lower + upper);
                sigma = next;
            } else {
                lower = sigma;
                sigma = 0.5 * (lower + upper);
            }
            if (upper - lower <= 1.0e-14 * std::max(1.0, upper)) break;
        }
        length = step_norm(sigma);
    }
    Eigen::VectorXd step = Eigen::VectorXd::Zero(modes.rows());
    for (Eigen::Index k = 0; k < m; ++k) {
        const double d = mu(k) + sigma;
        if (d > 0.0) step += (c(k) / d) * modes.col(k);
    }
    if (sigma_floor > 0.0 && sigma == sigma_floor && length < radius) {
        // In the hard case the force is orthogonal to the most negative
        // eigenspace. The shifted solution needs its nullspace component
        // to reach the boundary and minimize the indefinite quadratic.
        const double relative_length = length / radius;
        const double remaining =
            radius * std::sqrt(std::max(0.0, (1.0 - relative_length) *
                                                 (1.0 + relative_length)));
        step += remaining * modes.col(minimum_mode);
        out.descends_measured = true;
    }
    if (!step.allFinite() || !(step.norm() > 0.0)) return out;
    out.valid = true;
    out.step = step;
    out.sigma = sigma;
    out.length = step.norm();
    return out;
}

}  // namespace optim
}  // namespace gpr

#endif  // GPR_OPTIMIZATION_SPECTRAL_TRUST_REGION_H_
