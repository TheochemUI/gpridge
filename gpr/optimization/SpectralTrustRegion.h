// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPRIDGEIZATION_SPECTRAL_TRUST_REGION_H_
#define GPRIDGEIZATION_SPECTRAL_TRUST_REGION_H_

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "gpr/linalg/SafeMath.h"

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
        !curvatures.allFinite() || !modes.allFinite() ||
        !(curvatures(mode_index) < 0.0))
        return out;
    Eigen::VectorXd mu = curvatures;
    mu(mode_index) = -mu(mode_index);
    Eigen::VectorXd c = modes.transpose() * force;
    c(mode_index) = -c(mode_index);
    if (!c.allFinite()) return out;
    double requested_residual = 0.0;
    for (Eigen::Index k = 0; k < m; ++k) {
        if (k == mode_index || mu(k) > 0.0) {
            out.kept_residual_sq += c(k) * c(k);
            continue;
        }
        bool measured = false;
        for (const auto& [direction, measured_curvature]: measured_negative) {
            if (direction.size() != modes.rows()) continue;
            if (!std::isfinite(measured_curvature)) continue;
            const double dir_norm = direction.stableNorm();
            if (!(dir_norm > 0.0) || !std::isfinite(dir_norm)) continue;
            const Eigen::VectorXd unit = direction / dir_norm;
            if (!unit.allFinite()) continue;
            const double overlap = unit.dot(modes.col(k));
            if (std::isfinite(overlap) && overlap * overlap > 0.5) {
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
    if (!std::isfinite(sigma_floor)) return out;
    const double c_norm = gpr::safemath::blueNorm2(c);
    if (!std::isfinite(c_norm)) return out;
    Eigen::VectorXd step_terms(m);
    auto step_norm = [&](double sigma) {
        if (!std::isfinite(sigma))
            return std::numeric_limits<double>::infinity();
        std::size_t count = 0;
        for (Eigen::Index k = 0; k < m; ++k) {
            const double d = mu(k) + sigma;
            if (!(d > 0.0) || !std::isfinite(d)) {
                if (c(k) != 0.0) return std::numeric_limits<double>::infinity();
                continue;
            }
            const double term = c(k) / d;
            if (!std::isfinite(term))
                return std::numeric_limits<double>::infinity();
            step_terms(static_cast<Eigen::Index>(count++)) = term;
        }
        return gpr::safemath::blueNorm2(step_terms.data(), count);
    };
    double sigma = sigma_floor;
    double length = step_norm(sigma);
    if (!(length <= radius)) {
        // Newton on 1/|s(sigma)| - 1/radius, monotone and nearly linear
        // in sigma; bisection safeguards the bracket.
        double lower = sigma_floor;
        const double radius_scale = c_norm / radius;
        double upper = sigma_floor + radius_scale;
        if (!std::isfinite(upper)) return out;
        int expansions = 0;
        while (step_norm(upper) > radius) {
            if (++expansions > 64 || !std::isfinite(upper)) return out;
            const double grown = 2.0 * upper + radius_scale;
            if (!(grown > upper) || !std::isfinite(grown)) return out;
            upper = grown;
        }
        sigma = upper;
        for (int iteration = 0; iteration < 200; ++iteration) {
            const double s_norm = step_norm(sigma);
            if (std::isfinite(s_norm) && s_norm > 0.0) {
                double derivative = 0.0;
                for (Eigen::Index k = 0; k < m; ++k) {
                    const double d = mu(k) + sigma;
                    if (!(d > 0.0) || !std::isfinite(d)) continue;
                    const double term = (c(k) * c(k)) / (d * d * d);
                    if (!std::isfinite(term)) {
                        derivative = std::numeric_limits<double>::infinity();
                        break;
                    }
                    derivative += term;
                }
                const double phi = 1.0 / s_norm - 1.0 / radius;
                if (std::isfinite(phi) && std::abs(phi) * radius <= 1.0e-10)
                    break;
                if (s_norm > radius)
                    lower = sigma;
                else
                    upper = sigma;
                double next = 0.5 * (lower + upper);
                const double slope = derivative / (s_norm * s_norm * s_norm);
                if (slope > 0.0 && std::isfinite(slope) && std::isfinite(phi)) {
                    const double newton = sigma - phi / slope;
                    if (newton > lower && newton < upper &&
                        std::isfinite(newton))
                        next = newton;
                }
                if (!std::isfinite(next)) return out;
                sigma = next;
            } else {
                if (!std::isfinite(sigma)) return out;
                lower = sigma;
                sigma = 0.5 * (lower + upper);
                if (!std::isfinite(sigma)) return out;
            }
            if (upper - lower <= 1.0e-14 * std::max(1.0, upper)) break;
        }
        length = step_norm(sigma);
        if (!std::isfinite(length)) return out;
    }
    Eigen::VectorXd step = Eigen::VectorXd::Zero(modes.rows());
    for (Eigen::Index k = 0; k < m; ++k) {
        const double d = mu(k) + sigma;
        if (!(d > 0.0) || !std::isfinite(d)) continue;
        const double coef = c(k) / d;
        if (!std::isfinite(coef)) return out;
        step += coef * modes.col(k);
    }
    if (sigma_floor > 0.0 && sigma == sigma_floor && length < radius) {
        // In the hard case the force is orthogonal to the most negative
        // eigenspace. The shifted solution needs its nullspace component
        // to reach the boundary and minimize the indefinite quadratic.
        const double relative_length = length / radius;
        const double remaining =
            radius * std::sqrt(std::max(0.0, (1.0 - relative_length) *
                                                 (1.0 + relative_length)));
        if (!std::isfinite(remaining)) return out;
        step += remaining * modes.col(minimum_mode);
        out.descends_measured = true;
    }
    if (!step.allFinite()) return out;
    double accepted = step.stableNorm();
    if (!std::isfinite(accepted) || !(accepted > 0.0)) return out;
    if (accepted > radius) {
        if (!(accepted <= radius * (1.0 + 1.0e-6))) return out;
        const double scale = std::nextafter(radius / accepted, 0.0);
        if (!(scale > 0.0) || !(scale < 1.0) || !std::isfinite(scale))
            return out;
        step *= scale;
        if (!step.allFinite()) return out;
        accepted = step.stableNorm();
        if (!std::isfinite(accepted) || !(accepted > 0.0) || accepted > radius)
            return out;
    }
    out.valid = true;
    out.step = step;
    out.sigma = sigma;
    out.length = accepted;
    return out;
}

}  // namespace optim
}  // namespace gpr

#endif  // GPRIDGEIZATION_SPECTRAL_TRUST_REGION_H_
