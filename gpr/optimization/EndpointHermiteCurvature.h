// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <limits>

namespace gpr::optim {

/// Endpoint curvature supplied by the cubic Hermite energy interpolant,
/// beyond the ordinary gradient secant: eta / (s.s), where
/// eta = 3 (g0 + g1).s - 6 (E1 - E0). After an ordinary symmetric secant
/// update B*s = g1-g0, adding this scalar times u*u^T, u=s/|s|, changes
/// only the longitudinal curvature at the accepted endpoint. It preserves
/// the ordinary update's cross terms and perpendicular block; it supplies
/// no full-Hessian, index, or convergence guarantee.
///
/// All vectors use one fixed coordinate frame. In mass-weighted coordinates
/// s=sqrt(M)*dx and g=inv(sqrt(M))*g_cart, so directional work is unchanged.
/// The endpoint displacement is the measured displacement, not a proposal
/// before coordinate rounding. A probe that retains its origin does not
/// request this endpoint correction.
///
/// The uncertainty bound propagates half-ulp quantization of the binary64
/// energy and gradient inputs and roundoff in the long-double expression.
/// For relative energies fl(raw_energy-energy_origin), the raw measurement
/// scale and the subtraction's rounding cell remain in that bound. A common
/// stored origin cancels from the energy difference, including its common
/// reference error; it does not grant the raw measurement finer precision.
/// It does not bound error in the oracle's energy or gradient calculation.
/// The supplied displacement is fixed. Arithmetic assumes round-to-nearest
/// and gradual underflow; unresolved, invalid, or unrepresentable data give
/// zero. Extended long-double range retains extreme binary64 products.
inline double endpointHermiteDirectionalCorrection(
    const Eigen::VectorXd& step, const Eigen::VectorXd& gradient_start,
    const Eigen::VectorXd& gradient_end, double energy_start, double energy_end,
    double energy_origin = 0.0)
{
    if (step.size() == 0 || gradient_start.size() != step.size() ||
        gradient_end.size() != step.size() || !step.allFinite() ||
        !gradient_start.allFinite() || !gradient_end.allFinite() ||
        !std::isfinite(energy_start) || !std::isfinite(energy_end) ||
        !std::isfinite(energy_origin) || std::fegetround() != FE_TONEAREST)
        return 0.0;

    using Wide = long double;
    const Wide infinity = std::numeric_limits<Wide>::infinity();
    const auto upward = [&](Wide value) {
        return std::nextafter(value, infinity);
    };
    const auto add_up = [&](Wide a, Wide b) {
        if (a == 0.0L) return b;
        if (b == 0.0L) return a;
        return upward(a + b);
    };
    const auto multiply_up = [&](Wide a, Wide b) {
        if (a == 0.0L || b == 0.0L) return 0.0L;
        return upward(a * b);
    };
    // The wider adjacent binary64 gap bounds a rounding cell also at binade
    // boundaries. At the largest finite value its finite adjacent gap applies.
    const auto input_quantization = [&](double value) {
        const double below =
            std::nextafter(value, -std::numeric_limits<double>::infinity());
        const double above =
            std::nextafter(value, std::numeric_limits<double>::infinity());
        Wide gap = 0.0L;
        if (std::isfinite(below))
            gap = static_cast<Wide>(value) - static_cast<Wide>(below);
        if (std::isfinite(above))
            gap = std::max(gap,
                           static_cast<Wide>(above) - static_cast<Wide>(value));
        return upward(0.5L * gap);
    };
    const auto energy_quantization = [&](double relative) {
        const Wide subtraction = input_quantization(relative);
        if (energy_origin == 0.0) return subtraction;
        // r=fl(E-o) implies |E| <= |o|+|r|+q(r), where q is the wider
        // half-ulp cell. q is nondecreasing with magnitude. Evaluate it at
        // a binary64 upper bound on that magnitude, with every intermediate
        // bound rounded outward; add q(r) for the zeroing subtraction.
        const Wide magnitude =
            add_up(std::abs(static_cast<Wide>(energy_origin)),
                   add_up(std::abs(static_cast<Wide>(relative)), subtraction));
        if (!std::isfinite(magnitude) ||
            magnitude > std::numeric_limits<double>::max())
            return infinity;
        double upper = static_cast<double>(magnitude);
        if (static_cast<Wide>(upper) < magnitude)
            upper =
                std::nextafter(upper, std::numeric_limits<double>::infinity());
        if (!std::isfinite(upper)) return infinity;
        return add_up(input_quantization(upper), subtraction);
    };

    Wide scale = 0.0L;
    for (Eigen::Index k = 0; k < step.size(); ++k)
        scale = std::max(scale, std::abs(static_cast<Wide>(step(k))));
    if (!(scale > 0.0L)) return 0.0;

    Wide work_start = 0.0L, work_end = 0.0L;
    Wide absolute_work = 0.0L, gradient_quantization = 0.0L;
    Wide scaled_squared_length = 0.0L;
    for (Eigen::Index k = 0; k < step.size(); ++k) {
        const Wide s = static_cast<Wide>(step(k));
        const Wide g0 = static_cast<Wide>(gradient_start(k));
        const Wide g1 = static_cast<Wide>(gradient_end(k));
        work_start += g0 * s;
        work_end += g1 * s;
        absolute_work = add_up(
            absolute_work,
            multiply_up(std::abs(s), add_up(std::abs(g0), std::abs(g1))));
        gradient_quantization =
            add_up(gradient_quantization,
                   multiply_up(std::abs(s),
                               add_up(input_quantization(gradient_start(k)),
                                      input_quantization(gradient_end(k)))));
        const Wide normalized = s / scale;
        scaled_squared_length += normalized * normalized;
    }
    const Wide e0 = static_cast<Wide>(energy_start);
    const Wide e1 = static_cast<Wide>(energy_end);
    const Wide eta = 3.0L * (work_start + work_end) - 6.0L * (e1 - e0);

    // Each dot-product term crosses at most n+4 rounded operations in eta.
    // The full expression has 4n+5 operations; a gradual-underflow error
    // encounters a coefficient no larger than six. gamma bounds the
    // multiplicative errors and the second term bounds absolute underflow.
    const Wide n = static_cast<Wide>(step.size());
    const Wide unit_roundoff = std::numeric_limits<Wide>::epsilon() / 2.0L;
    const Wide ku = multiply_up(add_up(n, 4.0L), unit_roundoff);
    if (!(ku < 1.0L)) return 0.0;
    const Wide denominator = std::nextafter(1.0L - ku, 0.0L);
    if (!(denominator > 0.0L)) return 0.0;
    const Wide gamma = upward(ku / denominator);
    const Wide magnitude =
        add_up(multiply_up(3.0L, absolute_work),
               multiply_up(6.0L, add_up(std::abs(e0), std::abs(e1))));
    const Wide operations = add_up(multiply_up(4.0L, n), 5.0L);
    const Wide underflow =
        upward(multiply_up(multiply_up(6.0L, operations),
                           std::numeric_limits<Wide>::denorm_min()) /
               denominator);
    const Wide arithmetic = add_up(multiply_up(gamma, magnitude), underflow);
    const Wide quantization =
        add_up(multiply_up(3.0L, gradient_quantization),
               multiply_up(6.0L, add_up(energy_quantization(energy_start),
                                        energy_quantization(energy_end))));
    const Wide uncertainty = add_up(arithmetic, quantization);
    if (!std::isfinite(eta) || !std::isfinite(uncertainty) ||
        !(std::abs(eta) > uncertainty) || !(scaled_squared_length > 0.0L) ||
        !std::isfinite(scaled_squared_length))
        return 0.0;

    // Divide by the scaled squared length before its two scale factors,
    // avoiding a squared norm that overflows or underflows in binary64.
    const Wide correction = ((eta / scaled_squared_length) / scale) / scale;
    if (!std::isfinite(correction) ||
        std::abs(correction) > std::numeric_limits<double>::max())
        return 0.0;
    const double result = static_cast<double>(correction);
    return std::isfinite(result) ? result : 0.0;
}

}  // namespace gpr::optim
