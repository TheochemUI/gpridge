// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Closed forms proved in scripts/derive_kernel_blocks.py. This header is the
// reference the C++ kernels are compared against. It does not include those
// kernels.

#ifndef GPR_TESTS_KERNEL_BLOCK_REFERENCE_H_
#define GPR_TESTS_KERNEL_BLOCK_REFERENCE_H_

#include <cmath>
#include <numbers>

namespace kernel_block_reference {

inline double se_value(double variance, double squared_distance)
{
    return variance * std::exp(-0.5 * squared_distance);
}

inline double se_derivative(double variance, double squared_distance)
{
    return -0.5 * se_value(variance, squared_distance);
}

inline double se_second_derivative(double variance, double squared_distance)
{
    return 0.25 * se_value(variance, squared_distance);
}

inline double matern52_value(double variance, double squared_distance)
{
    const double radius = std::sqrt(std::max(0.0, squared_distance));
    const double root_five = std::sqrt(5.0);
    return variance *
           (1.0 + root_five * radius + (5.0 / 3.0) * squared_distance) *
           std::exp(-root_five * radius);
}

inline double matern52_derivative(double variance, double squared_distance)
{
    const double radius = std::sqrt(std::max(0.0, squared_distance));
    const double root_five = std::sqrt(5.0);
    return variance * (-5.0 / 6.0) * (1.0 + root_five * radius) *
           std::exp(-root_five * radius);
}

inline double matern52_second_derivative(double variance,
                                         double squared_distance)
{
    const double radius = std::sqrt(std::max(0.0, squared_distance));
    return variance * (25.0 / 12.0) * std::exp(-std::sqrt(5.0) * radius);
}

/// mode 0 is the covariance, 1 is d/d log length, 2 is d²/d (log length)².
/// A negative channel is energy. Both gradient channels use the contractions
/// d_L, d_R and the tangent t; an energy channel ignores the contraction on
/// that side.
inline double se_chart_block(int mode, bool left_energy, bool right_energy,
                             double kernel, double a, double s, double d_l,
                             double d_r, double tangent)
{
    const double q2 = s * s - 6.0 * s + 4.0;
    if (left_energy && right_energy) {
        if (mode == 2) return kernel * s * (s - 2.0);
        if (mode == 1) return kernel * s;
        return kernel;
    }
    const double factor = mode == 2 ? q2 : (mode == 1 ? (s - 2.0) : 1.0);
    if (left_energy) return kernel * a * d_r * factor;
    if (right_energy) return -kernel * a * d_l * factor;
    if (mode == 2) {
        return kernel * (a * tangent * q2 -
                         a * a * d_l * d_r * (s * s - 10.0 * s + 16.0));
    }
    if (mode == 1) {
        return kernel *
               (a * tangent * (s - 2.0) - a * a * d_l * d_r * (s - 4.0));
    }
    return kernel * (a * tangent - a * a * d_l * d_r);
}

/// kind 0 energy-energy, 1 energy-right gradient (uses d_r), 2 left
/// gradient-energy (uses d_l), 3 gradient-gradient.
inline double matern52_chart_block(double variance, double length,
                                   double radius, double d_l, double d_r,
                                   double tangent, int kind)
{
    const double rho = std::sqrt(5.0) / length;
    const double scaled = rho * radius;
    const double decay = std::exp(-scaled);
    const double phi = variance * (rho * rho / 3.0) * (1.0 + scaled) * decay;
    if (kind == 0) {
        return variance * (1.0 + scaled + (scaled * scaled) / 3.0) * decay;
    }
    if (kind == 1) return phi * d_r;
    if (kind == 2) return -phi * d_l;
    const double outer = variance * (rho * rho * rho * rho / 3.0) * decay;
    return phi * tangent - outer * d_l * d_r;
}

inline double periodic_se(double phase_a, double phase_b, double length)
{
    const double sine = std::sin(std::numbers::pi * (phase_a - phase_b));
    return std::exp(-2.0 * sine * sine / (length * length));
}

inline double periodic_se_dphase(double phase_a, double phase_b, double length)
{
    const double kernel = periodic_se(phase_a, phase_b, length);
    const double twice = 2.0 * std::numbers::pi * (phase_a - phase_b);
    return kernel *
           (-2.0 * std::numbers::pi * std::sin(twice) / (length * length));
}

inline double periodic_se_d2phase(double phase_a, double phase_b, double length)
{
    const double kernel = periodic_se(phase_a, phase_b, length);
    const double delta = phase_a - phase_b;
    const double sine = std::sin(std::numbers::pi * delta);
    const double cosine = std::cos(std::numbers::pi * delta);
    const double length2 = length * length;
    return kernel * (-4.0 * std::numbers::pi * std::numbers::pi *
                     (length2 * std::cos(2.0 * std::numbers::pi * delta) -
                      4.0 * sine * sine * cosine * cosine) /
                     (length2 * length2));
}

/// Chordal Matérn 3/2 on the side sin(pi (a-b)) > 0, where the absolute
/// value in the C++ kernel is the identity.
inline double periodic_matern32(double phase_a, double phase_b, double length)
{
    const double sine = std::sin(std::numbers::pi * (phase_a - phase_b));
    const double scaled = std::sqrt(3.0) * 2.0 * sine / length;
    return (1.0 + scaled) * std::exp(-scaled);
}

inline double periodic_matern32_dphase(double phase_a, double phase_b,
                                       double length)
{
    const double delta = phase_a - phase_b;
    const double sine = std::sin(std::numbers::pi * delta);
    const double cosine = std::cos(std::numbers::pi * delta);
    const double scaled = std::sqrt(3.0) * 2.0 * sine / length;
    return -12.0 * std::numbers::pi * std::exp(-scaled) * sine * cosine /
           (length * length);
}

inline double periodic_matern32_d2phase(double phase_a, double phase_b,
                                        double length)
{
    const double delta = phase_a - phase_b;
    const double sine = std::sin(std::numbers::pi * delta);
    const double cosine = std::cos(std::numbers::pi * delta);
    const double scaled = std::sqrt(3.0) * 2.0 * sine / length;
    return -12.0 * std::numbers::pi * std::numbers::pi *
           (-length * sine * sine + length * cosine * cosine -
            2.0 * std::sqrt(3.0) * sine * cosine * cosine) *
           std::exp(-scaled) / (length * length * length);
}

inline double periodized_matern32(double delta, double length)
{
    const double alpha = std::sqrt(3.0) / length;
    const double q = std::exp(-alpha);
    const double denominator = 1.0 - q;
    const double tail = alpha * q / denominator;
    const double left = alpha * delta;
    const double right = alpha * (1.0 - delta);
    const double numerator = std::exp(-left) * (1.0 + left + tail) +
                             std::exp(-right) * (1.0 + right + tail);
    return numerator / (1.0 + q + 2.0 * tail);
}

inline double periodized_matern32_dphase(double delta, double length)
{
    const double alpha = std::sqrt(3.0) / length;
    const double e1 = std::exp(alpha);
    const double e2 = std::exp(2.0 * alpha);
    const double ed = std::exp(2.0 * alpha * delta);
    const double numerator = alpha * alpha *
                             (-delta * e2 + delta * e1 + delta * ed -
                              delta * ed * e1 - e1 + ed * e1) *
                             std::exp(-alpha * delta);
    const double denominator = 2.0 * alpha * e1 + e2 - 1.0;
    return numerator / denominator;
}

inline double periodized_matern32_d2phase(double delta, double length)
{
    const double alpha = std::sqrt(3.0) / length;
    const double e1 = std::exp(alpha);
    const double e2 = std::exp(2.0 * alpha);
    const double ed = std::exp(2.0 * alpha * delta);
    const double numerator =
        alpha * alpha *
        (alpha * delta * e2 - alpha * delta * e1 + alpha * delta * ed -
         alpha * delta * ed * e1 + alpha * e1 + alpha * ed * e1 - e2 + e1 + ed -
         ed * e1) *
        std::exp(-alpha * delta);
    const double denominator = 2.0 * alpha * e1 + e2 - 1.0;
    return numerator / denominator;
}

/// d = x_first - x_second. Value 1/||d||, gradient -d/r^3, Hessian
/// -I/r^3 + 3 d d^T / r^5, stored row-major.
inline void inverse_distance_feature(const double d[3], double& value,
                                     double gradient[3], double hessian[9])
{
    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    const double r = std::sqrt(r2);
    const double inverse = 1.0 / r;
    const double inverse3 = inverse / r2;
    value = inverse;
    gradient[0] = -d[0] * inverse3;
    gradient[1] = -d[1] * inverse3;
    gradient[2] = -d[2] * inverse3;
    const double inverse5 = inverse3 / r2;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            hessian[3 * i + j] =
                ((i == j) ? -inverse3 : 0.0) + 3.0 * d[i] * d[j] * inverse5;
        }
    }
}

/// k = m exp(-q), q = sum (Δu)^2 / l^2. L and R are the projections
/// sum (Δu / l^2) ∇u, and J is sum (∇u_x ∇u_y^T / l^2).
inline double inverse_distance_kernel(double magnitude, double q)
{
    return magnitude * std::exp(-q);
}

inline double additive_pair_kernel(double magnitude, double inverse_length_sq,
                                   double delta)
{
    return magnitude * std::exp(-0.5 * inverse_length_sq * delta * delta);
}

}  // namespace kernel_block_reference

#endif  // GPR_TESTS_KERNEL_BLOCK_REFERENCE_H_
