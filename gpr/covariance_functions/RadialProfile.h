// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Squared-exponential and Matern 5/2 profiles k(q), q = r^2, and their first
// three q-derivatives, evaluated from the scaled radius r rather than from q.
//
// Every derivative block of a stationary kernel is a polynomial in the scaled
// separation z = (x - y) / l times a decaying exponential in r, divided by
// length scales. Forming q = |z|^2 overflows once r exceeds about 1.3e154
// while the exponential has long underflowed, and a product such as
// (1 + u + u^2/3) * exp(-u) then evaluates Inf * 0. The profiles below only
// multiply the exponential into factors that stay finite for finite r, and
// callers multiply each profile by the scaled separations before dividing by
// the length scales, so the decaying factor is applied first.

#ifndef GPR_RADIAL_PROFILE_H_
#define GPR_RADIAL_PROFILE_H_

#include <Eigen/Core>
#include <cmath>
#include <limits>

namespace gpr::radial {

enum class Family { SquaredExponential, Matern52 };

/// f_n = d^n k / dq^n at one radius. The third derivative is stored after
/// multiplication by r so callers can multiply by z / r without ever forming
/// an unbounded f3 at a subnormal radius.
struct Profile {
    double f0 = 0.0;
    double f1 = 0.0;
    double f2 = 0.0;
    double f3_times_r = 0.0;
};

/// Euclidean norm of z without forming squares that overflow. Returns +Inf
/// only when the norm itself exceeds the largest double.
[[nodiscard]] inline double scaledNorm(
    const Eigen::Ref<const Eigen::VectorXd>& z)
{
    const double largest = z.cwiseAbs().maxCoeff();
    if (!(largest > 0.0) || !std::isfinite(largest)) return largest;
    return largest * (z / largest).norm();
}

/// Profile derivatives at radius r >= 0. For r beyond the largest double every
/// derivative carries exp(-r^2 / 2) or exp(-sqrt(5) r) and is zero in double
/// precision, which is the value returned.
[[nodiscard]] inline Profile evaluate(Family family, double variance, double r)
{
    Profile p;
    if (!(r < std::numeric_limits<double>::infinity())) return p;
    if (family == Family::SquaredExponential) {
        p.f0 = variance * std::exp(-0.5 * r * r);
        p.f1 = -0.5 * p.f0;
        p.f2 = 0.25 * p.f0;
        p.f3_times_r = (-0.125 * p.f0) * r;
        return p;
    }
    const double root_five = std::sqrt(5.0);
    const double u = root_five * r;
    if (!std::isfinite(u)) return p;
    const double decay = std::exp(-u);
    if (decay == 0.0) return p;
    // u^2 exp(-u) = (u exp(-u/2))^2 stays finite where u^2 overflows.
    const double half = u * std::exp(-0.5 * u);
    p.f0 = variance * (decay + u * decay + half * half / 3.0);
    p.f1 = -(5.0 / 6.0) * variance * (decay + u * decay);
    p.f2 = (25.0 / 12.0) * variance * decay;
    p.f3_times_r =
        r > 0.0 ? -(25.0 * root_five / 24.0) * variance * decay : 0.0;
    return p;
}

}  // namespace gpr::radial

#endif  // GPR_RADIAL_PROFILE_H_
