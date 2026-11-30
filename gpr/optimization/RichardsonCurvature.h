// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_OPTIMIZATION_RICHARDSON_CURVATURE_H_
#define GPR_OPTIMIZATION_RICHARDSON_CURVATURE_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace gpr {
namespace optim {

/// Central-difference curvature measurements along a direction drop every
/// even power of the displacement, so the separations h and 2h combine
/// into an estimate exact through the quartic force term
/// (scripts/derive_richardson_transverse_curvature.py,
/// proofs/lean/GprOptim/RichardsonCurvature.lean):
///   c_R = (4 c(h) - c(2h)) / 3,  delta = (c(2h) - c(h)) / 3 = d h^2,
/// where delta is the truncation term the single-separation estimate
/// carried. The same combination applies entrywise to the measured
/// Hessian actions the Rayleigh-Ritz curvatures are built from.
inline Eigen::VectorXd richardsonExtrapolate(const Eigen::VectorXd& at_h,
                                             const Eigen::VectorXd& at_2h)
{
    return (4.0 * at_h - at_2h) / 3.0;
}

inline Eigen::VectorXd richardsonTruncation(const Eigen::VectorXd& at_h,
                                            const Eigen::VectorXd& at_2h)
{
    return (at_2h - at_h) / 3.0;
}

/// What a refined (Richardson) curvature says about the sign of a mode.
/// The refinement's own truncation estimate is not the only resolution
/// scale: the coarse stencil that spawned it measured an anharmonicity
/// scale, and a Taylor series that changed sign between h and 2h is not
/// resolved below it. A curvature within the larger of the two scales of
/// zero is unresolved: no stencil the run can afford separates it from a
/// flat mode, and repeating the same measurement cannot either (10_ene:
/// -0.0024 then -0.0007 eV/A^2 against an anharmonic scale of 0.002, each
/// escape returning to the same point at 90 oracle calls; 17_oxycope:
/// -6e-5 against 5e-4).
enum class RefinedCurvatureSign { Positive, Negative, Unresolved };

inline double refinedCurvatureResolution(double refined_resolution,
                                         double anharmonic_scale) noexcept
{
    double resolution =
        std::isfinite(refined_resolution) ? std::abs(refined_resolution) : 0.0;
    if (std::isfinite(anharmonic_scale))
        resolution = std::max(resolution, std::abs(anharmonic_scale));
    return resolution;
}

inline RefinedCurvatureSign refinedCurvatureSign(
    double curvature, double refined_resolution,
    double anharmonic_scale) noexcept
{
    const double resolution =
        refinedCurvatureResolution(refined_resolution, anharmonic_scale);
    if (!std::isfinite(curvature)) return RefinedCurvatureSign::Unresolved;
    if (curvature > resolution) return RefinedCurvatureSign::Positive;
    if (curvature < -resolution) return RefinedCurvatureSign::Negative;
    return RefinedCurvatureSign::Unresolved;
}

/// Screen for refining a single-separation curvature: its magnitude against
/// the stencil's own anharmonicity scale, the even residual
/// (F(h) + F(-h))/2 - F(0) = b h^2 of the same three measurements over h.
/// This is not a sign certificate. The even residual is F''(0) h^2 / 2 and
/// vanishes on a symmetric direction whatever the truncation is; the
/// certificate is curvatureResolvedByThirdDerivative.
inline bool curvatureResolvedByStencil(double measured,
                                       double anharmonic_scale) noexcept
{
    if (!std::isfinite(measured)) return false;
    if (!std::isfinite(anharmonic_scale)) return false;
    return std::abs(measured) > std::abs(anharmonic_scale);
}

/// One central difference resolves the sign of the curvature only against
/// an explicit third-derivative bound. If abs(phi''') <= third on
/// [-step, step], abs((phi(step) - phi(-step)) / (2 * step) - phi'(0))
/// <= third * step * step / 6
/// (`centralCurvature_error`). The even residual
/// `(φ(step) + φ(-step)) / 2 - φ(0)` is `φ''(0) step² / 2` and does not
/// bound that error: `φ(t) = t - 100 t³` at `step = 0.2` has even residual 0
/// and a central quotient of `-3`, while the true curvature is `+1`.
inline bool curvatureResolvedByThirdDerivative(double measured, double third,
                                               double step) noexcept
{
    if (!std::isfinite(measured) || !std::isfinite(third) || !(third >= 0.0) ||
        !(step > 0.0) || !std::isfinite(step))
        return false;
    return std::abs(measured) > third * step * step / 6.0;
}

/// One measured side only (the dimer axis: the midpoint and one image):
/// the forward difference c_f(h) = (F(h) - F(0))/h carries c + b h + d h^2,
/// and 2 c_f(h) - c_f(2h) = c - 2 d h^2 is exact through the quadratic
/// force term; c_f(2h) - c_f(h) = b h + 3 d h^2 is the first-order
/// truncation the single estimate carried.
inline double richardsonForwardExtrapolate(double at_h, double at_2h) noexcept
{
    return 2.0 * at_h - at_2h;
}

inline double richardsonForwardTruncation(double at_h, double at_2h) noexcept
{
    return at_2h - at_h;
}

/// With one measured side there is no even residual; the surrogate's
/// disagreement with the measurement is the only resolution scale a
/// single-separation estimate carries.
inline bool curvatureResolvedBySurrogate(double measured,
                                         double surrogate) noexcept
{
    if (!std::isfinite(measured)) return false;
    if (!std::isfinite(surrogate)) return true;
    return std::abs(measured) > std::abs(measured - surrogate);
}

/// The sign of the extrapolated curvature certified against its
/// truncation estimate: +1 or -1 when the magnitude exceeds the estimate,
/// 0 when the measurement cannot resolve the sign.
inline int certifiedCurvatureSign(double extrapolated, double estimate) noexcept
{
    if (!std::isfinite(extrapolated) || !std::isfinite(estimate)) return 0;
    const double resolution = std::abs(estimate);
    if (extrapolated > resolution) return 1;
    if (extrapolated < -resolution) return -1;
    return 0;
}

}  // namespace optim
}  // namespace gpr

#endif  // GPR_OPTIMIZATION_RICHARDSON_CURVATURE_H_
