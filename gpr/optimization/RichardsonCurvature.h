// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#ifndef GPR_OPTIMIZATION_RICHARDSON_CURVATURE_H_
#define GPR_OPTIMIZATION_RICHARDSON_CURVATURE_H_

#include <Eigen/Dense>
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

/// A single-separation curvature stands on its own when its magnitude
/// exceeds the stencil's own anharmonicity scale: the even residual
/// (F(h) + F(-h))/2 - F(0) = b h^2 of the same three measurements, over
/// h, is the cubic force coefficient at the separation; a curvature
/// below it can change sign with the truncation term the second
/// separation resolves.
inline bool curvatureResolvedByStencil(double measured,
                                       double anharmonic_scale) noexcept
{
    if (!std::isfinite(measured)) return false;
    if (!std::isfinite(anharmonic_scale)) return false;
    return std::abs(measured) > std::abs(anharmonic_scale);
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
