// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

#include "gpr/quantum/GaussianSegments.h"

namespace gpr::quantum {
struct ReferenceForceGradientValue {
    double potentialCorrection{};
    Eigen::VectorXd gradientCorrection;
};
// All gradients and Hessian actions use mass coordinates. The action must
// represent Hessian(V)-K for a physical derivative; search curvature gives
// only a proposal derivative. The closed-trace correction is not an
// independent fourth-order open-endpoint propagator.
inline ReferenceForceGradientValue referenceForceGradient(
    const Eigen::VectorXd& residualGradient,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>&
        residualHessianAction,
    double step)
{
    if (residualGradient.size() == 0 || !residualGradient.allFinite() ||
        !residualHessianAction || !(step > 0) || !std::isfinite(step))
        throw std::invalid_argument(
            "Finite mass gradient, physical Hessian action and positive step "
            "required");
    const Eigen::VectorXd response = residualHessianAction(residualGradient);
    if (response.size() != residualGradient.size() || !response.allFinite())
        throw std::invalid_argument(
            "Matching finite residual Hessian response required");
    ReferenceForceGradientValue result{
        step * step * residualGradient.squaredNorm() / 24.,
        step * step * response / 12.};
    if (!std::isfinite(result.potentialCorrection) ||
        !result.gradientCorrection.allFinite())
        throw std::overflow_error(
            "Nonfinite reference force-gradient correction");
    return result;
}
// Exact Gaussian reference with symmetric residual endpoint weights. For
// a physical quadratic V, the positive correction adds h^3(H-K)^2/24 to
// each endpoint block and preserves the reference normalization and link.
inline gpr::quantum::gaussian::Segment referenceForceGradientQuadratic(
    const Eigen::MatrixXd& nativeCurvature,
    const Eigen::MatrixXd& referenceCurvature, double step,
    bool corrected = true)
{
    const auto d = nativeCurvature.rows();
    if (d == 0 || nativeCurvature.cols() != d ||
        referenceCurvature.rows() != d || referenceCurvature.cols() != d ||
        !nativeCurvature.allFinite() || !referenceCurvature.allFinite() ||
        (nativeCurvature - nativeCurvature.transpose()).norm() >
            1e-12 * std::max(1., nativeCurvature.norm()) ||
        (referenceCurvature - referenceCurvature.transpose()).norm() >
            1e-12 * std::max(1., referenceCurvature.norm()))
        throw std::invalid_argument(
            "Matching finite symmetric native and reference curvature "
            "required");
    auto link = gpr::quantum::gaussian::exactSegment(referenceCurvature, step);
    const Eigen::MatrixXd residual = nativeCurvature - referenceCurvature;
    Eigen::MatrixXd endpoint = .5 * step * residual;
    if (corrected)
        endpoint.noalias() += step * step * step / 24. * residual * residual;
    link.A += endpoint;
    link.rightA = link.A;
    if (!link.A.allFinite())
        throw std::overflow_error("Nonfinite corrected Gaussian endpoint");
    return link;
}
}  // namespace gpr::quantum
