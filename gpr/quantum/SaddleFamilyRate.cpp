// SPDX-License-Identifier: MIT
#include "SaddleFamilyRate.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace gpr::quantum {
double phasePlaneJacobian(const Eigen::VectorXd& normal,
                          const Eigen::VectorXd& derivative,
                          double targetDerivative, const Eigen::VectorXd& point)
{
    if (!normal.size() || derivative.size() != normal.size() ||
        point.size() != normal.size() || !normal.allFinite() ||
        !derivative.allFinite() || !point.allFinite() ||
        !std::isfinite(targetDerivative) ||
        std::abs(normal.squaredNorm() - 1) > 1e-12 ||
        std::abs(normal.dot(derivative)) >
            1e-12 * std::max(1., derivative.norm()))
        throw std::invalid_argument(
            "Finite matching unit phase plane and tangent derivative required");
    const double jacobian = std::abs(targetDerivative - derivative.dot(point));
    if (!(jacobian > 0) || !std::isfinite(jacobian))
        throw std::domain_error(
            "Phase plane does not define a resolved regular chart");
    return jacobian;
}

double logImFSaddleFamilyRate(double referenceAction,
                              const gaussian::TwistedTraceResult& reference,
                              const std::vector<SaddleFamilyPoint>& family,
                              double hbar, double symmetryFactor)
{
    if (!std::isfinite(referenceAction) || !(hbar > 0) ||
        !std::isfinite(hbar) || !(symmetryFactor > 0) ||
        !std::isfinite(symmetryFactor) || family.empty() ||
        reference.dimension < 2 || !(reference.duration > 0) ||
        !std::isfinite(reference.duration))
        throw std::invalid_argument(
            "Finite matched reactant, phase quadrature and positive scales "
            "required");
    const double referenceLog = reference.logPositiveTrace();
    std::vector<double> logarithms;
    for (const auto& point: family) {
        const auto& result = point.fluctuations;
        if (!std::isfinite(point.action) || !(point.quadratureWeight > 0) ||
            !std::isfinite(point.quadratureWeight) ||
            !(point.phaseJacobian > 0) || !std::isfinite(point.phaseJacobian) ||
            result.codimension != 1 ||
            result.dimension != reference.dimension - 1 ||
            !std::isfinite(result.duration) ||
            std::abs(result.duration - reference.duration) >
                128 * std::numeric_limits<double>::epsilon() *
                    reference.duration)
            throw std::invalid_argument(
                "Finite regular saddle-family points must match the reactant "
                "measure");
        if (!result.logAbsNormalizedDet ||
            !std::isfinite(*result.logAbsNormalizedDet) ||
            result.inertia.negative != 1 || result.inertia.zero ||
            result.unresolvedBorderEigenvalues ||
            result.inertia.positive !=
                static_cast<std::size_t>(result.dimension - 1))
            throw std::domain_error(
                "Each transverse saddle Gaussian must have exactly one "
                "resolved negative mode");
        const double value = std::log(point.quadratureWeight) +
                             std::log(point.phaseJacobian) +
                             (referenceAction - point.action) / hbar -
                             .5 * *result.logAbsNormalizedDet - referenceLog;
        if (!std::isfinite(value))
            throw std::overflow_error(
                "Unrepresentable saddle-family logarithm");
        logarithms.push_back(value);
    }
    const double largest =
        *std::max_element(logarithms.begin(), logarithms.end());
    long double sum = 0;
    for (double value: logarithms)
        sum += std::exp(static_cast<long double>(value - largest));
    const double result =
        largest + static_cast<double>(std::log(sum)) +
        std::log(symmetryFactor) - std::log(reference.duration) -
        .5 * (std::log(2 * std::numbers::pi) + std::log(hbar));
    if (!std::isfinite(result))
        throw std::overflow_error(
            "Unrepresentable saddle-family rate logarithm");
    return result;
}
}  // namespace gpr::quantum
