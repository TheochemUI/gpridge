// SPDX-License-Identifier: MIT
#include "ConstrainedFamilyRate.h"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace gpr::quantum {
double logConstraintFamilyJacobian(
    const Eigen::MatrixXd& normals,
    const std::vector<Eigen::MatrixXd>& derivatives,
    const Eigen::MatrixXd& targets, const Eigen::VectorXd& point)
{
    const auto k = normals.cols(), d = normals.rows();
    if (k < 1 || d < k || point.size() != d || targets.rows() != k ||
        targets.cols() != k ||
        derivatives.size() != static_cast<std::size_t>(k) ||
        !normals.allFinite() || !targets.allFinite() || !point.allFinite() ||
        (normals.transpose() * normals - Eigen::MatrixXd::Identity(k, k))
                .norm() > 1e-12 * k)
        throw std::invalid_argument(
            "Finite matching orthonormal constraint chart required");
    Eigen::MatrixXd jacobian(k, k);
    double logScale = 0;
    for (Eigen::Index b = 0; b < k; ++b) {
        const auto& derivative = derivatives[b];
        if (derivative.rows() != d || derivative.cols() != k ||
            !derivative.allFinite() ||
            (normals.transpose() * derivative +
             derivative.transpose() * normals)
                    .stableNorm() >
                1e-12 * std::max(1., derivative.stableNorm()))
            throw std::invalid_argument(
                "Constraint derivatives must be tangent to the orthonormal "
                "frame");
        jacobian.col(b) = targets.col(b) - derivative.transpose() * point;
        const double scale = jacobian.col(b).stableNorm();
        if (!(scale > 0) || !std::isfinite(scale))
            throw std::domain_error(
                "Constraint parameters define a singular or unrepresentable "
                "chart");
        jacobian.col(b) /= scale;
        logScale += std::log(scale);
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(jacobian);
    const auto& singular = svd.singularValues();
    if (svd.info() != Eigen::Success || !singular.allFinite() ||
        singular.minCoeff() <= 128 * std::numeric_limits<double>::epsilon() *
                                   k * singular.maxCoeff())
        throw std::domain_error(
            "Constraint parameters do not resolve an independent chart");
    const double result = logScale + singular.array().log().sum();
    if (!std::isfinite(result))
        throw std::overflow_error("Unrepresentable coarea logarithm");
    return result;
}

double logImFConstrainedFamilyRate(
    double referenceAction, const gaussian::TwistedTraceResult& reference,
    const std::vector<ConstrainedFamilyPoint>& family, Eigen::Index k,
    double hbar, double symmetryFactor)
{
    if (k < 1 || reference.dimension <= k || !std::isfinite(referenceAction) ||
        !(hbar > 0) || !std::isfinite(hbar) || !(symmetryFactor > 0) ||
        !std::isfinite(symmetryFactor) || family.empty() ||
        !(reference.duration > 0) || !std::isfinite(reference.duration))
        throw std::invalid_argument(
            "Finite reference, retained coordinates and positive integration "
            "scales required");
    const double referenceLog = reference.logPositiveTrace();
    std::vector<double> logarithms;
    for (const auto& point: family) {
        const auto& result = point.fluctuations;
        if (!std::isfinite(point.action) || !(point.quadratureWeight > 0) ||
            !std::isfinite(point.quadratureWeight) ||
            !std::isfinite(point.logParameterJacobian) ||
            result.codimension != k ||
            result.dimension != reference.dimension - k ||
            !std::isfinite(result.duration) ||
            std::abs(result.duration - reference.duration) >
                128 * std::numeric_limits<double>::epsilon() *
                    reference.duration)
            throw std::invalid_argument(
                "Conditional family must match reference measure and retained "
                "dimension");
        if (!result.logAbsNormalizedDet ||
            !std::isfinite(*result.logAbsNormalizedDet) ||
            result.inertia.negative != 1 || result.inertia.zero ||
            result.unresolvedBorderEigenvalues ||
            result.inertia.positive !=
                static_cast<std::size_t>(result.dimension - 1))
            throw std::domain_error(
                "Conditional transverse Gaussian must have one resolved "
                "negative mode");
        const double value = std::log(point.quadratureWeight) +
                             point.logParameterJacobian +
                             (referenceAction - point.action) / hbar -
                             .5 * *result.logAbsNormalizedDet - referenceLog;
        if (!std::isfinite(value))
            throw std::overflow_error(
                "Unrepresentable conditional family integrand");
        logarithms.push_back(value);
    }
    const double maximum =
        *std::max_element(logarithms.begin(), logarithms.end());
    long double sum = 0;
    for (const auto value: logarithms)
        sum += std::exp(static_cast<long double>(value - maximum));
    const double result = maximum + static_cast<double>(std::log(sum)) +
                          std::log(symmetryFactor) -
                          std::log(reference.duration) -
                          .5 * static_cast<double>(k) *
                              (std::log(2 * std::numbers::pi) + std::log(hbar));
    if (!std::isfinite(result))
        throw std::overflow_error("Unrepresentable conditional family rate");
    return result;
}
}  // namespace gpr::quantum
