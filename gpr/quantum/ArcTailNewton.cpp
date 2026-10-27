// SPDX-License-Identifier: MIT
#include "ArcTailNewton.h"

#include <limits>

#include "GaussianTwistedRestriction.h"

namespace gpr::quantum {
namespace {
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
M applyKernel(const std::vector<gaussian::Segment>& links, const M& x)
{
    const auto n = links.size();
    const auto d = links.front().A.rows();
    M result = M::Zero(x.rows(), x.cols());
    for (std::size_t j = 0; j < n; ++j) {
        const auto k = (j + 1) % n;
        result.middleRows(j * d, d) += links[j].A * x.middleRows(j * d, d) -
                                       links[j].L * x.middleRows(k * d, d);
        result.middleRows(k * d, d) +=
            links[j].rightEndpoint() * x.middleRows(k * d, d) -
            links[j].L.transpose() * x.middleRows(j * d, d);
    }
    return result;
}
}  // namespace
ArcTailNewtonStep solveArcTailNewton(const ArcTailEvaluation& state,
                                     const std::vector<M>& normals,
                                     const V& correction)
{
    const auto n = state.gradient.size();
    if (n < 2 || state.fluctuationSegments.size() != n ||
        state.durationCrossGradient.size() != n || normals.size() != n ||
        correction.size() < 1 || !correction.allFinite() ||
        !std::isfinite(state.durationGradient) ||
        !std::isfinite(state.durationHessian))
        throw std::invalid_argument(
            "Matching finite arc-tail derivatives, links and constraint blocks "
            "required");
    const auto d = state.gradient.front().size(), k = correction.size();
    M normal(n * d, k);
    V gradient(n * d), cross(n * d);
    for (std::size_t j = 0; j < n; ++j) {
        if (state.gradient[j].size() != d ||
            state.durationCrossGradient[j].size() != d ||
            normals[j].rows() != d || normals[j].cols() != k ||
            !state.gradient[j].allFinite() ||
            !state.durationCrossGradient[j].allFinite() ||
            !normals[j].allFinite())
            throw std::invalid_argument(
                "Arc-tail Newton metric or derivative dimensions differ");
        normal.middleRows(j * d, d) = normals[j];
        gradient.segment(j * d, d) = state.gradient[j];
        cross.segment(j * d, d) = state.durationCrossGradient[j];
    }
    if ((normal.transpose() * normal - M::Identity(k, k)).norm() > 1e-10)
        throw std::invalid_argument(
            "Arc-tail constraint normals must be jointly orthonormal");
    const V particular = normal * correction;
    M sources(n * d, 2);
    sources.col(0) =
        -gradient - applyKernel(state.fluctuationSegments, particular);
    sources.col(1) = cross;
    const auto solved = gaussian::solveRestrictedTraceKernel(
        state.fluctuationSegments, M::Identity(d, d), normal, sources);
    const V first = solved.values.col(0), response = solved.values.col(1);
    const double contraction = cross.dot(response);
    const double schur = state.durationHessian - contraction;
    const double tolerance =
        128 * std::numeric_limits<double>::epsilon() *
        (std::abs(state.durationHessian) + std::abs(contraction));
    if (!std::isfinite(schur) || std::abs(schur) <= tolerance)
        throw std::runtime_error(
            "Arc-tail duration equation has an unresolved Schur complement");
    ArcTailNewtonStep result;
    result.durationSchurComplement = schur;
    result.durationDisplacement =
        (-state.durationGradient - cross.dot(particular) - cross.dot(first)) /
        schur;
    const V step = particular + first - response * result.durationDisplacement;
    result.multipliers =
        solved.multipliers.col(0) -
        solved.multipliers.col(1) * result.durationDisplacement;
    const V spatial = applyKernel(state.fluctuationSegments, step) +
                      cross * result.durationDisplacement +
                      normal * result.multipliers + gradient;
    const double temporal =
        cross.dot(step) + state.durationHessian * result.durationDisplacement +
        state.durationGradient;
    result.relativeEquationResidual =
        std::hypot(spatial.norm(), temporal) /
        std::max(1., std::hypot(gradient.norm(), state.durationGradient));
    result.constraintResidual = (normal.transpose() * step - correction).norm();
    if (!step.allFinite() || !std::isfinite(result.durationDisplacement) ||
        result.relativeEquationResidual > 1e-8 ||
        result.constraintResidual > 1e-10)
        throw std::runtime_error(
            "Arc-tail Newton step fails its joint coordinate and energy "
            "equations");
    for (std::size_t j = 0; j < n; ++j)
        result.displacement.push_back(step.segment(j * d, d));
    return result;
}
}  // namespace gpr::quantum
