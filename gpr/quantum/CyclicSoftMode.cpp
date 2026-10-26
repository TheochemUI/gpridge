// SPDX-License-Identifier: MIT
#include "CyclicSoftMode.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace gpr::quantum {
namespace {
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
double tolerance(const M& a)
{
    return 256 * std::numeric_limits<double>::epsilon() * a.rows() * a.norm();
}
void symmetric(const M& a, Eigen::Index d)
{
    if (a.rows() != d || a.cols() != d || !a.allFinite() ||
        (a - a.transpose()).norm() > 1e-12 * std::max(1., a.norm()))
        throw std::invalid_argument(
            "Matching finite symmetric link blocks required");
}
V response(const M& matrix, const V& cubic, bool centroid)
{
    Eigen::SelfAdjointEigenSolver<M> eigen(matrix);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
        throw std::runtime_error("Harmonic response eigensolve failed");
    const auto& values = eigen.eigenvalues();
    const double tol = tolerance(matrix);
    const auto negative = (values.array() < -tol).count();
    if ((values.array().abs() <= tol).any() || negative != (centroid ? 1 : 0))
        throw std::invalid_argument(
            "Centroid index one and positive second harmonic required");
    return V(
        -.25 * eigen.eigenvectors() *
        ((eigen.eigenvectors().transpose() * cubic).array() / values.array())
            .matrix());
}
}  // namespace
CyclicSoftMode cyclicSoftMode(const gaussian::Segment& link, std::size_t nodes)
{
    const auto d = link.A.rows();
    if (!d || nodes < 5 || !(link.duration > 0) ||
        !std::isfinite(link.duration))
        throw std::invalid_argument(
            "Nonempty positive-duration link and at least five nodes required");
    symmetric(link.A, d);
    symmetric(link.L, d);
    symmetric(link.rightEndpoint(), d);
    if ((link.A - link.rightEndpoint()).norm() >
        1e-12 * std::max(1., link.A.norm()))
        throw std::invalid_argument(
            "Uniform identical endpoint curvatures required");
    const double angle = 2 * std::numbers::pi / static_cast<double>(nodes);
    const M diagonal = link.A + link.rightEndpoint();
    const M first = (diagonal - 2 * std::cos(angle) * link.L) / link.duration;
    Eigen::SelfAdjointEigenSolver<M> eigen(first);
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
        throw std::runtime_error("Fundamental mode eigensolve failed");
    const double tol = tolerance(first);
    if (d > 1 && (eigen.eigenvalues()[1] - eigen.eigenvalues()[0] <= tol ||
                  eigen.eigenvalues()[1] <= tol))
        throw std::invalid_argument(
            "A simple isolated fundamental soft mode is required");
    CyclicSoftMode result{
        eigen.eigenvectors().col(0),
        M((diagonal - 2 * link.L) / link.duration),
        M((diagonal - 2 * std::cos(2 * angle) * link.L) / link.duration),
        eigen.eigenvalues()[0],
        link.duration * nodes,
        nodes};
    if (!std::isfinite(result.duration))
        throw std::overflow_error("Nonfinite cyclic duration");
    response(result.centroidCurvature, V::Zero(d), true);
    response(result.secondHarmonicCurvature, V::Zero(d), false);
    return result;
}
CyclicQuarticReduction cyclicQuarticReduction(const gaussian::Segment& link,
                                              std::size_t nodes, const V& cubic,
                                              double fourth)
{
    CyclicQuarticReduction result;
    result.mode = cyclicSoftMode(link, nodes);
    if (cubic.size() != result.mode.direction.size() || !cubic.allFinite() ||
        !std::isfinite(fourth))
        throw std::invalid_argument(
            "Finite matching physical third and fourth derivatives required");
    result.centroidResponse =
        response(result.mode.centroidCurvature, cubic, true);
    result.secondHarmonicResponse =
        response(result.mode.secondHarmonicCurvature, cubic, false);
    result.quadraticCoefficient = result.mode.fundamentalCurvature / 4;
    result.quarticCoefficient = fourth / 64 +
                                cubic.dot(result.centroidResponse) / 8 +
                                cubic.dot(result.secondHarmonicResponse) / 16;
    if (!std::isfinite(result.quarticCoefficient) ||
        !(result.quarticCoefficient > 0))
        throw std::invalid_argument(
            "A positive finite reduced quartic coefficient is required");
    if (result.quadraticCoefficient < 0) {
        const double a2 =
            -result.quadraticCoefficient / (2 * result.quarticCoefficient);
        result.positiveAmplitude = std::sqrt(a2);
        result.actionChange =
            -result.mode.duration * result.quarticCoefficient * a2 * a2;
        if (!std::isfinite(*result.positiveAmplitude) ||
            !std::isfinite(*result.actionChange))
            throw std::overflow_error("Nonfinite quartic branch prediction");
    }
    return result;
}
std::vector<V> cyclicQuarticSeed(const CyclicQuarticReduction& reduction,
                                 double phase)
{
    if (!reduction.positiveAmplitude || !std::isfinite(phase))
        throw std::invalid_argument(
            "A positive-amplitude branch and finite phase required");
    const double a = *reduction.positiveAmplitude;
    std::vector<V> result;
    for (std::size_t j = 0; j < reduction.mode.nodes; ++j) {
        const double theta =
            2 * std::numbers::pi * j / reduction.mode.nodes - phase;
        result.emplace_back(
            a * std::cos(theta) * reduction.mode.direction +
            a * a *
                (reduction.centroidResponse +
                 std::cos(2 * theta) * reduction.secondHarmonicResponse));
    }
    return result;
}
}  // namespace gpr::quantum
