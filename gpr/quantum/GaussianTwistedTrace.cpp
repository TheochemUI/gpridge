// SPDX-License-Identifier: MIT
#include "GaussianTwistedTrace.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>

namespace gpr::quantum::gaussian {
namespace {
double magnitude(const Matrix &matrix)
{
    return matrix.size() ? matrix.cwiseAbs().maxCoeff() : 0;
}
}  // namespace

double TwistedTraceResult::logPositiveTrace() const
{
    if (!logAbsNormalizedDet || !std::isfinite(*logAbsNormalizedDet) ||
        inertia.negative || inertia.zero || unresolvedSchurEigenvalues ||
        inertia.positive != static_cast<std::size_t>(dimension))
        throw std::domain_error(
            "Twisted Gaussian trace is not resolved and positive");
    return -.5 * *logAbsNormalizedDet;
}

TwistedTraceResult traceDeterminant(const std::vector<Segment> &segments,
                                    const Matrix &twist)
{
    const Factorization open(segments);
    const Eigen::Index d = open.blockDimension();
    constexpr double eps = std::numeric_limits<double>::epsilon();
    if (twist.rows() != d || twist.cols() != d || !twist.allFinite())
        throw std::invalid_argument(
            "Twist must be a finite matrix matching the segment dimension");
    const Matrix gram = twist.transpose() * twist;
    if (!gram.allFinite() || magnitude(gram - Matrix::Identity(d, d)) >
                                 64 * eps * d * std::max(1.0, magnitude(gram)))
        throw std::invalid_argument(
            "Twist must be orthogonal in the mass-weighted metric");
    if (segments.size() >
        static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max() / d))
        throw std::overflow_error(
            "Twisted trace dimension exceeds index range");

    const Matrix endpoint =
        segments.front().A +
        twist.transpose() * segments.back().rightEndpoint() * twist;
    Matrix correction;
    if (segments.size() == 1) {
        correction = segments.front().L * twist +
                     twist.transpose() * segments.front().L.transpose();
    } else {
        Matrix coupling = Matrix::Zero(open.interiorDimension(), d);
        coupling.topRows(d) -= segments.front().L.transpose();
        coupling.bottomRows(d) -= segments.back().L * twist;
        Matrix response(coupling.rows(), d);
        for (Eigen::Index col = 0; col < d; ++col)
            response.col(col) = open.solve(Vector(coupling.col(col)));
        correction = coupling.transpose() * response;
    }
    Matrix schur = endpoint - correction;
    const double scale = magnitude(endpoint) + magnitude(correction);
    const double tolerance = 64 * eps * d * scale;
    if (!schur.allFinite() || !std::isfinite(tolerance) ||
        magnitude(schur - schur.transpose()) > tolerance)
        throw std::runtime_error(
            "Twisted Schur matrix exceeds arithmetic roundoff");
    schur = (.5 * schur + .5 * schur.transpose()).eval();
    Eigen::SelfAdjointEigenSolver<Matrix> eig(schur);
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite())
        throw std::runtime_error("Twisted Schur eigendecomposition failed");

    TwistedTraceResult result;
    result.inertia = open.inertia();
    result.dimension = static_cast<Eigen::Index>(segments.size()) * d;
    result.duration = open.duration();
    double logDet = open.logAbsD();
    for (double value: eig.eigenvalues()) {
        if (std::abs(value) <= tolerance) {
            ++result.unresolvedSchurEigenvalues;
            ++result.inertia.zero;
        } else {
            if (value > 0)
                ++result.inertia.positive;
            else
                ++result.inertia.negative;
            logDet += std::log(std::abs(value));
        }
    }
    if (!result.unresolvedSchurEigenvalues) {
        if (!std::isfinite(logDet))
            throw std::overflow_error(
                "Nonfinite normalized twisted determinant");
        result.logAbsNormalizedDet = logDet;
    }
    return result;
}
}  // namespace gpr::quantum::gaussian
