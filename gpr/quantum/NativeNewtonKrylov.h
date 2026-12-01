// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
namespace gpr::quantum {
struct NativeNewtonKrylovResult {
    Eigen::VectorXd step;
    double residualNorm{};
    std::size_t operatorCalls{}, iterations{};
    bool converged{};
};
// Right-preconditioned GMRES permits indefinite search curvature. Native
// Jacobian actions define its residual; a fitted model only supplies the
// preconditioner. A fresh operator action verifies every convergence claim.
inline NativeNewtonKrylovResult refineNativeNewtonStep(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& jacobian,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>&
        preconditioner,
    const Eigen::VectorXd& rhs, const Eigen::VectorXd& initial,
    double relativeTolerance = .1, std::size_t maximumIterations = 24)
{
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    const auto d = rhs.size();
    if (!jacobian || !preconditioner || d < 1 || initial.size() != d ||
        !rhs.allFinite() || !initial.allFinite() ||
        !(relativeTolerance > 0 && relativeTolerance < 1) || !maximumIterations)
        throw std::invalid_argument(
            "Finite matching native Krylov controls required");
    NativeNewtonKrylovResult out;
    out.step = initial;
    auto apply = [&](const V& v) {
        V result = jacobian(v);
        ++out.operatorCalls;
        if (result.size() != d || !result.allFinite())
            throw std::runtime_error("Invalid native Jacobian action");
        return result;
    };
    if (rhs.norm() == 0) {
        out.step = V::Zero(d);
        out.converged = true;
        return out;
    }
    const double target = relativeTolerance * rhs.norm();
    const V residual = rhs - apply(initial);
    const double beta = residual.norm();
    out.residualNorm = beta;
    if (beta <= target) {
        out.converged = true;
        return out;
    }
    const auto count = std::min<std::size_t>(maximumIterations, d);
    M basis = M::Zero(d, count + 1), directions = M::Zero(d, count),
      h = M::Zero(count + 1, count);
    basis.col(0) = residual / beta;
    for (std::size_t j = 0; j < count; ++j) {
        V z = preconditioner(basis.col(j));
        if (z.size() != d || !z.allFinite())
            throw std::runtime_error("Invalid native Krylov preconditioner");
        directions.col(j) = z;
        V w = apply(z);
        const double original = w.norm();
        for (int pass = 0; pass < 2; ++pass)
            for (std::size_t i = 0; i <= j; ++i) {
                const double projection = basis.col(i).dot(w);
                h(i, j) += projection;
                w -= projection * basis.col(i);
            }
        h(j + 1, j) = w.norm();
        const bool breakdown =
            h(j + 1, j) <=
            64 * std::numeric_limits<double>::epsilon() * original;
        if (!breakdown) basis.col(j + 1) = w / h(j + 1, j);
        V wanted = V::Zero(j + 2);
        wanted[0] = beta;
        const M small = h.topLeftCorner(j + 2, j + 1);
        const V weights = small.colPivHouseholderQr().solve(wanted);
        const double estimate = (small * weights - wanted).norm();
        out.iterations = j + 1;
        if (estimate <= target || breakdown || j + 1 == count) {
            const V candidate = initial + directions.leftCols(j + 1) * weights;
            const double actual = (rhs - apply(candidate)).norm();
            if (actual < out.residualNorm) {
                out.step = candidate;
                out.residualNorm = actual;
            }
            if (actual <= target) {
                out.converged = true;
                return out;
            }
            if (breakdown) break;
        }
    }
    return out;
}
}  // namespace gpr::quantum
