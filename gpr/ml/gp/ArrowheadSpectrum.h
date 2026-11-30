// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Eigenpairs of an arrowhead, the one-row border of a diagonal matrix.
//
// A kernel that grows by one training row at fixed hyperparameters is
// that border of its previous eigenbasis. The roots of the secular
// equation are the eigenvalues of the bordered matrix, and the
// eigenvectors are the corresponding rank-one formulas. A gap the
// symmetric backward error cannot separate is left to a full solve:
// clustering inside that error is where two drivers disagree.

#ifndef GPR_ML_GP_ARROWHEAD_SPECTRUM_H_
#define GPR_ML_GP_ARROWHEAD_SPECTRUM_H_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "gpr/linalg/CanonicalEigen.h"

namespace gpr {

/// Eigenpairs of ``[diag(diagonal), spike; spike^T, corner]``, ascending.
/// False when a pole gap is inside the symmetric backward error: the
/// caller then uses the full eigensolver, whose basis is the one the
/// search already runs.
[[nodiscard]] inline bool arrowheadEigenpairs(
    const Eigen::Ref<const Eigen::VectorXd>& diagonal,
    const Eigen::Ref<const Eigen::VectorXd>& spike, double corner,
    Eigen::VectorXd& evals, Eigen::MatrixXd& evecs)
{
    const Eigen::Index n = diagonal.size();
    if (n <= 0 || spike.size() != n || !diagonal.allFinite() ||
        !spike.allFinite() || !std::isfinite(corner))
        return false;

    double scale = std::abs(corner);
    for (Eigen::Index i = 0; i < n; ++i)
        scale = std::max(scale, std::abs(diagonal(i)));
    scale = std::max(scale, spike.cwiseAbs().maxCoeff());
    const double gap = linalg::symmetricBackwardError(n + 1, scale);

    std::vector<Eigen::Index> order(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i)
        order[static_cast<std::size_t>(i)] = i;
    std::sort(order.begin(), order.end(), [&](Eigen::Index a, Eigen::Index b) {
        return diagonal(a) < diagonal(b);
    });
    for (std::size_t i = 1; i < order.size(); ++i) {
        if (diagonal(order[i]) - diagonal(order[i - 1]) <= gap) return false;
    }

    Eigen::VectorXd d(n);
    Eigen::VectorXd u(n);
    std::vector<Eigen::Index> active;
    active.reserve(static_cast<std::size_t>(n));
    const double spike_scale = std::max(spike.cwiseAbs().maxCoeff(), 1.0);
    for (Eigen::Index i = 0; i < n; ++i) {
        d(i) = diagonal(order[static_cast<std::size_t>(i)]);
        u(i) = spike(order[static_cast<std::size_t>(i)]);
        if (std::abs(u(i)) > gap * spike_scale) active.push_back(i);
    }

    const auto secular = [&](double lambda) {
        long double sum = static_cast<long double>(corner - lambda);
        for (const Eigen::Index i: active) {
            const long double denom = static_cast<long double>(d(i)) -
                                      static_cast<long double>(lambda);
            sum -= static_cast<long double>(u(i)) *
                   static_cast<long double>(u(i)) / denom;
        }
        return static_cast<double>(sum);
    };

    const double reach = spike.norm() + std::abs(corner) + scale + 1.0;
    std::vector<std::pair<double, double>> brackets;
    brackets.reserve(static_cast<std::size_t>(active.size() + 2));
    if (!active.empty()) {
        brackets.emplace_back(d(active.front()) - reach, d(active.front()));
        for (std::size_t i = 1; i < active.size(); ++i)
            brackets.emplace_back(d(active[i - 1]), d(active[i]));
        brackets.emplace_back(d(active.back()), d(active.back()) + reach);
    } else {
        brackets.emplace_back(corner - reach, corner + reach);
    }

    const auto isolate = [&](double left, double right, double& root) {
        const double width = right - left;
        if (!(width > gap)) return false;
        const double pad =
            std::max(gap, width * std::numeric_limits<double>::epsilon());
        double lo = left + pad;
        double hi = right - pad;
        if (!(lo < hi)) return false;
        double flo = secular(lo);
        double fhi = secular(hi);
        if (!std::isfinite(flo) || !std::isfinite(fhi) || flo * fhi > 0.0)
            return false;
        for (int iter = 0; iter < 80 && hi - lo > gap; ++iter) {
            const double mid = 0.5 * (lo + hi);
            const double fmid = secular(mid);
            if (!std::isfinite(fmid)) return false;
            if (flo * fmid <= 0.0) {
                hi = mid;
                fhi = fmid;
            } else {
                lo = mid;
                flo = fmid;
            }
        }
        root = 0.5 * (lo + hi);
        return std::isfinite(root);
    };

    std::vector<double> roots;
    roots.reserve(brackets.size());
    for (const auto& bracket: brackets) {
        double root = 0.0;
        if (!isolate(bracket.first, bracket.second, root)) return false;
        roots.push_back(root);
    }
    if (static_cast<Eigen::Index>(
            roots.size() + (n - static_cast<Eigen::Index>(active.size()))) !=
        n + 1)
        return false;

    evals.resize(n + 1);
    evecs = Eigen::MatrixXd::Zero(n + 1, n + 1);
    Eigen::Index col = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (std::abs(u(i)) > gap * spike_scale) continue;
        evals(col) = d(i);
        evecs(i, col) = 1.0;
        ++col;
    }
    for (const double lambda: roots) {
        evals(col) = lambda;
        double norm_sq = 1.0;
        for (const Eigen::Index i: active) {
            // (D - λ I) v_head + spike * v_corner = 0 with v_corner = 1.
            const double component = u(i) / (lambda - d(i));
            evecs(i, col) = component;
            norm_sq += component * component;
        }
        evecs(n, col) = 1.0;
        evecs.col(col) /= std::sqrt(norm_sq);
        ++col;
    }
    if (col != n + 1) return false;

    // The secular vectors are in the sorted-diagonal order. Permute the
    // leading rows back to the caller's diagonal order; the new row stays.
    Eigen::MatrixXd restored = evecs;
    for (Eigen::Index i = 0; i < n; ++i)
        restored.row(order[static_cast<std::size_t>(i)]) = evecs.row(i);
    evecs = restored;
    linalg::canonicalizeEigenpairs(evals, evecs);
    return true;
}

/// Eigenpairs of ``grown``, whose leading principal submatrix has eigenpairs
/// ``diagonal`` / ``basis`` (columns). Each new row is one arrowhead in that
/// basis. False when any arrowhead is too clustered for the secular roots;
/// the caller keeps the full eigensolver.
[[nodiscard]] inline bool extendSymmetricSpectrum(
    const Eigen::Ref<const Eigen::MatrixXd>& grown,
    const Eigen::Ref<const Eigen::VectorXd>& diagonal,
    const Eigen::Ref<const Eigen::MatrixXd>& basis, Eigen::VectorXd& evals,
    Eigen::MatrixXd& evecs)
{
    const Eigen::Index n0 = diagonal.size();
    const Eigen::Index n = grown.rows();
    if (n0 <= 0 || n <= n0 || grown.cols() != n || basis.rows() != n0 ||
        basis.cols() != n0 || !grown.allFinite())
        return false;

    Eigen::VectorXd d = diagonal;
    Eigen::MatrixXd q = basis;
    for (Eigen::Index col = n0; col < n; ++col) {
        const Eigen::Index m = q.rows();
        const Eigen::VectorXd border = grown.col(col).head(m);
        const Eigen::VectorXd spike = q.transpose() * border;
        Eigen::VectorXd next_d;
        Eigen::MatrixXd next_v;
        if (!arrowheadEigenpairs(d, spike, grown(col, col), next_d, next_v))
            return false;
        Eigen::MatrixXd next_q(m + 1, m + 1);
        next_q.topRows(m).noalias() = q * next_v.topRows(m);
        next_q.row(m) = next_v.row(m);
        q = std::move(next_q);
        d = std::move(next_d);
    }

    const double scale = grown.cwiseAbs().maxCoeff();
    // A dense matvec spreads the per-entry backward error across the
    // vector. Roots inside this bound are the same eigenpairs a full
    // symmetric solve is allowed to return.
    const double residual_tol =
        1024.0 * std::sqrt(static_cast<double>(n)) *
        linalg::symmetricBackwardError(n, std::max(scale, 1.0));
    for (Eigen::Index j = 0; j < d.size(); ++j) {
        const double residual = (grown * q.col(j) - d(j) * q.col(j)).norm();
        if (!std::isfinite(residual) || residual > residual_tol) return false;
    }
    evals = std::move(d);
    evecs = std::move(q);
    return true;
}

}  // namespace gpr

#endif  // GPR_ML_GP_ARROWHEAD_SPECTRUM_H_
