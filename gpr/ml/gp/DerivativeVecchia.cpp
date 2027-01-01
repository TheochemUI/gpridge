// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "gpr/ml/gp/DerivativeVecchia.h"

#include <rgsafemath_exp.h>

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace gpr {
namespace vecchia {

Eigen::MatrixXd jointBlock(const Eigen::VectorXd& a, const Eigen::VectorXd& b,
                           double lengthscale)
{
    const Eigen::Index d = a.size();
    const double l2 = lengthscale * lengthscale;
    const Eigen::VectorXd diff = a - b;
    const double k = rgsafemath_exp_scalar(-0.5 * diff.squaredNorm() / l2);

    Eigen::MatrixXd block(1 + d, 1 + d);
    block(0, 0) = k;
    for (Eigen::Index p = 0; p < d; ++p) {
        // d/da_p and d/db_p carry opposite signs.
        block(1 + p, 0) = -diff(p) / l2 * k;
        block(0, 1 + p) = diff(p) / l2 * k;
    }
    for (Eigen::Index p = 0; p < d; ++p) {
        for (Eigen::Index q = 0; q < d; ++q) {
            const double kron = (p == q) ? 1.0 / l2 : 0.0;
            block(1 + p, 1 + q) = (kron - diff(p) * diff(q) / (l2 * l2)) * k;
        }
    }
    return block;
}

namespace {

/// Assemble the joint kernel over an ordered list of point indices.
Eigen::MatrixXd assemble(const Eigen::MatrixXd& points,
                         const std::vector<int>& idx, double lengthscale,
                         double noise)
{
    const Eigen::Index d = points.cols();
    const Eigen::Index bs = 1 + d;
    const Eigen::Index n = static_cast<Eigen::Index>(idx.size());
    Eigen::MatrixXd K(n * bs, n * bs);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            K.block(i * bs, j * bs, bs, bs) = jointBlock(
                points.row(idx[static_cast<std::size_t>(i)]).transpose(),
                points.row(idx[static_cast<std::size_t>(j)]).transpose(),
                lengthscale);
        }
    }
    K.diagonal().array() += noise;
    return K;
}

/// Gather the stacked observations for a list of points.
Eigen::VectorXd gather(const Eigen::VectorXd& y, const std::vector<int>& idx,
                       Eigen::Index block_size)
{
    Eigen::VectorXd out(static_cast<Eigen::Index>(idx.size()) * block_size);
    for (std::size_t i = 0; i < idx.size(); ++i) {
        out.segment(static_cast<Eigen::Index>(i) * block_size, block_size) =
            y.segment(idx[i] * block_size, block_size);
    }
    return out;
}

}  // namespace

std::vector<std::vector<int>> nearestPredecessors(const Eigen::MatrixXd& points,
                                                  int max_neighbours)
{
    const int n = static_cast<int>(points.rows());
    std::vector<std::vector<int>> out(static_cast<std::size_t>(std::max(0, n)));
    if (n <= 0) return out;
    const int cap = std::max(0, max_neighbours);
    for (int i = 0; i < n; ++i) {
        std::vector<std::pair<double, int>> candidates;
        candidates.reserve(static_cast<std::size_t>(i));
        for (int j = 0; j < i; ++j) {
            candidates.emplace_back(
                (points.row(i) - points.row(j)).squaredNorm(), j);
        }
        const std::size_t keep =
            std::min(static_cast<std::size_t>(cap), candidates.size());
        std::partial_sort(
            candidates.begin(),
            candidates.begin() + static_cast<std::ptrdiff_t>(keep),
            candidates.end());
        std::vector<int> nb;
        nb.reserve(keep);
        for (std::size_t k = 0; k < keep; ++k)
            nb.push_back(candidates[k].second);
        out[static_cast<std::size_t>(i)] = std::move(nb);
    }
    return out;
}

VecchiaResult evaluate(const Eigen::MatrixXd& points, const Eigen::VectorXd& y,
                       double lengthscale, double noise, int max_neighbours)
{
    VecchiaResult result;
    const Eigen::Index n = points.rows();
    const Eigen::Index d = points.cols();
    const Eigen::Index bs = 1 + d;
    if (n == 0 || d == 0) return result;
    if (y.size() != n * bs) {
        throw std::invalid_argument(
            "Vecchia: observation vector size mismatch");
    }
    if (!(lengthscale > 0.0)) {
        throw std::invalid_argument("Vecchia: lengthscale must be positive");
    }

    const std::vector<std::vector<int>> neighbours =
        nearestPredecessors(points, max_neighbours);

    for (Eigen::Index i = 0; i < n; ++i) {
        const std::vector<int>& nb = neighbours[static_cast<std::size_t>(i)];
        const Eigen::VectorXd xi = points.row(i).transpose();
        const Eigen::VectorXd yi = y.segment(i * bs, bs);
        Eigen::MatrixXd cond = jointBlock(xi, xi, lengthscale);
        cond.diagonal().array() += noise;
        Eigen::VectorXd mean = Eigen::VectorXd::Zero(bs);

        if (!nb.empty()) {
            const Eigen::MatrixXd Knn =
                assemble(points, nb, lengthscale, noise);
            const Eigen::Index m = static_cast<Eigen::Index>(nb.size()) * bs;
            Eigen::MatrixXd Kin(bs, m);
            for (std::size_t j = 0; j < nb.size(); ++j) {
                Kin.block(0, static_cast<Eigen::Index>(j) * bs, bs, bs) =
                    jointBlock(xi, points.row(nb[j]).transpose(), lengthscale);
            }
            const Eigen::LLT<Eigen::MatrixXd> llt(Knn);
            if (llt.info() != Eigen::Success) return result;
            const Eigen::MatrixXd solved = llt.solve(Kin.transpose());
            cond.noalias() -= Kin * solved;
            mean.noalias() = Kin * llt.solve(gather(y, nb, bs));
            result.largest_local_solve = std::max<std::size_t>(
                result.largest_local_solve, static_cast<std::size_t>(m + bs));
            result.total_local_rows += static_cast<std::size_t>(m + bs);
        } else {
            result.largest_local_solve = std::max<std::size_t>(
                result.largest_local_solve, static_cast<std::size_t>(bs));
            result.total_local_rows += static_cast<std::size_t>(bs);
        }

        // Symmetrize before factoring: the Schur complement above is symmetric
        // in exact arithmetic and only nearly so in floating point.
        cond = 0.5 * (cond + cond.transpose()).eval();
        const Eigen::LLT<Eigen::MatrixXd> cllt(cond);
        if (cllt.info() != Eigen::Success) return result;
        const Eigen::VectorXd residual = yi - mean;
        const Eigen::VectorXd w = cllt.solve(residual);
        result.quadratic_form += residual.dot(w);
        // log det from the Cholesky diagonal, doubled.
        result.log_determinant +=
            2.0 *
            cllt.matrixL().nestedExpression().diagonal().array().log().sum();
    }
    result.valid = true;
    return result;
}

VecchiaResult evaluateExact(const Eigen::MatrixXd& points,
                            const Eigen::VectorXd& y, double lengthscale,
                            double noise)
{
    VecchiaResult result;
    const Eigen::Index n = points.rows();
    const Eigen::Index d = points.cols();
    if (n == 0 || d == 0) return result;
    std::vector<int> all(static_cast<std::size_t>(n));
    std::iota(all.begin(), all.end(), 0);
    const Eigen::MatrixXd K = assemble(points, all, lengthscale, noise);
    const Eigen::LLT<Eigen::MatrixXd> llt(K);
    if (llt.info() != Eigen::Success) return result;
    result.quadratic_form = y.dot(llt.solve(y));
    result.log_determinant =
        2.0 * llt.matrixL().nestedExpression().diagonal().array().log().sum();
    result.largest_local_solve = static_cast<std::size_t>(K.rows());
    result.total_local_rows = static_cast<std::size_t>(K.rows());
    result.valid = true;
    return result;
}

}  // namespace vecchia
}  // namespace gpr
