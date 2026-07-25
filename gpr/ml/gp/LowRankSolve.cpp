// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands

#include "LowRankSolve.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <vector>

namespace gpr {

void LowRankCholesky::factorize(const Eigen::MatrixXd& K, double rtol,
                                int max_rank)
{
    const Eigen::Index n = K.rows();
    const Eigen::Index cap =
        max_rank > 0 ? std::min<Eigen::Index>(max_rank, n) : n;

    // Greedy pivoted partial Cholesky (Harbrecht-Peters-Schneider 2012). The
    // residual diagonal d tracks K - L L^T's diagonal; each step pivots on its
    // largest entry and appends one Cholesky column. Stopping when the residual
    // trace falls below rtol * trace(K) drops exactly the tail eigenvalues that
    // carry the ill-conditioning, so the kept factor is well-conditioned.
    Eigen::VectorXd d = K.diagonal();
    const double trace0 = d.sum();
    const double stop = rtol * (trace0 > 0.0 ? trace0 : 1.0);

    Eigen::MatrixXd L(n, cap);
    Eigen::Index r = 0;
    for (; r < cap; ++r) {
        Eigen::Index j = 0;
        const double dmax = d.maxCoeff(&j);
        if (!(dmax > stop)) break;
        // column j of the residual: K(:,j) - L(:,0:r) * L(j,0:r)^T
        Eigen::VectorXd col = K.col(j);
        if (r > 0)
            col.noalias() -= L.leftCols(r) * L.row(j).head(r).transpose();
        const double piv = std::sqrt(dmax);
        L.col(r) = col / piv;
        // d <- d - L(:,r)^2, clamped at 0 (round-off can push slightly < 0).
        d.noalias() -= L.col(r).cwiseAbs2();
        d = d.cwiseMax(0.0);
    }
    L_ = L.leftCols(r);
}

Eigen::VectorXd LowRankCholesky::solveNoisy(const Eigen::VectorXd& y,
                                            double sigma2) const
{
    // (L L^T + sigma2 I)^{-1} y
    //   = (1/sigma2) [ y - L (sigma2 I_r + L^T L)^{-1} (L^T y) ].
    const Eigen::Index r = L_.cols();
    if (r == 0) return y / sigma2;
    Eigen::MatrixXd M =
        L_.transpose() * L_ + sigma2 * Eigen::MatrixXd::Identity(r, r);
    const Eigen::LLT<Eigen::MatrixXd> llt(M);
    const Eigen::VectorXd inner = llt.solve(L_.transpose() * y);  // r
    return (y - L_ * inner) / sigma2;
}

double LowRankCholesky::logDetNoisy(double sigma2) const
{
    // Matrix determinant lemma:
    //   log det(L L^T + sigma2 I)
    //     = (nobs - r) log sigma2 + log det(sigma2 I_r + L^T L).
    const Eigen::Index n = L_.rows();
    const Eigen::Index r = L_.cols();
    double ld = static_cast<double>(n - r) * std::log(sigma2);
    if (r > 0) {
        Eigen::MatrixXd M =
            L_.transpose() * L_ + sigma2 * Eigen::MatrixXd::Identity(r, r);
        const Eigen::LLT<Eigen::MatrixXd> llt(M);
        // log det(M) = 2 sum log diag(chol(M)).
        ld +=
            2.0 * llt.matrixL().toDenseMatrix().diagonal().array().log().sum();
    }
    return ld;
}

}  // namespace gpr
