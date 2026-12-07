// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Preconditioner.h"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "Krylov.h"

namespace gpr::linalg::linop {

double pivotFlops(double column_flops, Eigen::Index order, Eigen::Index rank)
{
    return column_flops +
           2.0 * static_cast<double>(order) * static_cast<double>(rank + 1);
}

PartialCholesky partialPivotedCholesky(
    const SymmetricOperator& kernel,
    const std::function<bool(Eigen::Index, double, double)>& keep_going)
{
    const Eigen::Index n = kernel.order();
    PartialCholesky result;
    result.residual_diagonal = kernel.diagonal();
    result.residual_trace.push_back(result.residual_diagonal.sum());
    const double column_flops = kernel.applyFlops(1);

    // Grow contiguous column-major buffer geometrically so every update uses
    // one BLAS-2 GEMV instead of rank scalar axpy loops.
    Eigen::Index capacity = std::min<Eigen::Index>(n, 32);
    Eigen::MatrixXd F(n, capacity);
    Eigen::Index rank = 0;

    while (rank < n) {
        Eigen::Index pivot = 0;
        const double d = result.residual_diagonal.maxCoeff(&pivot);
        if (!(d > 0.0) || !std::isfinite(d)) break;
        if (!keep_going(rank, result.residual_trace.back(), result.flops))
            break;
        if (rank == capacity) {
            capacity = std::min<Eigen::Index>(n, std::max<Eigen::Index>(capacity * 2, rank + 1));
            F.conservativeResize(n, capacity);
        }
        Eigen::VectorXd l = kernel.column(pivot);
        if (rank > 0) {
            l.noalias() -=
                F.leftCols(rank) * F.row(pivot).head(rank).transpose();
        }
        l /= std::sqrt(d);
        for (const Eigen::Index p: result.pivots)
            l(p) = 0.0;
        result.residual_diagonal.array() -= l.array().square();
        result.residual_diagonal(pivot) = 0.0;
        result.residual_diagonal = result.residual_diagonal.cwiseMax(0.0);
        result.pivots.push_back(pivot);
        F.col(rank) = l;
        ++rank;
        result.residual_trace.push_back(result.residual_diagonal.sum());
        result.flops += pivotFlops(column_flops, n, rank - 1);
    }
    result.factor = F.leftCols(rank);
    return result;
}

Eigen::MatrixXd randomizedNystromFactor(const SymmetricOperator& kernel,
                                        Eigen::Index rank, std::uint64_t seed,
                                        double* flops_out)
{
    const Eigen::Index n = kernel.order();
    if (n <= 0 || rank <= 0) {
        if (flops_out) *flops_out = 0.0;
        return Eigen::MatrixXd::Zero(std::max<Eigen::Index>(n, 0), 0);
    }
    const Eigen::Index l = std::min<Eigen::Index>(n, rank);
    const Eigen::MatrixXd Omega = standardNormalProbes(n, l, seed);
    Eigen::MatrixXd Y;
    kernel.apply(Omega, Y);

    // Stabilized Nystrom shift nu = sqrt(n) * eps * ||Y||_F (Tropp et al. 2017).
    const double y_norm = Y.norm();
    const double nu =
        std::sqrt(static_cast<double>(n)) *
        std::numeric_limits<double>::epsilon() * std::max(1.0, y_norm);
    const Eigen::MatrixXd Y_nu = Y + nu * Omega;

    Eigen::MatrixXd B = Omega.transpose() * Y_nu;
    B = 0.5 * (B + B.transpose());
    Eigen::LLT<Eigen::MatrixXd> llt(B);
    if (llt.info() != Eigen::Success) {
        // Fallback: eigendecompose B directly and clip tiny eigenvalues.
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(B);
        if (es.info() != Eigen::Success) {
            if (flops_out) *flops_out = kernel.applyFlops(l);
            return Eigen::MatrixXd::Zero(n, 0);
        }
        const double max_ev = std::max(0.0, es.eigenvalues().maxCoeff());
        const double floor_ev = 1e-13 * std::max(1.0, max_ev);
        std::vector<Eigen::Index> keep;
        for (Eigen::Index i = 0; i < l; ++i) {
            if (es.eigenvalues()[i] > floor_ev) keep.push_back(i);
        }
        if (keep.empty()) {
            if (flops_out) *flops_out = kernel.applyFlops(l);
            return Eigen::MatrixXd::Zero(n, 0);
        }
        const Eigen::Index k = static_cast<Eigen::Index>(keep.size());
        Eigen::MatrixXd V_inv_sqrt(l, k);
        for (Eigen::Index j = 0; j < k; ++j) {
            const Eigen::Index idx = keep[static_cast<std::size_t>(j)];
            V_inv_sqrt.col(j) =
                es.eigenvectors().col(idx) / std::sqrt(es.eigenvalues()[idx]);
        }
        const Eigen::MatrixXd Z = Y_nu * V_inv_sqrt;
        Eigen::BDCSVD<Eigen::MatrixXd> svd(Z, Eigen::ComputeThinU);
        const Eigen::VectorXd sv = svd.singularValues();
        Eigen::VectorXd lam = (sv.array().square() - nu).cwiseMax(0.0).sqrt();
        if (flops_out) {
            *flops_out = kernel.applyFlops(l) +
                         4.0 * static_cast<double>(n * l * l);
        }
        return svd.matrixU() * lam.asDiagonal();
    }

    // Z = Y_nu * C^{-1} where B = C^T C (C = L^T), so Z^T = L^{-1} Y_nu^T.
    const Eigen::MatrixXd Z =
        llt.matrixL().solve(Y_nu.transpose()).transpose();
    Eigen::BDCSVD<Eigen::MatrixXd> svd(Z, Eigen::ComputeThinU);
    const Eigen::VectorXd sv = svd.singularValues();
    const Eigen::VectorXd lam_sqrt =
        (sv.array().square() - nu).cwiseMax(0.0).sqrt();

    if (flops_out) {
        *flops_out = kernel.applyFlops(l) +
                     4.0 * static_cast<double>(n * l * l);
    }
    return svd.matrixU() * lam_sqrt.asDiagonal();
}

PivotedCholeskyPreconditioner randomizedNystromPreconditioner(
    const SymmetricOperator& kernel, Eigen::VectorXd shift, Eigen::Index rank,
    std::uint64_t seed, double* flops_out)
{
    Eigen::MatrixXd factor =
        randomizedNystromFactor(kernel, rank, seed, flops_out);
    return PivotedCholeskyPreconditioner(std::move(factor), std::move(shift));
}

std::vector<double> schurResidualTraces(const Eigen::MatrixXd& L)
{
    const Eigen::Index n = L.rows();
    std::vector<double> traces(static_cast<std::size_t>(n + 1), 0.0);
    long double tail = 0.0L;
    for (Eigen::Index j = n - 1; j >= 0; --j) {
        tail += static_cast<long double>(L.col(j).tail(n - j).squaredNorm());
        traces[static_cast<std::size_t>(j)] = static_cast<double>(tail);
    }
    return traces;
}

PivotedCholeskyPreconditioner::PivotedCholeskyPreconditioner(
    Eigen::MatrixXd factor, Eigen::VectorXd shift)
    : factor_(std::move(factor)), shift_(std::move(shift))
{
    if (factor_.rows() != shift_.size() || !(shift_.array() > 0.0).all())
        throw std::invalid_argument(
            "pivoted-Cholesky preconditioner needs a positive shift");
    inv_shift_ = shift_.cwiseInverse();
    const Eigen::Index r = factor_.cols();
    Eigen::MatrixXd capacitance = Eigen::MatrixXd::Identity(r, r);
    capacitance.noalias() +=
        factor_.transpose() * inv_shift_.asDiagonal() * factor_;
    capacitance_.compute(capacitance);
    valid_ = capacitance_.info() == Eigen::Success;
}

Eigen::MatrixXd PivotedCholeskyPreconditioner::solve(
    const Eigen::MatrixXd& X) const
{
    Eigen::MatrixXd scaled = inv_shift_.asDiagonal() * X;
    if (factor_.cols() == 0) return scaled;
    const Eigen::MatrixXd inner =
        capacitance_.solve(factor_.transpose() * scaled);
    scaled.noalias() -= inv_shift_.asDiagonal() * (factor_ * inner);
    return scaled;
}

Eigen::MatrixXd PivotedCholeskyPreconditioner::apply(
    const Eigen::MatrixXd& X) const
{
    Eigen::MatrixXd Y = shift_.asDiagonal() * X;
    if (factor_.cols() != 0) Y.noalias() += factor_ * (factor_.transpose() * X);
    return Y;
}

double PivotedCholeskyPreconditioner::logDeterminant() const
{
    double logdet = shift_.array().log().sum();
    if (factor_.cols() != 0)
        logdet += 2.0 * capacitance_.matrixLLT().diagonal().array().log().sum();
    return logdet;
}

Eigen::MatrixXd PivotedCholeskyPreconditioner::sample(
    const Eigen::MatrixXd& G) const
{
    const Eigen::Index n = order(), r = rank();
    if (G.rows() != n + r)
        throw std::invalid_argument("preconditioner sample needs n + r rows");
    Eigen::MatrixXd Z = shift_.cwiseSqrt().asDiagonal() * G.topRows(n);
    if (r != 0) Z.noalias() += factor_ * G.bottomRows(r);
    return Z;
}

double PivotedCholeskyPreconditioner::solveFlops(Eigen::Index rhs) const
{
    const double n = static_cast<double>(order());
    const double r = static_cast<double>(rank());
    return static_cast<double>(rhs) * (4.0 * n * r + 2.0 * r * r + 2.0 * n);
}

}  // namespace gpr::linalg::linop
