// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "gpr/bo/SpectralApproximations.h"
#include "gpr/linalg/linop/Krylov.h"
#include "gpr/linalg/linop/Operator.h"
#include "gpr/linalg/linop/Preconditioner.h"
#include "gpr/linalg/linop/StructuredOperators.h"

namespace linop = gpr::linalg::linop;

namespace {

Eigen::MatrixXd denseToeplitz(const Eigen::VectorXd& first_row)
{
    const Eigen::Index n = first_row.size();
    Eigen::MatrixXd T(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            T(i, j) = first_row[std::abs(i - j)];
        }
    }
    return T;
}

Eigen::MatrixXd kronDense(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B)
{
    // Matches axis-0-fastest layout: kron(B, A).
    Eigen::MatrixXd out(A.rows() * B.rows(), A.cols() * B.cols());
    for (Eigen::Index i = 0; i < B.rows(); ++i) {
        for (Eigen::Index j = 0; j < B.cols(); ++j) {
            out.block(i * A.rows(), j * A.cols(), A.rows(), A.cols()) =
                B(i, j) * A;
        }
    }
    return out;
}

}  // namespace

TEST(StructuredOperators, ToeplitzFftMatchesDenseExactly)
{
    for (Eigen::Index n : {17, 64, 130}) {
        Eigen::VectorXd row(n);
        for (Eigen::Index k = 0; k < n; ++k) {
            const double r = static_cast<double>(k) / 8.0;
            row[k] = 1.7 * (1.0 + std::sqrt(5.0) * r + (5.0 / 3.0) * r * r) *
                     std::exp(-std::sqrt(5.0) * r);
        }
        const Eigen::MatrixXd T = denseToeplitz(row);
        const linop::ToeplitzFftOperator op(row);

        const Eigen::MatrixXd X = linop::standardNormalProbes(n, 5, 101);
        const Eigen::MatrixXd Y = op.apply(X);
        const Eigen::MatrixXd Y_ref = T * X;
        EXPECT_LT((Y - Y_ref).norm() / Y_ref.norm(), 1e-12);
        EXPECT_LT((op.diagonal() - T.diagonal()).norm(), 1e-13);
        EXPECT_LT((op.column(n / 3) - T.col(n / 3)).norm(), 1e-13);
    }
}

TEST(StructuredOperators, KroneckerOperatorMatchesDense2DAnd3D)
{
    Eigen::VectorXd r0(6), r1(5), r2(4);
    for (int k = 0; k < 6; ++k) r0[k] = std::exp(-0.2 * k * k);
    for (int k = 0; k < 5; ++k) r1[k] = std::exp(-0.3 * k * k);
    for (int k = 0; k < 4; ++k) r2[k] = std::exp(-0.4 * k * k);

    const Eigen::MatrixXd A0 = denseToeplitz(r0);
    const Eigen::MatrixXd A1 = denseToeplitz(r1);
    const Eigen::MatrixXd A2 = denseToeplitz(r2);

    auto f0 = std::make_shared<linop::ToeplitzFftOperator>(r0);
    auto f1 = std::make_shared<linop::ToeplitzFftOperator>(r1);
    auto f2 = std::make_shared<linop::ToeplitzFftOperator>(r2);

    // 2D
    const linop::KroneckerOperator op2({f0, f1});
    const Eigen::MatrixXd K2 = kronDense(A0, A1);
    const Eigen::MatrixXd X2 = linop::standardNormalProbes(30, 4, 7);
    EXPECT_LT((op2.apply(X2) - K2 * X2).norm(), 1e-12);
    EXPECT_LT((op2.diagonal() - K2.diagonal()).norm(), 1e-13);
    EXPECT_LT((op2.column(13) - K2.col(13)).norm(), 1e-13);

    // 3D
    const linop::KroneckerOperator op3({f0, f1, f2});
    const Eigen::MatrixXd K3 = kronDense(K2, A2);
    const Eigen::MatrixXd X3 = linop::standardNormalProbes(120, 3, 9);
    EXPECT_LT((op3.apply(X3) - K3 * X3).norm(), 1e-12);
    EXPECT_LT((op3.diagonal() - K3.diagonal()).norm(), 1e-13);
    EXPECT_LT((op3.column(57) - K3.col(57)).norm(), 1e-13);
}

TEST(StructuredOperators, SparseAndInterpolationAndLowRankMatchDense)
{
    // 1. SparseMatrixOperator
    const Eigen::Index n = 32;
    std::vector<Eigen::Triplet<double>> trips;
    for (Eigen::Index i = 0; i < n; ++i) {
        trips.emplace_back(i, i, 2.5);
        if (i + 1 < n) {
            trips.emplace_back(i, i + 1, -0.7);
            trips.emplace_back(i + 1, i, -0.7);
        }
    }
    Eigen::SparseMatrix<double> S(n, n);
    S.setFromTriplets(trips.begin(), trips.end());
    const Eigen::MatrixXd S_dense = Eigen::MatrixXd(S);
    const linop::SparseMatrixOperator sop(S);
    const Eigen::MatrixXd X = linop::standardNormalProbes(n, 4, 15);
    EXPECT_LT((sop.apply(X) - S_dense * X).norm(), 1e-13);
    EXPECT_LT((sop.diagonal() - S_dense.diagonal()).norm(), 1e-13);
    EXPECT_LT((sop.column(10) - S_dense.col(10)).norm(), 1e-13);

    // 2. StructuredInterpolationOperator W * K_grid * W^T
    Eigen::SparseMatrix<double> W(20, n);
    std::vector<Eigen::Triplet<double>> wtrips;
    for (Eigen::Index i = 0; i < 20; ++i) {
        wtrips.emplace_back(i, i % n, 0.6);
        wtrips.emplace_back(i, (i + 3) % n, 0.4);
    }
    W.setFromTriplets(wtrips.begin(), wtrips.end());
    auto sptr = std::make_shared<linop::SparseMatrixOperator>(S);
    const linop::StructuredInterpolationOperator ski(W, sptr, 1.5);
    const Eigen::MatrixXd W_dense = Eigen::MatrixXd(W);
    const Eigen::MatrixXd K_ski = 1.5 * W_dense * S_dense * W_dense.transpose();
    const Eigen::MatrixXd Xw = linop::standardNormalProbes(20, 3, 21);
    EXPECT_LT((ski.apply(Xw) - K_ski * Xw).norm(), 1e-12);
    EXPECT_LT((ski.diagonal() - K_ski.diagonal()).norm(), 1e-12);
    EXPECT_LT((ski.column(7) - K_ski.col(7)).norm(), 1e-12);

    // 3. LowRankFeatureOperator Phi * Phi^T
    const Eigen::MatrixXd Phi = linop::standardNormalProbes(24, 6, 33);
    const linop::LowRankFeatureOperator lrop(Phi);
    const Eigen::MatrixXd LR = Phi * Phi.transpose();
    const Eigen::MatrixXd Xl = linop::standardNormalProbes(24, 4, 35);
    EXPECT_LT((lrop.apply(Xl) - LR * Xl).norm(), 1e-12);
    EXPECT_LT((lrop.diagonal() - LR.diagonal()).norm(), 1e-12);
    EXPECT_LT((lrop.column(5) - LR.col(5)).norm(), 1e-12);
}

TEST(StructuredOperators, TensorTrainMpoMatchesKroneckerSumDense)
{
    const auto ax0 = gpr::bo::buildFvm1D({0.0, 0.25, 0.5, 0.75, 1.0});
    const auto ax1 = gpr::bo::buildFvm1D({0.0, 0.33, 0.66, 1.0});
    const auto ax2 = gpr::bo::buildFvm1D({0.0, 0.5, 1.0});

    // 3D anisotropic elliptic operator: 2.0 M0xM1xM2 + K0xM1xM2 + M0xK1xM2 + M0xM1xK2
    const std::vector<std::vector<Eigen::MatrixXd>> terms = {
        {ax0.mass, ax1.mass, ax2.mass},
        {ax0.stiffness, ax1.mass, ax2.mass},
        {ax0.mass, ax1.stiffness, ax2.mass},
        {ax0.mass, ax1.mass, ax2.stiffness},
    };
    const std::vector<double> weights = {2.0, 1.0, 1.0, 1.0};
    const auto mpo = linop::TensorTrainMpoOperator::fromKroneckerSum(terms, weights);

    Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(mpo.order(), mpo.order());
    for (std::size_t t = 0; t < terms.size(); ++t) {
        dense += weights[t] *
                 kronDense(kronDense(terms[t][0], terms[t][1]), terms[t][2]);
    }
    const Eigen::MatrixXd X = linop::standardNormalProbes(mpo.order(), 4, 41);
    EXPECT_LT((mpo.apply(X) - dense * X).norm() / (dense * X).norm(), 1e-13);
    EXPECT_LT((mpo.diagonal() - dense.diagonal()).norm(), 1e-13);
    EXPECT_LT((mpo.column(11) - dense.col(11)).norm(), 1e-13);
}

TEST(StructuredOperators, RandomizedNystromPreconditionerAndHutchinsonPlusPlus)
{
    const Eigen::Index n = 96;
    Eigen::VectorXd row(n);
    for (Eigen::Index k = 0; k < n; ++k) {
        const double r = static_cast<double>(k) / 12.0;
        row[k] = std::exp(-0.5 * r * r);
    }
    auto A0 = std::make_shared<linop::ToeplitzFftOperator>(row);
    const Eigen::VectorXd shift = Eigen::VectorXd::Constant(n, 1e-3);
    const linop::ShiftedOperator K(A0, shift);

    // Randomized Nystrom preconditioner accelerates batchConjugateGradients
    // across heterogeneous tolerances (exercising active-column compaction).
    double prec_flops = 0.0;
    const auto P = linop::randomizedNystromPreconditioner(*A0, shift, 24, 77,
                                                          &prec_flops);
    ASSERT_TRUE(P.valid());
    EXPECT_GT(prec_flops, 0.0);

    const Eigen::MatrixXd B = linop::standardNormalProbes(n, 6, 88);
    linop::BatchSolveSettings settings;
    settings.tolerance.resize(6);
    settings.tolerance << 1e-2, 1e-4, 1e-6, 1e-8, 1e-9, 1e-10;
    settings.flop_budget = std::numeric_limits<double>::infinity();
    const auto solved = linop::batchConjugateGradients(K, P, B, settings);
    ASSERT_TRUE(solved.converged);
    EXPECT_LT(solved.iterations, 20);

    const Eigen::MatrixXd R = B - K.apply(solved.X);
    for (Eigen::Index j = 0; j < 6; ++j) {
        EXPECT_LE(R.col(j).norm(), settings.tolerance[j] * (1.0 + 1e-6));
    }

    // Hutchinson++ achieves high accuracy on fast-decaying spectrum with few queries.
    const double exact_trace = A0->diagonal().sum();
    const auto est = linop::hutchinsonPlusPlusTrace(*A0, 45, 99);
    EXPECT_LT(std::abs(est.trace - exact_trace) / exact_trace, 1e-3);
}

TEST(StructuredOperators, KroneckerSpdeOperatorWrapsPrecisionAndCovariance)
{
    const auto ax = gpr::bo::buildFvm1D({0.0, 0.2, 0.4, 0.6, 0.8, 1.0});
    auto spde = std::make_shared<gpr::bo::KroneckerSpdeField>(
        std::vector<gpr::bo::AxisOperators1D>{ax, ax}, 2.0, 2.0, 1.0);
    const linop::KroneckerSpdeOperator Q_op(spde, linop::SpdeOperatorKind::Precision);
    const linop::KroneckerSpdeOperator C_op(spde, linop::SpdeOperatorKind::Covariance);

    const Eigen::MatrixXd X = linop::standardNormalProbes(spde->size(), 3, 51);
    const Eigen::MatrixXd roundtrip = Q_op.apply(C_op.apply(X));
    EXPECT_LT((roundtrip - X).norm() / X.norm(), 1e-12);
    EXPECT_LT((C_op.diagonal() - spde->marginalVariances()).norm(), 1e-13);
}
