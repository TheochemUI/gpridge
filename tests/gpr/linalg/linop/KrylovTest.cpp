// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <memory>
#include <string>

#include "../../../../gpr/linalg/BackendContext.h"
#include "../../../../gpr/linalg/linop/CostModel.h"
#include "../../../../gpr/linalg/linop/CovarianceSolver.h"
#include "../../../../gpr/linalg/linop/Krylov.h"
#include "../../../../gpr/linalg/linop/Operator.h"
#include "../../../../gpr/linalg/linop/Preconditioner.h"
#include "../../../../gpr/linalg/linop/StationaryGram.h"

namespace linop = gpr::linalg::linop;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

/// Squared-exponential Gram on points spread over [0, span] in 3D.
Eigen::MatrixXd seGram(Eigen::Index n, double length, unsigned seed)
{
    const Eigen::MatrixXd unit =
        0.5 * (linop::standardNormalProbes(n, 3, seed).array().tanh() + 1.0);
    const Eigen::MatrixXd x = 4.0 * unit;
    Eigen::MatrixXd K(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            K(i, j) = std::exp(-(x.row(i) - x.row(j)).squaredNorm() /
                               (2.0 * length * length));
    return K;
}

struct Problem {
    Eigen::MatrixXd kernel;
    Eigen::VectorXd noise;
    Eigen::MatrixXd full;
    double lambda_min = 0.0;
    double lambda_max = 0.0;
};

Problem makeProblem(Eigen::Index n, double length, double noise, unsigned seed)
{
    Problem p;
    p.kernel = seGram(n, length, seed);
    p.noise = Eigen::VectorXd::Constant(n, noise);
    p.noise.tail(n / 2).array() *= 2.0;
    p.full = p.kernel;
    p.full.diagonal() += p.noise;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(p.full);
    p.lambda_min = eig.eigenvalues().minCoeff();
    p.lambda_max = eig.eigenvalues().maxCoeff();
    return p;
}

double denseLogDet(const Eigen::MatrixXd& A)
{
    const Eigen::LLT<Eigen::MatrixXd> llt(A);
    return 2.0 * llt.matrixLLT().diagonal().array().log().sum();
}

}  // namespace

TEST(LinopKrylovTest, EmptyFactorsCannotIdentifyCachedResults)
{
    linop::DenseResultCache cache;
    const gpr::EigenMatrix empty;
    const gpr::EigenMatrix rhs = gpr::EigenMatrix::Identity(2, 2);
    cache.storeInverse(empty, 2.0 * rhs);
    EXPECT_EQ(cache.inverse(empty), nullptr);
    EXPECT_EQ(cache.inverseEvaluations(), 1);
}

TEST(LinopKrylovTest, FullRankPivotedCholeskyReproducesTheKernel)
{
    const Problem p = makeProblem(40, 0.7, 1e-2, 3);
    const linop::DenseOperator A0(p.kernel);
    const auto pc = linop::partialPivotedCholesky(
        A0, [](Eigen::Index, double, double) { return true; });
    const Eigen::MatrixXd E = p.kernel - pc.factor * pc.factor.transpose();
    // Pivoted Cholesky is backward stable: the residual is a modest multiple
    // of n eps |A| for a PSD input (Higham, ASNA 2nd ed., Thm 10.14).
    EXPECT_LE(E.cwiseAbs().maxCoeff(), 40.0 * 40.0 * kEps * p.kernel.norm());
    for (std::size_t r = 1; r < pc.residual_trace.size(); ++r)
        EXPECT_LE(pc.residual_trace[r], pc.residual_trace[r - 1] * (1 + kEps));
}

TEST(LinopKrylovTest, SchurTracesBoundTheNaturalOrderKernelResidual)
{
    const Problem p = makeProblem(30, 0.8, 5e-3, 5);
    const Eigen::LLT<Eigen::MatrixXd> llt(p.full);
    const Eigen::MatrixXd L = llt.matrixL();
    const auto traces = linop::schurResidualTraces(L);
    ASSERT_EQ(traces.size(), 31u);
    for (Eigen::Index r = 0; r <= 30; ++r) {
        const Eigen::Index t = 30 - r;
        double kernel_residual = 0.0;
        if (r == 0) {
            kernel_residual = p.kernel.trace();
        } else if (t > 0) {
            const Eigen::MatrixXd S =
                p.kernel.bottomRightCorner(t, t) -
                p.kernel.bottomLeftCorner(t, r) *
                    p.kernel.topLeftCorner(r, r).ldlt().solve(
                        p.kernel.topRightCorner(r, t));
            kernel_residual = S.trace();
        }
        EXPECT_GE(traces[static_cast<std::size_t>(r)] *
                      (1.0 + 1e3 * kEps * p.lambda_max / p.lambda_min),
                  kernel_residual)
            << "rank " << r;
    }
}

TEST(LinopKrylovTest, PreconditionerInvertsItselfAndKnowsItsLogDeterminant)
{
    const Problem p = makeProblem(25, 0.6, 1e-2, 7);
    const linop::DenseOperator A0(p.kernel);
    const auto pc = linop::partialPivotedCholesky(
        A0, [](Eigen::Index r, double, double) { return r < 6; });
    const linop::PivotedCholeskyPreconditioner P(pc.factor, p.noise);
    ASSERT_TRUE(P.valid());
    Eigen::MatrixXd dense = pc.factor * pc.factor.transpose();
    dense.diagonal() += p.noise;
    const Eigen::MatrixXd X = linop::standardNormalProbes(25, 3, 11);
    const double kappa_p = 1.0 + pc.factor.squaredNorm() / p.noise.minCoeff();
    EXPECT_LE((P.solve(P.apply(X)) - X).norm(),
              1e2 * kappa_p * kEps * X.norm());
    EXPECT_NEAR(P.logDeterminant(), denseLogDet(dense),
                1e2 * kappa_p * kEps * std::abs(denseLogDet(dense)));
}

TEST(LinopKrylovTest, BatchConjugateGradientsMeetTheirResidualBound)
{
    const Problem p = makeProblem(60, 0.5, 1e-2, 13);
    const linop::DenseOperator K(p.full);
    const linop::DenseOperator A0(p.kernel);
    const auto pc = linop::partialPivotedCholesky(
        A0, [](Eigen::Index r, double, double) { return r < 10; });
    const linop::PivotedCholeskyPreconditioner P(pc.factor, p.noise);
    const Eigen::MatrixXd B = linop::standardNormalProbes(60, 4, 17);
    linop::BatchSolveSettings settings;
    settings.tolerance = Eigen::VectorXd::Constant(4, 1e-9);
    settings.flop_budget = std::numeric_limits<double>::infinity();
    const auto solved = linop::batchConjugateGradients(K, P, B, settings);
    ASSERT_TRUE(solved.converged);
    const Eigen::MatrixXd exact = p.full.llt().solve(B);
    for (Eigen::Index j = 0; j < 4; ++j) {
        // |x - x*| <= |r| / lambda_min, plus the rounding of the reference.
        const double bound = 1e-9 / p.lambda_min + 1e2 * kEps * p.lambda_max /
                                                       p.lambda_min *
                                                       exact.col(j).norm();
        EXPECT_LE((solved.X.col(j) - exact.col(j)).norm(), bound);
    }
}

TEST(LinopKrylovTest, BatchConjugateGradientsStopAtTheBudget)
{
    const Problem p = makeProblem(60, 0.5, 1e-6, 19);
    const linop::DenseOperator K(p.full);
    const linop::PivotedCholeskyPreconditioner P(Eigen::MatrixXd(60, 0),
                                                 p.noise);
    linop::BatchSolveSettings settings;
    settings.tolerance = Eigen::VectorXd::Constant(1, 1e-12);
    settings.flop_budget = 3.0 * K.applyFlops(1);
    const auto solved = linop::batchConjugateGradients(
        K, P, Eigen::VectorXd::Ones(60), settings);
    EXPECT_FALSE(solved.converged);
    EXPECT_LE(solved.flops, settings.flop_budget);
}

TEST(LinopKrylovTest, LanczosQuadratureFromCgCoefficientsIsTheLogQuadraticForm)
{
    // With a diagonal preconditioner and n steps the Krylov space is
    // complete, so the quadrature is v^T log(A) v for A = S^-1/2 K S^-1/2.
    const Eigen::Index n = 14;
    const Problem p = makeProblem(n, 0.4, 0.2, 23);
    const linop::DenseOperator K(p.full);
    const linop::PivotedCholeskyPreconditioner P(Eigen::MatrixXd(n, 0),
                                                 p.noise);
    const Eigen::VectorXd z = linop::standardNormalProbes(n, 1, 29);
    linop::BatchSolveSettings settings;
    settings.tolerance = Eigen::VectorXd::Constant(1, 0.0);
    settings.flop_budget = static_cast<double>(n) *
                               (K.applyFlops(1) + P.solveFlops(1) + 10.0 * n) +
                           P.solveFlops(1);
    const auto solved = linop::batchConjugateGradients(K, P, z, settings);
    const Eigen::VectorXd s = p.noise.cwiseSqrt().cwiseInverse();
    const Eigen::MatrixXd A = s.asDiagonal() * p.full * s.asDiagonal();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(A);
    const Eigen::VectorXd v = s.asDiagonal() * z;
    const Eigen::VectorXd c = eig.eigenvectors().transpose() * v;
    const double exact =
        (c.array().square() * eig.eigenvalues().array().log()).sum();
    const double kappa =
        eig.eigenvalues().maxCoeff() / eig.eigenvalues().minCoeff();
    // Lanczos run to completion in floating point: the quadrature error
    // grows with the condition number of the preconditioned operator.
    EXPECT_NEAR(linop::lanczosLogQuadrature(solved, 0), exact,
                1e3 * kappa * kEps * v.squaredNorm());
}

TEST(LinopKrylovTest, LanczosVarianceCacheBoundsItsOwnError)
{
    const Problem p = makeProblem(50, 0.6, 1e-2, 31);
    const linop::DenseOperator K(p.full);
    linop::LanczosVarianceCache cache(K, Eigen::VectorXd::Ones(50));
    const Eigen::MatrixXd C = p.kernel.leftCols(7);
    const Eigen::VectorXd exact =
        (C.array() * p.full.llt().solve(C).array()).colwise().sum().transpose();
    const double tolerance = 1e-6;
    const auto q =
        cache.quadraticDiagonal(C, tolerance, p.noise.minCoeff(),
                                std::numeric_limits<double>::infinity());
    ASSERT_TRUE(q.within_tolerance);
    const double rounding = 1e2 * kEps * p.lambda_max / p.lambda_min;
    for (Eigen::Index j = 0; j < 7; ++j) {
        // Galerkin forms never exceed c^T K^-1 c, and the gap is bounded.
        EXPECT_LE(q.value(j), exact(j) * (1.0 + rounding));
        EXPECT_LE(exact(j) - q.value(j),
                  q.error_bound(j) + rounding * exact(j));
        EXPECT_LE(q.error_bound(j), tolerance);
    }
}

TEST(LinopKrylovTest, KrylovSolverMeetsTheObjectiveTolerance)
{
    const Eigen::Index n = 80;
    const Problem p = makeProblem(n, 0.5, 5e-2, 37);
    const Eigen::VectorXd y = linop::standardNormalProbes(n, 1, 41);
    auto K = std::make_shared<linop::DenseOperator>(p.full);
    linop::KrylovCovarianceSolver solver(K, p.noise);
    linop::KrylovTolerances tol;
    tol.objective = 0.5;
    tol.gradient = 0.5;
    tol.inverse_trace_weight = 0.5 * p.noise.minCoeff();
    ASSERT_TRUE(solver.prepare(y, 20, tol,
                               std::numeric_limits<double>::infinity(), 43));
    const Eigen::LLT<Eigen::MatrixXd> llt(p.full);
    const Eigen::VectorXd alpha = llt.solve(y);
    // r^T K^-1 r <= objective tolerance by construction of the residual.
    EXPECT_LE(std::abs(solver.inverseQuadratic(y) - y.dot(alpha)),
              tol.objective);
    // The log det is a mean of probes; its standard error was driven
    // below twice the objective tolerance. Four standard errors.
    EXPECT_NEAR(solver.logDeterminant(), denseLogDet(p.full),
                4.0 * 2.0 * tol.objective);
    const double trace = llt.solve(Eigen::MatrixXd::Identity(n, n)).trace();
    EXPECT_NEAR(solver.traceInverse(), trace,
                4.0 * tol.gradient / tol.inverse_trace_weight);
    EXPECT_GE(solver.probes(), 2);
}

TEST(LinopKrylovTest, AdaptiveRankStaysMatrixFree)
{
    const Eigen::Index n = 40;
    const Problem p = makeProblem(n, 0.5, 1e-2, 71);
    const Eigen::MatrixXd points =
        4.0 * 0.5 *
        (linop::standardNormalProbes(n, 3, 71).array().tanh() + 1.0);
    auto gram = std::make_shared<linop::StationaryGramOperator>(
        points, 1.0, 0.5, linop::GramKind::Scalar);
    auto K = std::make_shared<linop::ShiftedOperator>(gram, p.noise);
    Eigen::MatrixXd full(n, n);
    K->apply(Eigen::MatrixXd::Identity(n, n), full);
    linop::KrylovTolerances tol;
    tol.objective = 1e-3;
    tol.gradient = 1e-3;
    const Eigen::VectorXd y = Eigen::VectorXd::Ones(n);
    linop::KrylovCovarianceSolver solver(K, p.noise);
    const bool reached =
        solver.prepare(y, -1, tol, std::numeric_limits<double>::infinity(), 1);
    // The adaptive rank stops short of the order. Completing it would be
    // the dense factor, and that switch is not this solver's.
    EXPECT_LT(solver.rank(), n);
    EXPECT_GE(solver.probes(), 2);
    if (reached) {
        EXPECT_TRUE(solver.estimatorReached());
        const double se = std::sqrt(std::max(solver.estimatorVariance(), 0.0));
        EXPECT_LE(se, solver.estimatorTolerance() + 1e-12);
        EXPECT_NEAR(solver.logDeterminant(), denseLogDet(full),
                    4.0 * 2.0 * tol.objective + 4.0 * se);
    } else {
        EXPECT_FALSE(solver.estimatorReached());
        EXPECT_TRUE(std::isfinite(solver.probeVariance()) ||
                    solver.probeVariance() ==
                        std::numeric_limits<double>::infinity());
    }
    linop::KrylovCovarianceSolver again(K, p.noise);
    EXPECT_EQ(
        again.prepare(y, -1, tol, std::numeric_limits<double>::infinity(), 1),
        reached);
    EXPECT_EQ(again.probes(), solver.probes());
    EXPECT_EQ(again.rank(), solver.rank());
    if (reached) EXPECT_EQ(again.logDeterminant(), solver.logDeterminant());
}

TEST(LinopKrylovTest, DiagonalPreconditionerReachesWhenTheKrylovBasisIsComplete)
{
    const Eigen::Index n = 24;
    const Problem p = makeProblem(n, 0.4, 1e-2, 19);
    const Eigen::MatrixXd points =
        4.0 * 0.5 *
        (linop::standardNormalProbes(n, 3, 19).array().tanh() + 1.0);
    auto gram = std::make_shared<linop::StationaryGramOperator>(
        points, 1.0, 0.4, linop::GramKind::Scalar);
    auto K = std::make_shared<linop::ShiftedOperator>(gram, p.noise);
    Eigen::MatrixXd full(n, n);
    K->apply(Eigen::MatrixXd::Identity(n, n), full);
    linop::KrylovTolerances tol;
    tol.objective = 1e-3;
    tol.gradient = 1e-3;
    tol.parameters = 2;
    const Eigen::VectorXd y = Eigen::VectorXd::Ones(n);
    linop::KrylovCovarianceSolver solver(K, p.noise);
    // Rank 0 keeps the diagonal preconditioner. The quadrature still runs
    // to the order, where the reorthogonalised basis is exact, so the
    // log determinant meets the budget derived from the search tolerance.
    ASSERT_TRUE(
        solver.prepare(y, 0, tol, std::numeric_limits<double>::infinity(), 11));
    EXPECT_TRUE(solver.estimatorReached());
    EXPECT_EQ(solver.rank(), 0);
    EXPECT_EQ(solver.probes(), n);
    EXPECT_LE(solver.estimatorVariance(),
              linop::estimatorBudget(tol.objective, tol.gradient,
                                     tol.gradient_norm, tol.parameters));
    const double scale = std::max(1.0, std::abs(denseLogDet(full))) * 1e-8 *
                         static_cast<double>(n);
    EXPECT_NEAR(solver.logDeterminant(), denseLogDet(full), scale);
    const Eigen::VectorXd alpha = full.llt().solve(y);
    EXPECT_NEAR(
        solver.inverseQuadratic(y), y.dot(alpha),
        1e-8 * static_cast<double>(n) * y.squaredNorm() / p.noise.minCoeff());
    const Eigen::MatrixXd columns = full.leftCols(4);
    const Eigen::VectorXd exact =
        (columns.array() * full.llt().solve(columns).array())
            .colwise()
            .sum()
            .transpose();
    const Eigen::VectorXd got = solver.quadraticDiagonal(columns);
    EXPECT_NEAR((got - exact).norm(), 0.0,
                1e-8 * static_cast<double>(n) * exact.norm());
}

TEST(LinopKrylovTest, KrylovSolverGivesUpWithinItsBudget)
{
    const Eigen::Index n = 60;
    const Problem p = makeProblem(n, 0.9, 1e-7, 47);
    auto K = std::make_shared<linop::DenseOperator>(p.full);
    linop::KrylovCovarianceSolver solver(K, p.noise);
    linop::KrylovTolerances tol;
    tol.objective = 1e-6;
    // A budget below the factor plan returns before the apply, so the
    // counter stays at zero. The dense objective budget pays for that
    // factor, and the solve then stays inside it.
    EXPECT_FALSE(solver.prepare(Eigen::VectorXd::Ones(n), 0, tol, 1.0, 1));
    EXPECT_EQ(solver.flops(), 0.0);
    const double budget = linop::denseObjectiveFlops(n, 3);
    EXPECT_TRUE(solver.prepare(Eigen::VectorXd::Ones(n), 0, tol, budget, 1));
    EXPECT_TRUE(solver.estimatorReached());
    EXPECT_LE(solver.flops(), budget);
}

TEST(LinopKrylovTest, CostModelFollowsTheSpectrumNotTheOrder)
{
    // The 16_oxirane refit Gram (order 820): pivot residual traces 1.2e5,
    // 9.2e4, 1.9e4 and 802 at ranks 0, 100, 300 and 600, smallest eigenvalue
    // 5.2e-4. CG cannot beat the factor there, at any rank.
    const Eigen::Index n = 820;
    linop::KrylovObjectiveInputs in;
    in.order = n;
    in.hyperparameters = 4;
    in.matvec_flops = 2.0 * n * n;
    in.column_flops = 2.0 * n;
    in.relative_tolerance = 1e-4;
    in.probes = 2;
    const double ranks[] = {0, 100, 300, 600, 820};
    const double traces[] = {1.2e5, 9.2e4, 1.9e4, 802, 1e-12};
    in.residual_trace.resize(n + 1);
    for (Eigen::Index r = 0; r <= n; ++r) {
        int k = 0;
        while (ranks[k + 1] < r)
            ++k;
        const double t = (r - ranks[k]) / (ranks[k + 1] - ranks[k]);
        in.residual_trace[static_cast<std::size_t>(r)] = std::exp(
            (1 - t) * std::log(traces[k]) + t * std::log(traces[k + 1]));
    }
    const double dense = linop::denseObjectiveFlops(n, 4);
    in.noise_floor = 5.2e-4;
    EXPECT_GT(linop::planKrylovObjective(in).flops, dense);
    // Same order, a noise floor above the residual tail: a low-rank
    // preconditioner and a few iterations undercut the factor.
    in.noise_floor = 50.0;
    for (Eigen::Index r = 0; r <= n; ++r)
        in.residual_trace[static_cast<std::size_t>(r)] =
            1e4 * std::exp(-static_cast<double>(r) / 20.0);
    const auto plan = linop::planKrylovObjective(in);
    EXPECT_LT(plan.flops, dense);
    EXPECT_GT(plan.rank, 0);
    EXPECT_LT(plan.rank, n);
}

TEST(LinopKrylovTest, DenseSolverIsTheBackendCallForCall)
{
    const Problem p = makeProblem(35, 0.6, 1e-3, 53);
    const Eigen::VectorXd u = Eigen::VectorXd::Constant(35, 0.3);
    const Eigen::VectorXd y = linop::standardNormalProbes(35, 1, 59);
    const Eigen::MatrixXd B = p.kernel.leftCols(5);
    gpr::linalg::BackendContext backend;
    gpr::EigenMatrix via_solver, direct;
    linop::DenseResultCache cache;
    const linop::DenseCholeskySolver solver(backend, via_solver, &cache);
    ASSERT_TRUE(
        linop::DenseCholeskySolver::factorize(backend, p.full, u, via_solver));
    ASSERT_TRUE(backend.cholesky(p.full, direct) &&
                backend.cholesky_rank_update(direct, u));
    EXPECT_TRUE((via_solver.array() == direct.array()).all());
    const Eigen::VectorXd b = backend.forward_solve(direct, y);
    EXPECT_TRUE((solver.whiten(y).array() == b.array()).all());
    EXPECT_TRUE(
        (solver.unwhiten(b).array() == backend.back_solve(direct, b).array())
            .all());
    EXPECT_EQ(solver.inverseQuadratic(y), b.dot(b));
    EXPECT_EQ(solver.halfLogDeterminant(), backend.log_det_cholesky(direct));
    EXPECT_TRUE(
        (solver.inverse().array() == backend.cholesky_inverse(direct).array())
            .all());
    EXPECT_TRUE(
        (solver.quadraticDiagonal(B).array() ==
         backend.forward_solve_mat_colwise_squared_norm(direct, B).array())
            .all());
}

TEST(LinopKrylovTest, DenseCacheReturnsOnlyResultsOfAnIdenticalFactor)
{
    const Problem p = makeProblem(30, 0.6, 1e-3, 61);
    const Eigen::VectorXd u = Eigen::VectorXd::Constant(30, 0.2);
    gpr::linalg::BackendContext backend;
    gpr::EigenMatrix L;
    linop::DenseResultCache cache;
    ASSERT_TRUE(linop::DenseCholeskySolver::factorize(backend, p.full, u, L));
    const linop::DenseCholeskySolver solver(backend, L, &cache);
    const gpr::EigenMatrix first = solver.inverse();
    EXPECT_TRUE((solver.inverse().array() == first.array()).all());
    const Eigen::MatrixXd B = p.kernel.leftCols(4);
    const Eigen::VectorXd q1 = solver.quadraticDiagonal(B);
    EXPECT_TRUE((solver.quadraticDiagonal(B).array() == q1.array()).all());
    gpr::EigenMatrix B2 = B;
    B2(3, 2) = std::nextafter(B2(3, 2), 2.0);
    EXPECT_TRUE((solver.quadraticDiagonal(B2).array() ==
                 backend.forward_solve_mat_colwise_squared_norm(L, B2).array())
                    .all());
#ifdef GPR_LINALG_SCALAPACK
    ASSERT_EQ(L.size(), 0);
    EXPECT_EQ(cache.inverse(L), nullptr);
    EXPECT_EQ(backend.distributed().inverse_builds(), 1U);
    gpr::EigenMatrix changed = p.full;
    changed(7, 7) += 0.05;
    ASSERT_TRUE(linop::DenseCholeskySolver::factorize(backend, changed, u, L));
    const gpr::EigenMatrix updated = solver.inverse();
    EXPECT_TRUE((updated.array() == backend.cholesky_inverse(L).array()).all());
    EXPECT_NE((updated - first).norm(), 0.0);
    EXPECT_EQ(backend.distributed().inverse_builds(), 2U);
    EXPECT_EQ(cache.inverse(L), nullptr);
#else
    EXPECT_EQ(cache.inverseEvaluations(), 1);
    L(7, 3) = std::nextafter(L(7, 3), 2.0);
    EXPECT_TRUE(
        (solver.inverse().array() == backend.cholesky_inverse(L).array())
            .all());
    EXPECT_EQ(cache.inverseEvaluations(), 2);
#endif
}

TEST(LinopKrylovTest, FitcResidualDiagonalReachesTheLogDetTolerance)
{
    // A large diagonal plus a short spectrum. Rank-32 pivoted Cholesky
    // spends its pivots on the diagonal, and P = F F^T + diag(noise) leaves
    // the rest of that diagonal out, so the log-det variance misses the
    // tolerance. FITC puts the residual diagonal back without forming K.
    const Eigen::Index n = 80;
    Eigen::MatrixXd signal = Eigen::MatrixXd::Identity(n, n) * 25.0;
    const Eigen::MatrixXd spike = linop::standardNormalProbes(n, 4, 9);
    signal.noalias() += spike * spike.transpose();
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(n, 1e-2);
    Eigen::MatrixXd full = signal;
    full.diagonal() += noise;
    auto K = std::make_shared<linop::DenseOperator>(full);
    linop::KrylovCovarianceSolver solver(K, noise);
    linop::KrylovTolerances tol;
    tol.objective = 1e-3;
    tol.gradient = 1e-3;
    // The pivot residual is a diagonal, so the preconditioner is the FITC
    // shift. The log determinant does not stop there: the Krylov basis
    // runs to the order and the quadrature is the eigenvalue sum.
    ASSERT_TRUE(solver.prepare(Eigen::VectorXd::Ones(n), -1, tol,
                               std::numeric_limits<double>::infinity(), 3));
    EXPECT_TRUE(solver.estimatorReached());
    EXPECT_STREQ(solver.preconditionerKind(), "fitc");
    EXPECT_LT(solver.rank(), n);
    EXPECT_EQ(solver.probes(), n);
    const double scale = std::max(1.0, std::abs(denseLogDet(full))) * 1e-8 *
                         static_cast<double>(n);
    EXPECT_NEAR(solver.logDeterminant(), denseLogDet(full), scale);
}

TEST(LinopKrylovTest, ResidualBlockJacobiReachesWhenTheFactorLeavesTheBlocks)
{
    // Ten dense geometry blocks. A rank-32 factor and a FITC diagonal both
    // leave the within-block coupling, so the estimate is short until the
    // residual block Jacobi. The factor stays far below the order.
    const Eigen::Index n = 80;
    const Eigen::Index width = 8;
    Eigen::MatrixXd signal = Eigen::MatrixXd::Zero(n, n);
    for (Eigen::Index b = 0; b < n; b += width) {
        const Eigen::MatrixXd draw =
            linop::standardNormalProbes(width, width, 100 + b);
        signal.block(b, b, width, width) =
            draw * draw.transpose() +
            Eigen::MatrixXd::Identity(width, width) * 4.0;
    }
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(n, 1e-2);
    Eigen::MatrixXd full = signal;
    full.diagonal() += noise;
    auto K = std::make_shared<linop::DenseOperator>(full);
    linop::KrylovCovarianceSolver solver(K, noise);
    solver.setObservationBlock(width);
    linop::KrylovTolerances tol;
    tol.objective = 1e-3;
    tol.gradient = 1e-3;
    ASSERT_TRUE(solver.prepare(Eigen::VectorXd::Ones(n), -1, tol,
                               std::numeric_limits<double>::infinity(), 5));
    EXPECT_TRUE(solver.estimatorReached());
    EXPECT_LT(solver.rank(), n);
    EXPECT_STREQ(solver.preconditionerKind(), "block");
    EXPECT_NEAR(solver.logDeterminant(), denseLogDet(full),
                4.0 * 2.0 * tol.objective);
}

TEST(LinopKrylovTest, FactorPathIsTheDenseRankOneUpdate)
{
    // Equilibrate A, then u u^T. Folding u into A before the factor changes
    // the row scaling, so the weights are not the dense weights.
    const Eigen::Index n = 36;
    const Problem p = makeProblem(n, 0.7, 2e-3, 83);
    const Eigen::VectorXd u = Eigen::VectorXd::Constant(n, 0.4);
    const Eigen::VectorXd y = linop::standardNormalProbes(n, 1, 89);
    auto K = std::make_shared<linop::DenseOperator>(p.full);
    linop::KrylovCovarianceSolver solver(K, p.noise);
    solver.setBuildPreconditioner(false);
    solver.setRankOne(u);
    linop::KrylovTolerances tol;
    tol.objective = 1e-8;
    tol.gradient = 1e-8;
    ASSERT_TRUE(
        solver.prepare(y, -1, tol, std::numeric_limits<double>::infinity(), 1));
    EXPECT_TRUE(solver.factorized());
    EXPECT_STREQ(solver.preconditionerKind(), "factor");
    gpr::linalg::BackendContext backend;
    gpr::EigenMatrix L;
    ASSERT_TRUE(linop::DenseCholeskySolver::factorize(backend, p.full, u, L));
    const Eigen::VectorXd alpha =
        backend.back_solve(L, backend.forward_solve(L, y));
    EXPECT_EQ((solver.weights() - alpha).norm(), 0.0);
    EXPECT_EQ(solver.logDeterminant(), backend.log_det_cholesky(L) * 2.0);
    const Eigen::VectorXd whitened = backend.forward_solve(L, y);
    EXPECT_EQ(solver.inverseQuadratic(y), whitened.dot(whitened));
    EXPECT_EQ((solver.covarianceInverse() - backend.cholesky_inverse(L)).norm(),
              0.0);
    const Eigen::MatrixXd B = p.kernel.leftCols(4);
    EXPECT_EQ((solver.quadraticDiagonal(B) -
               backend.forward_solve_mat_colwise_squared_norm(L, B))
                  .norm(),
              0.0);
    EXPECT_EQ(
        (solver.whitenColumns(B) - backend.forward_solve_mat(L, B)).norm(),
        0.0);
}
