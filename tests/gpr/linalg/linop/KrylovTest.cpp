// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <cmath>
#include <limits>
#include <memory>

#include "../../../../gpr/bo/SplitMix64.h"
#include "../../../../gpr/linalg/BackendContext.h"
#include "../../../../gpr/linalg/linop/CostModel.h"
#include "../../../../gpr/linalg/linop/CovarianceSolver.h"
#include "../../../../gpr/linalg/linop/Krylov.h"
#include "../../../../gpr/linalg/linop/Operator.h"
#include "../../../../gpr/linalg/linop/Preconditioner.h"

namespace linop = gpr::linalg::linop;

TEST(KrylovProbesTest, UniformsExcludeBothBinary64Endpoints)
{
    using gpr::bo::SplitMix64;
    EXPECT_GT(SplitMix64::unitOpen(0), 0.0);
    EXPECT_EQ(SplitMix64::unitOpen(std::numeric_limits<std::uint64_t>::max()),
              std::nextafter(1.0, 0.0));
}

TEST(KrylovProbesTest, OddColumnsFollowThePosteriorStream)
{
    const auto probes = linop::standardNormalProbes(7, 3, 0);
    gpr::bo::SplitMix64 stream(0);
    Eigen::VectorXd sample(7);
    for (int j = 0; j < 3; ++j) {
        gpr::bo::fillStandardNormal(stream, sample);
        EXPECT_TRUE((sample.array() == probes.col(j).array()).all());
    }
}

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

TEST(LinopKrylovTest, BatchConjugateGradientsCertifyTheExplicitResidual)
{
    // Jacobi preconditioning of a spectrum with condition number 1e6.
    // A dense factor of this Gram leaves an explicit residual of a few
    // times 1e-11, so the absolute tolerance is 1e-10. The recurrence
    // still falls through that tolerance while K times the solution is
    // about twice as far from the right hand side.
    const Eigen::Index n = 20;
    const double kappa = 1e6;
    const double tol = 1e-10;
    Eigen::VectorXd lam(n);
    for (Eigen::Index i = 0; i < n; ++i)
        lam(i) = std::pow(kappa, -static_cast<double>(i) / (n - 1));
    const Eigen::MatrixXd G = linop::standardNormalProbes(n, n, 0);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(G);
    const Eigen::MatrixXd Q =
        qr.householderQ() * Eigen::MatrixXd::Identity(n, n);
    Eigen::MatrixXd Kmat = Q * lam.asDiagonal() * Q.transpose();
    Kmat = 0.5 * (Kmat + Kmat.transpose());
    const Eigen::VectorXd shift = Kmat.diagonal().cwiseMax(1e-30);
    const linop::DenseOperator K(Kmat);
    const linop::PivotedCholeskyPreconditioner P(Eigen::MatrixXd(n, 0), shift);
    const Eigen::MatrixXd B = linop::standardNormalProbes(n, 1, 100);
    linop::BatchSolveSettings settings;
    settings.tolerance = Eigen::VectorXd::Constant(1, tol);
    const double per = K.applyFlops(1) + P.solveFlops(1) + 10.0 * n;
    settings.flop_budget = P.solveFlops(1) + 400.0 * per;
    const auto solved = linop::batchConjugateGradients(K, P, B, settings);
    Eigen::MatrixXd KX;
    K.apply(solved.X, KX);
    const double truth = (B - KX).norm();
    ASSERT_TRUE(solved.converged) << truth;
    EXPECT_LE(truth, tol) << truth;
}

TEST(LinopKrylovTest, PrepareAndSolveDoNotReturnAnUncertifiedColumn)
{
    // Same Gram. The residual asked of prepare is 1e-10, which the
    // restarted batch reaches, but the restarted CG coefficients are not
    // a log determinant quadrature. prepare declines. solve then has only
    // the n step budget and must not return that column.
    const Eigen::Index n = 20;
    const double kappa = 1e6;
    Eigen::VectorXd lam(n);
    for (Eigen::Index i = 0; i < n; ++i)
        lam(i) = std::pow(kappa, -static_cast<double>(i) / (n - 1));
    const Eigen::MatrixXd G = linop::standardNormalProbes(n, n, 0);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(G);
    const Eigen::MatrixXd Q =
        qr.householderQ() * Eigen::MatrixXd::Identity(n, n);
    Eigen::MatrixXd Kmat = Q * lam.asDiagonal() * Q.transpose();
    Kmat = 0.5 * (Kmat + Kmat.transpose());
    const Eigen::VectorXd shift = Kmat.diagonal().cwiseMax(1e-30);
    auto op = std::make_shared<linop::DenseOperator>(Kmat);
    const Eigen::VectorXd y = linop::standardNormalProbes(n, 1, 100);
    const double residual = 1e-10;
    {
        linop::KrylovCovarianceSolver solver(op, shift);
        linop::KrylovTolerances tol;
        tol.objective = residual * residual / shift.minCoeff();
        ASSERT_FALSE(solver.prepare(
            y, 0, tol, std::numeric_limits<double>::infinity(), 1));
        EXPECT_THROW((void)solver.solve(y), std::runtime_error);
    }
    {
        // A loose residual certifies the weights. The variance tolerance
        // is then far below what n CG steps can certify, so the direct
        // fallback must refuse the column.
        linop::KrylovCovarianceSolver solver(op, shift);
        linop::KrylovTolerances tol;
        tol.objective = 1.0;
        ASSERT_TRUE(solver.prepare(y, 0, tol,
                                   std::numeric_limits<double>::infinity(), 1));
        solver.setVarianceTolerance(1e-18);
        EXPECT_THROW((void)solver.quadraticDiagonal(y), std::runtime_error);
    }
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

TEST(LinopKrylovTest, KrylovSolverGivesUpWithinItsBudget)
{
    const Eigen::Index n = 60;
    const Problem p = makeProblem(n, 0.9, 1e-7, 47);
    auto K = std::make_shared<linop::DenseOperator>(p.full);
    linop::KrylovCovarianceSolver solver(K, p.noise);
    linop::KrylovTolerances tol;
    tol.objective = 1e-6;
    const double budget = linop::denseObjectiveFlops(n, 3);
    EXPECT_FALSE(solver.prepare(Eigen::VectorXd::Ones(n), 0, tol, budget, 1));
    EXPECT_LE(solver.flops(), budget);
}

TEST(LinopKrylovTest, ForcedPrepareDeclinesAboveTheProbeCeiling)
{
    // Infinite flop budget is the forced signal. It is exempt from
    // max(4 n, 4096) and still refuses a forecast whose two probe matrices
    // would pass the memory ceiling, 4096 * 4096 / n columns. This Gram's
    // quadrature spread at this tolerance asks for more than that, after
    // the first certified batch of two probes.
    const Eigen::Index n = 60;
    const Problem p = makeProblem(n, 0.9, 1e-2, 47);
    auto K = std::make_shared<linop::DenseOperator>(p.full);
    linop::KrylovCovarianceSolver solver(K, p.noise);
    linop::KrylovTolerances tol;
    tol.objective = 1e-4;
    EXPECT_FALSE(solver.prepare(Eigen::VectorXd::Ones(n), 8, tol,
                                std::numeric_limits<double>::infinity(), 1));
    EXPECT_EQ(solver.probes(), 2);
}

TEST(LinopKrylovTest, ForcedPrepareKeepsAForecastPastTheAutoDispatchCap)
{
    // Order 60: the auto-dispatch cap is 4096 probes and the forced
    // ceiling is 4096 * 4096 / 60 = 279620. This tolerance asks for a
    // forecast between the two. The largest finite budget still declines
    // after the first batch; an infinite budget keeps it.
    const Eigen::Index n = 60;
    const Problem p = makeProblem(n, 0.9, 1e-2, 47);
    auto K = std::make_shared<linop::DenseOperator>(p.full);
    linop::KrylovTolerances tol;
    tol.objective = 1e-1;
    linop::KrylovCovarianceSolver capped(K, p.noise);
    EXPECT_FALSE(capped.prepare(Eigen::VectorXd::Ones(n), 8, tol,
                                std::numeric_limits<double>::max(), 1));
    EXPECT_EQ(capped.probes(), 2);
    linop::KrylovCovarianceSolver forced(K, p.noise);
    ASSERT_TRUE(forced.prepare(Eigen::VectorXd::Ones(n), 8, tol,
                               std::numeric_limits<double>::infinity(), 1));
    EXPECT_GT(forced.probes(), 4096);
    EXPECT_LE(forced.probes(), 279620);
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
