// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// A squared-exponential Gram whose dense storage exceeds 8 GiB, solved by
// tiled matvecs. The accounted resident bytes and the process high-water
// mark stay far below that Gram.

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>

#include "../../../../gpr/linalg/linop/CovarianceSolver.h"
#include "../../../../gpr/linalg/linop/Krylov.h"
#include "../../../../gpr/linalg/linop/Operator.h"
#include "../../../../gpr/linalg/linop/Preconditioner.h"
#include "../../../../gpr/linalg/linop/StationaryGram.h"

namespace linop = gpr::linalg::linop;

namespace {

std::uint64_t vmHighWaterBytes()
{
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) != 0) continue;
        std::istringstream fields(line);
        std::string key;
        std::string unit;
        std::uint64_t kibibytes = 0;
        fields >> key >> kibibytes >> unit;
        return kibibytes * 1024;
    }
    return 0;
}

}  // namespace

TEST(StationaryGram, ImplicitSolveStaysInsideTheTileBudget)
{
    // 32768^2 doubles are exactly 8 GiB. One more row puts the Gram over it.
    constexpr Eigen::Index n = 32769;
    constexpr std::uint64_t eight_gib = 8ull << 30;
    Eigen::MatrixXd points(n, 3);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double t = static_cast<double>(i);
        points(i, 0) = std::sin(0.17 * t);
        points(i, 1) = std::cos(0.11 * t);
        points(i, 2) = std::sin(0.07 * t + 0.3);
    }
    auto kernel = std::make_shared<linop::StationaryGramOperator>(
        std::move(points), 1.0, 1.0, linop::GramKind::Scalar);
    ASSERT_GT(kernel->logicalGramBytes(), eight_gib);
    ASSERT_LT(kernel->residentBytes(), 64ull << 20);

    // Noise equal to the order puts the preconditioned eigenvalues near one,
    // so a diagonal preconditioner converges in a few matvecs.
    const Eigen::VectorXd noise =
        Eigen::VectorXd::Constant(n, static_cast<double>(n));
    auto covariance = std::make_shared<linop::ShiftedOperator>(kernel, noise);
    // Rank zero is P = diag(noise). An absolute log-determinant tolerance of
    // 1e-2 is not part of this proof: |log K|_F^2 is about n log(n)^2, near
    // 3.5e6 here, and driving the Hutchinson standard error under 1e-2 asks
    // for about 1e10 probes. The training linear system is the part that
    // has to run.
    linop::PivotedCholeskyPreconditioner preconditioner(Eigen::MatrixXd(n, 0),
                                                        noise);
    ASSERT_TRUE(preconditioner.valid());
    const Eigen::VectorXd y = Eigen::VectorXd::Ones(n);
    const double allowed = linop::KrylovCovarianceSolver::residualTolerance(
        /*objective_tolerance=*/1e-2, noise.minCoeff());
    linop::BatchSolveSettings settings;
    settings.tolerance = Eigen::VectorXd::Constant(1, allowed);
    settings.flop_budget = std::numeric_limits<double>::infinity();
    const std::uint64_t before = vmHighWaterBytes();
    const linop::BatchSolve solved = linop::batchConjugateGradients(
        *covariance, preconditioner, y, settings);
    const std::uint64_t after = vmHighWaterBytes();
    EXPECT_LT(after < before ? 0 : after - before, 512ull << 20);
    EXPECT_LT(kernel->residentBytes(), 64ull << 20);
    ASSERT_TRUE(solved.converged);
    EXPECT_LE(solved.residual_norm(0), allowed * (1.0 + 1e-8));

    const Eigen::VectorXd image = covariance->apply(solved.X.col(0));
    EXPECT_LE((image - y).norm(), allowed * (1.0 + 1e-8));
}
