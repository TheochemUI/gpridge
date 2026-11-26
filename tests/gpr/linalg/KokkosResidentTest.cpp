// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>

#include "gpr/linalg/BackendContext.h"
#include "gpr/linalg/ExactSchur.h"
#include "gpr/linalg/KokkosBackend.h"
#include "gpr/linalg/linop/CovarianceSolver.h"

namespace {

gpr::EigenMatrix covarianceA()
{
    gpr::EigenMatrix matrix(3, 3);
    matrix << 4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.5;
    return matrix;
}

gpr::EigenMatrix covarianceB()
{
    gpr::EigenMatrix matrix(3, 3);
    matrix << 3.5, -0.4, 0.3, -0.4, 2.75, 0.6, 0.3, 0.6, 4.25;
    return matrix;
}

gpr::EigenMatrix factorOf(const gpr::EigenMatrix& covariance)
{
    Eigen::LLT<gpr::EigenMatrix> decomposition(covariance);
    EXPECT_EQ(decomposition.info(), Eigen::Success);
    return gpr::EigenMatrix(decomposition.matrixL());
}

gpr::EigenMatrix fixedRhs()
{
    gpr::EigenMatrix rhs(3, 2);
    rhs << 1.0, -0.5, 2.0, 1.0, 3.0, 0.25;
    return rhs;
}

std::size_t bytes(const gpr::EigenMatrix& matrix)
{
    return static_cast<std::size_t>(matrix.size()) * sizeof(double);
}

void expectStatsEqual(const gpr::linalg::KokkosTransferStats& actual,
                      const gpr::linalg::KokkosTransferStats& expected)
{
    EXPECT_EQ(actual.factor_uploads, expected.factor_uploads);
    EXPECT_EQ(actual.factor_upload_bytes, expected.factor_upload_bytes);
    EXPECT_EQ(actual.rhs_upload_bytes, expected.rhs_upload_bytes);
    EXPECT_EQ(actual.result_download_bytes, expected.result_download_bytes);
}

}  // namespace

TEST(KokkosWorkspace, StrictForwardBackwardAndFusedSolves)
{
    const gpr::EigenMatrix covariance = covarianceA();
    const gpr::EigenMatrix factor = factorOf(covariance);
    const gpr::EigenMatrix rhs = fixedRhs();
    gpr::linalg::KokkosWorkspace workspace;

    const gpr::EigenMatrix forward = workspace.forward(factor, rhs);
    const gpr::EigenMatrix backward = workspace.backward(factor, rhs);

    const gpr::EigenMatrix forward_reference =
        factor.triangularView<Eigen::Lower>().solve(rhs);
    const gpr::EigenMatrix backward_reference =
        factor.transpose().triangularView<Eigen::Upper>().solve(rhs);

    EXPECT_LT((forward - forward_reference).norm(), 1e-12);
    EXPECT_LT((backward - backward_reference).norm(), 1e-12);
    EXPECT_LT((factor * forward - rhs).norm(), 1e-12);
    EXPECT_LT((factor.transpose() * backward - rhs).norm(), 1e-12);

    const auto separate_stats = workspace.transferStats();
    EXPECT_EQ(separate_stats.factor_uploads, 1U);
    EXPECT_EQ(separate_stats.factor_upload_bytes, bytes(factor));
    EXPECT_EQ(separate_stats.rhs_upload_bytes, 2U * bytes(rhs));
    EXPECT_EQ(separate_stats.result_download_bytes, 2U * bytes(rhs));

    workspace.resetTransferStats();
    const gpr::EigenMatrix solution = workspace.solve(factor, rhs);
    const gpr::EigenMatrix reference = covariance.llt().solve(rhs);

    EXPECT_LT((solution - reference).norm(), 1e-12);
    EXPECT_LT((covariance * solution - rhs).norm(), 1e-12);

    const auto fused_stats = workspace.transferStats();
    EXPECT_EQ(fused_stats.factor_uploads, 0U);
    EXPECT_EQ(fused_stats.factor_upload_bytes, 0U);
    EXPECT_EQ(fused_stats.rhs_upload_bytes, bytes(rhs));
    EXPECT_EQ(fused_stats.result_download_bytes, bytes(rhs));
}

TEST(KokkosWorkspace, ReusesFactorAcrossDifferentRightHandSides)
{
    const gpr::EigenMatrix covariance = covarianceA();
    const gpr::EigenMatrix factor = factorOf(covariance);
    const gpr::EigenMatrix first_rhs = fixedRhs();
    gpr::EigenMatrix second_rhs(3, 2);
    second_rhs << -0.25, 2.0, 0.75, -1.0, 1.5, 0.125;

    gpr::linalg::KokkosWorkspace workspace;
    const gpr::EigenMatrix first = workspace.solve(factor, first_rhs);
    const gpr::EigenMatrix second = workspace.solve(factor, second_rhs);

    EXPECT_LT((covariance * first - first_rhs).norm(), 1e-12);
    EXPECT_LT((covariance * second - second_rhs).norm(), 1e-12);

    const auto stats = workspace.transferStats();
    EXPECT_EQ(stats.factor_uploads, 1U);
    EXPECT_EQ(stats.factor_upload_bytes, bytes(factor));
    EXPECT_EQ(stats.rhs_upload_bytes, bytes(first_rhs) + bytes(second_rhs));
    EXPECT_EQ(stats.result_download_bytes,
              bytes(first_rhs) + bytes(second_rhs));
}

TEST(KokkosWorkspace, SquaredNormsDownloadOnlyTheResultVector)
{
    const gpr::EigenMatrix factor = factorOf(covarianceA());
    const gpr::EigenMatrix rhs = fixedRhs();
    const gpr::EigenMatrix solved =
        factor.triangularView<Eigen::Lower>().solve(rhs);
    const Eigen::VectorXd reference =
        solved.colwise().squaredNorm().transpose();

    gpr::linalg::KokkosWorkspace workspace;
    const Eigen::VectorXd result = workspace.squaredNorms(factor, rhs);

    EXPECT_LT((result - reference).norm(), 1e-12);

    const auto stats = workspace.transferStats();
    EXPECT_EQ(stats.factor_uploads, 1U);
    EXPECT_EQ(stats.factor_upload_bytes, bytes(factor));
    EXPECT_EQ(stats.rhs_upload_bytes, bytes(rhs));
    EXPECT_EQ(stats.result_download_bytes,
              static_cast<std::size_t>(rhs.cols()) * sizeof(double));
}

TEST(KokkosWorkspace, ExactWitnessRejectsInterleavedAndMutatedFactors)
{
    const gpr::EigenMatrix covariance_a = covarianceA();
    const gpr::EigenMatrix covariance_b = covarianceB();
    gpr::EigenMatrix factor_a = factorOf(covariance_a);
    const gpr::EigenMatrix factor_b = factorOf(covariance_b);
    const gpr::EigenMatrix rhs = fixedRhs();

    gpr::linalg::KokkosWorkspace workspace;

    const gpr::EigenMatrix first_a = workspace.solve(factor_a, rhs);
    const gpr::EigenMatrix result_b = workspace.solve(factor_b, rhs);
    const gpr::EigenMatrix second_a = workspace.solve(factor_a, rhs);

    EXPECT_LT((covariance_a * first_a - rhs).norm(), 1e-12);
    EXPECT_LT((covariance_b * result_b - rhs).norm(), 1e-12);
    EXPECT_LT((covariance_a * second_a - rhs).norm(), 1e-12);

    factor_a(0, 0) += 0.25;
    const gpr::EigenMatrix mutated_covariance = factor_a * factor_a.transpose();
    const gpr::EigenMatrix mutated = workspace.solve(factor_a, rhs);
    EXPECT_LT((mutated_covariance * mutated - rhs).norm(), 1e-12);

    const auto stats = workspace.transferStats();
    EXPECT_EQ(stats.factor_uploads, 4U);
    EXPECT_EQ(stats.factor_upload_bytes, 4U * bytes(factor_a));
    EXPECT_EQ(stats.rhs_upload_bytes, 4U * bytes(rhs));
    EXPECT_EQ(stats.result_download_bytes, 4U * bytes(rhs));
}

TEST(KokkosWorkspace, IndependentWorkspacesDoNotShareResidentFactor)
{
    const gpr::EigenMatrix factor = factorOf(covarianceA());
    const gpr::EigenMatrix rhs = fixedRhs();

    gpr::linalg::KokkosWorkspace first;
    gpr::linalg::KokkosWorkspace second;

    const gpr::EigenMatrix first_result = first.solve(factor, rhs);
    const gpr::EigenMatrix second_result = second.solve(factor, rhs);

    EXPECT_LT((first_result - second_result).norm(), 1e-12);
    EXPECT_EQ(first.transferStats().factor_uploads, 1U);
    EXPECT_EQ(second.transferStats().factor_uploads, 1U);
    EXPECT_EQ(first.transferStats().factor_upload_bytes, bytes(factor));
    EXPECT_EQ(second.transferStats().factor_upload_bytes, bytes(factor));
}

TEST(KokkosWorkspace, InverseResetAndClearPreserveDefinedSemantics)
{
    const gpr::EigenMatrix covariance = covarianceA();
    const gpr::EigenMatrix factor = factorOf(covariance);
    const gpr::EigenMatrix identity =
        gpr::EigenMatrix::Identity(covariance.rows(), covariance.cols());
    gpr::linalg::KokkosWorkspace workspace;

    const gpr::EigenMatrix inverse = workspace.inverse(factor);
    EXPECT_LT((covariance * inverse - identity).norm(), 2e-12);

    auto stats = workspace.transferStats();
    EXPECT_EQ(stats.factor_uploads, 1U);
    EXPECT_EQ(stats.factor_upload_bytes, bytes(factor));
    EXPECT_EQ(stats.rhs_upload_bytes, 0U);
    EXPECT_EQ(stats.result_download_bytes, bytes(inverse));

    workspace.resetTransferStats();
    const gpr::EigenMatrix reused_inverse = workspace.inverse(factor);
    EXPECT_LT((covariance * reused_inverse - identity).norm(), 2e-12);

    stats = workspace.transferStats();
    EXPECT_EQ(stats.factor_uploads, 0U);
    EXPECT_EQ(stats.factor_upload_bytes, 0U);
    EXPECT_EQ(stats.rhs_upload_bytes, 0U);
    EXPECT_EQ(stats.result_download_bytes, bytes(reused_inverse));

    workspace.clear();
    const auto before_reload = workspace.transferStats();
    const gpr::EigenMatrix reloaded_inverse = workspace.inverse(factor);
    const auto after_reload = workspace.transferStats();

    EXPECT_LT((covariance * reloaded_inverse - identity).norm(), 2e-12);
    EXPECT_EQ(after_reload.factor_uploads, before_reload.factor_uploads + 1U);
    EXPECT_EQ(after_reload.factor_upload_bytes,
              before_reload.factor_upload_bytes + bytes(factor));
    EXPECT_EQ(after_reload.rhs_upload_bytes, before_reload.rhs_upload_bytes);
    EXPECT_EQ(after_reload.result_download_bytes,
              before_reload.result_download_bytes + bytes(reloaded_inverse));
}

TEST(KokkosWorkspace, InvalidShapesDoNotCorruptReusableFactor)
{
    const gpr::EigenMatrix covariance = covarianceA();
    const gpr::EigenMatrix factor = factorOf(covariance);
    const gpr::EigenMatrix rhs = fixedRhs();
    gpr::linalg::KokkosWorkspace workspace;

    const gpr::EigenMatrix initial = workspace.solve(factor, rhs);
    EXPECT_LT((covariance * initial - rhs).norm(), 1e-12);
    const auto before_invalid = workspace.transferStats();

    const gpr::EigenMatrix wrong_rhs =
        gpr::EigenMatrix::Ones(factor.rows() + 1, 1);
    const gpr::EigenMatrix rectangular =
        gpr::EigenMatrix::Ones(factor.rows(), factor.cols() - 1);

    EXPECT_THROW(workspace.solve(factor, wrong_rhs), std::invalid_argument);
    EXPECT_THROW(workspace.solve(rectangular, rhs), std::invalid_argument);
    expectStatsEqual(workspace.transferStats(), before_invalid);

    const gpr::EigenMatrix reused = workspace.solve(factor, rhs);
    EXPECT_LT((covariance * reused - rhs).norm(), 1e-12);

    const auto final_stats = workspace.transferStats();
    EXPECT_EQ(final_stats.factor_uploads, before_invalid.factor_uploads);
    EXPECT_EQ(final_stats.factor_upload_bytes,
              before_invalid.factor_upload_bytes);
    EXPECT_EQ(final_stats.rhs_upload_bytes,
              before_invalid.rhs_upload_bytes + bytes(rhs));
    EXPECT_EQ(final_stats.result_download_bytes,
              before_invalid.result_download_bytes + bytes(rhs));
}

TEST(KokkosFactor, OwnsItsFactorIndependentlyOfTheSourceMatrix)
{
    const gpr::EigenMatrix covariance = covarianceA();
    gpr::EigenMatrix source = factorOf(covariance);
    const gpr::EigenMatrix expected_factor = source;
    const gpr::EigenMatrix rhs = fixedRhs();
    gpr::linalg::KokkosFactor factor(source);
    EXPECT_EQ(factor.order(), covariance.rows());
    EXPECT_EQ(factor.transferStats().factor_uploads, 1U);
    EXPECT_EQ(factor.transferStats().factor_upload_bytes, bytes(source));
    source.setConstant(-7.0);
    source.resize(0, 0);
    factor.resetTransferStats();

    const gpr::EigenMatrix first = factor.solve(rhs);
    const gpr::EigenMatrix second = factor.solve(2.0 * rhs);
    const gpr::EigenMatrix forward = factor.forward(rhs);
    const gpr::EigenMatrix backward = factor.backward(rhs);
    const Eigen::VectorXd norms = factor.squaredNorms(rhs);
    const gpr::EigenMatrix inverse = factor.inverse();
    EXPECT_LT((covariance * first - rhs).norm(), 1e-12);
    EXPECT_LT((covariance * second - 2.0 * rhs).norm(), 1e-12);
    EXPECT_LT((expected_factor * forward - rhs).norm(), 1e-12);
    EXPECT_LT((expected_factor.transpose() * backward - rhs).norm(), 1e-12);
    EXPECT_LT((norms - forward.colwise().squaredNorm().transpose()).norm(),
              1e-12);
    EXPECT_LT((covariance * inverse -
               gpr::EigenMatrix::Identity(covariance.rows(), covariance.cols()))
                  .norm(),
              2e-12);
    const auto stats = factor.transferStats();
    EXPECT_EQ(stats.factor_uploads, 0U);
    EXPECT_EQ(stats.factor_upload_bytes, 0U);
    EXPECT_EQ(stats.rhs_upload_bytes, 5U * bytes(rhs));
    EXPECT_EQ(stats.result_download_bytes,
              4U * bytes(rhs) + bytes(inverse) +
                  static_cast<std::size_t>(rhs.cols()) * sizeof(double));
}

TEST(KokkosFactor, IndependentFactorsRemainValidWhenInterleaved)
{
    const gpr::EigenMatrix first_covariance = covarianceA();
    const gpr::EigenMatrix second_covariance = covarianceB();
    const gpr::EigenMatrix rhs = fixedRhs();
    gpr::linalg::KokkosFactor first(factorOf(first_covariance));
    gpr::linalg::KokkosFactor second(factorOf(second_covariance));
    const gpr::EigenMatrix first_result = first.solve(rhs);
    const gpr::EigenMatrix second_result = second.solve(rhs);
    const gpr::EigenMatrix repeated = first.solve(rhs);
    EXPECT_LT((first_covariance * first_result - rhs).norm(), 1e-12);
    EXPECT_LT((second_covariance * second_result - rhs).norm(), 1e-12);
    EXPECT_LT((first_covariance * repeated - rhs).norm(), 1e-12);
    EXPECT_EQ(first.transferStats().factor_uploads, 1U);
    EXPECT_EQ(second.transferStats().factor_uploads, 1U);
    const auto before = first.transferStats();
    EXPECT_THROW(first.solve(gpr::EigenMatrix::Ones(4, 1)),
                 std::invalid_argument);
    expectStatsEqual(first.transferStats(), before);
}

TEST(KokkosFactor, EmptyFactorHasDefinedResultsWithoutTransfers)
{
    gpr::linalg::KokkosFactor factor(gpr::EigenMatrix(0, 0));
    const gpr::EigenMatrix rhs(0, 2);
    const gpr::EigenMatrix solved = factor.solve(rhs);
    EXPECT_EQ(solved.rows(), 0);
    EXPECT_EQ(solved.cols(), 2);
    EXPECT_EQ(factor.inverse().size(), 0);
    const Eigen::VectorXd norms = factor.squaredNorms(rhs);
    ASSERT_EQ(norms.size(), 2);
    EXPECT_EQ(norms.squaredNorm(), 0.0);
    expectStatsEqual(factor.transferStats(), {});
    EXPECT_THROW(gpr::linalg::KokkosFactor(gpr::EigenMatrix::Zero(2, 3)),
                 std::invalid_argument);
}

TEST(KokkosFactor, PosteriorVarianceDiagonalReadsTheResidentFactor)
{
    const gpr::EigenMatrix covariance = covarianceA();
    const gpr::EigenMatrix host_factor = factorOf(covariance);
    const std::shared_ptr<const gpr::linalg::KokkosFactor> resident =
        std::make_shared<const gpr::linalg::KokkosFactor>(host_factor);
    gpr::linalg::BackendContext backend;
    // The solver holds no host factor: every operation, the variance
    // included, has to go through the resident one, as whiten and solve do.
    const gpr::EigenMatrix no_host_factor;
    const gpr::linalg::linop::DenseCholeskySolver solver(
        backend, no_host_factor, nullptr, resident);

    const gpr::EigenMatrix cross = fixedRhs();
    Eigen::VectorXd prior(cross.cols());
    prior << 9.0, 7.5;
    const gpr::EigenMatrix whitened =
        host_factor.triangularView<Eigen::Lower>().solve(cross);
    const Eigen::VectorXd expected =
        prior - whitened.colwise().squaredNorm().transpose();

    const bool previous = gpr::linalg::stablePosteriorVarianceEnabled();
    for (const bool stable: {false, true}) {
        SCOPED_TRACE(stable);
        gpr::linalg::configureStablePosteriorVariance(stable);
        const Eigen::VectorXd variance =
            solver.posteriorVarianceDiagonal(cross, prior);
        ASSERT_EQ(variance.size(), prior.size());
        EXPECT_LT((variance - expected).cwiseAbs().maxCoeff(), 1e-12);
        const Eigen::VectorXd norms = solver.quadraticDiagonal(cross);
        EXPECT_LT((prior - norms - variance).cwiseAbs().maxCoeff(), 1e-12);
    }
    gpr::linalg::configureStablePosteriorVariance(previous);
}

TEST(KokkosFactor, SchurRelativeErrorCountsTheFactorDownload)
{
    const gpr::EigenMatrix factor_matrix = factorOf(covarianceA());
    gpr::linalg::KokkosFactor factor(factor_matrix);
    factor.resetTransferStats();
    const double relative = factor.schurRelativeError();
    EXPECT_TRUE(std::isfinite(relative));
    EXPECT_GT(relative, 0.0);
    const std::size_t matrix_bytes = bytes(factor_matrix);
    // ||L||_F comes back as one double, the inverse columns as one matrix,
    // and the factor itself as another. The factor copy used to be omitted.
    EXPECT_EQ(factor.transferStats().result_download_bytes,
              sizeof(double) + 2U * matrix_bytes);
    EXPECT_EQ(factor.transferStats().factor_uploads, 0U);
}
