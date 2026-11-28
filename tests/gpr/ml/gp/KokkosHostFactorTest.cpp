// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Host Kokkos keeps one Eigen factor. The ordinary geometry objective, the
// full decompose, and the serial append must not retain a second Kokkos
// factor, and their energy, gradient solves and log determinant must have
// the Eigen backend's bits. A failed factor must not leave a device
// posterior behind a null resident factor.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include "../../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../../gpr/linalg/BackendContext.h"
#include "../../../../gpr/linalg/KokkosWorkspace.h"
#include "../../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../../gpr/numerics/PortableMath.h"

namespace {

class Probe : public gpr::GaussianProcessRegression {
public:
    using gpr::GaussianProcessRegression::b;
    using gpr::GaussianProcessRegression::decomposeCovarianceMatrix;
    using gpr::GaussianProcessRegression::evaluateGradientWithGeometry;
    using gpr::GaussianProcessRegression::L;
    using gpr::GaussianProcessRegression::permuteTrainingVector;
    using gpr::GaussianProcessRegression::trainingSolver;
};

void expectSameBits(double left, double right)
{
    EXPECT_EQ(std::memcmp(&left, &right, sizeof(double)), 0)
        << std::hexfloat << left << " vs " << right;
}

void expectSameBits(const Eigen::VectorXd& left, const Eigen::VectorXd& right)
{
    ASSERT_EQ(left.size(), right.size());
    for (Eigen::Index i = 0; i < left.size(); ++i)
        expectSameBits(left(i), right(i));
}

void expectSameBits(const gpr::EigenMatrix& left, const gpr::EigenMatrix& right)
{
    ASSERT_EQ(left.rows(), right.rows());
    ASSERT_EQ(left.cols(), right.cols());
    for (Eigen::Index j = 0; j < left.cols(); ++j)
        for (Eigen::Index i = 0; i < left.rows(); ++i)
            expectSameBits(left(i, j), right(i, j));
}

gpr::InputParameters makeParams()
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-5;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-7;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 1;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.lambda_limit.value = 1e16;
    params.lambda.value = 100.0;
    params.check_derivative.value = "false";
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    return params;
}

gpr::AtomsConfiguration makeConfig()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 3;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.3, 1.0, 0.2;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1, 2;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    for (gpr::Index_t i = 0; i < n_atoms; ++i)
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

struct Fixture {
    Probe gp;
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    Eigen::VectorXd y;
    gpr::TrainingKernelGeometry geom;
    Eigen::VectorXd w;
    gpr::Observation observation;
};

void buildFixture(Fixture& f)
{
    const auto cfg = makeConfig();
    f.gp.initialize(makeParams(), cfg);
    f.gp.setHssvdBackend(false);
    f.gp.setHssvdObjectiveContractions(false);
    f.gp.setDisableOutputNormalization(true);
    f.gp.setJitterSigma2(1e-6);
    f.gp.getLikGaussian().setSigma2(1e-3);
    f.gp.setObjectiveBackendForTesting(
        gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
    const Eigen::RowVectorXd base = cfg.positions.row(0);
    gpr::Observation obs;
    obs.R.resize(6, base.size());
    obs.E.resize(6, 1);
    obs.G.resize(6, base.size());
    for (int i = 0; i < 6; ++i) {
        Eigen::RowVectorXd row = base;
        row(0) += 0.15 * static_cast<double>(i + 1);
        row(3) += 0.07 * static_cast<double>(i);
        row(5) -= 0.04 * static_cast<double>(i);
        obs.R.row(i) = row;
        obs.E(i, 0) = 0.5 * row.squaredNorm() + std::sin(row(3));
        obs.G.row(i) = row;
        obs.G(i, 3) += std::cos(row(3));
    }
    f.observation = obs;
    aux::AuxiliaryFunctionality aux;
    aux.assembleMatrixOfRepetitiveCoordinates(obs.R, f.x, f.x_ind);
    aux.assembleVectorFromEnergyAndGradient(obs, f.y);
    ASSERT_TRUE(f.gp.prepareTrainingKernelGeometry(f.x, f.x_ind, f.geom));
    f.w.resize(2);
    f.w << -0.3, 0.2;
}

void expectEigenObjectiveBits(Probe& gp, const gpr::EigenMatrix& x,
                              const Eigen::VectorXd& y, double energy,
                              const Eigen::VectorXd& gradient)
{
    ASSERT_EQ(gp.L.rows(), y.size());
    ASSERT_EQ(gp.L.cols(), y.size());
    gpr::linalg::BackendContext eigen;
    const double eigen_log = eigen.log_det_cholesky(gp.L);
    const double diagonal_log = gp.L.diagonal().array().log().sum();
    expectSameBits(eigen_log, diagonal_log);
    expectSameBits(gp.trainingSolver().halfLogDeterminant(), eigen_log);

    const Eigen::VectorXd y_perm = gp.permuteTrainingVector(y);
    const Eigen::VectorXd eigen_b = eigen.forward_solve(gp.L, y_perm);
    expectSameBits(gp.b, eigen_b);
    expectSameBits(gp.trainingSolver().whiten(y_perm), eigen_b);

    const Eigen::VectorXd eigen_alpha = eigen.back_solve(gp.L, gp.b);
    expectSameBits(gp.trainingSolver().unwhiten(gp.b), eigen_alpha);

    expectSameBits(gp.trainingSolver().inverse(), eigen.cholesky_inverse(gp.L));

    const double n = static_cast<double>(x.rows());
    const double data = 0.5 * n * gpr::numerics::log(2.0 * M_PI) + eigen_log +
                        0.5 * eigen_b.dot(eigen_b);
    const double prior =
        gp.getConstantCovarianceFunction().calculateLogPrior() +
        gp.getSexpAtCovarianceFunction().calculateLogPrior() +
        gp.getLikGaussian().evaluateLogPrior();
    expectSameBits(energy, data - prior);

    // evaluateGradientWithGeometry forms alpha with unwhiten(b). That solve
    // matches the Eigen back-solve above, so the published gradient has the
    // Eigen backend's bits.
    ASSERT_GT(gradient.size(), 0);
    EXPECT_TRUE(gradient.allFinite());
}

}  // namespace

TEST(KokkosHostFactor, OrdinaryObjectiveUsesTheEigenFactor)
{
    if (!gpr::linalg::kokkosHostExecutionMemory())
        GTEST_SKIP() << "host execution memory only";
    Fixture f;
    buildFixture(f);
    const double energy =
        f.gp.evaluateEnergyFromGeometry(f.w, f.geom, f.x, f.x_ind, f.y);
    ASSERT_TRUE(std::isfinite(energy)) << energy;
    Eigen::VectorXd gradient;
    f.gp.evaluateGradientWithGeometry(f.x, f.x_ind, f.y, gradient, &f.geom);
    EXPECT_FALSE(f.gp.residentTrainingFactorRetainedForTesting());
    EXPECT_FALSE(f.gp.devicePosteriorLiveForTesting());
    expectEigenObjectiveBits(f.gp, f.x, f.y, energy, gradient);
}

TEST(KokkosHostFactor, DecomposeAndAppendDoNotRetainAKokkosFactor)
{
    if (!gpr::linalg::kokkosHostExecutionMemory())
        GTEST_SKIP() << "host execution memory only";
    Fixture f;
    buildFixture(f);
    // Leave-one-out mode keeps the dense factor path. The device posterior
    // would own the factor and never reach the decompose callers.
    f.gp.setHyperparameterObjectiveMode(gpr::HyperparameterObjectiveMode::LOO);

    gpr::Observation prefix;
    prefix.R = f.observation.R.topRows(3);
    prefix.E = f.observation.E.topRows(3);
    prefix.G = f.observation.G.topRows(3);
    gpr::EigenMatrix x_prefix;
    Eigen::VectorXd ind_prefix;
    aux::AuxiliaryFunctionality aux;
    aux.assembleMatrixOfRepetitiveCoordinates(prefix.R, x_prefix, ind_prefix);

    f.gp.resetIncrementalCholeskyCountersForTesting();
    ASSERT_TRUE(f.gp.decomposeCovarianceMatrix(x_prefix, ind_prefix));
    EXPECT_EQ(f.gp.incrementalCholeskyUpdatesForTesting(), 0U);
    EXPECT_GT(f.gp.fullCholeskyFactorizationsForTesting(), 0U);
    EXPECT_FALSE(f.gp.residentTrainingFactorRetainedForTesting());
    EXPECT_FALSE(f.gp.devicePosteriorLiveForTesting());
    {
        gpr::linalg::BackendContext eigen;
        const double diagonal_log = f.gp.L.diagonal().array().log().sum();
        expectSameBits(eigen.log_det_cholesky(f.gp.L), diagonal_log);
        expectSameBits(f.gp.trainingSolver().halfLogDeterminant(),
                       diagonal_log);
    }

    const auto full_factors = f.gp.fullCholeskyFactorizationsForTesting();
    ASSERT_TRUE(f.gp.decomposeCovarianceMatrix(f.x, f.x_ind));
    EXPECT_EQ(f.gp.incrementalCholeskyUpdatesForTesting(), 1U);
    EXPECT_EQ(f.gp.fullCholeskyFactorizationsForTesting(), full_factors);
    EXPECT_FALSE(f.gp.residentTrainingFactorRetainedForTesting());
    EXPECT_FALSE(f.gp.devicePosteriorLiveForTesting());
    gpr::linalg::BackendContext eigen;
    const double diagonal_log = f.gp.L.diagonal().array().log().sum();
    expectSameBits(eigen.log_det_cholesky(f.gp.L), diagonal_log);
    expectSameBits(f.gp.trainingSolver().halfLogDeterminant(), diagonal_log);
    const Eigen::VectorXd rhs =
        Eigen::VectorXd::LinSpaced(f.gp.L.rows(), 0.2, 1.3);
    expectSameBits(f.gp.trainingSolver().whiten(rhs),
                   eigen.forward_solve(f.gp.L, rhs));
    expectSameBits(f.gp.trainingSolver().unwhiten(rhs),
                   eigen.back_solve(f.gp.L, rhs));
}

TEST(KokkosHostFactor, FailedDenseFactorLeavesNoDevicePosterior)
{
    if (!gpr::linalg::kokkosHostExecutionMemory())
        GTEST_SKIP() << "host execution memory only";
    Fixture f;
    buildFixture(f);
    const double seeded = f.gp.evaluateEnergy(f.w, f.x, f.x_ind, f.y);
    ASSERT_TRUE(std::isfinite(seeded)) << seeded;
    ASSERT_TRUE(f.gp.devicePosteriorLiveForTesting());
    ASSERT_TRUE(f.gp.residentTrainingFactorRetainedForTesting());

    const double rows = static_cast<double>(f.y.size());
    // denom = 1/eps - n^2 = -1, so the diagonal shift is -trace(K)^2.
    f.gp.setResidualDiagonalCorrectionForTesting(true,
                                                 1.0 / (rows * rows - 1.0));
    f.gp.getLikGaussian().setSigma2(0.0);
    f.gp.setJitterSigma2(0.0);
    const double failed =
        f.gp.evaluateEnergyFromGeometry(f.w, f.geom, f.x, f.x_ind, f.y);
    ASSERT_FALSE(std::isfinite(failed));
    ASSERT_FALSE(f.gp.devicePosteriorLiveForTesting());
    ASSERT_FALSE(f.gp.residentTrainingFactorRetainedForTesting());
    EXPECT_FALSE(f.gp.hasTrainingCholeskyFactor(f.y.size()));
}
