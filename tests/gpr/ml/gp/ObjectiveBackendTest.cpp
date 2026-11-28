// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The hyperparameter objective and gradient through the operator layer: the
// dense backend against the factor it wraps, the Krylov backend against the
// dense one within its own error bounds, the cost-model plan, and the exact
// result cache of the dense backend.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "../../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../../gpr/linalg/linop/Krylov.h"
#include "../../../../gpr/ml/GaussianProcessRegression.h"

namespace {

class ProbeGP : public gpr::GaussianProcessRegression {
public:
    using gpr::GaussianProcessRegression::backend;
    using gpr::GaussianProcessRegression::C;
    using gpr::GaussianProcessRegression::currentThetaIncludesLikelihoodNoise;
    using gpr::GaussianProcessRegression::evaluateGradientWithGeometry;
    using gpr::GaussianProcessRegression::L;
    using gpr::GaussianProcessRegression::trainingSolver;
};

gpr::InputParameters makeParams(double tolerance)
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
    params.tolerance_func.value = tolerance;
    params.tolerance_sol.value = tolerance;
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
    ProbeGP gp;
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    Eigen::VectorXd y;
    gpr::TrainingKernelGeometry geom;
    Eigen::VectorXd w;
};

void buildFixture(Fixture& f, double noise, double tolerance)
{
    const auto cfg = makeConfig();
    f.gp.initialize(makeParams(tolerance), cfg);
    f.gp.setHssvdBackend(false);
    f.gp.setDisableOutputNormalization(true);
    f.gp.setJitterSigma2(1e-6);
    f.gp.getLikGaussian().setSigma2(noise);
    const Eigen::RowVectorXd base = cfg.positions.row(0);
    const Eigen::MatrixXd shifts =
        gpr::linalg::linop::standardNormalProbes(6, base.size(), 7);
    gpr::Observation obs;
    obs.R.resize(6, base.size());
    obs.E.resize(6, 1);
    obs.G.resize(6, base.size());
    for (int i = 0; i < 6; ++i) {
        const Eigen::RowVectorXd r = base + 0.15 * shifts.row(i);
        obs.R.row(i) = r;
        obs.E(i, 0) = 0.5 * r.squaredNorm() + std::sin(r(3));
        obs.G.row(i) = r;
        obs.G(i, 3) += std::cos(r(3));
    }
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(obs.R, f.x, f.x_ind);
    aux_func.assembleVectorFromEnergyAndGradient(obs, f.y);
    ASSERT_TRUE(f.gp.prepareTrainingKernelGeometry(f.x, f.x_ind, f.geom));
    f.w.resize(2);
    f.w << -0.3, 0.2;
}

// The same data with the likelihood noise as a third hyperparameter: a theta
// longer than the covariance parameters carries log(noise) at its end.
void buildLearnedNoiseFixture(Fixture& f, double noise, double tolerance)
{
    buildFixture(f, noise, tolerance);
    f.w.conservativeResize(3);
    f.w(2) = std::log(noise);
}

struct Evaluation {
    double energy = 0.0;
    Eigen::VectorXd gradient;
};

Evaluation evaluate(Fixture& f)
{
    Evaluation out;
    out.energy =
        f.gp.evaluateEnergyFromGeometry(f.w, f.geom, f.x, f.x_ind, f.y);
    f.gp.evaluateGradientWithGeometry(f.x, f.x_ind, f.y, out.gradient, &f.geom);
    return out;
}

std::size_t inverseBuilds(ProbeGP& gp)
{
#ifdef GPR_LINALG_SCALAPACK
    return gp.backend().distributed().inverse_builds();
#else
    return gp.denseResultsForTesting().inverseEvaluations();
#endif
}

}  // namespace

TEST(ObjectiveBackend, HssvdHostFactorClearsALiveDevicePosterior)
{
    Fixture f;
    buildFixture(f, 1e-3, 1e-3);
    const double device_energy = f.gp.evaluateEnergy(f.w, f.x, f.x_ind, f.y);
    ASSERT_TRUE(std::isfinite(device_energy)) << device_energy;
#ifdef GPR_LINALG_KOKKOS
    ASSERT_TRUE(f.gp.devicePosteriorLiveForTesting());
#endif
    f.gp.setHssvdBackend(true);
    f.gp.setHssvdObjectiveContractions(true);
    const double hssvd_energy =
        f.gp.evaluateEnergyFromGeometry(f.w, f.geom, f.x, f.x_ind, f.y);
    ASSERT_TRUE(std::isfinite(hssvd_energy)) << hssvd_energy;
    EXPECT_FALSE(f.gp.devicePosteriorLiveForTesting());
    const Eigen::VectorXd rhs = Eigen::VectorXd::Ones(f.y.size());
    Eigen::VectorXd solved;
    ASSERT_NO_THROW(solved = f.gp.solveTrainingCovarianceInFactorLayout(rhs));
    EXPECT_EQ(solved.size(), rhs.size());
    EXPECT_TRUE(solved.allFinite());
}

TEST(ObjectiveBackend, DefaultKeepsTheDenseObjective)
{
    Fixture f;
    buildFixture(f, 10.0, 10.0);
    for (int repeat = 0; repeat < 2; ++repeat) {
        const Evaluation result = evaluate(f);
        EXPECT_TRUE(std::isfinite(result.energy));
        EXPECT_EQ(f.gp.lastObjectiveBackend(),
                  gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
        EXPECT_EQ(f.gp.objectivePlan().order, -1);
    }
    EXPECT_THROW(
        f.gp.setObjectiveBackend(
            gpr::GaussianProcessRegression::ObjectiveBackend::Krylov, -1),
        std::invalid_argument);
}

TEST(ObjectiveBackend, DenseObjectiveIsItsFactorsLogDetAndQuadratic)
{
    Fixture f;
    buildFixture(f, 1e-3, 1e-3);
    f.gp.setObjectiveBackendForTesting(
        gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
    const Evaluation e = evaluate(f);
    ASSERT_TRUE(std::isfinite(e.energy)) << e.energy;
    EXPECT_EQ(f.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
    // The objective factor includes the constant kernel.
#ifdef GPR_LINALG_SCALAPACK
    ASSERT_EQ(f.gp.C.size(), 0);
    ASSERT_EQ(f.gp.L.size(), 0);
    const gpr::EigenMatrix factor = f.gp.wholeRankCachedCholeskyFactor();
    ASSERT_EQ(factor.rows(), f.y.size());
    ASSERT_EQ(factor.cols(), f.y.size());
    gpr::EigenMatrix covariance;
    f.gp.evaluateTrainingCovarianceMatrix(f.x, f.x_ind, covariance, true);
    covariance = f.gp.symmetricMatrixInTrainingFactorLayout(covariance);
    covariance.diagonal().array() += f.gp.getJitterSigma2();
    EXPECT_LE((factor * factor.transpose() - covariance).cwiseAbs().maxCoeff(),
              1e3 * std::numeric_limits<double>::epsilon() *
                  covariance.diagonal().maxCoeff());
    EXPECT_EQ(f.gp.trainingSolver().halfLogDeterminant(),
              f.gp.backend().log_det_cholesky(f.gp.L));
#else
    gpr::linalg::BackendContext backend;
    gpr::EigenMatrix factor;
    ASSERT_EQ(f.gp.C.rows(), f.y.size());
    ASSERT_EQ(f.gp.L.rows(), f.y.size());
    ASSERT_TRUE(backend.cholesky(f.gp.C, factor));
    EXPECT_LE((factor - f.gp.L).cwiseAbs().maxCoeff(),
              1e3 * std::numeric_limits<double>::epsilon() *
                  f.gp.C.diagonal().maxCoeff());
    // The same sum of logarithms; a device reduces it in another order.
    const double half_log_det = backend.log_det_cholesky(f.gp.L);
    EXPECT_NEAR(f.gp.trainingSolver().halfLogDeterminant(), half_log_det,
                static_cast<double>(f.y.size()) *
                    std::numeric_limits<double>::epsilon() *
                    std::max(1.0, std::abs(half_log_det)));
#endif
}

TEST(ObjectiveBackend,
     KrylovObjectiveAndGradientAgreeWithDenseWithinTheirBounds)
{
    constexpr double tolerance = 1e-2;
    Fixture dense, krylov;
    buildFixture(dense, 1e-2, tolerance);
    buildFixture(krylov, 1e-2, tolerance);
    dense.gp.setObjectiveBackendForTesting(
        gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
    krylov.gp.setObjectiveBackendForTesting(
        gpr::GaussianProcessRegression::ObjectiveBackend::Krylov, 8);
    const Evaluation reference = evaluate(dense);
    const Evaluation e = evaluate(krylov);
#ifdef GPR_LINALG_SCALAPACK
    ASSERT_EQ(krylov.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
    EXPECT_EQ(krylov.gp.objectivePlan().order, -1);
    ASSERT_EQ(krylov.gp.wholeRankCachedCholeskyFactor().rows(),
              krylov.y.size());
#else
    ASSERT_EQ(krylov.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Krylov);
#endif
    ASSERT_TRUE(std::isfinite(e.energy));
    // Half the log det has standard error at most the tolerance and the
    // quadratic term errs by at most the tolerance: five standard errors.
    EXPECT_NEAR(e.energy, reference.energy, 5.0 * tolerance);
    ASSERT_EQ(e.gradient.size(), reference.gradient.size());
    // The quadratic part of each component errs with the solve; the trace
    // part is a probe mean held to the tolerance through tr(K^-1). The
    // length-scale traces have no closed-form spread, hence the relative
    // allowance.
    for (Eigen::Index j = 0; j < e.gradient.size(); ++j)
        EXPECT_NEAR(e.gradient(j), reference.gradient(j),
                    1e-2 * std::abs(reference.gradient(j)) + 5.0 * tolerance)
            << j;
}

TEST(ObjectiveBackend, PlanFollowsNoiseAndToleranceAtOneOrder)
{
    // Same data and order. A tight fit tolerance on a small noise floor
    // keeps the dense factor; a loose tolerance on a large floor takes CG.
    Fixture tight, loose;
    buildFixture(tight, 1e-6, 1e-3);
    buildFixture(loose, 10.0, 10.0);
    tight.gp.setObjectiveBackend(
        gpr::GaussianProcessRegression::ObjectiveBackend::Auto);
    loose.gp.setObjectiveBackend(
        gpr::GaussianProcessRegression::ObjectiveBackend::Auto);
    const Evaluation tight_first = evaluate(tight);
    const Evaluation loose_first = evaluate(loose);
    const auto a = tight.gp.objectivePlan();
    const auto b = loose.gp.objectivePlan();
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_EQ(a.order, -1);
    EXPECT_EQ(b.order, -1);
    EXPECT_FALSE(a.krylov);
    EXPECT_FALSE(b.krylov);
    const Evaluation tight_again = evaluate(tight);
    const Evaluation loose_again = evaluate(loose);
    EXPECT_DOUBLE_EQ(tight_again.energy, tight_first.energy);
    EXPECT_DOUBLE_EQ(loose_again.energy, loose_first.energy);
    EXPECT_TRUE(
        (tight_again.gradient.array() == tight_first.gradient.array()).all());
    EXPECT_TRUE(
        (loose_again.gradient.array() == loose_first.gradient.array()).all());
    EXPECT_EQ(tight.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
    EXPECT_EQ(loose.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
#else
    ASSERT_EQ(a.order, b.order);
    ASSERT_GT(a.order, 0);
    EXPECT_FALSE(a.krylov);
    EXPECT_GT(a.krylov_flops, a.dense_flops);
    EXPECT_TRUE(b.krylov);
    EXPECT_LT(b.krylov_flops, b.dense_flops);
    // The next evaluation at that order follows the plan.
    (void)evaluate(loose);
    EXPECT_EQ(loose.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Krylov);
    (void)evaluate(tight);
    EXPECT_EQ(tight.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
#endif
}

TEST(ObjectiveBackend, RepeatedGradientAtOneFactorDoesNotReplicateTheInverse)
{
    Fixture f;
    buildFixture(f, 1e-3, 1e-3);
    f.gp.setObjectiveBackendForTesting(
        gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
    const Evaluation first = evaluate(f);
    // The dense gradient solves against dK and does not replicate K^{-1}.
    EXPECT_EQ(f.gp.gradientReplicatedInverseEntriesForTesting(), 0U);
    const auto after_first = inverseBuilds(f.gp);
    Eigen::VectorXd again;
    f.gp.evaluateGradientWithGeometry(f.x, f.x_ind, f.y, again, &f.geom);
    EXPECT_EQ(inverseBuilds(f.gp), after_first);
    EXPECT_TRUE((again.array() == first.gradient.array()).all());
    f.w(1) += 0.1;
    (void)evaluate(f);
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_EQ(inverseBuilds(f.gp), after_first + 1);
#else
    EXPECT_EQ(inverseBuilds(f.gp), after_first);
#endif
}

TEST(ObjectiveBackend,
     KrylovLearnedNoiseGradientAgreesWithDenseAndFiniteDifference)
{
    constexpr double tolerance = 1e-2;
    constexpr double noise = 1e-2;
    Fixture dense, krylov;
    buildLearnedNoiseFixture(dense, noise, tolerance);
    buildLearnedNoiseFixture(krylov, noise, tolerance);
    dense.gp.setObjectiveBackendForTesting(
        gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
    krylov.gp.setObjectiveBackendForTesting(
        gpr::GaussianProcessRegression::ObjectiveBackend::Krylov, 8);
    const Evaluation reference = evaluate(dense);
    const Evaluation e = evaluate(krylov);
#ifdef GPR_LINALG_SCALAPACK
    ASSERT_EQ(krylov.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
#else
    ASSERT_EQ(krylov.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Krylov);
#endif
    ASSERT_TRUE(krylov.gp.currentThetaIncludesLikelihoodNoise());
    ASSERT_EQ(reference.gradient.size(), 3);
    ASSERT_EQ(e.gradient.size(), 3) << "the learned-noise component is missing";
    ASSERT_TRUE(std::isfinite(e.energy));
    EXPECT_NEAR(e.energy, reference.energy, 5.0 * tolerance);
    for (Eigen::Index j = 0; j < e.gradient.size(); ++j)
        EXPECT_NEAR(e.gradient(j), reference.gradient(j),
                    1e-2 * std::abs(reference.gradient(j)) + 5.0 * tolerance)
            << j;

    // The dense component is the derivative of the dense objective with
    // respect to log(noise); the Krylov component estimates the same number.
    const auto dense_energy_at = [&](const Eigen::VectorXd& w) {
        return dense.gp.evaluateEnergyFromGeometry(w, dense.geom, dense.x,
                                                   dense.x_ind, dense.y);
    };
    constexpr double h = 1e-5;
    Eigen::VectorXd wp = dense.w, wm = dense.w;
    wp(2) += h;
    wm(2) -= h;
    const double finite_difference =
        (dense_energy_at(wp) - dense_energy_at(wm)) / (2.0 * h);
    EXPECT_NEAR(reference.gradient(2), finite_difference,
                1e-6 * std::max(1.0, std::abs(finite_difference)));
    EXPECT_NEAR(e.gradient(2), finite_difference,
                1e-2 * std::abs(finite_difference) + 5.0 * tolerance);
}
