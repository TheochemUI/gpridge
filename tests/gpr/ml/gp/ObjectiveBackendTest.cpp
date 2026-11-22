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
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#include "../../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../../gpr/linalg/linop/Krylov.h"
#include "../../../../gpr/ml/GaussianProcessRegression.h"

namespace {

class ProbeGP : public gpr::GaussianProcessRegression {
public:
    using gpr::GaussianProcessRegression::backend;
    using gpr::GaussianProcessRegression::C;
    using gpr::GaussianProcessRegression::evaluateEnergy;
    using gpr::GaussianProcessRegression::evaluateGradientAfterEnergy;
    using gpr::GaussianProcessRegression::evaluateGradientWithGeometry;
    using gpr::GaussianProcessRegression::L;
    using gpr::GaussianProcessRegression::trainingSolver;

    [[nodiscard]] bool trainingCovarianceEvaluatedForTesting() const noexcept
    {
        return is_training_cov_matrix_evaluated;
    }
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

void buildFixture(Fixture& f, double noise, double tolerance,
                  int observations = 6)
{
    const auto cfg = makeConfig();
    f.gp.initialize(makeParams(tolerance), cfg);
    f.gp.setHssvdBackend(false);
    f.gp.setDisableOutputNormalization(true);
    f.gp.setJitterSigma2(1e-6);
    f.gp.getLikGaussian().setSigma2(noise);
    const Eigen::RowVectorXd base = cfg.positions.row(0);
    const Eigen::MatrixXd shifts =
        gpr::linalg::linop::standardNormalProbes(observations, base.size(), 7);
    gpr::Observation obs;
    obs.R.resize(observations, base.size());
    obs.E.resize(observations, 1);
    obs.G.resize(observations, base.size());
    for (int i = 0; i < observations; ++i) {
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

Evaluation evaluateJoint(Fixture& f, const Eigen::VectorXd& theta)
{
    Evaluation out;
    gpr::EnergyAndGradient result(out.energy, out.gradient);
    f.gp.evaluateEnergyAndGradient(theta, f.x, f.x_ind, f.y, result);
    return out;
}

Evaluation evaluateJoint(Fixture& f)
{
    return evaluateJoint(f, f.w);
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
            gpr::GaussianProcessRegression::ObjectiveBackend::Krylov, -2),
        std::invalid_argument);
    EXPECT_THROW(
        f.gp.setLinearSolver(
            gpr::GaussianProcessRegression::LinearSolver::DenseCholesky,
            std::numeric_limits<double>::infinity(), 0, 0),
        std::invalid_argument);
}

TEST(ObjectiveBackend, AdaptiveRankStaysMatrixFree)
{
    Fixture adaptive;
    buildFixture(adaptive, 1e-2, 1e-3);
#if defined(GPR_LINALG_KOKKOS) || defined(GPR_LINALG_SCALAPACK)
    EXPECT_THROW(
        adaptive.gp.setObjectiveBackendForTesting(
            gpr::GaussianProcessRegression::ObjectiveBackend::Krylov, -1),
        std::invalid_argument);
#else
    adaptive.gp.setObjectiveBackendForTesting(
        gpr::GaussianProcessRegression::ObjectiveBackend::Krylov, -1);
    const Evaluation got = evaluate(adaptive);
    // The Gram and its factor stay unstored. A finite energy is a reached
    // Lanczos quadrature; a non-finite one is the reported short status.
    EXPECT_EQ(adaptive.gp.C.size(), 0);
    EXPECT_EQ(adaptive.gp.L.size(), 0);
    EXPECT_EQ(adaptive.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Krylov);
    if (std::isfinite(got.energy)) {
        EXPECT_GT(got.gradient.size(), 0);
        EXPECT_TRUE(got.gradient.allFinite());
    }
#endif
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
#if defined(GPR_LINALG_KOKKOS) || defined(GPR_LINALG_SCALAPACK)
    EXPECT_THROW(
        krylov.gp.setObjectiveBackendForTesting(
            gpr::GaussianProcessRegression::ObjectiveBackend::Krylov, 8),
        std::invalid_argument);
#else
    krylov.gp.setObjectiveBackendForTesting(
        gpr::GaussianProcessRegression::ObjectiveBackend::Krylov, 8);
    const Evaluation reference = evaluate(dense);
    const Evaluation e = evaluate(krylov);
    ASSERT_EQ(krylov.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Krylov);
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
#endif
}

TEST(ObjectiveBackend, OperatorSolverDoesNotStoreTheGram)
{
    Fixture f;
    buildFixture(f, 1e-2, 1e-2);
#if defined(GPR_LINALG_KOKKOS) || defined(GPR_LINALG_SCALAPACK)
    EXPECT_THROW(
        f.gp.setLinearSolver(
            gpr::GaussianProcessRegression::LinearSolver::Operator, 0.0, 0, 0),
        std::invalid_argument);
#else
    f.gp.setLinearSolver(gpr::GaussianProcessRegression::LinearSolver::Operator,
                         0.0, 0, 0);
    const Evaluation result = evaluate(f);
    EXPECT_TRUE(std::isfinite(result.energy));
    EXPECT_EQ(f.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Krylov);
    EXPECT_EQ(f.gp.C.size(), 0);
    EXPECT_EQ(f.gp.L.size(), 0);
    EXPECT_GT(f.gp.matrixFreeResidentBytes(), 0u);
    EXPECT_LE(
        f.gp.matrixFreeResidentBytes(),
        (1ull << 20) + static_cast<std::uint64_t>(f.x.size()) * 8u + 4096u);
#endif
}

#if !defined(GPR_LINALG_KOKKOS) && !defined(GPR_LINALG_SCALAPACK)
TEST(ObjectiveBackend, JointOperatorEvaluationDoesNotAssembleTheGram)
{
    Fixture f;
    buildFixture(f, 1e-2, 1.0);
    f.gp.setLinearSolver(gpr::GaussianProcessRegression::LinearSolver::Operator,
                         0.0, 8, 64);

    const Evaluation result = evaluateJoint(f);

    ASSERT_TRUE(std::isfinite(result.energy));
    ASSERT_TRUE(result.gradient.allFinite());
    EXPECT_EQ(f.gp.C.size(), 0);
    EXPECT_EQ(f.gp.L.size(), 0);
    EXPECT_EQ(f.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Krylov);
}

TEST(ObjectiveBackend, OperatorRunsWithTheDefaultHssvdBackend)
{
    Fixture f;
    buildFixture(f, 1e-2, 1e-2);
    f.gp.setHssvdBackend(true);
    f.gp.setHssvdObjectiveContractions(true);
    f.gp.setLinearSolver(gpr::GaussianProcessRegression::LinearSolver::Operator,
                         0.0, 0, 0);
    const std::size_t geometry_builds_before =
        f.gp.fitGeometryBuildsForTesting();
    const Evaluation result = evaluateJoint(f);
    EXPECT_TRUE(std::isfinite(result.energy));
    EXPECT_TRUE(result.gradient.allFinite());
    EXPECT_EQ(f.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Krylov);
    EXPECT_EQ(f.gp.C.size(), 0);
    EXPECT_EQ(f.gp.L.size(), 0);
    EXPECT_EQ(f.gp.fitGeometryBuildsForTesting(), geometry_builds_before);
}

TEST(ObjectiveBackend, OperatorRefusalClearsTrainingCovarianceEvaluatedState)
{
    Fixture f;
    buildFixture(f, 1e-3, 1e-14);
    f.gp.setHssvdBackend(true);
    f.gp.setHssvdObjectiveContractions(true);
    f.gp.setLinearSolver(gpr::GaussianProcessRegression::LinearSolver::Operator,
                         1e-14, 1, 2, false);
    const Evaluation refused = evaluateJoint(f);
    ASSERT_FALSE(std::isfinite(refused.energy));
    EXPECT_FALSE(f.gp.trainingCovarianceEvaluatedForTesting());
}

TEST(ObjectiveBackend, ExplicitFullRankIsRejectedWithoutDenseFallback)
{
    Fixture f;
    buildFixture(f, 1e-3, 1.0);
    f.gp.setLinearSolver(gpr::GaussianProcessRegression::LinearSolver::Operator,
                         0.0, f.y.size(), 2, true);
    EXPECT_THROW((void)evaluateJoint(f), std::invalid_argument);
}

TEST(ObjectiveBackend, DenseFallbackMatchesTheDenseObjective)
{
    Fixture dense, fallback;
    buildFixture(dense, 1e-3, 1e-14);
    buildFixture(fallback, 1e-3, 1e-14);
    dense.gp.getConstantCovarianceFunction().setConstSigma2(0.7);
    fallback.gp.getConstantCovarianceFunction().setConstSigma2(0.7);
    dense.gp.setLinearSolver(
        gpr::GaussianProcessRegression::LinearSolver::DenseCholesky, 0.0, 0, 0);
    fallback.gp.setLinearSolver(
        gpr::GaussianProcessRegression::LinearSolver::Operator, 1e-14, 1, 2,
        true);

    const Evaluation reference = evaluateJoint(dense);
    const Evaluation got = evaluateJoint(fallback);

    ASSERT_TRUE(std::isfinite(reference.energy));
    ASSERT_TRUE(reference.gradient.allFinite());
    ASSERT_TRUE(std::isfinite(got.energy));
    ASSERT_TRUE(got.gradient.allFinite());
    EXPECT_NEAR(got.energy, reference.energy,
                1e3 * std::numeric_limits<double>::epsilon() *
                    std::abs(reference.energy));
    ASSERT_EQ(got.gradient.size(), reference.gradient.size());
    for (Eigen::Index j = 0; j < got.gradient.size(); ++j)
        EXPECT_NEAR(got.gradient(j), reference.gradient(j),
                    1e4 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(reference.gradient(j))));
    EXPECT_EQ(fallback.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
}

TEST(ObjectiveBackend, DenseSwitchClearsAnOperatorRefusal)
{
    Fixture f;
    buildFixture(f, 1e-3, 1e-14);
    f.gp.setLinearSolver(gpr::GaussianProcessRegression::LinearSolver::Operator,
                         1e-14, 1, 2, false);
    const Evaluation refused = evaluateJoint(f);
    ASSERT_FALSE(std::isfinite(refused.energy));

    f.gp.setLinearSolver(
        gpr::GaussianProcessRegression::LinearSolver::DenseCholesky, 0.0, 0, 0);
    const Evaluation dense = evaluateJoint(f);

    EXPECT_TRUE(std::isfinite(dense.energy));
    ASSERT_EQ(dense.gradient.size(), f.w.size());
    EXPECT_TRUE(dense.gradient.allFinite());
    EXPECT_EQ(f.gp.lastObjectiveBackend(),
              gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
}

TEST(ObjectiveBackend,
     OperatorLikelihoodGradientWithConstantKernelMatchesFiniteDifference)
{
    Fixture f;
    buildFixture(f, 1e-2, 1.0);
    f.gp.setHssvdBackend(true);
    f.gp.setHssvdObjectiveContractions(true);
    f.gp.getConstantCovarianceFunction().setConstSigma2(0.7);
    f.gp.getLikGaussian().setOptimizeSigma2(true);
    f.w.conservativeResize(3);
    f.w(2) = std::log(1e-2);
    f.gp.setLinearSolver(gpr::GaussianProcessRegression::LinearSolver::Operator,
                         0.0, 8, 4096);

    const Evaluation analytic = evaluateJoint(f);
    ASSERT_TRUE(std::isfinite(analytic.energy));
    ASSERT_EQ(analytic.gradient.size(), f.w.size());
    ASSERT_TRUE(analytic.gradient.allFinite());

    constexpr double step = 1e-5;
    Eigen::VectorXd finite_difference(f.w.size());
    for (Eigen::Index j = 0; j < f.w.size(); ++j) {
        Eigen::VectorXd plus = f.w;
        Eigen::VectorXd minus = f.w;
        plus(j) += step;
        minus(j) -= step;
        const double e_plus = evaluateJoint(f, plus).energy;
        const double e_minus = evaluateJoint(f, minus).energy;
        ASSERT_TRUE(std::isfinite(e_plus));
        ASSERT_TRUE(std::isfinite(e_minus));
        finite_difference(j) = (e_plus - e_minus) / (2.0 * step);
    }
    for (Eigen::Index j = 0; j < f.w.size(); ++j)
        EXPECT_NEAR(analytic.gradient(j), finite_difference(j),
                    5e-2 + 2e-2 * std::abs(finite_difference(j)))
            << j;
}
#endif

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

TEST(ObjectiveBackend, RepeatedGradientAtOneFactorFormsTheInverseOnce)
{
    Fixture f;
    buildFixture(f, 1e-3, 1e-3);
    f.gp.setObjectiveBackendForTesting(
        gpr::GaussianProcessRegression::ObjectiveBackend::Dense);
    const Evaluation first = evaluate(f);
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_EQ(f.gp.gradientReplicatedInverseEntriesForTesting(), 0U);
#else
    EXPECT_EQ(f.gp.gradientReplicatedInverseEntriesForTesting(),
              static_cast<std::size_t>(f.y.size() * f.y.size()));
#endif
    const auto after_first = inverseBuilds(f.gp);
    Eigen::VectorXd again;
    f.gp.evaluateGradientWithGeometry(f.x, f.x_ind, f.y, again, &f.geom);
    EXPECT_EQ(inverseBuilds(f.gp), after_first);
    EXPECT_TRUE((again.array() == first.gradient.array()).all());
    f.w(1) += 0.1;
    (void)evaluate(f);
    EXPECT_EQ(inverseBuilds(f.gp), after_first + 1);
}

#if !defined(GPR_LINALG_KOKKOS) && !defined(GPR_LINALG_SCALAPACK)
namespace {

using Solver = gpr::GaussianProcessRegression::LinearSolver;

Eigen::Index residualProbesAt(double tolerance, Eigen::Index rank,
                              Eigen::Index minimum)
{
    Fixture f;
    buildFixture(f, 1e-1, tolerance);
    f.gp.setLinearSolver(Solver::Operator, 0.0, rank, minimum);
    const Evaluation e = evaluate(f);
    EXPECT_TRUE(std::isfinite(e.energy));
    EXPECT_TRUE(e.gradient.allFinite());
    return f.gp.operatorResidualProbes();
}

#ifdef __linux__
std::uint64_t statusBytes(const char* key)
{
    std::ifstream status("/proc/self/status");
    std::string line;
    const std::string prefix = std::string(key) + ":";
    while (std::getline(status, line)) {
        if (line.rfind(prefix, 0) != 0) continue;
        std::istringstream fields(line.substr(prefix.size()));
        std::uint64_t kibibytes = 0;
        fields >> kibibytes;
        return kibibytes * 1024;
    }
    return 0;
}

// Writing 5 to clear_refs resets the high-water mark to the current RSS.
bool resetHighWater()
{
    std::ofstream clear("/proc/self/clear_refs");
    clear << "5";
    clear.flush();
    return static_cast<bool>(clear);
}
#endif

}  // namespace

TEST(ObjectiveBackend, MinimumProbesRaisesTheResidualProbeCount)
{
    const Eigen::Index free = residualProbesAt(1e-1, 0, 0);
    const Eigen::Index floored = residualProbesAt(1e-1, 0, 40);
    EXPECT_LT(free, 40);
    EXPECT_GE(floored, 40);
}

TEST(ObjectiveBackend, TighterToleranceDrawsMoreResidualProbes)
{
    // A fixed rank-4 preconditioner, so the variance is answered with
    // probes rather than a larger factor. The count scales as 1/tol^2.
    const Eigen::Index loose = residualProbesAt(3e-1, 4, 0);
    const Eigen::Index tight = residualProbesAt(1e-1, 4, 0);
    EXPECT_GT(loose, 2);
    EXPECT_GT(tight, 4 * loose);
}

#ifdef __linux__
TEST(ObjectiveBackend, OperatorSolverPeakMemoryStaysFarBelowTheGram)
{
    Fixture f;
    buildFixture(f, 10.0, 1.0, 600);
    f.gp.setLinearSolver(Solver::Operator, 0.0, 0, 0);
    const auto n = static_cast<std::uint64_t>(f.y.size());
    const std::uint64_t gram = n * n * sizeof(double);
    ASSERT_TRUE(resetHighWater());
    const std::uint64_t before = statusBytes("VmHWM");
    ASSERT_GT(before, 0u);
    const Evaluation e = evaluate(f);
    const std::uint64_t grown = statusBytes("VmHWM") - before;
    ASSERT_TRUE(std::isfinite(e.energy));
    ASSERT_TRUE(e.gradient.allFinite());
    EXPECT_EQ(f.gp.C.size(), 0);
    EXPECT_EQ(f.gp.L.size(), 0);
    const std::uint64_t reported = f.gp.matrixFreeResidentBytes();
    EXPECT_GT(reported, 0u);
    EXPECT_LT(reported, gram / 8);
    EXPECT_LT(grown, gram / 8);
    // Allocator rounding and page granularity on top of the accounting.
    EXPECT_LE(grown, reported + (16ull << 20));
}
#endif
#endif
