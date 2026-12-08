// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/auxiliary/InternalCoordinates.h"
#include "gpr/linalg/DenseLLTInverse.h"
#ifdef GPR_LINALG_SCALAPACK
#include "gpr/linalg/ScalapackPDPotrfInverse.h"
#endif
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/StudentTProcessRegression.h"
#include "gpr/ml/gp/NlmlHessianVector.h"
#include "gpr/ml/gp/QuadraticEvidence.h"

namespace {

gpr::AtomsConfiguration h2Configuration()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type.setZero();
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs.setConstant(1);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

Eigen::RowVectorXd h2Positions(double distance)
{
    Eigen::RowVectorXd positions(6);
    positions << 0.0, 0.0, 0.0, distance, 0.0, 0.0;
    return positions;
}

template <typename Model = gpr::GaussianProcessRegression>
struct FixedKernel {
    Model model;
    gpr::Observation observation;
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    Eigen::VectorXd y;
    Eigen::VectorXd theta;
};

template <typename Model>
void buildFixedEnergyForceKernel(FixedKernel<Model>& fixed,
                                 const std::string& curvature_mode = "exact",
                                 bool use_hssvd = false)
{
    gpr::InputParameters parameters;
    parameters.curvature_mode.value = curvature_mode;
    parameters.report_level.value = 0;
    fixed.model.initialize(parameters, h2Configuration());
    fixed.model.setHssvdBackend(use_hssvd);
    fixed.model.setUseZBLPriorMean(false);
    fixed.model.setDisableOutputNormalization(true);
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    fixed.model.setParameters(setup);
    fixed.model.getLikGaussian().setSigma2(1.0e-3);
    auto& kernel = fixed.model.getSexpAtCovarianceFunction();
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setMagnSigma2(1.0);
    kernel.setLengthScale(1.0);

    gpr::Observation& observation = fixed.observation;
    const std::vector<double> distances = {0.74, 1.10};
    observation.R.resize(2, 6);
    observation.E.resize(2, 1);
    observation.G.resize(2, 6);
    for (Eigen::Index row = 0; row < 2; ++row) {
        const double distance = distances[static_cast<std::size_t>(row)];
        observation.R.row(row) = h2Positions(distance);
        const double delta = distance - 0.74;
        observation.E(row, 0) = 0.5 * 5.0 * delta * delta;
        observation.G.row(row).setZero();
        observation.G(row, 0) = -5.0 * delta;
        observation.G(row, 3) = 5.0 * delta;
    }
    aux::AuxiliaryFunctionality aux;
    aux.assembleMatrixOfRepetitiveCoordinates(observation.R, fixed.x,
                                              fixed.x_ind);
    aux.assembleVectorFromEnergyAndGradient(observation, fixed.y);
    fixed.theta.resize(2);
    fixed.theta << 0.0, 0.0;
}

}  // namespace

TEST(NlmlHessianVector, ComponentMatchesTheRationalFixture)
{
    // python/tests/test_sympy_nlml_hvp.py::test_component_matches_the_rational_fixture
    Eigen::MatrixXd inverse(2, 2);
    inverse << 2.0, 0.25, 0.25, 0.5;
    Eigen::VectorXd alpha(2);
    alpha << 0.5, -0.25;
    Eigen::MatrixXd directional(2, 2);
    directional << 0.5, 0.25, 0.25, -0.5;
    const Eigen::VectorXd beta = inverse * (directional * alpha);
    const Eigen::MatrixXd metric = (inverse * directional) * inverse;
    Eigen::MatrixXd kernel(2, 2);
    kernel << 0.5, -0.25, -0.25, 0.25;
    Eigen::MatrixXd mixed(2, 2);
    mixed << 0.25, 0.125, 0.125, -0.25;
    const double value = gpr::detail::nlmlHessianVectorComponent(
        inverse, alpha, beta, metric, kernel, mixed);
    EXPECT_DOUBLE_EQ(value, -125.0 / 1024.0);

    // Scalar kernel K = exp(theta), y = 2, v = 1/2, theta = 0.
    // H = 2 and Hv = 1. beta = A (D alpha) = 1, E = 1/2.
    Eigen::MatrixXd inverse1(1, 1);
    inverse1 << 1.0;
    Eigen::VectorXd alpha1(1);
    alpha1 << 2.0;
    Eigen::VectorXd beta1(1);
    beta1 << 1.0;
    Eigen::MatrixXd metric1(1, 1);
    metric1 << 0.5;
    Eigen::MatrixXd kernel1(1, 1);
    kernel1 << 1.0;
    Eigen::MatrixXd mixed1(1, 1);
    mixed1 << 0.5;
    EXPECT_DOUBLE_EQ(gpr::detail::nlmlHessianVectorComponent(
                         inverse1, alpha1, beta1, metric1, kernel1, mixed1),
                     1.0);
}

TEST(NlmlHessianVector, FixedKernelMatchesCurvatureAndKeepsTheFactor)
{
    FixedKernel<> fixed;
    buildFixedEnergyForceKernel(fixed);
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient evaluated(energy, gradient);
    fixed.model.evaluateEnergyAndGradient(fixed.theta, fixed.x, fixed.x_ind,
                                          fixed.y, evaluated);
    ASSERT_TRUE(gradient.allFinite());
    ASSERT_TRUE(fixed.model.hasTrainingCholeskyFactor(fixed.y.size()));

    Eigen::VectorXd direction = Eigen::VectorXd::Zero(gradient.size());
    ASSERT_GE(direction.size(), 2);
    direction(0) = 0.2;
    direction(1) = -0.5;

    const Eigen::MatrixXd factor = fixed.model.getL();
    Eigen::VectorXd product;
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_FALSE(fixed.model.exactNlmlHessianVectorAvailable());
    EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, direction, product));
    return;
#endif
    ASSERT_TRUE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, direction, product));
    ASSERT_EQ(product.size(), direction.size());
    ASSERT_TRUE(product.allFinite());
    Eigen::VectorXd again;
    ASSERT_TRUE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, direction, again));
    EXPECT_DOUBLE_EQ(0.0, (product - again).cwiseAbs().maxCoeff());

    double curvature = 0.0;
    ASSERT_TRUE(fixed.model.evaluateDirectionalCurvature(
        fixed.x_ind, fixed.x, fixed.y, direction, curvature));
    const double scale = std::max(1.0, std::abs(curvature));
    EXPECT_NEAR(direction.dot(product), curvature, 1.0e-9 * scale);

    if (factor.size() > 0) {
        ASSERT_EQ(factor.rows(), fixed.model.getL().rows());
        ASSERT_EQ(factor.cols(), fixed.model.getL().cols());
        EXPECT_EQ(0, std::memcmp(factor.data(), fixed.model.getL().data(),
                                 static_cast<std::size_t>(factor.size()) *
                                     sizeof(double)));
    }

    // Central difference of the analytic gradient along the same direction.
    // This checks the product; it is not a production probe.
    const double step = 1.0e-5;
    double plus_energy = 0.0;
    Eigen::VectorXd plus_gradient;
    gpr::EnergyAndGradient plus(plus_energy, plus_gradient);
    fixed.model.evaluateEnergyAndGradient(fixed.theta + step * direction,
                                          fixed.x, fixed.x_ind, fixed.y, plus);
    double minus_energy = 0.0;
    Eigen::VectorXd minus_gradient;
    gpr::EnergyAndGradient minus(minus_energy, minus_gradient);
    fixed.model.evaluateEnergyAndGradient(fixed.theta - step * direction,
                                          fixed.x, fixed.x_ind, fixed.y, minus);
    const Eigen::VectorXd finite =
        (plus_gradient - minus_gradient) / (2.0 * step);
    const double finite_scale = std::max(1.0, finite.cwiseAbs().maxCoeff());
    EXPECT_LE((product - finite).cwiseAbs().maxCoeff(), 1.0e-6 * finite_scale);

    fixed.model.setHyperparameterObjectiveMode(
        gpr::HyperparameterObjectiveMode::LOO);
    Eigen::VectorXd refused;
    EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, direction, refused));
}

TEST(NlmlHessianVector, OneSidedDifferenceCanFlipTheEvidenceScreen)
{
    // f = 1/2 theta + 1/2 y^2 exp(-theta) with y^2 = 4 at theta = 0.
    // g = -3/2, h = 2. The one-sided step used by the old tie screen is
    // cbrt(eps). Its curvature sits on the other side of a cost placed
    // between the two gains, so the screen decision changes.
    const double step = std::cbrt(std::numeric_limits<double>::epsilon());
    const double gradient = -1.5;
    const double exact = 2.0;
    const double shifted = 0.5 - 2.0 * std::exp(-step);
    const double finite = (shifted - gradient) / step;
    const double lower = -8.0;
    const double upper = 8.0;
    const double exact_gain =
        gpr::detail::quadraticEvidenceGain(gradient, exact, lower, upper);
    const double finite_gain =
        gpr::detail::quadraticEvidenceGain(gradient, finite, lower, upper);
    ASSERT_GT(finite_gain, exact_gain);
    const double cost = 0.5 * (exact_gain + finite_gain);
    EXPECT_EQ(gpr::detail::screenQuadraticEvidence(gradient, exact, exact, cost,
                                                   lower, upper),
              gpr::detail::EvidenceScreen::Reject);
    EXPECT_EQ(gpr::detail::screenQuadraticEvidence(gradient, finite, finite,
                                                   cost, lower, upper),
              gpr::detail::EvidenceScreen::Pass);
}

namespace {

template <typename Model>
Eigen::VectorXd evaluateGradientAt(FixedKernel<Model>& fixed,
                                   const Eigen::VectorXd& theta)
{
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient evaluated(energy, gradient);
    fixed.model.evaluateEnergyAndGradient(theta, fixed.x, fixed.x_ind, fixed.y,
                                          evaluated);
    return gradient;
}

// Central difference of the objective's own gradient along direction.
template <typename Model>
Eigen::VectorXd centralGradientDifference(FixedKernel<Model>& fixed,
                                          const Eigen::VectorXd& direction)
{
    const double step = 1.0e-5;
    const Eigen::VectorXd plus =
        evaluateGradientAt(fixed, fixed.theta + step * direction);
    const Eigen::VectorXd minus =
        evaluateGradientAt(fixed, fixed.theta - step * direction);
    return (plus - minus) / (2.0 * step);
}

double maxAbs(const Eigen::VectorXd& v)
{
    return v.cwiseAbs().maxCoeff();
}

#ifndef GPR_LINALG_SCALAPACK
// The Gaussian product at the shared theta, checked against its own
// central difference so the comparison below measures the objective.
Eigen::VectorXd gaussianProduct(const Eigen::VectorXd& direction)
{
    FixedKernel<> gaussian;
    buildFixedEnergyForceKernel(gaussian);
    const Eigen::VectorXd gradient =
        evaluateGradientAt(gaussian, gaussian.theta);
    EXPECT_TRUE(gradient.allFinite());
    Eigen::VectorXd product;
    EXPECT_TRUE(gaussian.model.evaluateNlmlHessianVector(
        gaussian.x_ind, gaussian.x, gaussian.y, direction, product));
    const Eigen::VectorXd finite =
        centralGradientDifference(gaussian, direction);
    EXPECT_LE(maxAbs(product - finite), 1.0e-6 * std::max(1.0, maxAbs(finite)));
    return product;
}
#endif

Eigen::VectorXd probeDirection()
{
    Eigen::VectorXd direction(2);
    direction << 0.2, -0.5;
    return direction;
}

}  // namespace

TEST(NlmlHessianVector, DefaultHssvdCholeskyFormSupportsTheProduct)
{
    FixedKernel<> fixed;
    buildFixedEnergyForceKernel(fixed, "nlml_hessian_vector",
                                /*use_hssvd=*/true);
    const Eigen::VectorXd gradient = evaluateGradientAt(fixed, fixed.theta);
    ASSERT_TRUE(gradient.allFinite());
    ASSERT_TRUE(fixed.model.hssvdObjectiveTraceViaCholeskyForTesting());
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_FALSE(fixed.model.exactNlmlHessianVectorAvailable());
    Eigen::VectorXd product;
    EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, probeDirection(), product));
#else
    EXPECT_TRUE(fixed.model.exactNlmlHessianVectorAvailable());

    Eigen::VectorXd product;
    ASSERT_TRUE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, probeDirection(), product));
    double curvature = 0.0;
    ASSERT_TRUE(fixed.model.evaluateDirectionalCurvature(
        fixed.x_ind, fixed.x, fixed.y, probeDirection(), curvature));
    EXPECT_NEAR(probeDirection().dot(product), curvature,
                1.0e-9 * std::max(1.0, std::abs(curvature)));
#endif
}

#ifdef GPR_LINALG_SCALAPACK
TEST(NlmlHessianVector, ScaLAPACKDoesNotAdvertiseTheDenseInverseProduct)
{
    FixedKernel<> fixed;
    buildFixedEnergyForceKernel(fixed);
    EXPECT_FALSE(fixed.model.exactNlmlHessianVectorAvailable());
}
#endif

TEST(NlmlHessianVector, StudentTObjectiveRefusesTheGaussianProduct)
{
    // The Student-t gradient scales the quadratic term by a parameter-
    // dependent tp_scale, so its Hessian is not the Gaussian product.
    FixedKernel<gpr::StudentTProcessRegression> student;
    buildFixedEnergyForceKernel(student);
    ASSERT_TRUE(evaluateGradientAt(student, student.theta).allFinite());
    const Eigen::VectorXd direction = probeDirection();
#ifndef GPR_LINALG_SCALAPACK
    const Eigen::VectorXd product = gaussianProduct(direction);
    const Eigen::VectorXd finite =
        centralGradientDifference(student, direction);
    ASSERT_TRUE(finite.allFinite());
    EXPECT_GT(maxAbs(product - finite), 1.0e-3 * std::max(1.0, maxAbs(finite)));
#endif

    EXPECT_FALSE(student.model.exactNlmlHessianVectorAvailable());
    evaluateGradientAt(student, student.theta);
    Eigen::VectorXd refused;
    EXPECT_FALSE(student.model.evaluateNlmlHessianVector(
        student.x_ind, student.x, student.y, direction, refused));
}

TEST(NlmlHessianVector, ResidualCorrectionRefusesTheGaussianProduct)
{
    // The residual correction shifts the diagonal by a parameter-dependent
    // amount that the Gaussian product does not differentiate.
    FixedKernel<> corrected;
    buildFixedEnergyForceKernel(corrected);
    corrected.model.setResidualDiagonalCorrectionForTesting(true, 1.0e-3);
    ASSERT_TRUE(evaluateGradientAt(corrected, corrected.theta).allFinite());
    const Eigen::VectorXd direction = probeDirection();
#ifndef GPR_LINALG_SCALAPACK
    const Eigen::VectorXd product = gaussianProduct(direction);
    const Eigen::VectorXd finite =
        centralGradientDifference(corrected, direction);
    ASSERT_TRUE(finite.allFinite());
    EXPECT_GT(maxAbs(product - finite), 1.0e-3 * std::max(1.0, maxAbs(finite)));
#endif

    EXPECT_FALSE(corrected.model.exactNlmlHessianVectorAvailable());
    evaluateGradientAt(corrected, corrected.theta);
    Eigen::VectorXd refused;
    EXPECT_FALSE(corrected.model.evaluateNlmlHessianVector(
        corrected.x_ind, corrected.x, corrected.y, direction, refused));
}

namespace {

// Fits the same unsupported objective under nlml_hessian_vector and under
// finite_difference. The request must reach the finite_difference path
// explicitly (counted and logged) and land on the same bits.
template <typename Model, typename Configure>
void expectFitRoutedToFiniteDifference(Configure configure)
{
    FixedKernel<Model> requested;
    buildFixedEnergyForceKernel(requested, "nlml_hessian_vector");
    configure(requested.model);
    ASSERT_FALSE(requested.model.exactNlmlHessianVectorAvailable());
    FixedKernel<Model> finite;
    buildFixedEnergyForceKernel(finite, "finite_difference");
    configure(finite.model);

    ASSERT_NO_THROW(requested.model.optimize(requested.observation));
    ASSERT_NO_THROW(finite.model.optimize(finite.observation));
    EXPECT_GT(requested.model.nlmlHessianVectorFallbacks(), 0);
    EXPECT_EQ(finite.model.nlmlHessianVectorFallbacks(), 0);
    EXPECT_EQ(requested.model.failedOptim(), finite.model.failedOptim());
    const Eigen::VectorXd fitted =
        requested.model.getSexpAtCovarianceFunction().combineParameters();
    const Eigen::VectorXd reference =
        finite.model.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(fitted.size(), reference.size());
    for (Eigen::Index i = 0; i < fitted.size(); ++i)
        EXPECT_EQ(fitted(i), reference(i)) << "parameter " << i;
}

}  // namespace

TEST(NlmlHessianVector,
     RequestedProductRoutesAnUnsupportedFitToFiniteDifference)
{
    {
        SCOPED_TRACE("Student-t");
        expectFitRoutedToFiniteDifference<gpr::StudentTProcessRegression>(
            [](auto&) {});
    }
    {
        SCOPED_TRACE("residual correction");
        expectFitRoutedToFiniteDifference<gpr::GaussianProcessRegression>(
            [](auto& model) {
                model.setResidualDiagonalCorrectionForTesting(true, 1.0e-3);
            });
    }
    {
        SCOPED_TRACE("leave-one-out");
        expectFitRoutedToFiniteDifference<gpr::GaussianProcessRegression>(
            [](auto& model) {
                model.setHyperparameterObjectiveMode(
                    gpr::HyperparameterObjectiveMode::LOO);
            });
    }

    FixedKernel<> gaussian;
    buildFixedEnergyForceKernel(gaussian, "nlml_hessian_vector");
    ASSERT_NO_THROW(gaussian.model.optimize(gaussian.observation));
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_GT(gaussian.model.nlmlHessianVectorFallbacks(), 0);
#else
    EXPECT_EQ(gaussian.model.nlmlHessianVectorFallbacks(), 0);
#endif
}

TEST(NlmlHessianVector, FailedProductInTheOptimizerIsCounted)
{
    FixedKernel<> requested;
    buildFixedEnergyForceKernel(requested, "nlml_hessian_vector");
    requested.model.setNlmlHessianVectorFailureForTesting(true);
    FixedKernel<> finite;
    buildFixedEnergyForceKernel(finite, "finite_difference");

    ASSERT_NO_THROW(requested.model.optimize(requested.observation));
    ASSERT_NO_THROW(finite.model.optimize(finite.observation));
    EXPECT_GT(requested.model.nlmlHessianVectorFallbacks(), 0);
    EXPECT_EQ(finite.model.nlmlHessianVectorFallbacks(), 0);
    const Eigen::VectorXd fitted =
        requested.model.getSexpAtCovarianceFunction().combineParameters();
    const Eigen::VectorXd reference =
        finite.model.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(fitted.size(), reference.size());
    for (Eigen::Index i = 0; i < fitted.size(); ++i)
        EXPECT_EQ(fitted(i), reference(i)) << "parameter " << i;
}

TEST(NlmlHessianVector,
     RequestedProductRoutesTheStationarityOfAStudentTToTheSecant)
{
    FixedKernel<gpr::StudentTProcessRegression> student;
    buildFixedEnergyForceKernel(student, "nlml_hessian_vector");
    student.model.setObjectiveStationaritySkipThreshold(
        std::numeric_limits<double>::max());
    FixedKernel<gpr::StudentTProcessRegression> finite;
    buildFixedEnergyForceKernel(finite, "finite_difference");
    finite.model.setObjectiveStationaritySkipThreshold(
        std::numeric_limits<double>::max());

    double shift = 0.0;
    double finite_shift = 0.0;
    bool refreshed = false;
    ASSERT_NO_THROW(
        refreshed = student.model.refreshFullDataPosteriorIfObjectiveStationary(
            student.observation, &shift));
    const bool finite_refreshed =
        finite.model.refreshFullDataPosteriorIfObjectiveStationary(
            finite.observation, &finite_shift);
    EXPECT_GT(student.model.nlmlHessianVectorFallbacks(), 0);
    EXPECT_EQ(refreshed, finite_refreshed);
    EXPECT_NE(student.model.lastStationarityModel(), 6);
    EXPECT_EQ(student.model.lastStationarityModel(),
              finite.model.lastStationarityModel());
    EXPECT_EQ(std::memcmp(&shift, &finite_shift, sizeof(double)), 0)
        << shift << " against " << finite_shift;
}

namespace {

// Three moving atoms and two frozen atoms of three base types, with the
// second moving atom split into a fourth type: ten fine pair types tied to
// the six base pair types.
gpr::AtomsConfiguration tiedPairLocalConfiguration()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.positions.resize(1, 9);
    cfg.atoms_mov.positions << 0.0, 0.0, 0.0, 1.1, 0.2, 0.0, 0.3, 1.4, 0.5;
    cfg.atoms_mov.type.resize(1, 3);
    cfg.atoms_mov.type << 0, 3, 1;
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs.setConstant(1);
    cfg.atoms_froz_active.positions.resize(1, 6);
    cfg.atoms_froz_active.positions << 2.4, -0.3, 0.9, -1.2, 1.0, 1.6;
    cfg.atoms_froz_active.type.resize(1, 2);
    cfg.atoms_froz_active.type << 2, 2;
    Eigen::MatrixXi base_pairtype(3, 3);
    base_pairtype << 0, 1, 2, 1, 3, 4, 2, 4, 5;
    const std::vector<gpr::Index_t> base_of = {0, 1, 2, 0};
    cfg.pairtype.resize(4, 4);
    gpr::Index_t next = 0;
    for (gpr::Index_t a = 0; a < 4; ++a)
        for (gpr::Index_t b = a; b < 4; ++b) {
            cfg.pairtype(a, b) = cfg.pairtype(b, a) = next++;
            cfg.pair_type_parent.push_back(
                base_pairtype(base_of[a], base_of[b]));
        }
    cfg.n_pt = next;
    cfg.n_base_pt = 6;
    return cfg;
}

gpr::Observation tiedPairLocalObservation(const gpr::AtomsConfiguration& cfg,
                                          Eigen::Index n_conf, unsigned seed,
                                          double spread)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, spread);
    gpr::Observation observation;
    observation.R.resize(n_conf, 9);
    observation.E.resize(1, n_conf);
    observation.G.resize(n_conf, 9);
    for (Eigen::Index i = 0; i < n_conf; ++i)
        for (Eigen::Index c = 0; c < 9; ++c)
            observation.R(i, c) = cfg.atoms_mov.positions(0, c) + noise(rng);
    for (Eigen::Index i = 0; i < n_conf; ++i)
        observation.E(0, i) = noise(rng);
    for (Eigen::Index dim = 0; dim < 9; ++dim)
        for (Eigen::Index i = 0; i < n_conf; ++i)
            observation.G(i, dim) = noise(rng);
    return observation;
}

Eigen::VectorXd tiedPairLocalTheta(const gpr::AtomsConfiguration& cfg)
{
    Eigen::VectorXd base(7);
    base << std::log(0.8), std::log(0.35), std::log(0.5), std::log(0.7),
        std::log(0.45), std::log(0.6), std::log(0.9);
    Eigen::VectorXd theta(1 + cfg.n_pt);
    theta(0) = base(0);
    for (gpr::Index_t t = 0; t < cfg.n_pt; ++t)
        theta(1 + t) = base(1 + cfg.pair_type_parent[t]);
    return theta;
}

void fitTiedPairLocalModel(
    gpr::GaussianProcessRegression& model, const std::string& curvature_mode,
    const std::function<void(gpr::GaussianProcessRegression&)>& configure = {})
{
    const gpr::AtomsConfiguration cfg = tiedPairLocalConfiguration();
    gpr::InputParameters params;
    params.report_level.value = 0;
    params.curvature_mode.value = curvature_mode;
    model.initialize(params, cfg);
    model.setHssvdBackend(false);
    gpr::GPRSetup gpr_parameters;
    gpr_parameters.jitter_sigma2 = 0.0;
    model.setParameters(gpr_parameters);
    // The 1e-6 noise leaves this covariance too ill-conditioned to converge.
    model.getLikGaussian().setSigma2(1.0e-4);
    model.getConstantCovarianceFunction().setConstSigma2(1.0);
    const Eigen::VectorXd theta = tiedPairLocalTheta(cfg);
    auto& sexpat = model.getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, cfg.n_pt);
    for (Eigen::Index t = 0; t < cfg.n_pt; ++t)
        sexpat.getLengthScaleRef()(0, t) = std::exp(theta(1 + t));
    sexpat.setMagnSigma2(std::exp(theta(0)));
    sexpat.setConfInfo(cfg);
    model.setUseZBLPriorMean(false);
    model.setDisableOutputNormalization(false);
    model.setOptimizationSubsetHistory(0);
    if (configure) configure(model);
    model.optimize(tiedPairLocalObservation(cfg, 6, 29, 0.3));
}

}  // namespace

TEST(NlmlHessianVector,
     TieScreenTakesItsCurvatureFromTheProductOnlyWhenRequested)
{
    gpr::GaussianProcessRegression differenced;
    fitTiedPairLocalModel(differenced, "exact");
    ASSERT_FALSE(differenced.failedOptim());
    gpr::GaussianProcessRegression product;
    fitTiedPairLocalModel(product, "nlml_hessian_vector");
    ASSERT_FALSE(product.failedOptim());

    ASSERT_GT(differenced.lastTieScreenProbes(), 0);
    EXPECT_FALSE(differenced.lastTieScreenUsedHessianVector());
    ASSERT_GT(product.lastTieScreenProbes(), 0);
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_FALSE(product.lastTieScreenUsedHessianVector());
    EXPECT_GT(product.nlmlHessianVectorFallbacks(), 0);
    EXPECT_EQ(product.lastTieScreenCurvatures(),
              differenced.lastTieScreenCurvatures());
    return;
#endif
    EXPECT_TRUE(product.lastTieScreenUsedHessianVector());

    // Both fits end at the same point to the optimizer's tolerance, so both
    // screens measure the same diagonal: the one-sided difference agrees
    // with the product to its truncation and does not reproduce it.
    const auto& finite = differenced.lastTieScreenCurvatures();
    const auto& exact = product.lastTieScreenCurvatures();
    ASSERT_FALSE(exact.empty());
    ASSERT_EQ(finite.size(), exact.size());
    double scale = 0.0;
    for (const double c: finite)
        scale = std::max(scale, std::abs(c));
    ASSERT_GT(scale, 0.0);
    bool differs = false;
    for (std::size_t c = 0; c < exact.size(); ++c) {
        ASSERT_TRUE(std::isfinite(exact[c])) << "candidate " << c;
        EXPECT_NEAR(exact[c], finite[c], 1.0e-3 * scale) << "candidate " << c;
        differs = differs || exact[c] != finite[c];
    }
    EXPECT_TRUE(differs);

    const Eigen::VectorXd fitted =
        product.getSexpAtCovarianceFunction().combineParameters();
    const auto& ties = product.lengthScaleTies();
    ASSERT_TRUE(ties.valid);
    for (gpr::Index_t t = 0; t < ties.count(); ++t)
        EXPECT_DOUBLE_EQ(fitted(1 + t), fitted(1 + ties.leader[t]))
            << "pair type " << t;
}

TEST(NlmlHessianVector, FailedProductTakesTheFiniteDifferencePathEverywhere)
{
    // The product fails while the objective claims it: SCG (rgmin here), the
    // tie screen and the stationarity check each log and count the failure
    // and take the finite_difference path, so the whole fit lands on
    // finite_difference's bits.
    const auto failing = [](gpr::GaussianProcessRegression& model) {
        model.setNlmlHessianVectorFailureForTesting(true);
    };
    gpr::GaussianProcessRegression requested;
    fitTiedPairLocalModel(requested, "nlml_hessian_vector", failing);
#ifdef GPR_LINALG_SCALAPACK
    ASSERT_FALSE(requested.exactNlmlHessianVectorAvailable());
#else
    ASSERT_TRUE(requested.exactNlmlHessianVectorAvailable());
#endif
    gpr::GaussianProcessRegression finite;
    fitTiedPairLocalModel(finite, "finite_difference", failing);

    ASSERT_GT(requested.lastTieScreenProbes(), 0);
    EXPECT_FALSE(requested.lastTieScreenUsedHessianVector());
    EXPECT_GT(requested.nlmlHessianVectorFallbacks(), 0);
    EXPECT_EQ(finite.nlmlHessianVectorFallbacks(), 0);
    EXPECT_EQ(requested.lastTieScreenProbes(), finite.lastTieScreenProbes());
    EXPECT_EQ(requested.lastTieScreenCurvatures(),
              finite.lastTieScreenCurvatures());
    EXPECT_EQ(requested.failedOptim(), finite.failedOptim());
    const Eigen::VectorXd fitted =
        requested.getSexpAtCovarianceFunction().combineParameters();
    const Eigen::VectorXd reference =
        finite.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(fitted.size(), reference.size());
    for (Eigen::Index i = 0; i < fitted.size(); ++i)
        EXPECT_EQ(fitted(i), reference(i)) << "parameter " << i;

    const int fallbacks = requested.nlmlHessianVectorFallbacks();
    for (auto* model: {&requested, &finite}) {
        model->setObjectiveStationaritySkipThreshold(
            std::numeric_limits<double>::max());
    }
    const gpr::Observation observation =
        tiedPairLocalObservation(tiedPairLocalConfiguration(), 6, 29, 0.3);
    double shift = 0.0;
    double finite_shift = 0.0;
    const bool refreshed =
        requested.refreshFullDataPosteriorIfObjectiveStationary(observation,
                                                                &shift);
    const bool finite_refreshed =
        finite.refreshFullDataPosteriorIfObjectiveStationary(observation,
                                                             &finite_shift);
    EXPECT_EQ(refreshed, finite_refreshed);
    EXPECT_EQ(requested.lastStationarityModel(),
              finite.lastStationarityModel());
    EXPECT_EQ(std::memcmp(&shift, &finite_shift, sizeof(double)), 0)
        << shift << " against " << finite_shift;
    EXPECT_EQ(requested.lastStationarityModel(), 5);
    EXPECT_GT(requested.nlmlHessianVectorFallbacks(), fallbacks);
}

namespace {

// A diatomic on a bond-length chart. The chart kernel has a magnitude and
// one length scale; a theta one entry longer ends in the log of the learned
// noise variance.
struct ChartFixture {
    gpr::GaussianProcessRegression model;
    gpr::Observation observation;
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    Eigen::VectorXd y;
    Eigen::VectorXd theta;
};

constexpr double kChartNoiseVariance = 0.05;

gpr::AtomsConfiguration chartConfiguration()
{
    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 6);
    cfg.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    cfg.is_frozen.resize(1, 2);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, 2);
    cfg.id << 0, 1;
    cfg.type.resize(1, 2);
    cfg.type.setZero();
    cfg.atoms_mov.resize(2);
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type.setZero();
    for (gpr::Index_t atom = 0; atom < 2; ++atom) {
        gpr::coord::set(cfg.atoms_mov.positions, 0, atom,
                        gpr::coord::at(cfg.positions, atom));
    }
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs.setConstant(1);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

std::shared_ptr<const gpr::geometry::InternalCoordinateChart> bondChart()
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    Eigen::VectorXd anchor(6);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    auto internals = std::make_shared<InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1)});
    return std::make_shared<InternalCoordinateChart>(internals, anchor);
}

void buildChartFixture(ChartFixture& fixed, bool learn_noise,
                       const std::string& curvature_mode = "exact")
{
    const gpr::AtomsConfiguration cfg = chartConfiguration();
    gpr::InputParameters parameters;
    parameters.curvature_mode.value = curvature_mode;
    parameters.report_level.value = 0;
    fixed.model.initialize(parameters, cfg);
    fixed.model.setHssvdBackend(false);
    fixed.model.setUseZBLPriorMean(false);
    fixed.model.setDisableOutputNormalization(true);
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    fixed.model.setParameters(setup);
    fixed.model.setInternalCoordinateChart(bondChart(), 0.4);
    fixed.model.getSexpAtCovarianceFunction().setMagnSigma2(1.3);
    fixed.model.getConstantCovarianceFunction().setConstSigma2(0.0);
    fixed.model.getLikGaussian().setSigma2(kChartNoiseVariance);
    fixed.model.getLikGaussian().setOptimizeSigma2(learn_noise);

    const std::vector<double> distances = {0.82, 0.93, 1.04, 1.17, 1.31};
    gpr::Observation& observation = fixed.observation;
    const Eigen::Index n = static_cast<Eigen::Index>(distances.size());
    observation.R.resize(n, 6);
    observation.E.resize(n, 1);
    observation.G = Eigen::MatrixXd::Zero(n, 6);
    for (Eigen::Index row = 0; row < n; ++row) {
        const double d = distances[static_cast<std::size_t>(row)] - 1.0;
        observation.R.row(row) << 0.0, 0.0, 0.0, 1.0 + d, 0.0, 0.0;
        const double wobble = 0.03 * ((row % 2 == 0) ? 1.0 : -1.0);
        observation.E(row, 0) = 2.0 * d * d + 3.0 * d * d * d + wobble;
        const double slope = 4.0 * d + 9.0 * d * d - 2.0 * wobble;
        observation.G(row, 0) = -slope;
        observation.G(row, 3) = slope;
    }
    aux::AuxiliaryFunctionality aux;
    aux.assembleMatrixOfRepetitiveCoordinates(observation.R, fixed.x,
                                              fixed.x_ind);
    aux.assembleVectorFromEnergyAndGradient(observation, fixed.y);

    const Eigen::VectorXd base =
        fixed.model.getSexpAtCovarianceFunction().combineParameters();
    fixed.theta.resize(base.size() + (learn_noise ? 1 : 0));
    fixed.theta.head(base.size()) = base;
    if (learn_noise) fixed.theta(base.size()) = std::log(kChartNoiseVariance);
}

double chartEnergyAt(ChartFixture& fixed, const Eigen::VectorXd& theta)
{
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient evaluated(energy, gradient);
    fixed.model.evaluateEnergyAndGradient(theta, fixed.x, fixed.x_ind, fixed.y,
                                          evaluated);
    return energy;
}

Eigen::VectorXd chartGradientAt(ChartFixture& fixed,
                                const Eigen::VectorXd& theta)
{
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient evaluated(energy, gradient);
    fixed.model.evaluateEnergyAndGradient(theta, fixed.x, fixed.x_ind, fixed.y,
                                          evaluated);
    return gradient;
}

// d/deps grad(theta + eps v), central differences at steps h and h / 2
// combined by Richardson extrapolation (error O(h^4)).
Eigen::VectorXd richardsonHessianVector(ChartFixture& fixed,
                                        const Eigen::VectorXd& direction)
{
    const auto central = [&](double h) {
        return Eigen::VectorXd(
            (chartGradientAt(fixed, fixed.theta + h * direction) -
             chartGradientAt(fixed, fixed.theta - h * direction)) /
            (2.0 * h));
    };
    const double h = 0.02;
    return (4.0 * central(0.5 * h) - central(h)) / 3.0;
}

// d^T H d from the objective's value alone: second central differences at
// h and h / 2 combined by Richardson extrapolation.
double richardsonCurvatureFromEnergy(ChartFixture& fixed,
                                     const Eigen::VectorXd& direction)
{
    const double centre = chartEnergyAt(fixed, fixed.theta);
    const auto second = [&](double h) {
        return (chartEnergyAt(fixed, fixed.theta + h * direction) -
                2.0 * centre +
                chartEnergyAt(fixed, fixed.theta - h * direction)) /
               (h * h);
    };
    const double h = 0.08;
    return (4.0 * second(0.5 * h) - second(h)) / 3.0;
}

Eigen::VectorXd noiseDirection()
{
    Eigen::VectorXd direction(3);
    direction << 0.3, -0.4, 0.7;
    return direction;
}

}  // namespace

TEST(NlmlHessianVector, ChartProductMatchesRichardsonGradientDifferences)
{
    for (const bool learn_noise: {false, true}) {
        SCOPED_TRACE(learn_noise ? "learned noise" : "fixed noise");
        ChartFixture fixed;
        buildChartFixture(fixed, learn_noise);
        ASSERT_TRUE(
            fixed.model.getSexpAtCovarianceFunction().usesManifoldChart());
        const Eigen::Index p = fixed.theta.size();
        ASSERT_EQ(p, learn_noise ? 3 : 2);

        Eigen::MatrixXd hessian(p, p);
        for (Eigen::Index j = 0; j < p; ++j) {
            const Eigen::VectorXd axis = Eigen::VectorXd::Unit(p, j);
            const Eigen::VectorXd reference =
                richardsonHessianVector(fixed, axis);
            ASSERT_TRUE(chartGradientAt(fixed, fixed.theta).allFinite());
            Eigen::VectorXd product;
#ifdef GPR_LINALG_SCALAPACK
            EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
                fixed.x_ind, fixed.x, fixed.y, axis, product));
            static_cast<void>(reference);
            continue;
#endif
            ASSERT_TRUE(fixed.model.evaluateNlmlHessianVector(
                fixed.x_ind, fixed.x, fixed.y, axis, product));
            ASSERT_EQ(product.size(), p);
            EXPECT_LE(maxAbs(product - reference),
                      1.0e-6 * std::max(1.0, maxAbs(reference)))
                << "column " << j;
            hessian.col(j) = product;
        }
#ifdef GPR_LINALG_SCALAPACK
        continue;
#endif
        EXPECT_LE((hessian - hessian.transpose()).cwiseAbs().maxCoeff(),
                  1.0e-8 * std::max(1.0, hessian.cwiseAbs().maxCoeff()));

        Eigen::VectorXd direction = Eigen::VectorXd::Zero(p);
        direction(0) = 0.3;
        direction(1) = -0.4;
        if (learn_noise) direction(2) = 0.7;
        Eigen::VectorXd product;
        ASSERT_TRUE(fixed.model.evaluateNlmlHessianVector(
            fixed.x_ind, fixed.x, fixed.y, direction, product));
        EXPECT_LE(maxAbs(product - hessian * direction),
                  1.0e-9 * std::max(1.0, maxAbs(product)));
    }
}

TEST(NlmlHessianVector, FixedNoiseChartRefusesANoiseHessianVectorComponent)
{
    ChartFixture fixed;
    buildChartFixture(fixed, /*learn_noise=*/false);
    ASSERT_TRUE(chartGradientAt(fixed, fixed.theta).allFinite());
    ASSERT_EQ(fixed.theta.size(), 2);

    Eigen::VectorXd direction = Eigen::VectorXd::Zero(fixed.theta.size() + 1);
    direction.head(fixed.theta.size()) << 0.3, -0.4;
    direction(fixed.theta.size()) = 0.7;
    Eigen::VectorXd product;
    EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, direction, product));
}

TEST(NlmlHessianVector, ChartProductKeepsTheFactorAndRefusesWhatItCannotDo)
{
    ChartFixture fixed;
    buildChartFixture(fixed, /*learn_noise=*/true);
    ASSERT_TRUE(chartGradientAt(fixed, fixed.theta).allFinite());
    ASSERT_TRUE(fixed.model.hasTrainingCholeskyFactor(fixed.y.size()));
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_FALSE(fixed.model.exactNlmlHessianVectorAvailable());
    Eigen::VectorXd refused;
    EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, noiseDirection(), refused));
#else
    ASSERT_TRUE(fixed.model.exactNlmlHessianVectorAvailable());

    const Eigen::MatrixXd factor = fixed.model.getL();
    Eigen::VectorXd product;
    ASSERT_TRUE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, noiseDirection(), product));
    Eigen::VectorXd again;
    ASSERT_TRUE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, noiseDirection(), again));
    EXPECT_EQ(0.0, maxAbs(product - again));
    ASSERT_EQ(factor.rows(), fixed.model.getL().rows());
    ASSERT_EQ(factor.cols(), fixed.model.getL().cols());
    if (factor.size() > 0) {
        EXPECT_EQ(0, std::memcmp(factor.data(), fixed.model.getL().data(),
                                 static_cast<std::size_t>(factor.size()) *
                                     sizeof(double)));
    }

    // Longer than a noise-bearing theta, a direction has no parameter to
    // act on.
    Eigen::VectorXd too_long = Eigen::VectorXd::Ones(4);
    Eigen::VectorXd refused;
    EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, too_long, refused));

    fixed.model.setNlmlHessianVectorFailureForTesting(true);
    EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, noiseDirection(), refused));
    fixed.model.setNlmlHessianVectorFailureForTesting(false);

    fixed.model.setHyperparameterObjectiveMode(
        gpr::HyperparameterObjectiveMode::LOO);
    EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, noiseDirection(), refused));
#endif
}

TEST(NlmlHessianVector, ChartCurvatureIncludesTheLearnedNoiseDirection)
{
    ChartFixture fixed;
    buildChartFixture(fixed, /*learn_noise=*/true);
    const Eigen::VectorXd direction = noiseDirection();
    const double from_energy = richardsonCurvatureFromEnergy(fixed, direction);
    const Eigen::VectorXd gradient_difference =
        richardsonHessianVector(fixed, direction);
    ASSERT_TRUE(chartGradientAt(fixed, fixed.theta).allFinite());
    ASSERT_TRUE(std::isfinite(from_energy));
    const double from_gradient = direction.dot(gradient_difference);

    Eigen::VectorXd product;
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, direction, product));
    static_cast<void>(from_gradient);
    return;
#endif
    ASSERT_TRUE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, direction, product));
    const double from_product = direction.dot(product);

    double curvature = 0.0;
    ASSERT_TRUE(fixed.model.evaluateDirectionalCurvature(
        fixed.x_ind, fixed.x, fixed.y, direction, curvature));

    const double scale = std::max(1.0, std::abs(from_gradient));
    EXPECT_NEAR(from_energy, from_gradient, 1.0e-5 * scale);
    EXPECT_NEAR(from_product, from_gradient, 1.0e-6 * scale);
    EXPECT_NEAR(curvature, from_product, 1.0e-9 * scale);
    EXPECT_NEAR(curvature, from_energy, 1.0e-5 * scale);

    // The noise component alone carries curvature; a chart oracle that read
    // only the first two entries of the direction reports none of it.
    const Eigen::VectorXd noise_only = Eigen::VectorXd::Unit(3, 2);
    const double noise_from_energy =
        richardsonCurvatureFromEnergy(fixed, noise_only);
    ASSERT_TRUE(chartGradientAt(fixed, fixed.theta).allFinite());
    double noise_curvature = 0.0;
    ASSERT_TRUE(fixed.model.evaluateDirectionalCurvature(
        fixed.x_ind, fixed.x, fixed.y, noise_only, noise_curvature));
    Eigen::VectorXd noise_product;
    ASSERT_TRUE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, noise_only, noise_product));
    EXPECT_GT(std::abs(noise_product(2)), 1.0e-3);
    EXPECT_NEAR(noise_curvature, noise_from_energy,
                1.0e-5 * std::max(1.0, std::abs(noise_from_energy)));
    EXPECT_NEAR(noise_curvature, noise_product(2),
                1.0e-9 * std::max(1.0, std::abs(noise_product(2))));

    // Every direction, not only the aligned ones, is d^T H d.
    std::mt19937 rng(7);
    std::normal_distribution<double> draw(0.0, 1.0);
    for (int trial = 0; trial < 5; ++trial) {
        Eigen::VectorXd random(3);
        for (Eigen::Index i = 0; i < 3; ++i)
            random(i) = draw(rng);
        double c = 0.0;
        ASSERT_TRUE(fixed.model.evaluateDirectionalCurvature(
            fixed.x_ind, fixed.x, fixed.y, random, c));
        Eigen::VectorXd hv;
        ASSERT_TRUE(fixed.model.evaluateNlmlHessianVector(fixed.x_ind, fixed.x,
                                                          fixed.y, random, hv));
        EXPECT_NEAR(c, random.dot(hv),
                    1.0e-9 * std::max(1.0, std::abs(random.dot(hv))))
            << "trial " << trial;
    }
}

TEST(NlmlHessianVector, ChartStationarityCheckTakesTheProductWithLearnedNoise)
{
    ChartFixture product;
    buildChartFixture(product, /*learn_noise=*/true, "nlml_hessian_vector");
    product.model.setParameters(product.theta);
    product.model.setObjectiveStationaritySkipThreshold(
        std::numeric_limits<double>::max());
    ASSERT_TRUE(
        product.model.getSexpAtCovarianceFunction().usesManifoldChart());
    ASSERT_EQ(product.model.packInlaHyperparameters().size(), 3);
    double shift = 0.0;
    bool refreshed = false;
    ASSERT_NO_THROW(
        refreshed = product.model.refreshFullDataPosteriorIfObjectiveStationary(
            product.observation, &shift));
    static_cast<void>(refreshed);
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_GT(product.model.nlmlHessianVectorFallbacks(), 0);
    EXPECT_EQ(product.model.lastStationarityModel(), 5);
#else
    EXPECT_EQ(product.model.nlmlHessianVectorFallbacks(), 0);
    EXPECT_EQ(product.model.lastStationarityModel(), 6);
#endif
    EXPECT_TRUE(std::isfinite(shift));
}

TEST(NlmlHessianVector, LearnedLikelihoodNoiseIsNotALengthScale)
{
    // log(sigma2) is packed after the covariance parameters. With those
    // held, a full-weight MAP fit stays at the noise that minimizes the
    // marginal likelihood. The length-scale prior is centered at 1 and
    // does not apply to the noise.
    ChartFixture fixed;
    buildChartFixture(fixed, true);
    for (Eigen::Index row = 0; row < fixed.observation.R.rows(); ++row) {
        const double bond = fixed.observation.R(row, 3) - 1.0;
        const double wobble = 1.0e-3 * ((row % 2 == 0) ? 1.0 : -1.0);
        fixed.observation.E(row, 0) =
            2.0 * bond * bond + 3.0 * bond * bond * bond + wobble;
        const double slope = 4.0 * bond + 9.0 * bond * bond;
        fixed.observation.G.row(row).setZero();
        fixed.observation.G(row, 0) = -slope;
        fixed.observation.G(row, 3) = slope;
    }
    aux::AuxiliaryFunctionality aux;
    aux.assembleMatrixOfRepetitiveCoordinates(fixed.observation.R, fixed.x,
                                              fixed.x_ind);
    aux.assembleVectorFromEnergyAndGradient(fixed.observation, fixed.y);
    const double rms =
        std::sqrt(fixed.y.squaredNorm() / static_cast<double>(fixed.y.size()));
    ASSERT_GT(rms, 0.0);
    fixed.y /= rms;
    fixed.observation.E /= rms;
    fixed.observation.G /= rms;

    gpr::GPRSetup setup;
    setup.sigma2 = 0.05;
    setup.jitter_sigma2 = 0.0;
    setup.map_prior_weight_mode = gpr::MapPriorWeightMode::Full;
    setup.optimization_alg = SCG_opt;
    fixed.model.setParameters(setup);
    fixed.model.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    fixed.model.getConstantCovarianceFunction().setConstSigma2(0.0);
    fixed.model.getLikGaussian().setOptimizeSigma2(true);
    fixed.model.setSubsetFailureEscalation(false);
    fixed.model.setOptimizationSubsetHistory(8);

    const Eigen::VectorXd kernel =
        fixed.model.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(kernel.size(), 2);
    const auto marginal = [&](double log_noise) {
        Eigen::VectorXd theta(kernel.size() + 1);
        theta.head(kernel.size()) = kernel;
        theta(kernel.size()) = log_noise;
        return chartEnergyAt(fixed, theta);
    };
    double best_log_noise = std::log(1.0e-2);
    double best_energy = std::numeric_limits<double>::infinity();
    const auto consider = [&](double log_noise) {
        const double energy = marginal(log_noise);
        if (std::isfinite(energy) && energy < best_energy) {
            best_energy = energy;
            best_log_noise = log_noise;
        }
    };
    for (int i = 0; i <= 64; ++i) {
        consider(std::log(1.0e-6) + (std::log(1.0e1) - std::log(1.0e-6)) *
                                        static_cast<double>(i) / 64.0);
    }
    for (int i = -16; i <= 16; ++i)
        consider(best_log_noise + 0.015 * i);
    ASSERT_TRUE(std::isfinite(best_energy));

    Eigen::VectorXd start(kernel.size() + 1);
    start.head(kernel.size()) = kernel;
    start(kernel.size()) = best_log_noise;
    fixed.model.setParameters(start);
    std::vector<bool> mask(static_cast<std::size_t>(start.size()), false);
    mask.back() = true;
    fixed.model.setHyperparameterActiveMaskForTesting(mask);
    fixed.model.setScgMaxIterationsForTesting(80);
    fixed.model.optimize(fixed.observation);

    const Eigen::VectorXd fitted_kernel =
        fixed.model.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(fitted_kernel.size(), kernel.size());
    EXPECT_LT((fitted_kernel - kernel).cwiseAbs().maxCoeff(), 1.0e-8);
    ASSERT_FALSE(fixed.model.failedOptim()) << fixed.model.lastFitStopReason();
    const double fitted_noise = fixed.model.getLikGaussian().getSigma2();
    ASSERT_GT(fitted_noise, 0.0);
    const double log_fitted = std::log(fitted_noise);
    const auto marginal_at = [&](double log_noise) {
        Eigen::VectorXd theta(fitted_kernel.size() + 1);
        theta.head(fitted_kernel.size()) = fitted_kernel;
        theta(fitted_kernel.size()) = log_noise;
        return chartEnergyAt(fixed, theta);
    };
    const double h = 1.0e-4;
    const double noise_gradient =
        (marginal_at(log_fitted + h) - marginal_at(log_fitted - h)) / (2.0 * h);
    // The fit reports a stationary MAP point. With no length-scale prior on
    // log(sigma2), that stationarity is the marginal likelihood's.
    EXPECT_LT(std::abs(noise_gradient), 0.05)
        << "log_noise " << log_fitted << " gradient " << noise_gradient
        << " marginal " << best_log_noise;
}

TEST(NlmlHessianVector,
     DirectionalCurvatureWithKernelInverseMatchesTrainingFactor)
{
    FixedKernel<> fixed;
    buildFixedEnergyForceKernel(fixed);
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient evaluated(energy, gradient);
    fixed.model.evaluateEnergyAndGradient(fixed.theta, fixed.x, fixed.x_ind,
                                          fixed.y, evaluated);
    ASSERT_TRUE(gradient.allFinite());
    ASSERT_TRUE(fixed.model.hasTrainingCholeskyFactor(fixed.y.size()));

    gpr::EigenMatrix C;
    fixed.model.evaluateTrainingCovarianceMatrix(
        fixed.x, fixed.x_ind, C, /*serial_per_rank=*/true,
        /*include_constant=*/true, /*include_noise=*/true);
    ASSERT_EQ(C.rows(), fixed.y.size());
    ASSERT_EQ(C.cols(), fixed.y.size());

    gpr::linalg::DenseLLTInverse dense_inv;
    ASSERT_TRUE(dense_inv.factorise(C));

    const std::vector<Eigen::Vector2d> directions = {
        {1.0, 0.0},
        {0.0, 1.0},
        {0.2, -0.5},
        {-0.7, 0.3},
    };
    for (const Eigen::Vector2d& dir : directions) {
        const Eigen::VectorXd direction = dir;
        double ref_curv = 0.0;
        double dense_curv = 0.0;
        ASSERT_TRUE(fixed.model.evaluateDirectionalCurvature(
            fixed.x_ind, fixed.x, fixed.y, direction, ref_curv));
        ASSERT_TRUE(fixed.model.evaluateDirectionalCurvatureWithInverse(
            dense_inv, fixed.x_ind, fixed.x, fixed.y, direction, dense_curv));
        const double scale = std::max(1.0, std::abs(ref_curv));
        EXPECT_NEAR(dense_curv, ref_curv, 1.0e-9 * scale);
    }

#ifdef GPR_LINALG_SCALAPACK
    gpr::linalg::ScalapackPDPotrfInverse scalapack_inv;
    ASSERT_TRUE(scalapack_inv.factorise(C));
    for (const Eigen::Vector2d& dir : directions) {
        const Eigen::VectorXd direction = dir;
        double ref_curv = 0.0;
        double dist_curv = 0.0;
        ASSERT_TRUE(fixed.model.evaluateDirectionalCurvature(
            fixed.x_ind, fixed.x, fixed.y, direction, ref_curv));
        ASSERT_TRUE(fixed.model.evaluateDirectionalCurvatureWithInverse(
            scalapack_inv, fixed.x_ind, fixed.x, fixed.y, direction,
            dist_curv));
        const double scale = std::max(1.0, std::abs(ref_curv));
        EXPECT_NEAR(dist_curv, ref_curv, 1.0e-9 * scale);
    }
#endif
}
