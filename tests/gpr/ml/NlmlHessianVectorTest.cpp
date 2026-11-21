// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "gpr/auxiliary/AdditionalFunctionality.h"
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

Eigen::VectorXd probeDirection()
{
    Eigen::VectorXd direction(2);
    direction << 0.2, -0.5;
    return direction;
}

}  // namespace

TEST(NlmlHessianVector, DefaultHssvdQFormDoesNotAdvertiseTheProduct)
{
    FixedKernel<> fixed;
    buildFixedEnergyForceKernel(fixed, "nlml_hessian_vector",
                                /*use_hssvd=*/true);
    const Eigen::VectorXd gradient = evaluateGradientAt(fixed, fixed.theta);
    ASSERT_TRUE(gradient.allFinite());
    EXPECT_FALSE(fixed.model.exactNlmlHessianVectorAvailable());

    Eigen::VectorXd product;
    EXPECT_FALSE(fixed.model.evaluateNlmlHessianVector(
        fixed.x_ind, fixed.x, fixed.y, probeDirection(), product));

    FixedKernel<> finite;
    buildFixedEnergyForceKernel(finite, "finite_difference",
                                /*use_hssvd=*/true);
    ASSERT_NO_THROW(fixed.model.optimize(fixed.observation));
    ASSERT_NO_THROW(finite.model.optimize(finite.observation));
    EXPECT_GT(fixed.model.nlmlHessianVectorFallbacks(), 0);
    EXPECT_EQ(finite.model.nlmlHessianVectorFallbacks(), 0);
    const Eigen::VectorXd fitted =
        fixed.model.getSexpAtCovarianceFunction().combineParameters();
    const Eigen::VectorXd reference =
        finite.model.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(fitted.size(), reference.size());
    for (Eigen::Index i = 0; i < fitted.size(); ++i)
        EXPECT_EQ(fitted(i), reference(i)) << "parameter " << i;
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
    const Eigen::VectorXd product = gaussianProduct(direction);
    const Eigen::VectorXd finite =
        centralGradientDifference(student, direction);
    ASSERT_TRUE(finite.allFinite());
    EXPECT_GT(maxAbs(product - finite), 1.0e-3 * std::max(1.0, maxAbs(finite)));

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
    const Eigen::VectorXd product = gaussianProduct(direction);
    const Eigen::VectorXd finite =
        centralGradientDifference(corrected, direction);
    ASSERT_TRUE(finite.allFinite());
    EXPECT_GT(maxAbs(product - finite), 1.0e-3 * std::max(1.0, maxAbs(finite)));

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
    EXPECT_EQ(gaussian.model.nlmlHessianVectorFallbacks(), 0);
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
    ASSERT_TRUE(requested.exactNlmlHessianVectorAvailable());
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
