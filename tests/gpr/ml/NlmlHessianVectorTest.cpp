// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>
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
void buildFixedEnergyForceKernel(FixedKernel<Model>& fixed)
{
    gpr::InputParameters parameters;
    parameters.report_level.value = 0;
    fixed.model.initialize(parameters, h2Configuration());
    fixed.model.setHssvdBackend(false);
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
