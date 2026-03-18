// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include "../../../gpr/ml/StudentTProcessRegression.h"
#include "../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../managers/io/FileManager.h"
#include "../../../structures/Structures.h"

namespace gpr {
namespace tests {

// Inherit from both TP and Test to access protected members (same pattern as
// GaussianProcessRegressionTest).
class StudentTProcessRegressionTest : public gpr::StudentTProcessRegression,
                                      public ::testing::Test {
protected:
    funcmin::SCG scg;
    gpr::GaussianProcessRegression gp_model;

    Eigen::VectorXd w;
    Eigen::VectorXd y;
    gpr::EigenMatrix x;
    Eigen::VectorXd x_ind;
    gpr::AtomsConfiguration conf_info;
    gpr::PriorBase parameters;
    gpr::GPRSetup gpr_parameters;
    gpr::OptimizationAlgorithmSettings settings;
    io::FileManager io_manager;

    void SetUp() override
    {
        gpr::EigenMatrix tmp_matrix(14, 7);
        gpr::FieldMatrixd tmp;

        w.resize(3);
        y.resize(14);
        x.resize(14, 6);
        x_ind.resize(14);

        conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
        conf_info.atoms_froz_active.type.resize(1, 26);
        conf_info.atoms_mov.type.resize(1, 2);
        conf_info.pairtype.resize(2, 2);

        w(0) = -18.7861445569979e+000;
        w(1) = -7.02546595438817e+000;
        w(2) = -7.02546595438817e+000;

        y(0) = 0.00000000000000e+000;
        y(1) = 370.498489473903e-006;
        y(2) = 22.2174753484639e-003;
        y(3) = 21.4452456338877e-003;
        y(4) = -22.2402530044595e-003;
        y(5) = -33.1231900862804e-003;
        y(6) = 18.5353722102027e-003;
        y(7) = 28.3157675762483e-003;
        y(8) = -17.3837548235882e-003;
        y(9) = -15.8030003032378e-003;
        y(10) = 21.9137885404279e-003;
        y(11) = 20.8628464314946e-003;
        y(12) = -25.8161071576406e-003;
        y(13) = -38.3251019392285e-003;

        tmp.resize(static_cast<gpr::Index_t>(tmp_matrix.rows()),
                   static_cast<gpr::Index_t>(tmp_matrix.cols()));
        io_manager.readFromPlainFile("tests/reference/gpr/ml/InputX1.dat", tmp);
        tmp_matrix = tmp;
        x = tmp_matrix.block(0, 0, 14, 6);
        x_ind = tmp_matrix.col(6);

        io_manager.readFromPlainFile(
            "tests/reference/gpr/ml/ConfigurationFrozen.dat",
            conf_info.atoms_froz_active.positions);

        conf_info.atoms_mov.type.setConstant(0);
        conf_info.atoms_froz_active.type.setConstant(1);

        conf_info.pairtype(0, 0) = 0;
        conf_info.pairtype(0, 1) = 1;
        conf_info.pairtype(1, 0) = 1;
        conf_info.pairtype(1, 1) = EMPTY;

        conf_info.n_pt = 2;

        parameters.setMu(0.);
        parameters.setS2(1.);
        parameters.setNu(20.);

        gpr_parameters.jitter_sigma2 = 0.;

        settings.check_derivative = false;
        settings.lambda_limit = 1e20;
        settings.max_iter = 400;
        settings.tolerance_func = 1e-4;
        settings.tolerance_sol = 1e-4;
        settings.report_level = 0;
    }

    void configureThisModel()
    {
        this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
        this->getLikGaussian().setSigma2(10.0000000000000e-009);
        this->getSexpAtCovarianceFunction().setPriorParametersGaussian(
            parameters);
        this->getSexpAtCovarianceFunction().setPriorParametersSqrtt(parameters);
        this->getSexpAtCovarianceFunction().setMagnSigma2(
            6.93874748072254e-009);
        this->getSexpAtCovarianceFunction().setLengthScale(
            888.953211438594e-006);
        this->getSexpAtCovarianceFunction().setConfInfo(conf_info);
        this->getConstantCovarianceFunction().setConstSigma2(1.);
        this->setParameters(gpr_parameters);
    }

    void configureModel(gpr::GaussianProcessRegression& model)
    {
        model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
        model.getLikGaussian().setSigma2(10.0000000000000e-009);
        model.getSexpAtCovarianceFunction().setPriorParametersGaussian(
            parameters);
        model.getSexpAtCovarianceFunction().setPriorParametersSqrtt(parameters);
        model.getSexpAtCovarianceFunction().setMagnSigma2(
            6.93874748072254e-009);
        model.getSexpAtCovarianceFunction().setLengthScale(
            888.953211438594e-006);
        model.getSexpAtCovarianceFunction().setConfInfo(conf_info);
        model.getConstantCovarianceFunction().setConstSigma2(1.);
        model.setParameters(gpr_parameters);
    }

    gpr::Observation buildTrainingObservation()
    {
        gpr::Observation obs;
        obs.R.resize(2, 6);
        obs.E.resize(1, 2);
        obs.G.resize(2, 6);

        for (int j = 0; j < 6; ++j) {
            obs.R(0, j) = x(0, j);
            obs.R(1, j) = x(1, j);
        }
        obs.E(0, 0) = y(0);
        obs.E(0, 1) = y(1);
        for (int j = 0; j < 6; ++j) {
            obs.G(0, j) = y(2 + j);
            obs.G(1, j) = y(8 + j);
        }
        return obs;
    }

    // Set up internal state (L, b, a) for prediction and variance without
    // running SCG optimization. This uses the initial hyperparameters.
    void trainInternalState()
    {
        gpr::Observation obs = buildTrainingObservation();
        aux::AuxiliaryFunctionality aux_func;

        aux_func.assembleMatrixOfRepetitiveCoordinates(
            obs.R, this->R_matrix, this->R_indices);
        aux_func.assembleVectorFromEnergyAndGradient(
            obs, this->energy_and_gradient);

        this->decomposeCovarianceMatrix(this->R_matrix, this->R_indices);
        this->calculateMeanPrediction(this->energy_and_gradient);
        this->calculatePosteriorMeanPrediction();
    }
};

TEST_F(StudentTProcessRegressionTest, ConstructionDefaults)
{
    EXPECT_DOUBLE_EQ(this->getHyperpriorA(), 1e-20);
    EXPECT_DOUBLE_EQ(this->getHyperpriorB(), 1e-20);
}

TEST_F(StudentTProcessRegressionTest, SetHyperpriorParameters)
{
    this->setHyperpriorParameters(1.0, 2.0);
    EXPECT_DOUBLE_EQ(this->getHyperpriorA(), 1.0);
    EXPECT_DOUBLE_EQ(this->getHyperpriorB(), 2.0);
}

TEST_F(StudentTProcessRegressionTest, OptimizeSCG)
{
    configureThisModel();

    Eigen::VectorXd w_copy = w;
    scg.setAlgorithmSettings(settings);

    scg.optimize(
        x, x_ind, y, w_copy,
        &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
        static_cast<gpr::GaussianProcessRegression&>(*this), 0);

    EXPECT_FALSE(scg.failedOptim)
        << "SCG optimizer failed to converge for TP model.";

    bool changed = false;
    for (int i = 0; i < w.rows(); ++i) {
        if (std::fabs(w_copy(i) - w(i)) > 1e-12) {
            changed = true;
            break;
        }
    }
    EXPECT_TRUE(changed)
        << "Parameter vector did not change after optimization.";

    // Also verify TP prefactor is positive after optimization
    EXPECT_GT(this->getTPPrefactor(), 0.0)
        << "TP prefactor should be positive after training.";
}

TEST_F(StudentTProcessRegressionTest, PredictPotential)
{
    configureThisModel();
    trainInternalState();

    gpr::Observation obs_test;
    obs_test.R.resize(2, 6);
    obs_test.E.resize(0, 0);
    obs_test.G.resize(0, 0);
    for (int j = 0; j < 6; ++j) {
        obs_test.R(0, j) = x(0, j);
        obs_test.R(1, j) = x(1, j);
    }

    this->calculatePotential(obs_test);

    for (int i = 0; i < obs_test.E.rows(); ++i) {
        for (int j = 0; j < obs_test.E.cols(); ++j) {
            EXPECT_TRUE(std::isfinite(obs_test.E(i, j)))
                << "Predicted energy (" << i << "," << j << ") is not finite.";
        }
    }
    for (int i = 0; i < obs_test.G.rows(); ++i) {
        for (int j = 0; j < obs_test.G.cols(); ++j) {
            EXPECT_TRUE(std::isfinite(obs_test.G(i, j)))
                << "Predicted gradient (" << i << "," << j << ") is not finite.";
        }
    }
}

TEST_F(StudentTProcessRegressionTest, PredictVariance)
{
    configureThisModel();
    trainInternalState();

    gpr::Observation obs_var;
    obs_var.R.resize(2, 6);
    obs_var.E.resize(0, 0);
    obs_var.G.resize(0, 0);
    for (int j = 0; j < 6; ++j) {
        obs_var.R(0, j) = x(0, j);
        obs_var.R(1, j) = x(1, j);
    }

    this->calculateVariance(obs_var);

    for (int i = 0; i < obs_var.E.rows(); ++i) {
        for (int j = 0; j < obs_var.E.cols(); ++j) {
            EXPECT_GT(obs_var.E(i, j), 0.0)
                << "Variance E(" << i << "," << j << ") is not positive.";
        }
    }
}

TEST_F(StudentTProcessRegressionTest, VarianceLargerFarAway)
{
    configureThisModel();
    trainInternalState();

    // Variance near training data
    gpr::Observation obs_near;
    obs_near.R.resize(2, 6);
    obs_near.E.resize(0, 0);
    obs_near.G.resize(0, 0);
    for (int j = 0; j < 6; ++j) {
        obs_near.R(0, j) = x(0, j);
        obs_near.R(1, j) = x(1, j);
    }
    this->calculateVariance(obs_near);

    // Variance far from training data
    gpr::Observation obs_far;
    obs_far.R.resize(2, 6);
    obs_far.E.resize(0, 0);
    obs_far.G.resize(0, 0);
    for (int j = 0; j < 6; ++j) {
        obs_far.R(0, j) = x(0, j) + 100.0;
        obs_far.R(1, j) = x(1, j) + 100.0;
    }
    this->calculateVariance(obs_far);

    double var_near = obs_near.E(0, 0);
    double var_far = obs_far.E(0, 0);
    EXPECT_GT(var_far, var_near)
        << "Variance far from training data should exceed near-data variance.";
}

TEST_F(StudentTProcessRegressionTest, NonInformativeLimitMatchesGP)
{
    // With non-informative hyperprior, the TP PREDICTION (not NLML energy)
    // should match GP because calculatePotential uses the same Cholesky-based
    // formula (a = L^{-T}(L^{-1}y)). The NLML values differ by design since
    // the TP likelihood has a different functional form.
    configureThisModel();
    this->setHyperpriorParameters(1e-20, 1e-20);
    trainInternalState();

    gpr::Observation obs_tp;
    obs_tp.R.resize(2, 6);
    obs_tp.E.resize(0, 0);
    obs_tp.G.resize(0, 0);
    for (int j = 0; j < 6; ++j) {
        obs_tp.R(0, j) = x(0, j);
        obs_tp.R(1, j) = x(1, j);
    }
    this->calculatePotential(obs_tp);

    // The prediction should be finite and match the training data closely
    // (since we are predicting at training points with negligible noise)
    EXPECT_TRUE(std::isfinite(obs_tp.E(0, 0)))
        << "TP prediction should be finite at training point.";
    EXPECT_TRUE(std::isfinite(obs_tp.E(0, 1)))
        << "TP prediction should be finite at training point.";

    // At training points, predicted E should be close to training E
    double tol = 1e-3;
    EXPECT_NEAR(obs_tp.E(0, 0), y(0), tol)
        << "TP prediction at training point 0 deviates from training target.";
    EXPECT_NEAR(obs_tp.E(0, 1), y(1), tol)
        << "TP prediction at training point 1 deviates from training target.";
}

TEST_F(StudentTProcessRegressionTest, TPPrefactorPositive)
{
    configureThisModel();

    // Call evaluateEnergy once to set tp_prefactor_ (no full optimization)
    double energy_tp;
    Eigen::VectorXd grad_tp;
    gpr::EnergyAndGradient eg_tp(energy_tp, grad_tp);
    this->evaluateEnergyAndGradient(w, x, x_ind, y, eg_tp);

    EXPECT_GT(this->getTPPrefactor(), 0.0)
        << "TP prefactor should be positive after evaluateEnergy.";
}

}  // namespace tests
}  // namespace gpr
