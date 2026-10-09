// SPDX-License-Identifier: MIT
// Precision matrix equivalence test: verify that the precision matrix
// path (P = K^{-1}) gives identical results to the Cholesky path (L).

#include <gtest/gtest.h>

#include <cmath>

#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/StudentTProcessRegression.h"
#include "managers/io/FileManager.h"
#include "structures/Structures.h"

namespace gpr {
namespace tests {

class PrecisionMatrixTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        // Load CuH2 test data (same as GaussianProcessRegressionTest)
        x1.resize(14, 6);
        x1_ind.resize(14);
        conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
        conf_info.atoms_froz_active.type.resize(1, 26);
        conf_info.atoms_mov.type.resize(1, 2);
        conf_info.pairtype.resize(2, 2);

        FieldMatrixd tmp_vec;
        EigenMatrix tmp_matrix;

        tmp_vec.resize(14, 7);
        io_manager.readFromPlainFile("tests/reference/gpr/ml/InputX1.dat",
                                     tmp_vec);
        tmp_matrix = tmp_vec;
        x1 = tmp_matrix.block(0, 0, 14, 6);
        x1_ind = tmp_matrix.col(6);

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

        // Build training observation
        FieldMatrixd E_ref, G_ref, R_ref;
        tmp_vec.resize(2, 1);
        io_manager.readFromPlainFile(
            "tests/reference/gpr/auxiliary/InputRCuH2.dat", tmp_vec);
        // Use first 2 observations for simplicity
        obs.R.resize(2, x1.cols());
        obs.R.row(0) = x1.row(0);
        obs.R.row(1) = x1.row(1);
        obs.E.resize(2, 1);
        obs.E(0, 0) = 0.1;
        obs.E(1, 0) = 0.2;
        obs.G.resize(2, x1.cols());
        obs.G.setZero();
        obs.G(0, 0) = 0.01;
        obs.G(1, 0) = -0.02;
    }

    InputParameters makeParams(bool use_prec)
    {
        InputParameters params;
        params.jitter_sigma2.value = 1e-6;
        params.sigma2.value = 1e-6;
        params.magnSigma2.value = 10.0;
        params.max_iter.value = 50;
        params.report_level.value = 0;
        params.optimization_alg.value = "SCG_opt";
        params.use_precision.value = use_prec;
        return params;
    }

    EigenMatrix x1;
    Eigen::VectorXd x1_ind;
    AtomsConfiguration conf_info;
    Observation obs;
    io::FileManager io_manager;
};

TEST_F(PrecisionMatrixTest, EnergyEquivalence)
{
    // Train GP with Cholesky path
    GaussianProcessRegression gpr_chol;
    auto params_chol = makeParams(false);
    gpr_chol.initialize(params_chol, conf_info);
    gpr_chol.setHyperparameters(obs, conf_info);
    gpr_chol.optimize(obs);

    // Train GP with precision path (same hyperparameters)
    GaussianProcessRegression gpr_prec;
    auto params_prec = makeParams(true);
    gpr_prec.initialize(params_prec, conf_info);
    gpr_prec.setHyperparameters(obs, conf_info);
    gpr_prec.optimize(obs);

    // The two factorization paths see one objective: the fits end the same
    // way, at the same hyperparameters, and predict the same energy and
    // gradient between the two training points.
    EXPECT_EQ(gpr_chol.failedOptim(), gpr_prec.failedOptim());
    const Eigen::VectorXd theta_chol =
        gpr_chol.getSexpAtCovarianceFunction().combineParameters();
    const Eigen::VectorXd theta_prec =
        gpr_prec.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(theta_chol.size(), theta_prec.size());
    EXPECT_TRUE(theta_chol.isApprox(theta_prec, 1e-10))
        << theta_chol.transpose() << " vs " << theta_prec.transpose();

    Observation probe;
    probe.R.resize(1, obs.R.cols());
    probe.R.row(0) = (obs.R.row(0) + obs.R.row(1)) / 2.0;
    probe.E.resize(1, 1);
    probe.G.resize(1, obs.R.cols());
    Observation probe_chol = probe;
    Observation probe_prec = probe;
    gpr_chol.calculatePotential(probe_chol);
    gpr_prec.calculatePotential(probe_prec);
    EXPECT_NEAR(probe_chol.E(0, 0), probe_prec.E(0, 0), 1e-10);
    for (int d = 0; d < obs.R.cols(); ++d)
        EXPECT_NEAR(probe_chol.G(0, d), probe_prec.G(0, d), 1e-10) << d;
}

TEST_F(PrecisionMatrixTest, PredictionEquivalence)
{
    // Set up two GPs with same fixed hyperparameters (no optimization)
    GaussianProcessRegression gpr_chol;
    auto params_chol = makeParams(false);
    params_chol.max_iter.value = 0;  // skip optimization
    gpr_chol.initialize(params_chol, conf_info);
    gpr_chol.setHyperparameters(obs, conf_info);
    gpr_chol.optimize(obs);

    GaussianProcessRegression gpr_prec;
    auto params_prec = makeParams(true);
    params_prec.max_iter.value = 0;
    gpr_prec.initialize(params_prec, conf_info);
    gpr_prec.setHyperparameters(obs, conf_info);
    gpr_prec.optimize(obs);

    // Predict at a test point
    Observation test_obs;
    test_obs.R.resize(1, obs.R.cols());
    test_obs.R.row(0) = (obs.R.row(0) + obs.R.row(1)) / 2.0;
    test_obs.E.resize(1, 1);
    test_obs.G.resize(1, obs.R.cols());

    Observation test_chol = test_obs;
    Observation test_prec = test_obs;

    gpr_chol.calculatePotential(test_chol);
    gpr_prec.calculatePotential(test_prec);

    // Energy prediction should match
    EXPECT_NEAR(test_chol.E(0, 0), test_prec.E(0, 0), 1e-12)
        << "Energy predictions differ between Cholesky and precision paths";

    // Gradient prediction should match
    for (int d = 0; d < obs.R.cols(); ++d) {
        EXPECT_NEAR(test_chol.G(0, d), test_prec.G(0, d), 1e-12)
            << "Gradient component " << d << " differs";
    }
}

TEST_F(PrecisionMatrixTest, VarianceEquivalence)
{
    GaussianProcessRegression gpr_chol;
    auto params_chol = makeParams(false);
    params_chol.max_iter.value = 0;
    gpr_chol.initialize(params_chol, conf_info);
    gpr_chol.setHyperparameters(obs, conf_info);
    gpr_chol.optimize(obs);

    GaussianProcessRegression gpr_prec;
    auto params_prec = makeParams(true);
    params_prec.max_iter.value = 0;
    gpr_prec.initialize(params_prec, conf_info);
    gpr_prec.setHyperparameters(obs, conf_info);
    gpr_prec.optimize(obs);

    // Compute variance at test point
    Observation test_obs;
    test_obs.R.resize(1, obs.R.cols());
    test_obs.R.row(0) = (obs.R.row(0) + obs.R.row(1)) / 2.0;
    test_obs.E.resize(1, 1);
    test_obs.G.resize(1, obs.R.cols());

    Observation var_chol = test_obs;
    Observation var_prec = test_obs;

    gpr_chol.calculateVariance(var_chol);
    gpr_prec.calculateVariance(var_prec);

    // Energy variance should match
    EXPECT_NEAR(var_chol.E(0, 0), var_prec.E(0, 0), 1e-10)
        << "Energy variance differs";

    // Gradient variance should match
    for (int d = 0; d < obs.R.cols(); ++d) {
        EXPECT_NEAR(var_chol.G(0, d), var_prec.G(0, d), 1e-10)
            << "Gradient variance component " << d << " differs";
    }
}

TEST_F(PrecisionMatrixTest, TPPredictionEquivalence)
{
    // Same test but with Student-t process
    gpr::StudentTProcessRegression tp_chol;
    auto params_chol = makeParams(false);
    params_chol.max_iter.value = 0;
    tp_chol.initialize(params_chol, conf_info);
    tp_chol.setHyperpriorParameters(2.0, 1.0);
    tp_chol.setHyperparameters(obs, conf_info);
    tp_chol.optimize(obs);

    gpr::StudentTProcessRegression tp_prec;
    auto params_prec = makeParams(true);
    params_prec.max_iter.value = 0;
    tp_prec.initialize(params_prec, conf_info);
    tp_prec.setHyperpriorParameters(2.0, 1.0);
    tp_prec.setHyperparameters(obs, conf_info);
    tp_prec.optimize(obs);

    Observation test_obs;
    test_obs.R.resize(1, obs.R.cols());
    test_obs.R.row(0) = (obs.R.row(0) + obs.R.row(1)) / 2.0;
    test_obs.E.resize(1, 1);
    test_obs.G.resize(1, obs.R.cols());

    Observation test_chol = test_obs;
    Observation test_prec = test_obs;

    tp_chol.calculatePotential(test_chol);
    tp_prec.calculatePotential(test_prec);

    EXPECT_NEAR(test_chol.E(0, 0), test_prec.E(0, 0), 1e-12)
        << "TP energy predictions differ";

    for (int d = 0; d < obs.R.cols(); ++d) {
        EXPECT_NEAR(test_chol.G(0, d), test_prec.G(0, d), 1e-12)
            << "TP gradient component " << d << " differs";
    }

    // TP variance equivalence
    Observation var_chol = test_obs;
    Observation var_prec = test_obs;
    tp_chol.calculateVariance(var_chol);
    tp_prec.calculateVariance(var_prec);

    EXPECT_NEAR(var_chol.E(0, 0), var_prec.E(0, 0), 1e-10)
        << "TP energy variance differs";
}

}  // namespace tests
}  // namespace gpr

namespace {

class ExplicitPrecisionPosterior : public gpr::GaussianProcessRegression {
public:
    void installFactor(const gpr::EigenMatrix& lower)
    {
        L = lower;
    }
    Eigen::VectorXd coefficients(const Eigen::VectorXd& rhs)
    {
        calculateMeanPrediction(rhs);
        calculatePosteriorMeanPrediction(rhs);
        return a;
    }
};

TEST(PrecisionFactorIdentity, AlternatingFactorsDoNotUseAPosteriorEpochCache)
{
    gpr::EigenMatrix first(3, 3);
    first << 2.0, 0.0, 0.0, 1.0, 2.0, 0.0, -1.0, 0.5, 4.0;
    gpr::EigenMatrix second(3, 3);
    second << 1.0, 0.0, 0.0, 2.0, 4.0, 0.0, 0.5, -1.0, 2.0;
    const Eigen::Vector3d expected(1.0, -0.5, 2.0);
    ExplicitPrecisionPosterior model;
    model.setUsePrecisionMatrix(true);
    ASSERT_TRUE(model.usePrecisionMatrix());
    const auto epoch = model.factorEpoch();
    for (const auto* factor: {&first, &second, &first, &second}) {
        model.installFactor(*factor);
        const Eigen::VectorXd rhs = *factor * factor->transpose() * expected;
        EXPECT_LT((model.coefficients(rhs) - expected).norm(), 1e-12);
        EXPECT_EQ(model.factorEpoch(), epoch);
    }
    model.setUsePrecisionMatrix(false);
    ASSERT_FALSE(model.usePrecisionMatrix());
    const Eigen::VectorXd rhs = second * second.transpose() * expected;
    EXPECT_LT((model.coefficients(rhs) - expected).norm(), 1e-12);
}

}  // namespace
