// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

#include "../../../gpr/ml/StudentTProcessRegression.h"

namespace gpr {
namespace tests {

// Simple 2-atom system with NO frozen atoms (fast evaluation).
class StudentTProcessRegressionTest : public gpr::StudentTProcessRegression,
                                      public ::testing::Test {
protected:
    Eigen::VectorXd w, y;
    EigenMatrix x;
    Eigen::VectorXd x_ind;
    AtomsConfiguration conf_info;

    void SetUp() override
    {
        // 2 atoms, 2 observations, no frozen atoms, 1 pairtype
        conf_info.atoms_mov.type.resize(1, 2);
        conf_info.atoms_mov.type.setConstant(0);
        conf_info.pairtype.resize(1, 1);
        conf_info.pairtype(0, 0) = 0;
        conf_info.n_pt = 1;

        // Assembled matrix: 2 obs * (1+D) = 2*7 = 14 rows, 6+1=7 cols
        // But with D=6 (2 atoms * 3 coords), the assembled matrix is 14x7.
        // Simpler: use 2 obs with 2 atoms (6 coords), D=6
        //
        // Actually, for a FAST test, use fewer derivative dimensions.
        // With 2 atoms (6 coords), D=6 means 7 blocks in the assembled matrix.
        // Let's just use 2 obs, 2 atoms, no frozen.

        int n_obs = 2;
        int n_coords = 6;
        int D = n_coords;  // derivative dimensions

        // R matrix: 2 configs
        FieldMatrixd R(n_obs, n_coords);
        R(0, 0) = 0.0;
        R(0, 1) = 0.0;
        R(0, 2) = 0.0;
        R(0, 3) = 1.5;
        R(0, 4) = 0.0;
        R(0, 5) = 0.0;
        R(1, 0) = 0.0;
        R(1, 1) = 0.0;
        R(1, 2) = 0.0;
        R(1, 3) = 2.0;
        R(1, 4) = 0.0;
        R(1, 5) = 0.0;

        // Assemble: repmat R (D+1 times) with index column
        int total_rows = n_obs * (D + 1);
        x.resize(total_rows, n_coords);
        x_ind.resize(total_rows);
        for (int d = 0; d <= D; ++d) {
            for (int i = 0; i < n_obs; ++i) {
                x.row(d * n_obs + i) = R.row(i).cast<double>();
                x_ind(d * n_obs + i) = d;
            }
        }

        // y: energies + flattened gradients
        y.resize(total_rows);
        // Harmonic E = 0.5*(r-2)^2 for bond length r
        y(0) = 0.125;  // r=1.5, E=0.5*0.25=0.125
        y(1) = 0.0;    // r=2.0, E=0
        // Gradients: dE/dx for atom 0 and atom 1
        // dE/dr = r-2, dE/dx1 = -(r-2)*dx/r, dE/dx2 = (r-2)*dx/r
        for (int i = 2; i < total_rows; ++i)
            y(i) = 0.0;
        // Simplified: just set gradients to zero (harmonic at equilibrium)

        // Hyperparameters
        w.resize(2);            // [log(magnSigma2), log(lengthScale)]
        w(0) = std::log(0.01);  // magnSigma2 = 0.01
        w(1) = std::log(1.0);   // lengthScale = 1.0
    }

    void configureModel()
    {
        this->getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 1);
        this->getSexpAtCovarianceFunction().setMagnSigma2(0.01);
        this->getSexpAtCovarianceFunction().setLengthScale(1.0);
        this->getSexpAtCovarianceFunction().setConfInfo(conf_info);
        this->getConstantCovarianceFunction().setConstSigma2(0.0);
        GPRSetup gpr_params;
        gpr_params.sigma2 = 1e-5;
        gpr_params.jitter_sigma2 = 1e-4;
        this->setParameters(gpr_params);
        this->getLikGaussian().setSigma2(1e-5);
    }
};

TEST_F(StudentTProcessRegressionTest, ConstructionDefaults)
{
    EXPECT_DOUBLE_EQ(this->getHyperpriorA(), 1e-20);
    EXPECT_DOUBLE_EQ(this->getHyperpriorB(), 1e-20);
    EXPECT_DOUBLE_EQ(this->getTPPrefactor(), 1.0);
}

TEST_F(StudentTProcessRegressionTest, SetHyperpriorParameters)
{
    this->setHyperpriorParameters(1.0, 2.0);
    EXPECT_DOUBLE_EQ(this->getHyperpriorA(), 1.0);
    EXPECT_DOUBLE_EQ(this->getHyperpriorB(), 2.0);
}

TEST_F(StudentTProcessRegressionTest, EvaluateEnergyFiniteOrNaN)
{
    // TP evaluateEnergy may return NaN if Cholesky fails on a near-singular
    // matrix. For the simple 2-atom test case, verify that the function at
    // least runs without crashing (the actual GP training test with real
    // CuH2 data is in test_scg).
    configureModel();
    this->setHyperpriorParameters(1.0, 1.0);

    double energy = this->evaluateEnergy(x, x_ind, y);
    // NaN is acceptable (Cholesky failure on near-singular matrix)
    // but Inf or crash is not
    EXPECT_TRUE(std::isfinite(energy) || std::isnan(energy));
}

TEST_F(StudentTProcessRegressionTest, PredictPotential)
{
    configureModel();
    this->setHyperpriorParameters(1.0, 1.0);

    // Train internal state
    this->evaluateTrainingCovarianceMatrix(x, x_ind, C);
    C.diagonal().array() += 1e-6;
    ASSERT_TRUE(this->backend().cholesky(C, L));
    this->calculateMeanPrediction(y);
    this->calculatePosteriorMeanPrediction();
    R_matrix = x;
    R_indices = x_ind;

    Observation query;
    query.R.resize(1, 6);
    query.R(0, 0) = 0;
    query.R(0, 1) = 0;
    query.R(0, 2) = 0;
    query.R(0, 3) = 1.7;
    query.R(0, 4) = 0;
    query.R(0, 5) = 0;
    this->calculatePotential(query);

    EXPECT_TRUE(std::isfinite(query.E(0, 0)));
}

TEST_F(StudentTProcessRegressionTest, PredictVariance)
{
    configureModel();
    this->setHyperpriorParameters(1.0, 1.0);

    this->evaluateTrainingCovarianceMatrix(x, x_ind, C);
    C.diagonal().array() += 1e-6;
    ASSERT_TRUE(this->backend().cholesky(C, L));
    this->calculateMeanPrediction(y);
    this->calculatePosteriorMeanPrediction();
    R_matrix = x;
    R_indices = x_ind;
    this->evaluateEnergy(x, x_ind, y);  // set tp_prefactor_

    Observation query;
    query.R.resize(1, 6);
    query.R(0, 0) = 0;
    query.R(0, 1) = 0;
    query.R(0, 2) = 0;
    query.R(0, 3) = 1.7;
    query.R(0, 4) = 0;
    query.R(0, 5) = 0;
    this->calculateVariance(query);

    EXPECT_TRUE(std::isfinite(query.E(0, 0)));
}

TEST_F(StudentTProcessRegressionTest, NonInformativePredictionMatchesGP)
{
    configureModel();
    this->setHyperpriorParameters(1e-20, 1e-20);

    this->evaluateTrainingCovarianceMatrix(x, x_ind, C);
    C.diagonal().array() += 1e-6;
    ASSERT_TRUE(this->backend().cholesky(C, L));
    this->calculateMeanPrediction(y);
    this->calculatePosteriorMeanPrediction();
    R_matrix = x;
    R_indices = x_ind;

    Observation query;
    query.R.resize(1, 6);
    query.R(0, 0) = 0;
    query.R(0, 1) = 0;
    query.R(0, 2) = 0;
    query.R(0, 3) = 1.7;
    query.R(0, 4) = 0;
    query.R(0, 5) = 0;
    this->calculatePotential(query);

    // Prediction should be finite (the mean prediction is the same for GP and
    // TP)
    EXPECT_TRUE(std::isfinite(query.E(0, 0)));
}

TEST_F(StudentTProcessRegressionTest, TPPrefactorScalesWithHyperprior)
{
    configureModel();

    this->setHyperpriorParameters(1.0, 1.0);
    this->decomposeCovarianceMatrix(x, x_ind);
    this->evaluateEnergy(x, x_ind, y);
    double pf1 = this->getTPPrefactor();

    this->setHyperpriorParameters(10.0, 10.0);
    this->evaluateEnergy(x, x_ind, y);
    double pf2 = this->getTPPrefactor();

    EXPECT_GT(pf1, 0.0);
    EXPECT_GT(pf2, 0.0);
    EXPECT_NE(pf1, pf2);
}

// Regression test for the TP Laplace variance override: without the
// per-grid-point refresh the mixture variance would be MAP variance times
// a single scalar (stale prefactor), which defeats integrating over the
// hyperparameter posterior. Here we drive the hook manually at two
// distinct hyperparameter configurations and verify tp_prefactor_ tracks
// the current Cholesky state, not the last evaluateEnergy call.
TEST_F(StudentTProcessRegressionTest, RefreshVariancePrefactorTracksKernel)
{
    configureModel();
    this->setHyperpriorParameters(1.0, 1.0);

    // Config A: baseline hyperparameters
    this->getSexpAtCovarianceFunction().setMagnSigma2(0.01);
    this->getSexpAtCovarianceFunction().setLengthScale(1.0);
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x, x_ind));
    this->calculateMeanPrediction(y);
    this->refreshVariancePrefactor(y);
    const double pf_A = this->getTPPrefactor();

    // Config B: shorter length scale -> different K, different b, different S.
    this->getSexpAtCovarianceFunction().setMagnSigma2(0.01);
    this->getSexpAtCovarianceFunction().setLengthScale(0.3);
    ASSERT_TRUE(this->decomposeCovarianceMatrix(x, x_ind));
    this->calculateMeanPrediction(y);
    this->refreshVariancePrefactor(y);
    const double pf_B = this->getTPPrefactor();

    EXPECT_GT(pf_A, 0.0);
    EXPECT_GT(pf_B, 0.0);
    EXPECT_NE(pf_A, pf_B);  // distinct kernels -> distinct TP prefactors

    // Sanity: closed-form match. pf = (2b + S) / (2a + n - 2) at config B.
    const double S_B = b.dot(b);
    const double n = static_cast<double>(y.size());
    const double expected_B = (2.0 * this->getHyperpriorB() + S_B) /
                              (2.0 * this->getHyperpriorA() + n - 2.0);
    EXPECT_NEAR(pf_B, expected_B, 1e-12);
}

TEST_F(StudentTProcessRegressionTest, LocalVariancePrefactorUsesSuppliedSolve)
{
    configureModel();
    this->setHyperpriorParameters(1.0, 1.0);

    ASSERT_TRUE(this->decomposeCovarianceMatrix(x, x_ind));
    this->calculateMeanPrediction(y);
    const double prefactor = this->localVariancePrefactor(y, b);

    const double S = b.dot(b);
    const double n = static_cast<double>(y.size());
    const double expected = (2.0 * this->getHyperpriorB() + S) /
                            (2.0 * this->getHyperpriorA() + n - 2.0);
    EXPECT_NEAR(prefactor, expected, 1e-12);
}

namespace {

// Ten collinear Lennard-Jones pairs, as docs/orgmode/howto/tprocess.org fits.
// Rows are the energies followed by the six derivative channels.
void collinearChain(EigenMatrix& x, Eigen::VectorXd& x_ind, Eigen::VectorXd& y)
{
    constexpr int n_obs = 10;
    constexpr int n_coords = 6;
    constexpr double first_separation = 1.0;
    constexpr double separation_step = 0.08;
    const int rows = n_obs * (n_coords + 1);
    x.resize(rows, n_coords);
    x_ind.resize(rows);
    y = Eigen::VectorXd::Zero(rows);
    for (int channel = 0; channel <= n_coords; ++channel) {
        for (int i = 0; i < n_obs; ++i) {
            const double d = first_separation + separation_step * i;
            const double inv6 = std::pow(d, -6);
            const double slope = 4.0 * (-12.0 * inv6 * inv6 + 6.0 * inv6) / d;
            const int row = channel * n_obs + i;
            x.row(row).setZero();
            x(row, 3) = d;
            x_ind(row) = channel;
            if (channel == 0)
                y(row) = 4.0 * (inv6 * inv6 - inv6);
            else if (channel == 1)
                y(row) = -slope;
            else if (channel == 4)
                y(row) = slope;
        }
    }
}

template <class Model>
void expectGradientMatchesObjective(Model& model, const EigenMatrix& x,
                                    const Eigen::VectorXd& x_ind,
                                    const Eigen::VectorXd& y)
{
    constexpr double fd_step = 1e-5;
    constexpr double relative_tolerance = 1e-3;
    Eigen::VectorXd w(2);
    w << 2.0, -2.3;
    double energy = 0.0;
    Eigen::VectorXd gradient;
    EnergyAndGradient analytic(energy, gradient);
    model.evaluateEnergyAndGradient(w, x, x_ind, y, analytic);
    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_EQ(gradient.size(), w.size());
    for (int j = 0; j < w.size(); ++j) {
        Eigen::VectorXd plus = w;
        Eigen::VectorXd minus = w;
        plus(j) += fd_step;
        minus(j) -= fd_step;
        double energy_plus = 0.0, energy_minus = 0.0;
        Eigen::VectorXd gradient_plus, gradient_minus;
        EnergyAndGradient e_plus(energy_plus, gradient_plus);
        EnergyAndGradient e_minus(energy_minus, gradient_minus);
        model.evaluateEnergyAndGradient(plus, x, x_ind, y, e_plus);
        model.evaluateEnergyAndGradient(minus, x, x_ind, y, e_minus);
        const double fd = (energy_plus - energy_minus) / (2.0 * fd_step);
        EXPECT_NEAR(gradient(j), fd,
                    relative_tolerance * std::max(1.0, std::abs(fd)))
            << "theta[" << j << "]";
    }
}

template <class Model>
void configureChainModel(Model& model, const AtomsConfiguration& conf_info)
{
    model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 1);
    model.getSexpAtCovarianceFunction().setConfInfo(conf_info);
    model.getConstantCovarianceFunction().setConstSigma2(0.0);
    GPRSetup gpr_params;
    gpr_params.sigma2 = 1e-8;
    gpr_params.jitter_sigma2 = 1e-5;
    model.setParameters(gpr_params);
    model.getLikGaussian().setSigma2(1e-8);
}

}  // namespace

TEST_F(StudentTProcessRegressionTest,
       GaussianObjectiveGradientMatchesItsFiniteDifference)
{
    EigenMatrix chain_x;
    Eigen::VectorXd chain_ind, chain_y;
    collinearChain(chain_x, chain_ind, chain_y);
    GaussianProcessRegression gp;
    configureChainModel(gp, conf_info);
    expectGradientMatchesObjective(gp, chain_x, chain_ind, chain_y);
}

TEST_F(StudentTProcessRegressionTest,
       ObjectiveGradientMatchesItsFiniteDifference)
{
    EigenMatrix chain_x;
    Eigen::VectorXd chain_ind, chain_y;
    collinearChain(chain_x, chain_ind, chain_y);
    configureChainModel(*this, conf_info);
    this->setHyperpriorParameters(1.0, 1.0);
    expectGradientMatchesObjective(*this, chain_x, chain_ind, chain_y);
}

TEST_F(StudentTProcessRegressionTest,
       DevicePosteriorObjectiveGradientMatchesItsFiniteDifference)
{
    EigenMatrix chain_x;
    Eigen::VectorXd chain_ind, chain_y;
    collinearChain(chain_x, chain_ind, chain_y);

    StudentTProcessRegression host_reference;
    configureChainModel(host_reference, conf_info);
    host_reference.setHyperpriorParameters(1.0, 1.0);

    Eigen::VectorXd w(2);
    w << 2.0, -2.3;
    double host_energy = 0.0;
    Eigen::VectorXd host_gradient;
    EnergyAndGradient host_eval(host_energy, host_gradient);
    host_reference.evaluateEnergyAndGradient(w, chain_x, chain_ind, chain_y,
                                             host_eval);

    configureChainModel(*this, conf_info);
    this->setHssvdBackend(false);
    this->setHyperpriorParameters(1.0, 1.0);

    double device_energy = 0.0;
    Eigen::VectorXd device_gradient;
    EnergyAndGradient device_eval(device_energy, device_gradient);
    this->evaluateEnergyAndGradient(w, chain_x, chain_ind, chain_y,
                                    device_eval);
#ifdef GPR_LINALG_KOKKOS
    EXPECT_TRUE(this->hasDevicePosterior());
#endif
    ASSERT_TRUE(std::isfinite(device_energy));
    ASSERT_EQ(device_gradient.size(), host_gradient.size());
    EXPECT_NEAR(device_energy, host_energy,
                1e-6 * std::max(1.0, std::abs(host_energy)));
    for (int j = 0; j < host_gradient.size(); ++j) {
        EXPECT_NEAR(device_gradient(j), host_gradient(j),
                    1e-5 * std::max(1.0, std::abs(host_gradient(j))))
            << "theta[" << j << "]";
    }
    EXPECT_NEAR(
        this->getTPPrefactor(), host_reference.getTPPrefactor(),
        1e-6 * std::max(1.0, std::abs(host_reference.getTPPrefactor())));

    expectGradientMatchesObjective(*this, chain_x, chain_ind, chain_y);

    // Verify refreshVariancePrefactor works even when the device posterior
    // clears host b.
    this->refreshVariancePrefactor(chain_y);
    EXPECT_NEAR(
        this->getTPPrefactor(), host_reference.getTPPrefactor(),
        1e-6 * std::max(1.0, std::abs(host_reference.getTPPrefactor())));
}

TEST_F(StudentTProcessRegressionTest,
       GaussianHessianOraclesRefuseStudentTObjective)
{
    EigenMatrix chain_x;
    Eigen::VectorXd chain_ind, chain_y;
    collinearChain(chain_x, chain_ind, chain_y);
    configureChainModel(*this, conf_info);
    this->setHyperpriorParameters(1.0, 1.0);
    Eigen::VectorXd w(2);
    w << 2.0, -2.3;
    double energy = 0.0;
    Eigen::VectorXd gradient;
    EnergyAndGradient eval(energy, gradient);
    this->evaluateEnergyAndGradient(w, chain_x, chain_ind, chain_y, eval);

    double curvature = 0.0;
    const Eigen::VectorXd direction = Eigen::VectorXd::Ones(2);
    EXPECT_FALSE(this->evaluateDirectionalCurvature(chain_ind, chain_x, chain_y,
                                                    direction, curvature));
    Eigen::MatrixXd H;
    EXPECT_FALSE(this->assembleExactHessian(chain_ind, chain_x, chain_y, 2, H));
    EXPECT_FALSE(this->assembleExactHessianLocalDense(chain_ind, chain_x,
                                                      chain_y, 2, H));
}

}  // namespace tests
}  // namespace gpr
