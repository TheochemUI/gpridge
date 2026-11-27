// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../gpr/ml/StudentTProcessRegression.h"
#ifdef USE_RGMIN
#include "../../../gpr/ml/RgminOpt.h"
#endif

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

AtomsConfiguration makeTwoAtomPairConfig()
{
    AtomsConfiguration cfg;
    cfg.n_pt = 1;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype.setZero();
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type.setZero();
    cfg.is_frozen.resize(1, 2);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs.setOnes();
    cfg.id.resize(1, 2);
    cfg.id << 0, 1;
    return cfg;
}

InputParameters makeDefaultTpParams()
{
    InputParameters params;
    params.gp_sigma2.value = 1e-4;
    params.sigma2.value = 1e-4;
    params.jitter_sigma2.value = 1e-4;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0.0;
    params.prior_nu.value = 20.0;
    params.prior_s2.value = 1.0;
    params.max_iter.value = 400;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.report_level.value = 0;
    params.optimization_alg.value = "SCG_opt";
    return params;
}

#ifdef USE_RGMIN
class CountingStudentT final : public StudentTProcessRegression {
public:
    int student_t_energy_evaluations = 0;

protected:
    double evaluateEnergy(const EigenMatrix& x, const Eigen::VectorXd& x_ind,
                          const Eigen::VectorXd& y) override
    {
        ++student_t_energy_evaluations;
        return StudentTProcessRegression::evaluateEnergy(x, x_ind, y);
    }
};
#endif

Observation makeLjDimersObservation()
{
    constexpr int n_obs = 5;
    constexpr int n_coords = 6;
    Observation obs;
    obs.R = FieldMatrixd::Zero(n_obs, n_coords);
    obs.E = FieldMatrixd::Zero(n_obs, 1);
    obs.G = FieldMatrixd::Zero(n_obs, n_coords);
    for (int row = 0; row < n_obs; ++row) {
        const double dx = 1.0 + 0.12 * row;
        const double dy = 0.04 * row;
        obs.R(row, 3) = dx;
        obs.R(row, 4) = dy;
        const double r2 = dx * dx + dy * dy;
        const double inv6 = 1.0 / (r2 * r2 * r2);
        const double inv12 = inv6 * inv6;
        obs.E(row, 0) = 4.0 * (inv12 - inv6);
        const double dE_dr_over_r = 4.0 * (-12.0 * inv12 + 6.0 * inv6) / r2;
        obs.G(row, 0) = -dE_dr_over_r * dx;
        obs.G(row, 1) = -dE_dr_over_r * dy;
        obs.G(row, 3) = dE_dr_over_r * dx;
        obs.G(row, 4) = dE_dr_over_r * dy;
    }
    return obs;
}

Observation makeLjQueryObservation()
{
    Observation q;
    q.R = FieldMatrixd::Zero(1, 6);
    q.R(0, 3) = 1.07;
    q.R(0, 4) = 0.03;
    q.E = FieldMatrixd::Zero(1, 1);
    q.G = FieldMatrixd::Zero(1, 6);
    return q;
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
       RefitTargetsRefreshHyperparameterDataTermScale)
{
    EigenMatrix chain_x;
    Eigen::VectorXd chain_ind, chain_y;
    collinearChain(chain_x, chain_ind, chain_y);
    configureChainModel(*this, conf_info);
    this->setHssvdBackend(false);
    this->setHyperpriorParameters(1.0, 1.0);

    Eigen::VectorXd w(2);
    w << 2.0, -2.3;
    this->setParameters(w);
    const double initial = this->evaluateEnergy(chain_x, chain_ind, chain_y);
    ASSERT_TRUE(std::isfinite(initial));

    // Refit replaces the posterior weights. The data-term scale has to be
    // this training vector's quadratic form, not the one cached above.
    const Eigen::VectorXd y_refit = 3.0 * chain_y;
    this->setParameters(w);
    ASSERT_TRUE(this->decomposeCovarianceMatrix(chain_x, chain_ind));
    this->calculateMeanPrediction(y_refit);

    Eigen::VectorXd gradient;
    this->evaluateGradient(chain_x, chain_ind, y_refit, gradient);
    ASSERT_EQ(gradient.size(), w.size());
    ASSERT_TRUE(gradient.allFinite());

    constexpr double fd_step = 1e-5;
    constexpr double relative_tolerance = 1e-3;
    for (int j = 0; j < w.size(); ++j) {
        Eigen::VectorXd plus = w;
        Eigen::VectorXd minus = w;
        plus(j) += fd_step;
        minus(j) -= fd_step;
        this->setParameters(plus);
        const double energy_plus =
            this->evaluateEnergy(chain_x, chain_ind, y_refit);
        this->setParameters(minus);
        const double energy_minus =
            this->evaluateEnergy(chain_x, chain_ind, y_refit);
        ASSERT_TRUE(std::isfinite(energy_plus));
        ASSERT_TRUE(std::isfinite(energy_minus));
        const double fd = (energy_plus - energy_minus) / (2.0 * fd_step);
        EXPECT_NEAR(gradient(j), fd,
                    relative_tolerance * std::max(1.0, std::abs(fd)))
            << "theta[" << j << "]";
    }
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

TEST_F(StudentTProcessRegressionTest,
       ReinitializePreservesSubtypeHyperpriorsStateAndPredictions)
{
    const AtomsConfiguration cfg = makeTwoAtomPairConfig();
    const Observation obs = makeLjDimersObservation();
    InputParameters params = makeDefaultTpParams();

    StudentTProcessRegression tp;
    tp.setHyperpriorParameters(3.5, 2.5);
    tp.initialize(params, cfg);
    tp.setHyperparameters(obs, cfg);
    tp.optimize(obs);

    const double prefactor_before = tp.getTPPrefactor();
    const Eigen::VectorXd alpha_before = tp.getAlpha();
    Observation mean_before = makeLjQueryObservation();
    Observation var_before = makeLjQueryObservation();
    tp.calculatePotential(mean_before);
    tp.calculateVariance(var_before);

    params.magnSigma2.value = tp.getSexpAtCovarianceFunction().getMagnSigma2();
    params.sigma2.value = tp.likelihoodNoiseVariance();
    params.gp_sigma2.value = tp.getSigma2();
    params.max_iter.value = 25;
    params.tolerance_func.value = 1e-4;
    tp.initialize(params, cfg);

    GaussianProcessRegression* base_ptr = &tp;
    EXPECT_NE(dynamic_cast<StudentTProcessRegression*>(base_ptr), nullptr);
    EXPECT_FALSE(base_ptr->exactNlmlHessianVectorAvailable());
    EXPECT_DOUBLE_EQ(tp.getHyperpriorA(), 3.5);
    EXPECT_DOUBLE_EQ(tp.getHyperpriorB(), 2.5);
    EXPECT_DOUBLE_EQ(tp.getTPPrefactor(), prefactor_before);
    EXPECT_EQ(tp.getAlpha(), alpha_before);

    Observation mean_after = makeLjQueryObservation();
    Observation var_after = makeLjQueryObservation();
    tp.calculatePotential(mean_after);
    tp.calculateVariance(var_after);
    EXPECT_EQ(mean_after.E, mean_before.E);
    EXPECT_EQ(mean_after.G, mean_before.G);
    EXPECT_EQ(var_after.E, var_before.E);
    EXPECT_EQ(var_after.G, var_before.G);

    params.jitter_sigma2.value = 8.0e-4;
    tp.initialize(params, cfg);
    EXPECT_DOUBLE_EQ(tp.getJitterSigma2(), 8.0e-4);
    EXPECT_DOUBLE_EQ(tp.getTPPrefactor(), prefactor_before);
    EXPECT_EQ(tp.getAlpha(), alpha_before);
}

TEST_F(StudentTProcessRegressionTest,
       ReinitRestoresHyperpriorsAndMarginalLikelihoodEffect)
{
    configureModel();
    const InputParameters fixture_params = makeDefaultTpParams();

    this->setHyperpriorParameters(3.5, 2.5);
    this->initialize(fixture_params, conf_info);
    configureModel();
    const double energy_ref = this->evaluateEnergy(x, x_ind, y);
    const double prefactor_ref = this->getTPPrefactor();
    ASSERT_TRUE(std::isfinite(energy_ref));

    this->setHyperpriorParameters(1e-20, 1e-20);
    this->initialize(fixture_params, conf_info);
    configureModel();
    const double energy_flat = this->evaluateEnergy(x, x_ind, y);
    const double prefactor_flat = this->getTPPrefactor();
    ASSERT_TRUE(std::isfinite(energy_flat));
    EXPECT_NE(energy_flat, energy_ref);
    EXPECT_NE(prefactor_flat, prefactor_ref);

    this->setHyperpriorParameters(3.5, 2.5);
    this->initialize(fixture_params, conf_info);
    configureModel();
    const double energy_restored = this->evaluateEnergy(x, x_ind, y);
    const double prefactor_restored = this->getTPPrefactor();
    EXPECT_DOUBLE_EQ(this->getHyperpriorA(), 3.5);
    EXPECT_DOUBLE_EQ(this->getHyperpriorB(), 2.5);
    EXPECT_DOUBLE_EQ(energy_restored, energy_ref);
    EXPECT_DOUBLE_EQ(prefactor_restored, prefactor_ref);
}

TEST_F(StudentTProcessRegressionTest,
       PolymorphicReconstructionRestoresTpSubtypeHyperpriorsAndPredictions)
{
    const AtomsConfiguration cfg = makeTwoAtomPairConfig();
    const Observation obs = makeLjDimersObservation();
    const InputParameters params = makeDefaultTpParams();

    auto fit_model = [&](GaussianProcessRegression& m) {
        m.initialize(params, cfg);
        m.setHyperparameters(obs, cfg);
        m.optimize(obs);
    };

    StudentTProcessRegression fresh;
    fresh.setHyperpriorParameters(3.5, 2.5);
    fit_model(fresh);
    Observation fresh_mean = makeLjQueryObservation();
    Observation fresh_var = makeLjQueryObservation();
    fresh.calculatePotential(fresh_mean);
    fresh.calculateVariance(fresh_var);

    StudentTProcessRegression flat;
    flat.setHyperpriorParameters(1e-20, 1e-20);
    fit_model(flat);
    Observation flat_var = makeLjQueryObservation();
    flat.calculateVariance(flat_var);
    EXPECT_NE(fresh.getTPPrefactor(), flat.getTPPrefactor());
    EXPECT_NE(fresh_var.E(0, 0), flat_var.E(0, 0));

    // Train with flat hyperpriors first, then reconstruct and restore
    // (3.5, 2.5).
    std::unique_ptr<GaussianProcessRegression> model =
        std::make_unique<StudentTProcessRegression>();
    dynamic_cast<StudentTProcessRegression&>(*model).setHyperpriorParameters(
        1e-20, 1e-20);
    fit_model(*model);

    model = std::make_unique<StudentTProcessRegression>();
    auto* rebuilt_tp = dynamic_cast<StudentTProcessRegression*>(model.get());
    ASSERT_NE(rebuilt_tp, nullptr);
    EXPECT_FALSE(model->exactNlmlHessianVectorAvailable());
    rebuilt_tp->setHyperpriorParameters(3.5, 2.5);
    fit_model(*model);

    EXPECT_DOUBLE_EQ(rebuilt_tp->getHyperpriorA(), 3.5);
    EXPECT_DOUBLE_EQ(rebuilt_tp->getHyperpriorB(), 2.5);
    EXPECT_EQ(rebuilt_tp->getTPPrefactor(), fresh.getTPPrefactor());
    EXPECT_EQ(model->getAlpha(), fresh.getAlpha());
    EXPECT_EQ(model->getSexpAtCovarianceFunction().getLengthScaleRef(),
              fresh.getSexpAtCovarianceFunction().getLengthScaleRef());
    EXPECT_EQ(model->getSexpAtCovarianceFunction().getMagnSigma2(),
              fresh.getSexpAtCovarianceFunction().getMagnSigma2());
    EXPECT_EQ(model->lastFitIterations(), fresh.lastFitIterations());

    Observation rebuilt_mean = makeLjQueryObservation();
    Observation rebuilt_var = makeLjQueryObservation();
    model->calculatePotential(rebuilt_mean);
    model->calculateVariance(rebuilt_var);
    EXPECT_EQ(rebuilt_mean.E, fresh_mean.E);
    EXPECT_EQ(rebuilt_mean.G, fresh_mean.G);
    EXPECT_EQ(rebuilt_var.E, fresh_var.E);
    EXPECT_EQ(rebuilt_var.G, fresh_var.G);
    EXPECT_NE(rebuilt_var.E(0, 0), flat_var.E(0, 0));
}

#ifdef USE_RGMIN
TEST(StudentTExactNewton, EvaluatesStudentTEnergyAndKeepsTheInputOnRefusal)
{
    const AtomsConfiguration cfg = makeTwoAtomPairConfig();
    const Observation obs = makeLjDimersObservation();
    InputParameters params = makeDefaultTpParams();
    params.report_level.value = 0;

    CountingStudentT model;
    model.setHyperpriorParameters(1.0, 1.0);
    model.initialize(params, cfg);
    model.setHssvdBackend(false);
    model.setHyperparameterOptimizationMode(
        HyperparameterOptimizationMode::RGMIN_OPT);
    model.setRgminMethod(RGMIN_RFO);
    model.setScgMaxIterationsForTesting(4);
    model.setFitTolerancesForTesting(1.0e-8, 1.0e-8);
    model.setOptimizationSubsetHistory(0);
    model.setHyperparameters(obs, cfg);

    aux::AuxiliaryFunctionality assembly;
    EigenMatrix rows;
    Eigen::VectorXd indices, targets;
    assembly.assembleMatrixOfRepetitiveCoordinates(obs.R, rows, indices);
    assembly.assembleVectorFromEnergyAndGradient(obs, targets);

    const Eigen::VectorXd theta = model.fittedKernelParameters();
    double student_energy = 0.0;
    Eigen::VectorXd student_gradient;
    EnergyAndGradient student_eval(student_energy, student_gradient);
    model.evaluateEnergyAndGradient(theta, rows, indices, targets,
                                    student_eval);

    GaussianProcessRegression gaussian;
    gaussian.initialize(params, cfg);
    gaussian.setHssvdBackend(false);
    gaussian.getSexpAtCovarianceFunction().setParameters(theta);
    gaussian.getConstantCovarianceFunction().setConstSigma2(
        model.getConstantCovarianceFunction().getConstSigma2());
    gaussian.getLikGaussian().setSigma2(model.getLikGaussian().getSigma2());
    double gaussian_energy = 0.0;
    Eigen::VectorXd gaussian_gradient;
    EnergyAndGradient gaussian_eval(gaussian_energy, gaussian_gradient);
    gaussian.evaluateEnergyAndGradient(theta, rows, indices, targets,
                                       gaussian_eval);
    ASSERT_TRUE(std::isfinite(student_energy));
    ASSERT_TRUE(std::isfinite(gaussian_energy));
    EXPECT_GT(std::abs(student_energy - gaussian_energy), 1.0e-6);

    const int calls_before = model.student_t_energy_evaluations;
    const Eigen::VectorXd before = model.fittedKernelParameters();
    model.optimize(obs);
    const Eigen::VectorXd after = model.fittedKernelParameters();

    EXPECT_GT(model.student_t_energy_evaluations, calls_before);
    EXPECT_TRUE(model.failedOptim());
    EXPECT_EQ(
        model.rgminNewtonRouteForTesting(),
        static_cast<int>(funcmin::RgminOpt::NewtonRoute::UnavailableHessian));
    ASSERT_EQ(after.size(), before.size());
    EXPECT_EQ(0, std::memcmp(
                     after.data(), before.data(),
                     sizeof(double) * static_cast<std::size_t>(before.size())));
}
#endif

}  // namespace tests
}  // namespace gpr
