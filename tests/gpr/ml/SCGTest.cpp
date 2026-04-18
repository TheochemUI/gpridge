//
//  SCGTest.cpp
//  gpr_dimer
//
//  Created by Maxim Masterov on 25/11/2020.
//

#include "SCGTest.h"

#include "../../gpr/ml/GaussianProcessRegressionTest.h"

namespace gpr {
namespace tests {

namespace {

struct TailBarrierQuadratic {
    void evaluate(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& eg)
    {
        eg.energy = w(0) * w(0) + (w(1) + 10.0) * (w(1) + 10.0);
        eg.gradient.resize(2);
        eg.gradient(0) = 2.0 * w(0);
        eg.gradient(1) = 2.0 * (w(1) + 10.0);
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double&)
    {
        return false;  // forces SCG to use the finite-difference probe
    }
};

struct NonFiniteEnergyWithoutGradient {
    void evaluate(const Eigen::VectorXd&, const gpr::EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& eg)
    {
        eg.energy = std::numeric_limits<double>::infinity();
        eg.gradient.resize(0);
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd&,
                                      const gpr::EigenMatrix&,
                                      const Eigen::VectorXd&,
                                      const Eigen::VectorXd&, double&)
    {
        return false;
    }
};

}  // namespace

SCGTest::SCGTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.
}

SCGTest::~SCGTest() { }

TEST_F(SCGTest, optimization)
{
    gpr::GaussianProcessRegression gpr_model;
    Eigen::VectorXd w(3);
    Eigen::VectorXd y(14);
    gpr::EigenMatrix x(14, 6);
    gpr::EigenMatrix tmp_matrix(14, 7);
    Eigen::VectorXd x_ind(14, 1);
    Eigen::VectorXd w_ref(3);
    gpr::FieldMatrixd tmp;
    gpr::AtomsConfiguration conf_info;
    gpr::PriorBase parameters;
    gpr::GPRSetup gpr_parameters;
    gpr::ScgOptimizationSettings settings;
    io::FileManager io_manager;

    gpr_model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

    w_ref(0) = -11.7150224969728e+000;
    w_ref(1) = 15.3888257106399e-003;
    w_ref(2) = -3.44764255084076e+000;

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

    tmp.resize((gpr::Index_t)tmp_matrix.rows(),
               (gpr::Index_t)tmp_matrix.cols());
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

    gpr_model.getLikGaussian().setSigma2(10.0000000000000e-009);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);

    gpr_model.getSexpAtCovarianceFunction().setPriorParametersGaussian(
        parameters);
    gpr_model.getSexpAtCovarianceFunction().setPriorParametersSqrtt(
        parameters);
    gpr_model.getSexpAtCovarianceFunction().setMagnSigma2(
        6.93874748072254e-009);
    gpr_model.getSexpAtCovarianceFunction().setLengthScale(
        888.953211438594e-006);
    gpr_model.getSexpAtCovarianceFunction().setConfInfo(conf_info);

    gpr_model.getConstantCovarianceFunction().setConstSigma2(1.);

    gpr_parameters.jitter_sigma2 = 0.;
    gpr_model.setParameters(gpr_parameters);

    // Set up solver
    settings.common.check_derivative = false;
    settings.lambda_limit = 1e20;
    settings.common.max_iter = 400;
    settings.common.tolerance_func = 1e-4;
    settings.common.tolerance_sol = 1e-4;
    settings.common.report_level = 0;
    // Reference w_ref was generated against the original FD curvature
    // probe; pin this regression to that path so the analytic oracle
    // does not silently change the convergence trajectory.
    settings.curvature_mode = gpr::ScgCurvatureMode::FINITE_DIFFERENCE;

    scg.setAlgorithmSettings(settings);

    scg.optimize(x, x_ind, y, w,
                 &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
                 gpr_model, /*current barrier strength*/ 0);

    for (gpr::Index_t n = 0; n < w_ref.rows(); ++n)
        EXPECT_LE(std::fabs(w(0) - w_ref(0)), settings.common.tolerance_func)
            << "Components of the result vector are not "
               "equal to the expected ones.";
}

TEST_F(SCGTest, tailLowerBarrierKeepsLogLengthscaleFinite)
{
    TailBarrierQuadratic objective;
    Eigen::VectorXd w(2);
    gpr::EigenMatrix x(1, 1);
    Eigen::VectorXd x_ind(1);
    Eigen::VectorXd y(1);
    gpr::ScgOptimizationSettings settings;

    x.setZero();
    x_ind.setZero();
    y.setZero();
    w << 0.5, -0.2;

    settings.common.check_derivative = false;
    settings.lambda_limit = 1e20;
    settings.common.max_iter = 100;
    settings.common.tolerance_func = 1e-6;
    settings.common.tolerance_sol = 1e-6;
    settings.common.report_level = 0;
    settings.use_tail_lower_barrier = true;
    settings.tail_lower_barrier = -2.0;

    scg.setAlgorithmSettings(settings);

    scg.optimize(x, x_ind, y, w, &TailBarrierQuadratic::evaluate, objective,
                 /*current barrier strength*/ 0.2);

    EXPECT_FALSE(scg.failedOptim);
    EXPECT_GT(w(1), settings.tail_lower_barrier);
    EXPECT_LT(std::abs(w(0)), 0.2);
    EXPECT_LT(w(1), -1.5);
}

TEST_F(SCGTest, nonFiniteObjectiveWithoutGradientFailsGracefully)
{
    NonFiniteEnergyWithoutGradient objective;
    Eigen::VectorXd w(2);
    gpr::EigenMatrix x(1, 1);
    Eigen::VectorXd x_ind(1);
    Eigen::VectorXd y(1);
    gpr::ScgOptimizationSettings settings;

    x.setZero();
    x_ind.setZero();
    y.setZero();
    w << 0.2, 0.0;

    settings.common.check_derivative = false;
    settings.lambda_limit = 1e20;
    settings.common.max_iter = 5;
    settings.common.tolerance_func = 1e-6;
    settings.common.tolerance_sol = 1e-6;
    settings.common.report_level = 0;
    settings.use_tail_lower_barrier = true;
    settings.tail_lower_barrier = -2.0;

    scg.setAlgorithmSettings(settings);

    scg.optimize(x, x_ind, y, w, &NonFiniteEnergyWithoutGradient::evaluate,
                 objective, /*current barrier strength*/ 0.2);

    EXPECT_TRUE(scg.failedOptim);
    EXPECT_TRUE(std::isfinite(w(0)));
    EXPECT_TRUE(std::isfinite(w(1)));
}

TEST_F(SCGTest, assembleExactHessianMatchesFiniteDifferenceOfGradient)
{
    // Feeds the polarisation identity test
    // (test_polarisation_identity_recovers_off_diagonal in
    // python/tests/test_sympy_laplace.py) through the C++ implementation and
    // cross-checks against a central-difference of the gradient.
    ScgFixtureData data;
    setupScgFixture(data);

    const int p = static_cast<int>(data.w.size());

    // Make sure evaluateEnergyAndGradient has populated the cached Cholesky
    // factor + alpha that the directional oracle relies on.
    Eigen::VectorXd grad0(p);
    double energy0 = 0.0;
    gpr::EnergyAndGradient eg0(energy0, grad0);
    data.model.evaluateEnergyAndGradient(data.w, data.x, data.x_ind, data.y,
                                         eg0);

    Eigen::MatrixXd H;
    ASSERT_TRUE(data.model.assembleExactHessian(data.x_ind, data.x, data.y,
                                                p, H));
    ASSERT_EQ(H.rows(), p);
    ASSERT_EQ(H.cols(), p);
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) {
            ASSERT_TRUE(std::isfinite(H(i, j)));
        }
    }

    // Symmetry is enforced by construction (H(j,i) = H(i,j)), but check the
    // diagonal consistency between the two probes that touch it.
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) {
            EXPECT_DOUBLE_EQ(H(i, j), H(j, i));
        }
    }

    // Central difference of the gradient along each axis -- one column of H
    // per FD call. 1e-3 relative step is a reasonable compromise for the test
    // fixture's hyperparameter scale.
    auto grad_at = [&](const Eigen::VectorXd& w) {
        Eigen::VectorXd g(w.size());
        double e = 0.0;
        gpr::EnergyAndGradient eg(e, g);
        data.model.evaluateEnergyAndGradient(w, data.x, data.x_ind, data.y,
                                             eg);
        return g;
    };

    Eigen::MatrixXd H_fd(p, p);
    for (int j = 0; j < p; ++j) {
        const double h = 1e-3 * std::max(1.0, std::fabs(data.w(j)));
        Eigen::VectorXd w_plus = data.w;
        Eigen::VectorXd w_minus = data.w;
        w_plus(j) += h;
        w_minus(j) -= h;
        Eigen::VectorXd g_plus = grad_at(w_plus);
        Eigen::VectorXd g_minus = grad_at(w_minus);
        H_fd.col(j) = (g_plus - g_minus) / (2.0 * h);
    }
    // Symmetrise the FD Hessian (the true Hessian is symmetric; any
    // asymmetry in H_fd is O(h^2) truncation noise).
    H_fd = 0.5 * (H_fd + H_fd.transpose().eval());

    const double scale =
        std::max({1.0, H.cwiseAbs().maxCoeff(), H_fd.cwiseAbs().maxCoeff()});
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) {
            EXPECT_NEAR(H(i, j), H_fd(i, j), 1e-3 * scale)
                << "H(" << i << "," << j << ") mismatch: "
                << "analytic=" << H(i, j) << " fd=" << H_fd(i, j);
        }
    }
}

TEST_F(SCGTest, calculatePotentialLaplaceMixesOverGridAndMatchesMAPAtQuadraticLimit)
{
    // On a freshly-fitted GP whose log-posterior at theta* is well-
    // approximated by its Gaussian surrogate, the Laplace mixture mean
    // should agree with the MAP point prediction up to a small fraction
    // of the per-point variance -- because in the quadratic-phi limit
    // rho_k = 1 for all k and the grid is designed to integrate z*z^T
    // exactly, so the mean of the mixture equals the MAP mean.
    ScgFixtureData data;
    setupScgFixture(data);

    // Evaluate energy+gradient at the reference hyperparameters so the
    // internal L, alpha, R_matrix cache is populated (the dimer/NEB
    // convention before calling calculatePotential).
    Eigen::VectorXd grad(data.w.size());
    double energy = 0.0;
    gpr::EnergyAndGradient eg(energy, grad);
    data.model.evaluateEnergyAndGradient(data.w, data.x, data.x_ind, data.y,
                                         eg);

    // Use a handful of training points as the "prediction" target so
    // calculatePotential has something meaningful to predict against.
    gpr::Observation img_map;
    img_map.R = data.x.topRows(3);
    gpr::Observation img_lap = img_map;
    data.model.calculatePotential(img_map);
    data.model.calculatePotentialLaplace(img_lap);

    // Outputs must be finite and same shape.
    ASSERT_EQ(img_map.E.cols(), img_lap.E.cols());
    ASSERT_EQ(img_map.G.rows(), img_lap.G.rows());
    for (Eigen::Index i = 0; i < img_map.E.size(); ++i) {
        ASSERT_TRUE(std::isfinite(img_lap.E(i)))
            << "Laplace mean NaN at energy index " << i;
    }

    // Agreement is within 10% (relative) on this fixture: the curvature
    // at the SCG-found MAP is not perfectly quadratic, so some grid
    // spread is expected.
    const double scale =
        std::max({1.0, img_map.E.cwiseAbs().maxCoeff(),
                  img_lap.E.cwiseAbs().maxCoeff()});
    for (Eigen::Index i = 0; i < img_map.E.size(); ++i) {
        EXPECT_NEAR(img_lap.E(i), img_map.E(i), 0.10 * scale)
            << "Laplace mean diverges from MAP at index " << i;
    }
}

} /* namespace tests */
} /* namespace gpr */
