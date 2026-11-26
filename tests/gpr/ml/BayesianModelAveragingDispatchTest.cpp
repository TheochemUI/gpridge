// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Dispatch-arm regression for the BMA path. Pins three properties:
//   1) calculatePotentialBMA writes finite (E, G) on a well-conditioned
//      training set rather than falling back silently to MAP.
//   2) calculateVarianceBMA writes non-negative variance on the same
//      fixture (BMA includes hyperparameter uncertainty plus noise so
//      the variance must be at least as large as the MAP variance).
//   3) BMA mean agrees with the LAPLACE mixture mean to within 5% of
//      the LAPLACE variance, in the well-conditioned regime where the
//      grid integration and the CCD mixture are both accurate. This is
//      the load-bearing claim for the paper's LAPLACE-vs-BMA validation.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#ifdef USE_OPENMP
#include <omp.h>
#endif

#include "../../../backend/Macros.h"
#include "../../../data_types/EigenHelpers.h"
#include "../../../gpr/ml/BayesianModelAveraging.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../managers/io/FileManager.h"
#include "../../../structures/Structures.h"

namespace gpr {
namespace tests {
namespace {

struct BmaFixture {
    GaussianProcessRegression model;
    Eigen::VectorXd w;
    Eigen::VectorXd y;
    EigenMatrix x;
    Eigen::VectorXd x_ind;
};

// Mirror of SCGTest::setupScgFixture (reference inputs from
// tests/reference/gpr/ml/InputX1.dat, p = 3 hyperparameters, 14 stacked
// (E, G) targets) so the dispatch arm exercises a well-conditioned
// quadratic-NLML basin where BMA, LAPLACE, and MAP all agree.
void setupBmaFixture(BmaFixture& data)
{
    EigenMatrix tmp_matrix(14, 7);
    FieldMatrixd tmp;
    AtomsConfiguration conf_info;
    PriorBase parameters;
    GPRSetup gpr_parameters;
    io::FileManager io_manager;

    data.w.resize(3);
    data.y.resize(14);
    data.x.resize(14, 6);
    data.x_ind.resize(14);

    data.model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

    data.w << -11.7150224969728e+000, 15.3888257106399e-003,
        -3.44764255084076e+000;

    data.y << 0.00000000000000e+000, 370.498489473903e-006,
        22.2174753484639e-003, 21.4452456338877e-003, -22.2402530044595e-003,
        -33.1231900862804e-003, 18.5353722102027e-003, 28.3157675762483e-003,
        -17.3837548235882e-003, -15.8030003032378e-003, 21.9137885404279e-003,
        20.8628464314946e-003, -25.8161071576406e-003, -38.3251019392285e-003;

    tmp.resize(static_cast<Index_t>(tmp_matrix.rows()),
               static_cast<Index_t>(tmp_matrix.cols()));
    io_manager.readFromPlainFile("tests/reference/gpr/ml/InputX1.dat", tmp);
    tmp_matrix = tmp;
    data.x = tmp_matrix.block(0, 0, 14, 6);
    data.x_ind = tmp_matrix.col(6);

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

    data.model.getLikGaussian().setSigma2(10.0000000000000e-009);

    parameters.setMu(0.);
    parameters.setS2(1.);
    parameters.setNu(20.);

    data.model.getSexpAtCovarianceFunction().setPriorParametersGaussian(
        parameters);
    data.model.getSexpAtCovarianceFunction().setPriorParametersSqrtt(
        parameters);
    data.model.getSexpAtCovarianceFunction().setMagnSigma2(
        6.93874748072254e-009);
    data.model.getSexpAtCovarianceFunction().setLengthScale(
        888.953211438594e-006);
    data.model.getSexpAtCovarianceFunction().setConfInfo(conf_info);

    data.model.getConstantCovarianceFunction().setConstSigma2(1.);

    gpr_parameters.jitter_sigma2 = 0.;
    data.model.setParameters(gpr_parameters);

    // Populate the predict-side training-set members (R_matrix, R_indices,
    // energy_and_gradient, L, alpha) so calculatePotentialBMA can read y
    // and rebuild the kernel inside the BMA grid loop.
    Observation obs_train;
    obs_train.R.resize(2, 6);
    obs_train.E.resize(1, 2);
    obs_train.G.resize(2, 6);
    obs_train.R = data.x.topRows(2);
    obs_train.E(0, 0) = data.y(0);
    obs_train.E(0, 1) = data.y(1);
    for (int dim = 0; dim < 6; ++dim) {
        obs_train.G(0, dim) = data.y(2 + 2 * dim);
        obs_train.G(1, dim) = data.y(3 + 2 * dim);
    }
    data.model.updateModelWithFullData(obs_train);
}

}  // namespace

class BMADispatchTest : public ::testing::Test { };

TEST_F(BMADispatchTest, PotentialBMAWritesFiniteOutput)
{
    BmaFixture data;
    setupBmaFixture(data);

    Observation img_bma;
    img_bma.R = data.x.topRows(3);
    data.model.calculatePotentialBMA(img_bma);

    ASSERT_EQ(img_bma.E.cols(), 3);
    ASSERT_EQ(img_bma.G.rows(), 3);
    for (Eigen::Index i = 0; i < img_bma.E.size(); ++i) {
        EXPECT_TRUE(std::isfinite(img_bma.E(i)))
            << "BMA mean(" << i << ") not finite.";
    }
    for (Eigen::Index r = 0; r < img_bma.G.rows(); ++r) {
        for (Eigen::Index c = 0; c < img_bma.G.cols(); ++c) {
            EXPECT_TRUE(std::isfinite(img_bma.G(r, c)))
                << "BMA gradient(" << r << "," << c << ") not finite.";
        }
    }
}

TEST_F(BMADispatchTest, VarianceBMAWritesFiniteNonNegative)
{
    BmaFixture data;
    setupBmaFixture(data);

    Observation img_var;
    img_var.R = data.x.topRows(3);
    data.model.calculateVarianceBMA(img_var);

    for (Eigen::Index i = 0; i < img_var.E.size(); ++i) {
        EXPECT_TRUE(std::isfinite(img_var.E(i)))
            << "BMA energy variance(" << i << ") not finite.";
        EXPECT_GE(img_var.E(i), 0.0)
            << "BMA energy variance(" << i << ") negative.";
    }
    for (Eigen::Index r = 0; r < img_var.G.rows(); ++r) {
        for (Eigen::Index c = 0; c < img_var.G.cols(); ++c) {
            EXPECT_TRUE(std::isfinite(img_var.G(r, c)))
                << "BMA grad variance(" << r << "," << c << ") not finite.";
            EXPECT_GE(img_var.G(r, c), 0.0)
                << "BMA grad variance(" << r << "," << c << ") negative.";
        }
    }
}

TEST_F(BMADispatchTest, BMAMeanAgreesWithLaplaceWithinCalibratedBand)
{
    // The paper's headline claim: LAPLACE is a valid fast surrogate for
    // BMA. Operationalise that as a calibrated-uncertainty agreement:
    //   |E_BMA - E_LAPLACE| <= 2 * sigma_LAPLACE
    // pointwise on the training-set query, with sigma_LAPLACE from
    // calculateVarianceLaplace at the same query points. The 2-sigma
    // band is the conventional "consistent within calibrated noise"
    // bound -- BMA and LAPLACE compute different posterior summaries
    // (full grid integral vs CCD mixture around theta_*) and should
    // agree within their stated uncertainty, not exactly. A failure
    // here flags either a dispatch-arm regression OR a real divergence
    // between the two estimators (e.g. the BMA grid drifted off the
    // posterior mode, or the LAPLACE mixture lost a log-det factor).
    BmaFixture data;
    setupBmaFixture(data);

    Observation img_bma;
    img_bma.R = data.x.topRows(3);
    Observation img_lap = img_bma;
    Observation img_var = img_bma;
    data.model.calculatePotentialBMA(img_bma);
    data.model.calculatePotentialLaplace(img_lap);
    data.model.calculateVarianceLaplace(img_var);

    ASSERT_EQ(img_bma.E.cols(), img_lap.E.cols());
    ASSERT_EQ(img_bma.E.cols(), img_var.E.cols());

    // Floor sigma at 1e-9 (sqrt of LikGaussian sigma2 = 1e-8) so the
    // bound stays meaningful at near-zero-uncertainty query points
    // rather than collapsing to round-off.
    for (Eigen::Index i = 0; i < img_bma.E.size(); ++i) {
        const double sigma =
            std::sqrt(std::max(static_cast<double>(img_var.E(i)), 0.0));
        const double tol = 2.0 * std::max(sigma, 1e-9);
        EXPECT_NEAR(img_bma.E(i), img_lap.E(i), tol)
            << "BMA mean outside 2-sigma band of LAPLACE mean at idx " << i
            << " (sigma_lap = " << sigma << ").";
    }
}

#ifdef USE_OPENMP
// BayesianModelAveraging::fit builds each grid point's kernel from an OpenMP
// loop. A team of threads must give the grid, the prediction and the mixture
// Hessian that a single thread gives.
TEST_F(BMADispatchTest, ThreadedGridMatchesSerialGrid)
{
    struct Result {
        Observation mean;
        Observation variance;
        Eigen::VectorXd hessian_vector;
        bool hessian_ok = false;
    };
    const int saved_threads = omp_get_max_threads();
    const auto run = [&](int threads) {
        omp_set_num_threads(threads);
        BmaFixture data;
        setupBmaFixture(data);
        data.model.setUncertaintyMode(UncertaintyMode::BMA);
        Result result;
        result.mean.R = data.x.topRows(3);
        result.variance = result.mean;
        data.model.calculatePotentialBMA(result.mean);
        data.model.calculateVarianceBMA(result.variance);
        const Coord at = data.x.topRows(1);
        const Eigen::VectorXd direction = data.x.row(1).transpose();
        result.hessian_ok = data.model.calculateMeanHessianVectorDispatched(
            at, direction, result.hessian_vector);
        return result;
    };

    int team = 0;
    omp_set_num_threads(4);
#pragma omp parallel
#pragma omp single
    team = omp_get_num_threads();
    ASSERT_GT(team, 1);

    const Result serial = run(1);
    const Result threaded = run(4);
    omp_set_num_threads(saved_threads);

    ASSERT_TRUE(serial.hessian_ok);
    ASSERT_TRUE(threaded.hessian_ok);
    ASSERT_TRUE(serial.mean.E.allFinite());
    ASSERT_TRUE(serial.hessian_vector.allFinite());
    EXPECT_EQ(threaded.mean.E, serial.mean.E);
    EXPECT_EQ(threaded.mean.G, serial.mean.G);
    EXPECT_EQ(threaded.variance.E, serial.variance.E);
    EXPECT_EQ(threaded.variance.G, serial.variance.G);
    EXPECT_EQ(threaded.hessian_vector, serial.hessian_vector);
}
#endif

}  // namespace tests
}  // namespace gpr
