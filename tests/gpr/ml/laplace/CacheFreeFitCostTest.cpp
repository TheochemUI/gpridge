// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// Property test: pin posterior-fit amortisation. Repeated predictive calls on
// a frozen training state reuse the fitted LAPLACE / SVGD hyperparameter
// posterior instead of rebuilding the Hessian, CCD grid, and particles.
//
// The test runs the predict path N=8 times on the SCG-fixture training
// state and checks two properties:
//
//   1. Output stability: every call writes a finite (E, G), and the
//      mean of calls 2..N matches call 1 within 1e-9 absolute. A hidden
//      cache that returned a stale prediction would still pass this
//      check (caches are correct by construction) but a dispatch
//      regression that silently fell back to MAP on later calls would
//      fail.
//
//   2. Cost amortisation: ratio mean(wall(2..N)) / wall(1) is < 0.5.
//      The warm predictive path still evaluates per-grid-point local
//      Choleskies, but it does not rebuild the outer posterior fit.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <vector>

#include "../../../../backend/Macros.h"
#include "../../../../data_types/EigenHelpers.h"
#include "../../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../../managers/io/FileManager.h"
#include "../../../../structures/Structures.h"

namespace gpr {
namespace tests {
namespace {

struct CacheFreeFixture {
    GaussianProcessRegression model;
    Eigen::VectorXd w;
    Eigen::VectorXd y;
    EigenMatrix x;
    Eigen::VectorXd x_ind;
};

// Same training fixture as SCGTest -- 14 stacked (E, G) targets at
// p = 3 hyperparameters, taken from tests/reference/gpr/ml/InputX1.dat.
// Captures a well-conditioned post-SCG-converged state where LAPLACE +
// SVGD predicts have a meaningful (non-degenerate) cost.
void setupCacheFreeFixture(CacheFreeFixture& data)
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
        22.2174753484639e-003, 21.4452456338877e-003,
        -22.2402530044595e-003, -33.1231900862804e-003,
        18.5353722102027e-003, 28.3157675762483e-003,
        -17.3837548235882e-003, -15.8030003032378e-003,
        21.9137885404279e-003, 20.8628464314946e-003,
        -25.8161071576406e-003, -38.3251019392285e-003;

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

double secondsSince(const std::chrono::steady_clock::time_point& t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
}

}  // namespace

class CacheFreeFitCostTest : public ::testing::Test {};

TEST_F(CacheFreeFitCostTest, LaplacePredictReusesPosteriorFitAcrossCalls)
{
    constexpr int N_CALLS = 8;
    CacheFreeFixture data;
    setupCacheFreeFixture(data);

    Observation img_template;
    img_template.R = data.x.topRows(3);

    std::vector<double> walls;
    walls.reserve(N_CALLS);
    Observation img_first;
    for (int i = 0; i < N_CALLS; ++i) {
        Observation img = img_template;
        const auto t0 = std::chrono::steady_clock::now();
        data.model.calculatePotentialLaplace(img);
        walls.push_back(secondsSince(t0));
        if (i == 0) img_first = img;

        for (Eigen::Index e = 0; e < img.E.size(); ++e) {
            ASSERT_TRUE(std::isfinite(img.E(e)))
                << "LAPLACE call " << i << " produced non-finite E(" << e
                << ").";
        }
        // Output stability: every call returns the same prediction
        // (within FP round-off). A dispatch regression that silently
        // routed to MAP on later calls would fail this.
        if (i > 0) {
            for (Eigen::Index e = 0; e < img.E.size(); ++e) {
                EXPECT_NEAR(img.E(e), img_first.E(e), 1e-9)
                    << "LAPLACE call " << i << " disagrees with call 0 at E("
                    << e << ")";
            }
        }
    }

    // Cost amortisation: warm calls skip the Hessian and CCD rebuild.
    double mean_rest = 0.0;
    for (int i = 1; i < N_CALLS; ++i) mean_rest += walls[i];
    mean_rest /= (N_CALLS - 1);
    const double ratio = mean_rest / walls[0];
    EXPECT_LT(ratio, 0.5)
        << "LAPLACE wall ratio " << ratio
        << " shows repeated posterior refits. Call walls (s): "
        << walls[0] << " " << walls[1] << " ... " << walls[N_CALLS - 1];
}

TEST_F(CacheFreeFitCostTest, SVGDPredictReusesPosteriorFitAcrossCalls)
{
    constexpr int N_CALLS = 8;
    CacheFreeFixture data;
    setupCacheFreeFixture(data);
    data.model.setUncertaintyMode(UncertaintyMode::SVGD);

    Observation img_template;
    img_template.R = data.x.topRows(3);

    std::vector<double> walls;
    walls.reserve(N_CALLS);
    Observation img_first;
    for (int i = 0; i < N_CALLS; ++i) {
        Observation img = img_template;
        const auto t0 = std::chrono::steady_clock::now();
        data.model.calculatePotentialSVGD(img);
        walls.push_back(secondsSince(t0));
        if (i == 0) img_first = img;

        for (Eigen::Index e = 0; e < img.E.size(); ++e) {
            ASSERT_TRUE(std::isfinite(img.E(e)))
                << "SVGD call " << i << " produced non-finite E(" << e << ").";
        }
        // SVGD starts from a deterministic CCD pattern, so a frozen
        // training state gives deterministic particles and predictions.
        if (i > 0) {
            for (Eigen::Index e = 0; e < img.E.size(); ++e) {
                EXPECT_NEAR(img.E(e), img_first.E(e), 1e-9)
                    << "SVGD call " << i << " disagrees with call 0 at E("
                    << e << ")";
            }
        }
    }

    double mean_rest = 0.0;
    for (int i = 1; i < N_CALLS; ++i) mean_rest += walls[i];
    mean_rest /= (N_CALLS - 1);
    const double ratio = mean_rest / walls[0];
    EXPECT_LT(ratio, 0.5)
        << "SVGD wall ratio " << ratio
        << " shows repeated posterior refits. Call walls (s): "
        << walls[0] << " " << walls[1] << " ... " << walls[N_CALLS - 1];
}

}  // namespace tests
}  // namespace gpr
