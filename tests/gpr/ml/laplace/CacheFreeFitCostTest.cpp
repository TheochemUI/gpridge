// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Property test: pin the training-hyperposterior lifecycle. Laplace-INLA
// prediction builds a CCD posterior representation for one fixed training
// state, then reuses that representation across query predictions. Changing
// the training targets must rebuild the representation and change the
// prediction.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <ctime>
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
    Observation obs_train;
    Eigen::VectorXd w;
    Eigen::VectorXd y;
    EigenMatrix x;
    Eigen::VectorXd x_ind;
};

// Same training fixture as SCGTest -- 14 stacked (E, G) targets at
// p = 3 hyperparameters, taken from tests/reference/gpr/ml/InputX1.dat.
// Captures a well-conditioned post-SCG-converged state where LAPLACE +
// SVGD predicts have a meaningful (non-degenerate) cost.
void setupCacheFreeFixture(CacheFreeFixture& data, const int n_train_images = 2)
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

    data.obs_train.R.resize(n_train_images, 6);
    data.obs_train.E.resize(1, n_train_images);
    data.obs_train.G.resize(n_train_images, 6);
    for (int image = 0; image < n_train_images; ++image) {
        const int src = image % 2;
        data.obs_train.R.row(image) = data.x.row(src);
        data.obs_train.R(image, 5) += 1.0e-4 * static_cast<double>(image);
        data.obs_train.E(0, image) =
            data.y(src) + 1.0e-5 * static_cast<double>(image);
        for (int dim = 0; dim < 6; ++dim) {
            data.obs_train.G(image, dim) =
                data.y(2 + 2 * dim + src) +
                1.0e-5 * static_cast<double>((image + 1) * (dim + 1));
        }
    }
    data.model.updateModelWithFullData(data.obs_train);
}

// Processor time of this process. The property is the work of a call, and on
// a busy machine a wall clock also counts the work of the other processes.
double processorSeconds()
{
    return static_cast<double>(std::clock()) /
           static_cast<double>(CLOCKS_PER_SEC);
}

}  // namespace

class CacheFreeFitCostTest : public ::testing::Test { };

TEST_F(CacheFreeFitCostTest,
       LaplacePredictReusesTrainingPosteriorAcrossRepeatedCalls)
{
    constexpr int N_CALLS = 4;
    CacheFreeFixture data;
    setupCacheFreeFixture(data, 30);

    Observation img_template;
    img_template.R = data.x.topRows(3);

    std::vector<double> costs;
    costs.reserve(N_CALLS);
    Observation img_first;
    for (int i = 0; i < N_CALLS; ++i) {
        Observation img = img_template;
        const double before = processorSeconds();
        data.model.calculatePotentialLaplace(img);
        costs.push_back(processorSeconds() - before);
        if (i == 0) img_first = img;

        for (Eigen::Index e = 0; e < img.E.size(); ++e) {
            ASSERT_TRUE(std::isfinite(img.E(e)))
                << "LAPLACE call " << i << " produced non-finite E(" << e
                << ").";
        }
        if (i > 0) {
            for (Eigen::Index e = 0; e < img.E.size(); ++e) {
                EXPECT_NEAR(img.E(e), img_first.E(e), 1e-9)
                    << "LAPLACE call " << i << " disagrees with call 0 at E("
                    << e << ")";
            }
        }
    }

    double mean_rest = 0.0;
    for (int i = 1; i < N_CALLS; ++i)
        mean_rest += costs[i];
    mean_rest /= (N_CALLS - 1);
    const double ratio = mean_rest / costs[0];
    EXPECT_LT(ratio, 0.75)
        << "LAPLACE cost ratio " << ratio
        << " >= 0.75 -- repeated predictions are rebuilding the training "
           "hyperposterior. Processor time of the calls (s): "
        << costs[0] << " " << costs[1] << " ... " << costs[N_CALLS - 1];
}

TEST_F(CacheFreeFitCostTest, LaplacePredictRebuildsWhenTrainingTargetsChange)
{
    CacheFreeFixture data;
    setupCacheFreeFixture(data);

    Observation query;
    query.R = data.x.topRows(3);

    Observation baseline = query;
    data.model.calculatePotentialLaplace(baseline);

    Observation repeated = query;
    data.model.calculatePotentialLaplace(repeated);
    ASSERT_TRUE(baseline.E.isApprox(repeated.E, 1e-9));

    Observation shifted_train = data.obs_train;
    shifted_train.E.array() += 0.02;
    data.model.updateModelWithFullData(shifted_train);

    Observation shifted = query;
    data.model.calculatePotentialLaplace(shifted);
    ASSERT_EQ(shifted.E.size(), baseline.E.size());
    EXPECT_FALSE(shifted.E.isApprox(baseline.E, 1e-10))
        << "LAPLACE prediction stayed identical after training targets "
           "changed.";
}

TEST_F(CacheFreeFitCostTest, SVGDPredictCostStaysFlatAcrossRepeatedCalls)
{
    // The flat-cost property: a hidden cross-call particle cache makes
    // every call after the first much cheaper (ratio << 1), and a
    // per-call cost regression makes them much dearer (ratio >> 1).
    // A single round's ratio divides by ONE first call, which cold caches
    // and page faults perturb, so the measurement runs fresh rounds and
    // the MEDIAN round ratio carries the assertion.
    constexpr int N_CALLS = 8;
    constexpr int N_ROUNDS = 3;
    std::vector<double> round_ratios;
    round_ratios.reserve(N_ROUNDS);

    for (int round = 0; round < N_ROUNDS; ++round) {
        CacheFreeFixture data;
        setupCacheFreeFixture(data);
        data.model.setUncertaintyMode(UncertaintyMode::SVGD);

        Observation img_template;
        img_template.R = data.x.topRows(3);

        std::vector<double> costs;
        costs.reserve(N_CALLS);
        Observation img_first;
        for (int i = 0; i < N_CALLS; ++i) {
            Observation img = img_template;
            const double before = processorSeconds();
            data.model.calculatePotentialSVGD(img);
            costs.push_back(processorSeconds() - before);
            if (i == 0) img_first = img;

            for (Eigen::Index e = 0; e < img.E.size(); ++e) {
                ASSERT_TRUE(std::isfinite(img.E(e)))
                    << "SVGD call " << i << " produced non-finite E(" << e
                    << ").";
            }
            // SVGD has a stochastic-ish particle init via CCD; the CCD
            // pattern is deterministic, so successive calls on a frozen
            // training state should produce the same particles and the
            // same prediction. A cache that froze particles across
            // calls gives the same answer too -- the cost check below is
            // the discriminator.
            if (i > 0) {
                for (Eigen::Index e = 0; e < img.E.size(); ++e) {
                    EXPECT_NEAR(img.E(e), img_first.E(e), 1e-9)
                        << "SVGD call " << i << " disagrees with call 0 at E("
                        << e << ")";
                }
            }
        }

        std::vector<double> rest(costs.begin() + 1, costs.end());
        std::nth_element(rest.begin(), rest.begin() + rest.size() / 2,
                         rest.end());
        const double median_rest = rest[rest.size() / 2];
        round_ratios.push_back(median_rest / costs[0]);
    }

    std::nth_element(round_ratios.begin(),
                     round_ratios.begin() + round_ratios.size() / 2,
                     round_ratios.end());
    const double ratio = round_ratios[round_ratios.size() / 2];
    EXPECT_GE(ratio, 0.5)
        << "SVGD median cost ratio " << ratio
        << " < 0.5 -- a hidden particle cache appears active.";
    EXPECT_LE(ratio, 1.5)
        << "SVGD median cost ratio " << ratio
        << " > 1.5 -- per-call cost is regressing dramatically across calls.";
}

}  // namespace tests
}  // namespace gpr
