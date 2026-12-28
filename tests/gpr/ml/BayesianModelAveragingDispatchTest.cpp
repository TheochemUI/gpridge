// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Dispatch-arm regression for the BMA path. Pins three properties:
//   1) calculatePotentialBMA writes finite (E, G) on a well-conditioned
//      training set rather than falling back silently to MAP.
//   2) calculateVarianceBMA writes finite, non-negative variance on the
//      same fixture. Under the predictive convention each grid model's
//      query prior includes that model's grid noise once, plus the extra
//      noise of a query row that matches a robust or virtual geometry.
//      Under latent the prior is the kernel diagonal and both noises are
//      left out. MAP adds that same extra noise through the likelihood
//      diagonal, on top of its own likelihood variance.
//   3) BMA mean agrees with the LAPLACE mixture mean to within 5% of
//      the LAPLACE variance, in the well-conditioned regime where the
//      grid integration and the CCD mixture are both accurate. This is
//      the load-bearing claim for the paper's LAPLACE-vs-BMA validation.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <tuple>
#include <vector>
#ifdef USE_OPENMP
#include <omp.h>
#endif

#include "../../../backend/Macros.h"
#include "../../../data_types/EigenHelpers.h"
#include "../../../gpr/auxiliary/AdditionalFunctionality.h"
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

Observation trainingObservation(const BmaFixture& data)
{
    Observation obs;
    obs.R = data.x.topRows(2);
    obs.E.resize(1, 2);
    obs.G.resize(2, 6);
    obs.E(0, 0) = data.y(0);
    obs.E(0, 1) = data.y(1);
    for (int dim = 0; dim < 6; ++dim) {
        obs.G(0, dim) = data.y(2 + 2 * dim);
        obs.G(1, dim) = data.y(3 + 2 * dim);
    }
    return obs;
}

// Posterior mean of the log10 noise grid centred on sn2_centre, using the
// same noiseless training kernel and per-row excess as runBMAGrid. The
// predictive-minus-latent gap of that grid equals this mean.
double posteriorMeanGridNoise(GaussianProcessRegression& model,
                              const Eigen::VectorXd& y, double sn2_centre)
{
    auto& kernel = model.getSexpAtCovarianceFunction();
    const FieldMatrixd saved_lengths = kernel.getLengthScaleRef();
    const double ls_star = saved_lengths(0, 0);
    const EigenMatrix rows = model.getRMatrix();
    const Eigen::VectorXd row_ind = model.getRIndices();
    Eigen::VectorXd excess =
        model.getLikGaussian().evaluateTrainingVariance(rows);
    excess.array() -= model.getLikGaussian().getSigma2();

    const double log_sn_min = std::log10(sn2_centre) - 2.0;
    const double log_sn_max = std::log10(sn2_centre);
    BayesianModelAveraging bma;
    bma.setGrid(std::log10(ls_star) - 1.0, std::log10(ls_star) + 1.0, 5,
                log_sn_min, log_sn_max, 5);
    std::mutex kernel_state;
    const auto builder = [&](double ls, double /*noise_var*/) {
        const std::lock_guard<std::mutex> lock(kernel_state);
        kernel.setLengthScale(ls);
        EigenMatrix train;
        model.evaluateTrainingCovarianceMatrix(rows, row_ind, train,
                                               /*serial_per_rank=*/false,
                                               /*include_constant=*/true,
                                               /*include_noise=*/false);
        train.diagonal() += excess;
        return std::make_tuple(train, EigenMatrix(), Eigen::VectorXd());
    };
    bma.fit(y, builder);
    kernel.getLengthScaleRef() = saved_lengths;

    const std::vector<double>& weights = bma.getWeights();
    double mean_noise = 0.0;
    for (std::size_t idx = 0; idx < weights.size(); ++idx) {
        const int j = static_cast<int>(idx % 5);
        mean_noise +=
            weights[idx] *
            std::pow(10.0, log_sn_min + (log_sn_max - log_sn_min) * j / 4.0);
    }
    return mean_noise;
}

std::uint64_t doubleBits(double value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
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

// The log10 noise axis is the observation noise of each grid kernel.
// evaluateGP and BMA::predict add that variance once to a noiseless
// kernel. Two models that share sigma2 (the grid centre) and differ
// only in the likelihood variance must report the same posterior, with
// the principled nugget off and with it on. gprn leaves that nugget on,
// and it scales each assembled diagonal by (1 + eta).
TEST_F(BMADispatchTest, LogGridNoiseIsTheOnlyObservationNoise)
{
    const auto predict = [](double likelihood_noise, bool principled_nugget) {
        BmaFixture data;
        setupBmaFixture(data);
        data.model.setPrincipledNugget(principled_nugget);
        data.model.getLikGaussian().setSigma2(likelihood_noise);
        data.model.setUncertaintyMode(UncertaintyMode::BMA);
        struct Prediction {
            Observation mean;
            Observation variance;
            Eigen::VectorXd hessian;
            bool hessian_ok = false;
            double sigma2 = 0.0;
        } prediction;
        prediction.sigma2 = data.model.getSigma2();
        prediction.mean.R = data.x.topRows(2);
        prediction.variance.R = prediction.mean.R;
        data.model.calculatePotentialBMA(prediction.mean);
        data.model.calculateVarianceBMA(prediction.variance);
        const Coord at = data.x.topRows(1);
        const Eigen::VectorXd direction = data.x.row(1).transpose();
        prediction.hessian_ok = data.model.calculateMeanHessianVectorDispatched(
            at, direction, prediction.hessian);
        return prediction;
    };

    const auto near_matrix = [](const auto& left, const auto& right,
                                const char* label, const char* what) {
        ASSERT_EQ(left.rows(), right.rows());
        ASSERT_EQ(left.cols(), right.cols());
        for (Eigen::Index j = 0; j < left.cols(); ++j) {
            for (Eigen::Index i = 0; i < left.rows(); ++i) {
                const double scale = std::max(
                    1.0, std::max(std::abs(left(i, j)), std::abs(right(i, j))));
                EXPECT_NEAR(left(i, j), right(i, j), 1e-9 * scale)
                    << label << " " << what << " (" << i << "," << j << ")";
            }
        }
    };
    const auto agree = [&](bool principled_nugget, const char* label) {
        const auto loud = predict(1.0e-2, principled_nugget);
        const auto quiet = predict(1.0e-12, principled_nugget);
        // A zero physical sigma2 selects the same 1e-6 grid centre on both
        // models, whatever the likelihood variance; the likelihood
        // variance is the only thing that differs.
        ASSERT_DOUBLE_EQ(loud.sigma2, quiet.sigma2) << label;
        ASSERT_TRUE(std::isfinite(loud.sigma2)) << label;
        ASSERT_TRUE(loud.mean.E.allFinite()) << label;
        ASSERT_TRUE(quiet.mean.E.allFinite()) << label;
        ASSERT_TRUE(loud.variance.E.allFinite()) << label;
        ASSERT_TRUE(quiet.variance.E.allFinite()) << label;
        ASSERT_TRUE(loud.hessian_ok) << label;
        ASSERT_TRUE(quiet.hessian_ok) << label;
        ASSERT_EQ(loud.hessian.size(), quiet.hessian.size()) << label;

        near_matrix(loud.mean.E, quiet.mean.E, label, "BMA mean energy");
        near_matrix(loud.mean.G, quiet.mean.G, label, "BMA mean gradient");
        near_matrix(loud.variance.E, quiet.variance.E, label,
                    "BMA variance energy");
        near_matrix(loud.variance.G, quiet.variance.G, label,
                    "BMA variance gradient");
        for (Eigen::Index i = 0; i < loud.hessian.size(); ++i) {
            const double scale =
                std::max(1.0, std::max(std::abs(loud.hessian(i)),
                                       std::abs(quiet.hessian(i))));
            EXPECT_NEAR(loud.hessian(i), quiet.hessian(i), 1e-9 * scale)
                << label << " BMA mixture Hessian (" << i << ")";
        }
    };
    agree(false, "plain kernel");
    agree(true, "principled nugget");
}

// The grid replaces only the homoscedastic likelihood variance. A geometry
// the likelihood marks with extra noise (robust rows, virtual rows) keeps
// that noise in every grid kernel, so its targets weigh less in the
// average, the same as in the MAP posterior.
TEST_F(BMADispatchTest, GridKeepsPerGeometryExtraNoise)
{
    const auto predict = [](bool extra_noise) {
        BmaFixture data;
        setupBmaFixture(data);
        data.model.setUncertaintyMode(UncertaintyMode::BMA);
        if (extra_noise) {
            const Coord marked = data.x.middleRows(1, 1);
            data.model.getLikGaussian().setGeometryExtraNoise(
                marked, Eigen::VectorXd::Constant(1, 1.0));
        }
        Observation mean;
        mean.R = data.x.topRows(2);
        data.model.calculatePotentialBMA(mean);
        return mean;
    };
    const Observation plain = predict(false);
    const Observation marked = predict(true);
    ASSERT_TRUE(plain.E.allFinite());
    ASSERT_TRUE(marked.E.allFinite());
    ASSERT_TRUE(plain.G.allFinite());
    ASSERT_TRUE(marked.G.allFinite());
    ASSERT_EQ(plain.G.rows(), marked.G.rows());
    ASSERT_EQ(plain.G.cols(), marked.G.cols());
    const double shift = std::max((plain.E - marked.E).cwiseAbs().maxCoeff(),
                                  (plain.G - marked.G).cwiseAbs().maxCoeff());
    EXPECT_GT(shift, 1e-6)
        << "extra noise on a training geometry did not reach the BMA grid";
}

// Predictive variance includes the observation noise and latent variance
// does not. BMA's observation noise is the grid value. MAP's is the
// likelihood variance. The two agree on which of those variances they
// report. The MAP number is what calculateVarianceBMA returns when the
// grid cannot run.
TEST_F(BMADispatchTest, VarianceConventionAgreesWithMap)
{
    struct Result {
        Observation variance;
        double likelihood = 0.0;
    };
    const auto run =
        [](double likelihood,
           GaussianProcessRegression::VarianceConvention convention, bool bma) {
            BmaFixture data;
            setupBmaFixture(data);
            if (likelihood > 0.0) {
                data.model.getLikGaussian().setSigma2(likelihood);
            }
            data.model.setVarianceConvention(convention);
            Result result;
            result.likelihood = data.model.likelihoodNoiseVariance();
            result.variance.R = data.x.topRows(1);
            if (bma) {
                data.model.setUncertaintyMode(UncertaintyMode::BMA);
                data.model.calculateVarianceBMA(result.variance);
            } else {
                data.model.calculateVariance(result.variance);
            }
            return result;
        };
    const auto gap_of = [](const Observation& hi, const Observation& lo) {
        Eigen::VectorXd gap(hi.E.cols() + hi.G.size());
        gap.head(hi.E.cols()) = (hi.E - lo.E).transpose();
        gap.tail(hi.G.size()) =
            Eigen::Map<const Eigen::VectorXd>(hi.G.data(), hi.G.size()) -
            Eigen::Map<const Eigen::VectorXd>(lo.G.data(), lo.G.size());
        return gap;
    };

    using Convention = GaussianProcessRegression::VarianceConvention;
    const Result bma_predictive = run(0.0, Convention::Predictive, true);
    const Result bma_latent = run(0.0, Convention::Latent, true);
    const Result map_predictive = run(0.0, Convention::Predictive, false);
    const Result map_latent = run(0.0, Convention::Latent, false);
    const Result bma_loud_predictive =
        run(1.0e-2, Convention::Predictive, true);
    const Result bma_loud_latent = run(1.0e-2, Convention::Latent, true);

    ASSERT_TRUE(bma_predictive.variance.E.allFinite());
    ASSERT_TRUE(bma_latent.variance.E.allFinite());
    ASSERT_TRUE(bma_predictive.variance.G.allFinite());
    ASSERT_TRUE(bma_latent.variance.G.allFinite());
    ASSERT_TRUE(map_predictive.variance.E.allFinite());
    ASSERT_TRUE(map_latent.variance.E.allFinite());
    ASSERT_EQ(bma_predictive.variance.E.cols(), bma_latent.variance.E.cols());
    ASSERT_EQ(bma_predictive.variance.G.rows(), bma_latent.variance.G.rows());
    ASSERT_EQ(map_predictive.variance.G.rows(), map_latent.variance.G.rows());

    const Eigen::VectorXd bma_gap =
        gap_of(bma_predictive.variance, bma_latent.variance);
    const Eigen::VectorXd map_gap =
        gap_of(map_predictive.variance, map_latent.variance);
    const Eigen::VectorXd bma_loud_gap =
        gap_of(bma_loud_predictive.variance, bma_loud_latent.variance);
    ASSERT_GT(bma_gap.size(), 0);
    ASSERT_EQ(bma_gap.size(), bma_loud_gap.size());
    ASSERT_EQ(map_gap.size(), bma_gap.size());

    // One copy of a grid noise. With sigma2 at 0 the axis is the 1e-6
    // fallback, from a hundredth of that centre up to the centre. The
    // posterior mean of those noises sits in that span and does not move
    // when the likelihood variance changes. 9e-9 is under the lower
    // endpoint, whose double is a hair under 1e-8.
    for (Eigen::Index i = 0; i < bma_gap.size(); ++i) {
        EXPECT_GE(bma_gap(i), 9.0e-9) << "BMA gap " << i;
        EXPECT_LE(bma_gap(i), 1.0e-6) << "BMA gap " << i;
        EXPECT_NEAR(bma_loud_gap(i), bma_gap(i), 1.0e-12)
            << "BMA gap followed the likelihood variance at " << i;
    }
    for (Eigen::Index i = 0; i < map_gap.size(); ++i) {
        EXPECT_NEAR(map_gap(i), map_predictive.likelihood, 1.0e-15)
            << "MAP gap " << i;
    }
}

// The predictive-minus-latent BMA gap is the posterior mean of the grid
// noises, plus the extra noise of a query row that matches a robust or
// virtual geometry. The mixture is rebuilt from the model's public kernel
// and the fixture targets: the same grid, the training kernel without the
// uniform likelihood variance plus the per-row excess, and each grid
// noise added once by BayesianModelAveraging. A second copy of a grid
// noise or of the per-row excess on the training diagonal moves the
// mean away from the rebuilt one, and a second copy of a grid noise in
// the query prior doubles the gap. The convention changes only the
// variance, never the mean. A row that matches neither geometry keeps
// the grid-noise gap alone.
TEST_F(BMADispatchTest, PredictiveGapIsPosteriorMeanOfGridNoises)
{
    using Convention = GaussianProcessRegression::VarianceConvention;
    const auto check = [](bool extra_noise, const char* label) {
        const auto setup = [extra_noise](BmaFixture& data) {
            setupBmaFixture(data);
            if (extra_noise) {
                data.model.getLikGaussian().setGeometryExtraNoise(
                    data.x.middleRows(1, 1), Eigen::VectorXd::Constant(1, 1.0));
            }
        };
        const auto run = [&setup](Convention convention, Observation& mean,
                                  Observation& variance) {
            BmaFixture data;
            setup(data);
            data.model.setVarianceConvention(convention);
            data.model.setUncertaintyMode(UncertaintyMode::BMA);
            mean.R = data.x.topRows(2);
            variance.R = mean.R;
            data.model.calculatePotentialBMA(mean);
            data.model.calculateVarianceBMA(variance);
        };
        Observation mean, predictive, latent_mean, latent;
        run(Convention::Predictive, mean, predictive);
        run(Convention::Latent, latent_mean, latent);
        ASSERT_TRUE(mean.E.allFinite()) << label;
        ASSERT_TRUE(predictive.E.allFinite()) << label;
        ASSERT_TRUE(latent.E.allFinite()) << label;

        BmaFixture data;
        setup(data);
        GaussianProcessRegression& model = data.model;
        const EigenMatrix rows = model.getRMatrix();
        const Eigen::VectorXd row_ind = model.getRIndices();
        ASSERT_EQ(rows.rows(), data.y.size()) << label;
        auto& kernel = model.getSexpAtCovarianceFunction();
        const double ls_star = kernel.getLengthScaleRef()(0, 0);
        const double sn2_star =
            model.getSigma2() > 0.0 ? model.getSigma2() : 1e-6;
        Eigen::VectorXd excess =
            model.getLikGaussian().evaluateTrainingVariance(rows);
        excess.array() -= model.getLikGaussian().getSigma2();
        ASSERT_EQ(excess.maxCoeff() > 0.5, extra_noise) << label;
        EigenMatrix query;
        Eigen::VectorXd query_ind;
        aux::AuxiliaryFunctionality().assembleMatrixOfRepetitiveCoordinates(
            mean.R, query, query_ind);
        Eigen::VectorXd query_excess =
            model.getLikGaussian().evaluateTrainingVariance(query);
        query_excess.array() -= model.getLikGaussian().getSigma2();

        const double log_sn_min = std::log10(sn2_star) - 2.0;
        const double log_sn_max = std::log10(sn2_star);
        BayesianModelAveraging bma;
        bma.setGrid(std::log10(ls_star) - 1.0, std::log10(ls_star) + 1.0, 5,
                    log_sn_min, log_sn_max, 5);
        const auto builder = [&](double ls, double /*noise_var*/) {
            kernel.setLengthScale(ls);
            EigenMatrix train;
            model.evaluateTrainingCovarianceMatrix(rows, row_ind, train,
                                                   /*serial_per_rank=*/false,
                                                   /*include_constant=*/true,
                                                   /*include_noise=*/false);
            train.diagonal() += excess;
            EigenMatrix cross;
            model.evaluateCovarianceMatrix(rows, query, row_ind, query_ind,
                                           cross);
            return std::make_tuple(
                train, EigenMatrix(cross.transpose()),
                Eigen::VectorXd(query.rows()).setZero().eval());
        };
        bma.fit(data.y, builder);
        const BMAPrediction reference = bma.predict(data.y, builder);
        const std::vector<double>& weights = bma.getWeights();
        ASSERT_EQ(weights.size(), 25u) << label;
        double mean_noise = 0.0;
        for (std::size_t idx = 0; idx < weights.size(); ++idx) {
            const int j = static_cast<int>(idx % 5);
            mean_noise +=
                weights[idx] *
                std::pow(10.0, log_sn_min + (log_sn_max - log_sn_min) * j / 4);
        }

        const Eigen::Index n = mean.E.cols();
        const Eigen::Index d = mean.G.cols();
        ASSERT_EQ(reference.mean.size(), n * (d + 1)) << label;
        ASSERT_GT(mean_noise, 0.0) << label;
        // Relative to the compared gap, and never wider than the historical
        // absolute slack 1e-6 * mean_noise. On a noise-sized gap the two
        // agree. On a unit excess, 1e-6 of the gap would loosen that slack,
        // so the slack stays the smaller one and is 1e-13 of the gap.
        const auto gap_tolerance = [mean_noise](double expected) {
            const double old_absolute = 1e-6 * mean_noise;
            const double compared = std::max(std::abs(expected), mean_noise);
            return std::min(old_absolute,
                            std::max(1e-13 * compared,
                                     old_absolute * mean_noise / compared));
        };
        for (Eigen::Index i = 0; i < n; ++i) {
            EXPECT_NEAR(mean.E(0, i), reference.mean(i),
                        1e-9 * std::max(1.0, std::abs(reference.mean(i))))
                << label << " BMA mean energy " << i;
            EXPECT_DOUBLE_EQ(latent_mean.E(0, i), mean.E(0, i))
                << label << " BMA mean energy moved with the convention " << i;
            const double energy_gap = mean_noise + query_excess(i);
            EXPECT_NEAR(predictive.E(0, i) - latent.E(0, i), energy_gap,
                        gap_tolerance(energy_gap))
                << label << " BMA energy gap " << i;
        }
        for (Eigen::Index c = 0; c < d; ++c) {
            for (Eigen::Index i = 0; i < n; ++i) {
                const double ref = reference.mean(n + c * n + i);
                EXPECT_NEAR(mean.G(i, c), ref,
                            1e-9 * std::max(1.0, std::abs(ref)))
                    << label << " BMA mean gradient (" << i << "," << c << ")";
                EXPECT_DOUBLE_EQ(latent_mean.G(i, c), mean.G(i, c))
                    << label << " BMA mean gradient moved with the convention ("
                    << i << "," << c << ")";
                const double gradient_gap =
                    mean_noise + query_excess(n + c * n + i);
                EXPECT_NEAR(predictive.G(i, c) - latent.G(i, c), gradient_gap,
                            gap_tolerance(gradient_gap))
                    << label << " BMA gradient gap (" << i << "," << c << ")";
            }
        }
    };
    check(false, "uniform noise");
    check(true, "extra noise on one geometry");
}

// A query that bitwise-matches a robust or virtual geometry carries that
// geometry's extra noise in the predictive-minus-latent gap. MAP adds the
// likelihood diagonal. BMA must add the part of that diagonal above the
// uniform likelihood variance, on top of the grid noise, once. A row that
// matches neither geometry does not. Latent variance leaves the extra
// noise out. A virtual geometry that is not a training row leaves every
// other query row bit-identical to a model that never registered it.
TEST_F(BMADispatchTest, QueryOnMarkedGeometryKeepsExcessInPredictiveGap)
{
    using Convention = GaussianProcessRegression::VarianceConvention;
    const auto bits = [](double value) {
        std::uint64_t out = 0;
        std::memcpy(&out, &value, sizeof(out));
        return out;
    };
    const auto read = [](const Observation& obs, Eigen::Index geom,
                         Eigen::Index block) {
        return block == 0 ? obs.E(0, geom) : obs.G(geom, block - 1);
    };
    const auto prepare = [](BmaFixture& data, bool as_virtual, bool mark,
                            Coord& query) {
        setupBmaFixture(data);
        if (as_virtual) {
            Coord pinned = data.x.topRows(1);
            pinned(0, 0) += 0.5;
            if (mark) {
                data.model.getLikGaussian().setVirtualGeometryNoise(pinned,
                                                                    0.25);
            }
            query.resize(2, data.x.cols());
            query.row(0) = pinned.row(0);
            query.row(1) = data.x.row(1);
            return;
        }
        if (mark) {
            data.model.getLikGaussian().setGeometryExtraNoise(
                data.x.topRows(1), Eigen::VectorXd::Constant(1, 0.25));
        }
        query = data.x.topRows(2);
    };
    const auto check = [&](bool as_virtual, const char* label) {
        if (as_virtual) {
            BmaFixture probe;
            setupBmaFixture(probe);
            const Coord origin = probe.x.topRows(1);
            Coord pinned = origin;
            pinned(0, 0) += 0.5;
            ASSERT_FALSE((pinned.row(0).array() == origin.row(0).array()).all())
                << label;
            ASSERT_FALSE(
                (pinned.row(0).array() == probe.x.row(1).array()).all())
                << label;
        }
        BmaFixture marked;
        Coord query;
        prepare(marked, as_virtual, true, query);
        EigenMatrix assembled;
        Eigen::VectorXd assembled_ind;
        aux::AuxiliaryFunctionality().assembleMatrixOfRepetitiveCoordinates(
            query, assembled, assembled_ind);
        const double sigma2 = marked.model.getLikGaussian().getSigma2();
        const Eigen::VectorXd likelihood =
            marked.model.getLikGaussian().evaluateTrainingVariance(assembled);
        const auto run = [&](bool mark, Convention convention, bool bma) {
            BmaFixture data;
            Coord rows;
            prepare(data, as_virtual, mark, rows);
            data.model.setVarianceConvention(convention);
            Observation out;
            out.R = rows;
            if (bma) {
                data.model.setUncertaintyMode(UncertaintyMode::BMA);
                data.model.calculateVarianceBMA(out);
            } else {
                data.model.calculateVariance(out);
            }
            return out;
        };
        const Observation bma_pred = run(true, Convention::Predictive, true);
        const Observation bma_lat = run(true, Convention::Latent, true);
        const Observation map_pred = run(true, Convention::Predictive, false);
        const Observation map_lat = run(true, Convention::Latent, false);
        ASSERT_TRUE(bma_pred.E.allFinite() && bma_pred.G.allFinite()) << label;
        ASSERT_TRUE(bma_lat.E.allFinite() && bma_lat.G.allFinite()) << label;
        ASSERT_TRUE(map_pred.E.allFinite() && map_pred.G.allFinite()) << label;
        ASSERT_TRUE(map_lat.E.allFinite() && map_lat.G.allFinite()) << label;
        const Eigen::Index n = bma_pred.E.cols();
        const Eigen::Index d = bma_pred.G.cols();
        ASSERT_EQ(n, 2) << label;
        ASSERT_GT(d, 0) << label;
        ASSERT_EQ(likelihood.size(), n * (d + 1)) << label;
        const auto gap_of = [&](const Observation& pred, const Observation& lat,
                                Eigen::Index geom, Eigen::Index block) {
            return read(pred, geom, block) - read(lat, geom, block);
        };
        // Off-geometry energy and its first derivative are different cells.
        // Each is the grid-noise baseline for the other, so neither gap is
        // compared with itself.
        const double off_energy = gap_of(bma_pred, bma_lat, 1, 0);
        const double off_grad = gap_of(bma_pred, bma_lat, 1, 1);
        ASSERT_GE(off_energy, 9.0e-9) << label;
        ASSERT_LE(off_energy, 1.0e-6) << label;
        ASSERT_GE(off_grad, 9.0e-9) << label;
        ASSERT_LE(off_grad, 1.0e-6) << label;
        for (Eigen::Index block = 0; block <= d; ++block) {
            for (Eigen::Index geom = 0; geom < n; ++geom) {
                const Eigen::Index idx = block * n + geom;
                const double excess = likelihood(idx) - sigma2;
                const double known =
                    (geom == 0)
                        ? (as_virtual ? (block == 0 ? 1.0e6 : 0.25) : 0.25)
                        : 0.0;
                EXPECT_DOUBLE_EQ(likelihood(idx), sigma2 + known)
                    << label << " likelihood (" << geom << "," << block << ")";
                const double bma_gap = gap_of(bma_pred, bma_lat, geom, block);
                const double map_gap = gap_of(map_pred, map_lat, geom, block);
                const double grid_noise =
                    (geom == 1 && block == 0) ? off_grad : off_energy;
                const double bma_excess = bma_gap - grid_noise;
                const double map_excess = map_gap - sigma2;
                const double bma_tol =
                    1e-6 * std::max(std::abs(grid_noise),
                                    std::abs(grid_noise + excess));
                const double map_tol =
                    std::max(1e-12, 1e-9 * std::abs(sigma2 + excess));
                EXPECT_NEAR(bma_excess, excess, bma_tol)
                    << label << " BMA excess (" << geom << "," << block << ")";
                EXPECT_NEAR(map_excess, excess, map_tol)
                    << label << " MAP excess (" << geom << "," << block << ")";
                EXPECT_NEAR(bma_excess, map_excess, bma_tol)
                    << label << " BMA excess vs MAP (" << geom << "," << block
                    << ")";
            }
        }
        if (as_virtual) {
            const Observation twin_pred =
                run(false, Convention::Predictive, true);
            const Observation twin_lat = run(false, Convention::Latent, true);
            for (Eigen::Index block = 0; block <= d; ++block) {
                EXPECT_EQ(bits(read(bma_lat, 0, block)),
                          bits(read(twin_lat, 0, block)))
                    << label << " latent on-geometry changed (" << block << ")";
                EXPECT_EQ(bits(read(bma_lat, 1, block)),
                          bits(read(twin_lat, 1, block)))
                    << label << " latent off-geometry changed (" << block
                    << ")";
                EXPECT_EQ(bits(read(bma_pred, 1, block)),
                          bits(read(twin_pred, 1, block)))
                    << label << " predictive off-geometry changed (" << block
                    << ")";
            }
            EXPECT_NE(bits(read(bma_pred, 0, 0)), bits(read(twin_pred, 0, 0)))
                << label << " predictive variance ignored the virtual energy";
        }
    };
    check(false, "robust geometry");
    check(true, "virtual geometry");
}

// One query row is both robust and virtual. evaluateTrainingVariance adds
// each tag once, and that sum is likelihoodDiagonal minus sigma2. The
// dispatched physical excess is the same sum times y_scale^2, on the
// energy row and on a derivative row, and it matches MAP.
TEST_F(BMADispatchTest, RobustAndVirtualExcessMatchesMapAtOutputScale)
{
    using Convention = GaussianProcessRegression::VarianceConvention;
    const auto read = [](const Observation& obs, Eigen::Index geom,
                         Eigen::Index block) {
        return block == 0 ? obs.E(0, geom) : obs.G(geom, block - 1);
    };
    const auto check = [&](double y_scale) {
        const double scale2 = y_scale * y_scale;
        const double robust = 0.25;
        const double pin = 0.25;
        const double virtual_energy = 1.0e6;
        const auto prepare = [&](BmaFixture& data, Coord& query) {
            setupBmaFixture(data);
            data.model.setOutputScaleForTesting(y_scale);
            Coord pinned = data.x.topRows(1);
            pinned(0, 0) += 0.5;
            data.model.getLikGaussian().setGeometryExtraNoise(
                pinned, Eigen::VectorXd::Constant(1, robust));
            data.model.getLikGaussian().setVirtualGeometryNoise(pinned, pin);
            query.resize(2, data.x.cols());
            query.row(0) = pinned.row(0);
            query.row(1) = data.x.row(1);
        };
        BmaFixture marked;
        Coord query;
        prepare(marked, query);
        ASSERT_FALSE((query.row(0).array() == marked.x.row(0).array()).all())
            << y_scale;
        ASSERT_FALSE((query.row(0).array() == marked.x.row(1).array()).all())
            << y_scale;
        EigenMatrix assembled;
        Eigen::VectorXd assembled_ind;
        aux::AuxiliaryFunctionality().assembleMatrixOfRepetitiveCoordinates(
            query, assembled, assembled_ind);
        const double sigma2 = marked.model.getLikGaussian().getSigma2();
        const Eigen::VectorXd likelihood =
            marked.model.getLikGaussian().evaluateTrainingVariance(assembled);
        const auto run = [&](Convention convention, bool bma) {
            BmaFixture data;
            Coord rows;
            prepare(data, rows);
            data.model.setVarianceConvention(convention);
            data.model.setUncertaintyMode(bma ? UncertaintyMode::BMA
                                              : UncertaintyMode::MAP);
            Observation out;
            out.R = rows;
            data.model.calculateVarianceDispatched(out);
            return out;
        };
        const Observation bma_pred = run(Convention::Predictive, true);
        const Observation bma_lat = run(Convention::Latent, true);
        const Observation map_pred = run(Convention::Predictive, false);
        const Observation map_lat = run(Convention::Latent, false);
        ASSERT_TRUE(bma_pred.E.allFinite() && bma_pred.G.allFinite())
            << y_scale;
        ASSERT_TRUE(bma_lat.E.allFinite() && bma_lat.G.allFinite()) << y_scale;
        ASSERT_TRUE(map_pred.E.allFinite() && map_pred.G.allFinite())
            << y_scale;
        ASSERT_TRUE(map_lat.E.allFinite() && map_lat.G.allFinite()) << y_scale;
        const Eigen::Index n = bma_pred.E.cols();
        const Eigen::Index d = bma_pred.G.cols();
        ASSERT_EQ(n, 2) << y_scale;
        ASSERT_GT(d, 0) << y_scale << " derivative row";
        ASSERT_EQ(likelihood.size(), n * (d + 1)) << y_scale;
        const auto gap_of = [&](const Observation& pred, const Observation& lat,
                                Eigen::Index geom, Eigen::Index block) {
            return read(pred, geom, block) - read(lat, geom, block);
        };
        for (Eigen::Index block = 0; block <= d; ++block) {
            const double training_excess = likelihood(block * n) - sigma2;
            const double known =
                block == 0 ? robust + virtual_energy : robust + pin / scale2;
            EXPECT_DOUBLE_EQ(training_excess, known)
                << "y_scale " << y_scale << " likelihood excess block "
                << block;
            // Same channel, other geometry: the grid or likelihood noise
            // without this row's excess. Not the cell under test.
            const double bma_excess = gap_of(bma_pred, bma_lat, 0, block) -
                                      gap_of(bma_pred, bma_lat, 1, block);
            const double map_excess = gap_of(map_pred, map_lat, 0, block) -
                                      gap_of(map_pred, map_lat, 1, block);
            const double physical = known * scale2;
            const double tol = std::max(1e-9, 1e-9 * std::abs(physical));
            EXPECT_NEAR(bma_excess, physical, tol)
                << "y_scale " << y_scale << " BMA physical excess block "
                << block;
            EXPECT_NEAR(map_excess, physical, tol)
                << "y_scale " << y_scale << " MAP physical excess block "
                << block;
            EXPECT_NEAR(bma_excess, map_excess, tol)
                << "y_scale " << y_scale << " BMA vs MAP block " << block;
            EXPECT_NEAR(bma_excess / scale2, training_excess,
                        std::max(1e-12, 1e-9 * std::abs(training_excess)))
                << "y_scale " << y_scale
                << " BMA excess vs likelihoodDiagonal block " << block;
        }
    };
    check(2.0);
    check(10.0);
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

// sigma2 on the GPR is the physical likelihood variance. LikGaussian
// stores that variance divided by y_scale^2, which is the training-unit
// noise added to a kernel whose targets were divided by y_scale.
// calculateVarianceDispatched multiplies the BMA variance by y_scale^2
// on the way out. The log10 noise grid has to be centred on the
// training-unit value. y_scale == 1 leaves the two centres equal. A
// scale below 1 puts the whole physical grid under the fitted training
// noise. A scale of 20 puts that noise under the physical grid's
// smallest point. The predictive-minus-latent gap is the posterior mean
// of the grid noises, so it names the centre the model actually used.
TEST_F(BMADispatchTest, NoiseGridIsCentredOnTrainingUnitLikelihood)
{
    using Convention = GaussianProcessRegression::VarianceConvention;
    const auto check = [](double y_scale) {
        SCOPED_TRACE(::testing::Message() << "y_scale=" << y_scale);
        BmaFixture data;
        setupBmaFixture(data);
        const Observation training = trainingObservation(data);
        const double physical = 1.0e-4;
        data.model.restoreOutputTransform(0.0, y_scale, true);
        ASSERT_EQ(
            data.model.setLikelihoodNoiseVariance(physical, training),
            GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
        ASSERT_DOUBLE_EQ(data.model.outputScale(), y_scale);
        ASSERT_DOUBLE_EQ(data.model.getSigma2(), physical);
        const double scale2 = y_scale * y_scale;
        const double training_noise = physical / scale2;
        ASSERT_DOUBLE_EQ(data.model.getLikGaussian().getSigma2(),
                         training_noise);

        // Develop centres the grid on the physical likelihood and spans
        // the two decades below it. y_scale 0.1 puts the fitted
        // training-unit noise above that span. y_scale 20 puts it under
        // the span's smallest point. A scale of 1 leaves the two equal.
        const double physical_log = std::log10(physical);
        const double physical_lo = std::pow(10.0, physical_log - 2.0);
        const double physical_hi = std::pow(10.0, physical_log);
        if (y_scale < 1.0) {
            ASSERT_GT(training_noise, physical_hi);
        } else if (y_scale > 1.0) {
            ASSERT_LT(training_noise, physical_lo);
        } else {
            ASSERT_DOUBLE_EQ(training_noise, physical);
        }

        const auto variance_of = [&](Convention convention) {
            data.model.setVarianceConvention(convention);
            data.model.setUncertaintyMode(UncertaintyMode::BMA);
            Observation variance;
            variance.R = training.R;
            data.model.calculateVarianceBMA(variance);
            return variance;
        };
        const Observation predictive = variance_of(Convention::Predictive);
        const Observation latent = variance_of(Convention::Latent);
        ASSERT_TRUE(predictive.E.allFinite());
        ASSERT_TRUE(latent.E.allFinite());
        ASSERT_TRUE(predictive.G.allFinite());
        ASSERT_TRUE(latent.G.allFinite());

        Eigen::VectorXd y = data.y;
        if (y_scale != 1.0) y /= y_scale;
        const double training_mean =
            posteriorMeanGridNoise(data.model, y, training_noise);
        const double physical_mean =
            posteriorMeanGridNoise(data.model, y, physical);
        ASSERT_GT(training_mean, 0.0);
        ASSERT_GT(physical_mean, 0.0);

        const auto expect_gap = [&](double gap, const char* label) {
            ASSERT_TRUE(std::isfinite(gap)) << label;
            EXPECT_NEAR(gap, training_mean, 1.0e-6 * training_mean) << label;
            if (y_scale != 1.0) {
                EXPECT_GT(std::abs(gap - physical_mean),
                          0.25 * std::max(physical_mean, training_mean))
                    << label;
            } else {
                EXPECT_DOUBLE_EQ(training_mean, physical_mean) << label;
            }
        };
        for (Eigen::Index i = 0; i < predictive.E.cols(); ++i) {
            expect_gap(predictive.E(0, i) - latent.E(0, i), "energy");
        }
        for (Eigen::Index c = 0; c < predictive.G.cols(); ++c) {
            for (Eigen::Index i = 0; i < predictive.G.rows(); ++i) {
                expect_gap(predictive.G(i, c) - latent.G(i, c), "gradient");
            }
        }
    };

    check(1.0);
    check(0.1);
    check(20.0);
}

// setLikelihoodNoiseVariance(1e-4) runs at unit scale, then the output
// scale changes without rebuilding the targets. Both diagonals still
// subtract the likelihood noise 1e-4. y_scale 1e-160 stores a subnormal
// square, and the physical variance divided by that square overflows.
// Centring on the unscaled 1e-6 value, which was the previous fallback,
// makes the gap 9.0282063569394663e-08. The grid is centred on
// getSigma2(), still 1e-4. With the exact spectral sums the gap is
// 2.8802141328487013e-05. y_scale 1e160 squares to +inf. The output-scale
// conversion substitutes 1, the quotient stays 1e-4, and that grid is
// unchanged.
TEST_F(BMADispatchTest, NonFiniteTrainingQuotientUsesLikelihoodNoise)
{
    using Convention = GaussianProcessRegression::VarianceConvention;
    const auto check = [](double y_scale, bool quotient_overflows) {
        SCOPED_TRACE(::testing::Message() << "y_scale=" << y_scale);
        BmaFixture data;
        setupBmaFixture(data);
        const Observation training = trainingObservation(data);
        const double physical = 1.0e-4;
        ASSERT_EQ(
            data.model.setLikelihoodNoiseVariance(physical, training),
            GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
        ASSERT_DOUBLE_EQ(data.model.outputScale(), 1.0);
        ASSERT_DOUBLE_EQ(data.model.getSigma2(), physical);
        data.model.setOutputScaleForTesting(y_scale);
        ASSERT_DOUBLE_EQ(data.model.outputScale(), y_scale);
        ASSERT_DOUBLE_EQ(data.model.getSigma2(), physical);
        ASSERT_DOUBLE_EQ(data.model.getLikGaussian().getSigma2(), physical);

        const double scale2 = y_scale * y_scale;
        const double quotient =
            physical / ((std::isfinite(scale2) && scale2 > 0.0) ? scale2 : 1.0);
        if (quotient_overflows) {
            ASSERT_FALSE(std::isfinite(quotient));
        } else {
            ASSERT_DOUBLE_EQ(quotient, physical);
        }

        const auto variance_of = [&](Convention convention) {
            data.model.setVarianceConvention(convention);
            data.model.setUncertaintyMode(UncertaintyMode::BMA);
            Observation variance;
            variance.R = training.R;
            data.model.calculateVarianceBMA(variance);
            return variance;
        };
        const Observation predictive = variance_of(Convention::Predictive);
        const Observation latent = variance_of(Convention::Latent);
        ASSERT_TRUE(predictive.E.allFinite());
        ASSERT_TRUE(latent.E.allFinite());
        ASSERT_TRUE(predictive.G.allFinite());
        ASSERT_TRUE(latent.G.allFinite());

        const double centre_mean =
            posteriorMeanGridNoise(data.model, data.y, physical);
        const double discarded_mean =
            posteriorMeanGridNoise(data.model, data.y, 1.0e-6);
        ASSERT_GT(centre_mean, 0.0);
        ASSERT_GT(discarded_mean, 0.0);

        const auto expect_gap = [&](double gap, const char* label) {
            ASSERT_TRUE(std::isfinite(gap)) << label;
            EXPECT_NEAR(gap, centre_mean, 1.0e-6 * centre_mean) << label;
            if (quotient_overflows) {
                EXPECT_GT(std::abs(gap - discarded_mean),
                          0.25 * std::max(discarded_mean, centre_mean))
                    << label;
            }
        };
        for (Eigen::Index i = 0; i < predictive.E.cols(); ++i) {
            expect_gap(predictive.E(0, i) - latent.E(0, i), "energy");
        }
        for (Eigen::Index c = 0; c < predictive.G.cols(); ++c) {
            for (Eigen::Index i = 0; i < predictive.G.rows(); ++i) {
                expect_gap(predictive.G(i, c) - latent.G(i, c), "gradient");
            }
        }
        const double gap0 = predictive.E(0, 0) - latent.E(0, 0);
        EXPECT_DOUBLE_EQ(gap0, 2.8802141328487013e-05);

        data.model.setUncertaintyMode(UncertaintyMode::BMA);
        const Coord at = training.R.topRows(1);
        const Eigen::VectorXd direction = training.R.row(1).transpose();
        Eigen::VectorXd action;
        EXPECT_TRUE(data.model.calculateMeanHessianVectorDispatched(
            at, direction, action));
        EXPECT_EQ(action.size(), direction.size());
        EXPECT_TRUE(action.allFinite());
    };

    check(1.0e-160, true);
    check(1.0e160, false);
}

// A finite training-unit quotient can still rebuild as +inf.
// setLikelihoodNoiseVariance(1) at unit scale, then a scale of
// 0x1.0000000000002p-512, leaves the quotient at
// 1.7976931348623143e+308. log10 of it is finite and pow(10, log10 of
// it) is not. The centre falls through to getSigma2(), which is still
// 1, the centre develop uses. The energy gap is that develop gap.
TEST_F(BMADispatchTest, FiniteQuotientWithNonFiniteGridUsesLikelihoodNoise)
{
    using Convention = GaussianProcessRegression::VarianceConvention;
    BmaFixture data;
    setupBmaFixture(data);
    const Observation training = trainingObservation(data);
    const double physical = 1.0;
    const double y_scale = 0x1.0000000000002p-512;
    ASSERT_EQ(
        data.model.setLikelihoodNoiseVariance(physical, training),
        GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
    ASSERT_DOUBLE_EQ(data.model.outputScale(), 1.0);
    data.model.setOutputScaleForTesting(y_scale);
    ASSERT_DOUBLE_EQ(data.model.outputScale(), y_scale);
    ASSERT_DOUBLE_EQ(data.model.getSigma2(), physical);
    ASSERT_DOUBLE_EQ(data.model.getLikGaussian().getSigma2(), physical);

    const double scale2 = y_scale * y_scale;
    ASSERT_TRUE(std::isfinite(scale2) && scale2 > 0.0);
    const double quotient = physical / scale2;
    ASSERT_DOUBLE_EQ(quotient, 1.7976931348623143e+308);
    ASSERT_TRUE(std::isfinite(std::log10(quotient)));
    ASSERT_FALSE(std::isfinite(std::pow(10.0, std::log10(quotient))));

    const auto variance_of = [&](Convention convention) {
        data.model.setVarianceConvention(convention);
        data.model.setUncertaintyMode(UncertaintyMode::BMA);
        Observation variance;
        variance.R = training.R;
        data.model.calculateVarianceBMA(variance);
        return variance;
    };
    const Observation predictive = variance_of(Convention::Predictive);
    const Observation latent = variance_of(Convention::Latent);
    ASSERT_TRUE(predictive.E.allFinite());
    ASSERT_TRUE(latent.E.allFinite());
    ASSERT_TRUE(predictive.G.allFinite());
    ASSERT_TRUE(latent.G.allFinite());

    const double centre_mean =
        posteriorMeanGridNoise(data.model, data.y, physical);
    const double discarded_mean =
        posteriorMeanGridNoise(data.model, data.y, 1.0e-6);
    ASSERT_GT(centre_mean, 0.0);
    const double gap0 = predictive.E(0, 0) - latent.E(0, 0);
    EXPECT_EQ(doubleBits(gap0), 0x3fda89dd187ce702ULL);
    EXPECT_DOUBLE_EQ(gap0, 0.41466452971836543);
    EXPECT_NEAR(gap0, centre_mean, 1.0e-6 * centre_mean);
    EXPECT_GT(std::abs(gap0 - discarded_mean),
              0.25 * std::max(discarded_mean, centre_mean));

    data.model.setUncertaintyMode(UncertaintyMode::BMA);
    const Coord at = training.R.topRows(1);
    const Eigen::VectorXd direction = training.R.row(1).transpose();
    Eigen::VectorXd action;
    EXPECT_TRUE(
        data.model.calculateMeanHessianVectorDispatched(at, direction, action));
    EXPECT_EQ(action.size(), direction.size());
    EXPECT_TRUE(action.allFinite());
}

// The mixture-mean Hessian builds its own noise grid, so its centre is
// checked apart from the variance path. At output scales 0.1 and 20 the
// training-unit and physical centres span disjoint decades and give
// different averaged means. The Hessian-vector product has to match a
// central difference of the dispatched BMA mean gradient, whose grid
// runBMAGrid centres. The difference converges at second order: at this
// step it is within 2e-5 of the product, relative to the largest entry.
TEST_F(BMADispatchTest, MixtureMeanHessianSharesTheMeanGridCentre)
{
    const auto check = [](double y_scale) {
        SCOPED_TRACE(::testing::Message() << "y_scale=" << y_scale);
        BmaFixture data;
        setupBmaFixture(data);
        const Observation training = trainingObservation(data);
        data.model.restoreOutputTransform(0.0, y_scale, true);
        ASSERT_EQ(
            data.model.setLikelihoodNoiseVariance(1.0e-4, training),
            GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
        data.model.setUncertaintyMode(UncertaintyMode::BMA);

        const Coord at = training.R.topRows(1);
        Eigen::VectorXd direction =
            (training.R.row(1) - training.R.row(0)).transpose();
        direction.normalize();
        Eigen::VectorXd action;
        ASSERT_TRUE(data.model.calculateMeanHessianVectorDispatched(
            at, direction, action));
        ASSERT_EQ(action.size(), direction.size());
        ASSERT_TRUE(action.allFinite());

        const double step = 1.0e-6;
        Observation probe;
        probe.R.resize(2, at.cols());
        probe.R.row(0) = at.row(0) + step * direction.transpose();
        probe.R.row(1) = at.row(0) - step * direction.transpose();
        data.model.calculatePotentialDispatched(probe);
        ASSERT_TRUE(probe.G.allFinite());
        const Eigen::VectorXd difference =
            (probe.G.row(0) - probe.G.row(1)).transpose() / (2.0 * step);

        const double scale = difference.lpNorm<Eigen::Infinity>();
        ASSERT_GT(scale, 0.0);
        for (Eigen::Index i = 0; i < action.size(); ++i) {
            EXPECT_NEAR(action(i), difference(i), 1.0e-3 * scale) << i;
        }
    };
    check(0.1);
    check(20.0);
}

// y_scale 1e-155 squares to a positive subnormal. Physical noise 1e-4
// divided by that square is a finite training variance whose log10 grid
// is usable, so the centre is the converted value and the fitted targets
// have to be divided by the scale. Leaving them in the previous rebuild's
// units makes the gap match neither centre.
TEST_F(BMADispatchTest, SubnormalSquareWithUsableTrainingNoiseUsesScaledTargets)
{
    using Convention = GaussianProcessRegression::VarianceConvention;
    const double y_scale = 1e-155;
    const double physical = 1e-4;
    BmaFixture data;
    setupBmaFixture(data);
    const Observation training = trainingObservation(data);
    ASSERT_EQ(
        data.model.setLikelihoodNoiseVariance(physical, training),
        GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
    ASSERT_DOUBLE_EQ(data.model.outputScale(), 1.0);
    data.model.restoreOutputTransform(0.0, y_scale, true);
    ASSERT_DOUBLE_EQ(data.model.outputScale(), y_scale);
    ASSERT_DOUBLE_EQ(data.model.getSigma2(), physical);
    ASSERT_DOUBLE_EQ(data.model.getLikGaussian().getSigma2(), physical);

    const double scale2 = y_scale * y_scale;
    ASSERT_TRUE(std::isfinite(scale2) && scale2 > 0.0);
    ASSERT_LT(scale2, std::numeric_limits<double>::min());
    const double training_noise = physical / scale2;
    ASSERT_TRUE(std::isfinite(training_noise) && training_noise > 0.0);
    ASSERT_NE(training_noise, physical);
    const double log_noise = std::log10(training_noise);
    ASSERT_TRUE(std::isfinite(log_noise));
    ASSERT_TRUE(std::isfinite(std::pow(10.0, log_noise)));
    ASSERT_TRUE(std::isfinite(std::pow(10.0, log_noise - 2.0)));

    const auto variance_of = [&](Convention convention) {
        data.model.setVarianceConvention(convention);
        data.model.setUncertaintyMode(UncertaintyMode::BMA);
        Observation variance;
        variance.R = training.R;
        data.model.calculateVarianceBMA(variance);
        return variance;
    };
    const Observation predictive = variance_of(Convention::Predictive);
    const Observation latent = variance_of(Convention::Latent);
    ASSERT_TRUE(predictive.E.allFinite());
    ASSERT_TRUE(latent.E.allFinite());
    ASSERT_TRUE(predictive.G.allFinite());
    ASSERT_TRUE(latent.G.allFinite());

    Eigen::VectorXd scaled = data.y;
    scaled /= y_scale;
    const double scaled_centre =
        posteriorMeanGridNoise(data.model, scaled, training_noise);
    const double diagonal_centre =
        posteriorMeanGridNoise(data.model, data.y, physical);
    ASSERT_GT(scaled_centre, 0.0);
    ASSERT_GT(diagonal_centre, 0.0);

    const auto expect_gap = [&](double gap, const char* label) {
        ASSERT_TRUE(std::isfinite(gap)) << label;
        EXPECT_NEAR(gap, scaled_centre, 1.0e-6 * scaled_centre) << label;
        EXPECT_GT(std::abs(gap - diagonal_centre),
                  0.25 * std::max(diagonal_centre, scaled_centre))
            << label;
    };
    for (Eigen::Index i = 0; i < predictive.E.cols(); ++i) {
        expect_gap(predictive.E(0, i) - latent.E(0, i), "energy");
    }
    for (Eigen::Index c = 0; c < predictive.G.cols(); ++c) {
        for (Eigen::Index i = 0; i < predictive.G.rows(); ++i) {
            expect_gap(predictive.G(i, c) - latent.G(i, c), "gradient");
        }
    }
    const double gap0 = predictive.E(0, 0) - latent.E(0, 0);
    EXPECT_DOUBLE_EQ(gap0, scaled_centre);

    data.model.setUncertaintyMode(UncertaintyMode::BMA);
    const Coord at = training.R.topRows(1);
    const Eigen::VectorXd direction = training.R.row(1).transpose();
    Eigen::VectorXd action;
    EXPECT_TRUE(
        data.model.calculateMeanHessianVectorDispatched(at, direction, action));
    EXPECT_EQ(action.size(), direction.size());
    EXPECT_TRUE(action.allFinite());
}

// y_scale = sqrt(DBL_MIN) squares to DBL_MIN, a normal binary64, so the
// scale converts units. Physical noise 4 divided by that square overflows
// and the training grid is not the converting centre. The restore still
// divides by the caller's scale. The predictive and latent variances then
// agree, and the gap matches a rebuild at zero.
TEST_F(BMADispatchTest,
       NormalMinimumSquareWithOverflowingQuotientUsesLikelihoodNoise)
{
    using Convention = GaussianProcessRegression::VarianceConvention;
    const double y_scale = std::sqrt(std::numeric_limits<double>::min());
    const double physical = 4.0;
    BmaFixture data;
    setupBmaFixture(data);
    const Observation training = trainingObservation(data);
    ASSERT_EQ(
        data.model.setLikelihoodNoiseVariance(physical, training),
        GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
    ASSERT_DOUBLE_EQ(data.model.outputScale(), 1.0);
    data.model.restoreOutputTransform(0.0, y_scale, true);
    ASSERT_DOUBLE_EQ(data.model.outputScale(), y_scale);
    ASSERT_DOUBLE_EQ(data.model.getSigma2(), physical);
    ASSERT_DOUBLE_EQ(data.model.getLikGaussian().getSigma2(), physical);

    const double scale2 = y_scale * y_scale;
    ASSERT_DOUBLE_EQ(scale2, std::numeric_limits<double>::min());
    ASSERT_FALSE(std::isfinite(physical / scale2));

    const auto variance_of = [&](Convention convention) {
        data.model.setVarianceConvention(convention);
        data.model.setUncertaintyMode(UncertaintyMode::BMA);
        Observation variance;
        variance.R = training.R;
        data.model.calculateVarianceBMA(variance);
        return variance;
    };
    const Observation predictive = variance_of(Convention::Predictive);
    const Observation latent = variance_of(Convention::Latent);
    ASSERT_TRUE(predictive.E.allFinite());
    ASSERT_TRUE(latent.E.allFinite());
    ASSERT_TRUE(predictive.G.allFinite());
    ASSERT_TRUE(latent.G.allFinite());

    const double gap0 = predictive.E(0, 0) - latent.E(0, 0);
    EXPECT_DOUBLE_EQ(gap0, 0.0);
    for (Eigen::Index c = 0; c < predictive.G.cols(); ++c) {
        for (Eigen::Index i = 0; i < predictive.G.rows(); ++i) {
            const double gap = predictive.G(i, c) - latent.G(i, c);
            EXPECT_DOUBLE_EQ(gap, 0.0);
        }
    }

    data.model.setUncertaintyMode(UncertaintyMode::BMA);
    const Coord at = training.R.topRows(1);
    const Eigen::VectorXd direction = training.R.row(1).transpose();
    Eigen::VectorXd action;
    EXPECT_TRUE(
        data.model.calculateMeanHessianVectorDispatched(at, direction, action));
    EXPECT_EQ(action.size(), direction.size());
    EXPECT_TRUE(action.allFinite());
}

namespace {

// The restored model and one that then takes the same observations through
// updateModelWithFullData have to agree. The rebuild is the oracle: it
// divides by every positive non-unit scale, which is what a converting
// restore has to do as well.
void expectRestoreMatchesRebuild(GaussianProcessRegression& restored,
                                 GaussianProcessRegression& rebuilt,
                                 const Observation& training)
{
    rebuilt.updateModelWithFullData(training);
    Observation got;
    got.R = training.R;
    Observation want;
    want.R = training.R;
    restored.calculatePotentialDispatched(got);
    rebuilt.calculatePotentialDispatched(want);
    ASSERT_GT(got.E.size(), 0);
    ASSERT_EQ(got.E.rows(), want.E.rows());
    ASSERT_EQ(got.E.cols(), want.E.cols());
    ASSERT_EQ(got.G.rows(), want.G.rows());
    ASSERT_EQ(got.G.cols(), want.G.cols());
    for (Eigen::Index c = 0; c < got.E.cols(); ++c) {
        for (Eigen::Index r = 0; r < got.E.rows(); ++r) {
            EXPECT_DOUBLE_EQ(got.E(r, c), want.E(r, c)) << r << "," << c;
        }
    }
    for (Eigen::Index c = 0; c < got.G.cols(); ++c) {
        for (Eigen::Index r = 0; r < got.G.rows(); ++r) {
            EXPECT_DOUBLE_EQ(got.G(r, c), want.G(r, c)) << r << "," << c;
        }
    }
}

// BMA mean at the first training geometry. A skipped mean edit leaves this
// at the previous centre; a rebuild moves it.
double firstBmaEnergy(GaussianProcessRegression& model,
                      const Observation& training)
{
    Observation query;
    query.R = training.R.topRows(1);
    model.calculatePotentialBMA(query);
    return query.E(0, 0);
}

// setLikelihoodNoiseVariance writes the diagonal at scale 2.5. The helper
// checks it equals the converted training noise. A mean-only restore at
// that scale must then re-centre the fitted targets and match a full rebuild.
void restoreMeanAfterLikelihoodNoise(BmaFixture& data, bool noise_before_scale,
                                     double mean)
{
    setupBmaFixture(data);
    const Observation training = trainingObservation(data);
    if (noise_before_scale) {
        ASSERT_EQ(
            data.model.setLikelihoodNoiseVariance(1.0e-4, &training),
            GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
    }
    data.model.restoreOutputTransform(0.0, 2.5, true);
    ASSERT_EQ(
        data.model.setLikelihoodNoiseVariance(1.0e-4, &training),
        GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
    ASSERT_DOUBLE_EQ(data.model.outputScale(), 2.5);
    const double training_noise = data.model.getSigma2() / (2.5 * 2.5);
    ASSERT_DOUBLE_EQ(data.model.getLikGaussian().getSigma2(), training_noise);
    data.model.restoreOutputTransform(mean, 2.5, true);
    ASSERT_DOUBLE_EQ(data.model.outputMean(), mean);
    ASSERT_DOUBLE_EQ(data.model.outputScale(), 2.5);
    ASSERT_DOUBLE_EQ(data.model.getLikGaussian().getSigma2(), training_noise);
}

AtomsConfiguration twoAtomConfiguration()
{
    AtomsConfiguration cfg;
    const Index_t n_atoms = 2;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 0.9, 0.0, 0.0;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    cfg.atoms_mov.positions.resize(1, 3 * n_atoms);
    cfg.atoms_mov.positions = cfg.positions;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

// Energies 10*(1/2)(r-1)^2+3 and gradients scaled by 10, the two-atom set
// whose sample mean is 3.1583333333333332 and whose sample scale is the
// non-unit value setHyperparameters stores.
Observation scaledTwoAtomObservation()
{
    const int n = 6;
    const double r[n] = {0.80, 0.90, 1.00, 1.10, 1.20, 1.30};
    Observation obs;
    obs.R.resize(n, 6);
    obs.E.resize(n, 1);
    obs.G.resize(n, 6);
    obs.G.setZero();
    for (int i = 0; i < n; ++i) {
        obs.R.row(i) << 0.0, 0.0, 0.0, r[i], 0.0, 0.0;
        const double d = r[i] - 1.0;
        obs.E(i, 0) = 10.0 * (0.5 * d * d) + 3.0;
        obs.G(i, 3) = 10.0 * d;
    }
    return obs;
}

void restoreMeanAfterScaledTwoAtomHyperparameters(
    GaussianProcessRegression& model, const Observation& training,
    const AtomsConfiguration& cfg)
{
    InputParameters params;
    params.gp_sigma2.value = 1.0e-4;
    params.sigma2.value = 1.0e-4;
    params.jitter_sigma2.value = 1.0e-10;
    params.magnSigma2.value = 4.0;
    params.constSigma2.value = 0.0;
    params.report_level.value = 0;
    model.initialize(params, cfg);
    model.setHssvdBackend(false);
    model.setDisableOutputNormalization(true);
    model.setHyperparameters(training, cfg, false, false, false);
    GPRSetup setup;
    setup.sigma2 = 1.0e-4;
    setup.jitter_sigma2 = 1.0e-10;
    model.setParameters(setup);
    model.getLikGaussian().setSigma2(1.0e-4);
    model.getConstantCovarianceFunction().setConstSigma2(0.0);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, cfg.n_pt);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.0);
    model.getSexpAtCovarianceFunction().setMagnSigma2(4.0);
    model.getSexpAtCovarianceFunction().setConfInfo(cfg);
    model.updateModelWithFullData(training);
    ASSERT_DOUBLE_EQ(model.outputScale(), 1.0);

    model.setDisableOutputNormalization(false);
    model.setHyperparameters(training, cfg, false, false, false);
    const double scale = model.outputScale();
    const double mean = model.outputMean();
    ASSERT_DOUBLE_EQ(scale, 0.16557978942693058);
    ASSERT_DOUBLE_EQ(mean, 3.1583333333333332);
    ASSERT_DOUBLE_EQ(model.getSigma2(), 1.0e-4);
    const double training_noise = model.getSigma2() / (scale * scale);
    ASSERT_DOUBLE_EQ(model.getLikGaussian().getSigma2(), training_noise);
    model.restoreOutputTransform(mean + 1.0, scale, true);
    ASSERT_DOUBLE_EQ(model.outputMean(), mean + 1.0);
    ASSERT_DOUBLE_EQ(model.outputScale(), scale);
    ASSERT_DOUBLE_EQ(model.getLikGaussian().getSigma2(), training_noise);
}

}  // namespace

// setLikelihoodNoiseVariance(1e-4), restore(0, 2.5), set it again so the
// diagonal equals the training noise, then restore(3, 2.5). The mean edit
// has to match a rebuild at that transform.
TEST_F(BMADispatchTest, MeanOnlyRestoreAfterSecondLikelihoodNoiseMatchesRebuild)
{
    BmaFixture restored;
    BmaFixture rebuilt;
    restoreMeanAfterLikelihoodNoise(restored, true, 3.0);
    restoreMeanAfterLikelihoodNoise(rebuilt, true, 3.0);
    const Observation training = trainingObservation(restored);
    expectRestoreMatchesRebuild(restored.model, rebuilt.model, training);
    EXPECT_DOUBLE_EQ(firstBmaEnergy(restored.model, training),
                     -1.2000020699482303);
    EXPECT_DOUBLE_EQ(firstBmaEnergy(rebuilt.model, training),
                     -1.2000020699482303);
}

// restore(0, 2.5), setLikelihoodNoiseVariance(1e-4) on the training rows,
// then restore(1, 2.5). The mean-only restore has to re-centre the fitted
// targets and match a full rebuild at that same scale.
TEST_F(BMADispatchTest, MeanOnlyRestoreAfterLikelihoodRebuildMatchesRebuild)
{
    BmaFixture restored;
    BmaFixture rebuilt;
    restoreMeanAfterLikelihoodNoise(restored, false, 1.0);
    restoreMeanAfterLikelihoodNoise(rebuilt, false, 1.0);
    const Observation training = trainingObservation(restored);
    expectRestoreMatchesRebuild(restored.model, rebuilt.model, training);
    EXPECT_DOUBLE_EQ(firstBmaEnergy(restored.model, training),
                     -0.40000104422344496);
    EXPECT_DOUBLE_EQ(firstBmaEnergy(rebuilt.model, training),
                     -0.40000104422344496);
}

// setHyperparameters on the dispatch fixture stores scale
// 0.0002619819943263695 and a diagonal equal to that training noise. A
// mean-only restore at the same scale has to move the fitted targets.
TEST_F(BMADispatchTest, MeanOnlyRestoreAfterSetHyperparametersMatchesRebuild)
{
    BmaFixture restored;
    BmaFixture rebuilt;
    setupBmaFixture(restored);
    setupBmaFixture(rebuilt);
    const Observation training = trainingObservation(restored);
    const Observation rebuilt_training = trainingObservation(rebuilt);
    ASSERT_EQ(
        restored.model.setLikelihoodNoiseVariance(1.0e-4, &training),
        GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
    ASSERT_EQ(
        rebuilt.model.setLikelihoodNoiseVariance(1.0e-4, &rebuilt_training),
        GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
    restored.model.setDisableOutputNormalization(false);
    rebuilt.model.setDisableOutputNormalization(false);
    restored.model.setHyperparameters(training, restored.model.getAtomsConfig(),
                                      false, false, false);
    rebuilt.model.setHyperparameters(
        rebuilt_training, rebuilt.model.getAtomsConfig(), false, false, false);
    constexpr double scale = 0.0002619819943263695;
    constexpr double mean = 0.0001852492447369515;
    ASSERT_DOUBLE_EQ(restored.model.outputScale(), scale);
    ASSERT_DOUBLE_EQ(restored.model.outputMean(), mean);
    const double training_noise = restored.model.getSigma2() / (scale * scale);
    ASSERT_DOUBLE_EQ(restored.model.getLikGaussian().getSigma2(),
                     training_noise);
    restored.model.restoreOutputTransform(mean + 1.0, scale, true);
    rebuilt.model.restoreOutputTransform(mean + 1.0, scale, true);
    ASSERT_DOUBLE_EQ(restored.model.outputMean(), mean + 1.0);
    ASSERT_DOUBLE_EQ(restored.model.getLikGaussian().getSigma2(),
                     training_noise);
    expectRestoreMatchesRebuild(restored.model, rebuilt.model, training);
    EXPECT_DOUBLE_EQ(firstBmaEnergy(restored.model, training),
                     -3817.7177665860509);
    EXPECT_DOUBLE_EQ(firstBmaEnergy(rebuilt.model, training),
                     -3817.7177665860509);
}

// The scaled two-atom set stores scale 0.16557978942693058 and mean
// 3.1583333333333332. restore(mean+1, same scale) has to match a rebuild.
TEST_F(BMADispatchTest,
       ScaledTwoAtomMeanOnlyRestoreAfterSetHyperparametersMatchesRebuild)
{
    const AtomsConfiguration cfg = twoAtomConfiguration();
    const Observation training = scaledTwoAtomObservation();
    GaussianProcessRegression restored;
    GaussianProcessRegression rebuilt;
    restoreMeanAfterScaledTwoAtomHyperparameters(restored, training, cfg);
    restoreMeanAfterScaledTwoAtomHyperparameters(rebuilt, training, cfg);
    expectRestoreMatchesRebuild(restored, rebuilt, training);
    // Cholesky potential at r = 1.55. A skipped mean edit is this value
    // plus one; the rebuild is the value below. ScaLAPACK's tile-ordered
    // factor rounds in another order than Eigen's.
#ifdef GPR_LINALG_SCALAPACK
    constexpr double expected = 3.7723208801810317;
#else
    constexpr double expected = 3.7723208801774168;
#endif
    const auto energy_at = [](GaussianProcessRegression& model, double r) {
        Observation query;
        query.R.resize(1, 6);
        query.R << 0.0, 0.0, 0.0, r, 0.0, 0.0;
        model.calculatePotentialDispatched(query);
        return query.E(0, 0);
    };
    EXPECT_DOUBLE_EQ(energy_at(restored, 1.55), expected);
    EXPECT_DOUBLE_EQ(energy_at(rebuilt, 1.55), expected);
}

// setupBmaFixture passes GPRSetup::clear() to setParameters. That setup
// stores sigma2 = 0 and jitter_sigma2 = 0, and the fixture sets the
// likelihood diagonal to 1e-8. A scale of 4 has a real square, but the
// training noise is 0, so its grid is not usable and the centre stays on
// the unscaled 1e-6 value. updateModelWithFullData still divides the
// targets by 4. A restore that keeps the divisor at 1 then multiplies the
// prediction by 4.
TEST_F(BMADispatchTest, ZeroPhysicalVarianceRestoreMatchesRebuild)
{
    const auto prepare = [](BmaFixture& data) {
        setupBmaFixture(data);
        data.model.setHssvdBackend(true);
        data.model.setDisableOutputNormalization(false);
        data.model.setRigidNullDeflation(false);
        data.model.setUncertaintyMode(UncertaintyMode::MAP);
        ASSERT_DOUBLE_EQ(data.model.getSigma2(), 0.0);
        ASSERT_DOUBLE_EQ(data.model.getJitterSigma2(), 0.0);
        ASSERT_DOUBLE_EQ(data.model.getLikGaussian().getSigma2(), 1.0e-8);
        ASSERT_FALSE(data.model.getDisableOutputNormalization());
        data.model.restoreOutputTransform(0.0, 4.0, true);
        ASSERT_DOUBLE_EQ(data.model.outputMean(), 0.0);
        ASSERT_DOUBLE_EQ(data.model.outputScale(), 4.0);
        ASSERT_TRUE(data.model.outputMeanFrozen());
        ASSERT_DOUBLE_EQ(data.model.getSigma2(), 0.0);
        ASSERT_DOUBLE_EQ(data.model.getLikGaussian().getSigma2(), 1.0e-8);
    };

    BmaFixture restored;
    BmaFixture rebuilt;
    prepare(restored);
    prepare(rebuilt);
    const Observation training = trainingObservation(restored);
    expectRestoreMatchesRebuild(restored.model, rebuilt.model, training);

    const auto dispatched_energy = [](GaussianProcessRegression& model,
                                      const Observation& rows) {
        model.setUncertaintyMode(UncertaintyMode::MAP);
        Observation query;
        query.R = rows.R.topRows(1);
        model.calculatePotentialDispatched(query);
        return query.E(0, 0);
    };
    EXPECT_DOUBLE_EQ(dispatched_energy(restored.model, training),
                     0.00010935537475918722);
    EXPECT_DOUBLE_EQ(dispatched_energy(rebuilt.model, training),
                     0.00010935537475918722);
    EXPECT_DOUBLE_EQ(firstBmaEnergy(restored.model, training),
                     -8.9685486534522004e-07);
    EXPECT_DOUBLE_EQ(firstBmaEnergy(rebuilt.model, training),
                     -8.9685486534522004e-07);
}

// sqrt(DBL_MIN) squares to DBL_MIN, so the scale converts units. Physical
// noise 4 makes the training grid overflow, which is not the converting
// centre. The restore still has to match updateModelWithFullData.
TEST_F(BMADispatchTest, MinimumNormalSquareRestoreMatchesRebuild)
{
    const double y_scale = std::sqrt(std::numeric_limits<double>::min());
    ASSERT_DOUBLE_EQ(y_scale * y_scale, std::numeric_limits<double>::min());
    const auto prepare = [&](BmaFixture& data) {
        setupBmaFixture(data);
        const Observation training = trainingObservation(data);
        ASSERT_EQ(
            data.model.setLikelihoodNoiseVariance(4.0, training),
            GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
        data.model.restoreOutputTransform(0.0, y_scale, true);
        ASSERT_DOUBLE_EQ(data.model.outputScale(), y_scale);
        ASSERT_DOUBLE_EQ(data.model.getSigma2(), 4.0);
        ASSERT_DOUBLE_EQ(data.model.getLikGaussian().getSigma2(), 4.0);
        ASSERT_FALSE(std::isfinite(4.0 / (y_scale * y_scale)));
    };

    BmaFixture restored;
    BmaFixture rebuilt;
    prepare(restored);
    prepare(rebuilt);
    const Observation training = trainingObservation(restored);
    expectRestoreMatchesRebuild(restored.model, rebuilt.model, training);

    const auto dispatched_energy = [](GaussianProcessRegression& model,
                                      const Observation& rows) {
        Observation query;
        query.R = rows.R.topRows(1);
        model.calculatePotentialDispatched(query);
        return query.E(0, 0);
    };
    EXPECT_DOUBLE_EQ(dispatched_energy(restored.model, training),
                     6.1749739882919222e-05);
    EXPECT_DOUBLE_EQ(dispatched_energy(rebuilt.model, training),
                     6.1749739882919222e-05);

    const auto energy_gap = [](GaussianProcessRegression& model,
                               const Observation& rows) {
        using Convention = GaussianProcessRegression::VarianceConvention;
        model.setUncertaintyMode(UncertaintyMode::BMA);
        const auto variance_of = [&](Convention convention) {
            model.setVarianceConvention(convention);
            Observation variance;
            variance.R = rows.R;
            model.calculateVarianceBMA(variance);
            return variance;
        };
        const Observation predictive = variance_of(Convention::Predictive);
        const Observation latent = variance_of(Convention::Latent);
        return predictive.E(0, 0) - latent.E(0, 0);
    };
    EXPECT_DOUBLE_EQ(energy_gap(restored.model, training), 0.0);
    EXPECT_DOUBLE_EQ(energy_gap(rebuilt.model, training), 0.0);
}

// y_scale 1e-155 squares to a subnormal and the fixture's physical
// variance is 0, so the model-averaging training grid is not usable.
// updateModelWithFullData still divides by the scale. A restore that
// keeps the previous targets predicts the new mean alone, and gradients
// 155 decades too small.
TEST_F(BMADispatchTest,
       SubnormalSquareZeroPhysicalVarianceRestoreMatchesRebuild)
{
    const double y_scale = 1e-155;
    const auto prepare = [&](BmaFixture& data) {
        setupBmaFixture(data);
        data.model.setUncertaintyMode(UncertaintyMode::MAP);
        ASSERT_DOUBLE_EQ(data.model.getSigma2(), 0.0);
        data.model.restoreOutputTransform(0.5, y_scale, true);
        ASSERT_DOUBLE_EQ(data.model.outputMean(), 0.5);
        ASSERT_DOUBLE_EQ(data.model.outputScale(), y_scale);
    };
    BmaFixture restored;
    BmaFixture rebuilt;
    prepare(restored);
    prepare(rebuilt);
    const Observation training = trainingObservation(restored);
    expectRestoreMatchesRebuild(restored.model, rebuilt.model, training);
}

// Physical noise 1e10 over the subnormal square 1e-310 overflows, so the
// training grid is not usable. A mean-only restore at that scale has to
// move the fitted targets as a rebuild does.
TEST_F(BMADispatchTest,
       SubnormalSquareOverflowingGridMeanOnlyRestoreMatchesRebuild)
{
    const double y_scale = 1e-155;
    const auto prepare = [&](BmaFixture& data) {
        setupBmaFixture(data);
        data.model.setUncertaintyMode(UncertaintyMode::MAP);
        const Observation training = trainingObservation(data);
        (void)data.model.setLikelihoodNoiseVariance(1.0e10, training);
        data.model.restoreOutputTransform(0.0, y_scale, true);
        ASSERT_FALSE(
            std::isfinite(data.model.getSigma2() / (y_scale * y_scale)));
        data.model.restoreOutputTransform(1.0, y_scale, true);
        ASSERT_DOUBLE_EQ(data.model.outputMean(), 1.0);
    };
    BmaFixture restored;
    BmaFixture rebuilt;
    prepare(restored);
    prepare(rebuilt);
    const Observation training = trainingObservation(restored);
    expectRestoreMatchesRebuild(restored.model, rebuilt.model, training);
}

// y_scale 1e160 squares to +inf. updateModelWithFullData divides by it
// regardless, so the restore has to as well.
TEST_F(BMADispatchTest, OverflowingSquareRestoreMatchesRebuild)
{
    const double y_scale = 1e160;
    const auto prepare = [&](BmaFixture& data) {
        setupBmaFixture(data);
        data.model.setUncertaintyMode(UncertaintyMode::MAP);
        data.model.restoreOutputTransform(1.0, y_scale, true);
        ASSERT_FALSE(std::isfinite(y_scale * y_scale));
    };
    BmaFixture restored;
    BmaFixture rebuilt;
    prepare(restored);
    prepare(rebuilt);
    const Observation training = trainingObservation(restored);
    expectRestoreMatchesRebuild(restored.model, rebuilt.model, training);
}

// restore(0, 1e-155) with physical noise 1e-4 divides by the subnormal
// square's scale. A following restore(0, 1e160) that kept those targets
// would multiply them by 1e160 and predict +inf.
TEST_F(BMADispatchTest, SubnormalThenOverflowingSquareRestoreMatchesRebuild)
{
    const auto prepare = [](BmaFixture& data) {
        setupBmaFixture(data);
        data.model.setUncertaintyMode(UncertaintyMode::MAP);
        const Observation training = trainingObservation(data);
        ASSERT_EQ(
            data.model.setLikelihoodNoiseVariance(1.0e-4, training),
            GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Rebuilt);
        data.model.restoreOutputTransform(0.0, 1e-155, true);
        data.model.restoreOutputTransform(0.0, 1e160, true);
        ASSERT_DOUBLE_EQ(data.model.outputScale(), 1e160);
    };
    BmaFixture restored;
    BmaFixture rebuilt;
    prepare(restored);
    prepare(rebuilt);
    const Observation training = trainingObservation(restored);
    expectRestoreMatchesRebuild(restored.model, rebuilt.model, training);
}

}  // namespace tests
}  // namespace gpr
