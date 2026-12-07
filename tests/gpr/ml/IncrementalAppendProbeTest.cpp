// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <random>
#include <string>

#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/ml/GaussianProcessRegression.h"

namespace {

struct ThreadGuard {
    ThreadGuard()
    {
        setenv("OPENBLAS_NUM_THREADS", "1", 1);
        setenv("OMP_NUM_THREADS", "1", 1);
        setenv("MKL_NUM_THREADS", "1", 1);
    }
};

const ThreadGuard kOneBlasThread;

gpr::AtomsConfiguration pairConfiguration(double cutoff = 0.0,
                                          double width = 0.0)
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.positions.resize(1, 9);
    cfg.atoms_mov.positions << 0.0, 0.0, 0.0, 1.1, 0.2, 0.0, 0.3, 1.4, 0.5;
    cfg.atoms_mov.type.resize(1, 3);
    cfg.atoms_mov.type << 0, 0, 1;
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs.setConstant(1);
    cfg.atoms_froz_active.positions.resize(1, 6);
    cfg.atoms_froz_active.positions << 2.4, -0.3, 0.9, -1.2, 1.0, 1.6;
    cfg.atoms_froz_active.type.resize(1, 2);
    cfg.atoms_froz_active.type << 2, 2;
    cfg.pairtype.resize(3, 3);
    cfg.pairtype << 0, 1, 2, 1, 3, 4, 2, 4, 5;
    cfg.n_pt = 6;
    cfg.pair_cutoff = cutoff;
    cfg.pair_cutoff_width = width;
    return cfg;
}

Eigen::VectorXd pairTheta()
{
    Eigen::VectorXd theta(7);
    theta << std::log(0.8), std::log(0.35), std::log(0.5), std::log(0.7),
        std::log(0.45), std::log(0.6), std::log(0.9);
    return theta;
}

void prepare(gpr::GaussianProcessRegression& model,
             const gpr::AtomsConfiguration& cfg, bool geodesic)
{
    gpr::InputParameters params;
    params.report_level.value = 0;
    model.initialize(params, cfg);
    model.setDisableOutputNormalization(true);
    model.setHssvdBackend(false);
    model.setUseZBLPriorMean(false);
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    model.setParameters(setup);
    model.getLikGaussian().setSigma2(1.0e-4);
    model.getConstantCovarianceFunction().setConstSigma2(1.0);
    auto& sexpat = model.getSexpAtCovarianceFunction();
    sexpat.getLengthScaleRef().resize(1, cfg.n_pt);
    const Eigen::VectorXd theta = pairTheta();
    for (Eigen::Index t = 0; t < cfg.n_pt; ++t)
        sexpat.getLengthScaleRef()(0, t) = std::exp(theta(1 + t));
    sexpat.setMagnSigma2(std::exp(theta(0)));
    sexpat.setConfInfo(cfg);
    if (geodesic) {
        gpr::Coord path(4, cfg.atoms_mov.positions.cols());
        for (Eigen::Index frame = 0; frame < path.rows(); ++frame) {
            path.row(frame) = cfg.atoms_mov.positions;
            path(frame, 0) += 0.15 * static_cast<double>(frame);
            path(frame, 4) -= 0.08 * static_cast<double>(frame);
        }
        sexpat.setGeodesicHeatReferencePath(path, 0.35);
    }
    model.markHyperparametersFitted();
}

gpr::Observation makeObservation(const gpr::AtomsConfiguration& cfg,
                                 Eigen::Index n, unsigned seed,
                                 bool row_energy, bool duplicate_equal,
                                 bool duplicate_shifted)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, 0.08);
    gpr::Observation observation;
    observation.R.resize(n, 9);
    observation.G.resize(n, 9);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index c = 0; c < 9; ++c)
            observation.R(i, c) = cfg.atoms_mov.positions(0, c) + noise(rng);
        observation.G.row(i).setConstant(0.02 * static_cast<double>(i + 1));
        observation.G(i, 0) = 0.05 * static_cast<double>(i + 1);
        observation.G(i, 3) = -observation.G(i, 0);
    }
    if (duplicate_equal || duplicate_shifted) {
        observation.R.row(n - 1) = observation.R.row(0);
        observation.G.row(n - 1) = observation.G.row(0);
        if (duplicate_shifted) observation.G(n - 1, 1) += 0.2;
    }
    Eigen::VectorXd energy(n);
    for (Eigen::Index i = 0; i < n; ++i)
        energy(i) = 0.15 * static_cast<double>(i + 1);
    if (duplicate_equal) energy(n - 1) = energy(0);
    if (duplicate_shifted) energy(n - 1) = energy(0) + 0.4;
    if (row_energy) {
        observation.E.resize(1, n);
        observation.E.row(0) = energy.transpose();
    } else {
        observation.E = energy;
    }
    return observation;
}

gpr::Observation head(const gpr::Observation& all, Eigen::Index n)
{
    gpr::Observation out;
    out.R = all.R.topRows(n);
    out.G = all.G.topRows(n);
    if (all.E.rows() == 1)
        out.E = all.E.leftCols(n);
    else
        out.E = all.E.topRows(n);
    return out;
}

void expectClose(const char* name, double actual, double expected)
{
    const double scale = std::max(1.0, std::abs(expected));
    EXPECT_NEAR(actual, expected, 1.0e-10 * scale) << name;
}

void expectVector(const char* name, const Eigen::VectorXd& actual,
                  const Eigen::VectorXd& expected)
{
    ASSERT_EQ(actual.size(), expected.size()) << name;
    double worst = 0.0;
    Eigen::Index at = 0;
    for (Eigen::Index i = 0; i < actual.size(); ++i) {
        const double scale = std::max(1.0, std::abs(expected(i)));
        const double rel = std::abs(actual(i) - expected(i)) / scale;
        if (rel > worst) {
            worst = rel;
            at = i;
        }
    }
    EXPECT_LT(worst, 1.0e-10)
        << name << " worst relative " << worst << " at " << at
        << " actual " << actual(at) << " expected " << expected(at);
}

void expectMatrix(const char* name, const gpr::EigenMatrix& actual,
                  const gpr::EigenMatrix& expected)
{
    ASSERT_EQ(actual.rows(), expected.rows()) << name;
    ASSERT_EQ(actual.cols(), expected.cols()) << name;
    const double scale = std::max(1.0, expected.norm());
    EXPECT_LT((actual - expected).norm(), 1.0e-10 * scale) << name;
}

void expectPredictions(gpr::GaussianProcessRegression& grown,
                       gpr::GaussianProcessRegression& fresh,
                       const gpr::Observation& query)
{
    gpr::Observation mean = query;
    gpr::Observation mean_fresh = query;
    grown.calculatePotential(mean);
    fresh.calculatePotential(mean_fresh);
    expectMatrix("energy", mean.E, mean_fresh.E);
    expectMatrix("gradient", mean.G, mean_fresh.G);
    gpr::Observation variance = query;
    gpr::Observation variance_fresh = query;
    grown.calculateVariance(variance);
    fresh.calculateVariance(variance_fresh);
    expectMatrix("energy variance", variance.E, variance_fresh.E);
    expectMatrix("gradient variance", variance.G, variance_fresh.G);
    expectVector("alpha", grown.getAlpha(), fresh.getAlpha());
    const auto& grown_L = grown.getL();
    const auto& fresh_L = fresh.getL();
    ASSERT_EQ(grown_L.rows(), fresh_L.rows());
    double grown_logdet = 0.0;
    double fresh_logdet = 0.0;
    for (Eigen::Index i = 0; i < grown_L.rows(); ++i) {
        grown_logdet += std::log(grown_L(i, i));
        fresh_logdet += std::log(fresh_L(i, i));
    }
    expectClose("logdet", grown_logdet, fresh_logdet);
    expectVector("inverse diagonal", grown.trainingInverseDiagonalForTesting(),
                 fresh.trainingInverseDiagonalForTesting());
    const auto grown_loo = grown.calibrateLeaveOneOut(0.9);
    const auto fresh_loo = fresh.calibrateLeaveOneOut(0.9);
    expectClose("loo coverage", grown_loo.empirical_coverage,
                fresh_loo.empirical_coverage);
    expectClose("loo rms", grown_loo.rms_standardized_residual,
                fresh_loo.rms_standardized_residual);
    expectMatrix("covariance", grown.trainingCovarianceForTesting(),
                 fresh.trainingCovarianceForTesting());
}

gpr::Observation queryNear(const gpr::AtomsConfiguration& cfg)
{
    gpr::Observation query;
    query.R.resize(2, 9);
    query.R.row(0) = cfg.atoms_mov.positions;
    query.R.row(1) = cfg.atoms_mov.positions;
    query.R(1, 0) += 0.2;
    query.R(1, 4) -= 0.1;
    return query;
}

void growOneByOne(gpr::GaussianProcessRegression& model,
                  const gpr::Observation& all)
{
    ASSERT_TRUE(model.isDecomposedSuccessfully());
    for (Eigen::Index n = 3; n <= all.R.rows(); ++n) {
        const auto before = model.incrementalCholeskyUpdatesForTesting();
        ASSERT_TRUE(model.trainingFactorAppendable(n))
            << "refused append to " << n;
        model.updateModelWithFullData(head(all, n));
        ASSERT_TRUE(model.isDecomposedSuccessfully());
        EXPECT_EQ(model.incrementalCholeskyUpdatesForTesting(), before + 1)
            << "growth to " << n << " did not append";
    }
}

void compareGrowth(const gpr::AtomsConfiguration& cfg, const char* label,
                   bool geodesic, bool row_energy, bool duplicate_equal,
                   bool duplicate_shifted)
{
    SCOPED_TRACE(label);
    const gpr::Observation all = makeObservation(
        cfg, 4, 23, row_energy, duplicate_equal, duplicate_shifted);
    gpr::GaussianProcessRegression grown;
    gpr::GaussianProcessRegression fresh;
    prepare(grown, cfg, geodesic);
    prepare(fresh, cfg, geodesic);
    // Touch the inverse diagonal before the first append so the border
    // update, not a lazy rebuild, is what the later query reads.
    grown.updateModelWithFullData(head(all, 2));
    ASSERT_TRUE(grown.isDecomposedSuccessfully());
    (void)grown.trainingInverseDiagonalForTesting();
    (void)grown.calibrateLeaveOneOut(0.9);
    growOneByOne(grown, all);
    fresh.updateModelWithFullData(all);
    ASSERT_TRUE(fresh.isDecomposedSuccessfully());
    EXPECT_EQ(fresh.incrementalCholeskyUpdatesForTesting(), 0u);
    expectPredictions(grown, fresh, queryNear(cfg));
}

}  // namespace

TEST(IncrementalAppendProbe, SequentialGrowthMatchesFreshFactor)
{
    compareGrowth(pairConfiguration(), "plain", false, true, false, false);
}

TEST(IncrementalAppendProbe, EqualDuplicateMatchesFreshFactor)
{
    compareGrowth(pairConfiguration(), "duplicate-equal", false, true, true,
                  false);
}

TEST(IncrementalAppendProbe, ShiftedDuplicateMatchesFreshFactor)
{
    compareGrowth(pairConfiguration(), "duplicate-shifted", false, true, false,
                  true);
}

TEST(IncrementalAppendProbe, StableGeodesicMatchesFreshFactor)
{
    compareGrowth(pairConfiguration(), "geodesic", true, false, false, false);
}

TEST(IncrementalAppendProbe, EitherEnergyShapeAppendsTheFixedFactor)
{
    const auto cfg = pairConfiguration();
    for (const bool row_energy: {true, false}) {
        SCOPED_TRACE(row_energy);
        const gpr::Observation all =
            makeObservation(cfg, 4, 29, row_energy, false, false);
        if (row_energy) {
            ASSERT_EQ(all.E.rows(), 1);
            ASSERT_GT(all.E.cols(), 1);
        } else {
            ASSERT_EQ(all.E.cols(), 1);
            ASSERT_GT(all.E.rows(), 1);
        }
        gpr::GaussianProcessRegression grown;
        prepare(grown, cfg, false);
        grown.updateModelWithFullData(head(all, 2));
        ASSERT_TRUE(grown.isDecomposedSuccessfully());
        ASSERT_TRUE(grown.trainingFactorAppendable(all.R.rows()));
        const auto before = grown.incrementalCholeskyUpdatesForTesting();
        ASSERT_TRUE(grown.appendFixedHyperparameters(all));
        EXPECT_EQ(grown.incrementalCholeskyUpdatesForTesting(), before + 1);
        gpr::GaussianProcessRegression fresh;
        prepare(fresh, cfg, false);
        fresh.updateModelWithFullData(all);
        ASSERT_TRUE(fresh.isDecomposedSuccessfully());
        expectPredictions(grown, fresh, queryNear(cfg));
    }
}
