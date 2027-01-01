// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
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
                                 Eigen::Index n, unsigned seed, bool row_energy,
                                 bool duplicate_equal, bool duplicate_shifted)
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

constexpr double kFixedRelative = 1.0e-10;

void expectClose(const char* name, double actual, double expected,
                 double relative)
{
    const double scale = std::max(1.0, std::abs(expected));
    EXPECT_NEAR(actual, expected, relative * scale) << name;
}

void expectVector(const char* name, const Eigen::VectorXd& actual,
                  const Eigen::VectorXd& expected, double relative)
{
    ASSERT_EQ(actual.size(), expected.size()) << name;
    ASSERT_GT(expected.size(), 0) << name;
    ASSERT_TRUE(actual.allFinite() && expected.allFinite()) << name;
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
    EXPECT_LT(worst, relative)
        << name << " worst relative " << worst << " at " << at << " actual "
        << actual(at) << " expected " << expected(at);
}

void expectMatrix(const char* name, const gpr::EigenMatrix& actual,
                  const gpr::EigenMatrix& expected, double relative)
{
    ASSERT_EQ(actual.rows(), expected.rows()) << name;
    ASSERT_EQ(actual.cols(), expected.cols()) << name;
    const double scale = std::max(1.0, expected.norm());
    EXPECT_LT((actual - expected).norm(), relative * scale) << name;
}

struct Predictions {
    gpr::Observation mean;
    gpr::Observation variance;
    Eigen::VectorXd alpha;
    Eigen::VectorXd inverse_diagonal;
    gpr::EigenMatrix covariance;
    double logdet;
    double coverage;
    double residual;
};

// ScaLAPACK keeps one active solve slot per process. Read each fit while
// it owns that slot, before constructing a second posterior of the same size.
Predictions measure(gpr::GaussianProcessRegression& model,
                    const gpr::Observation& query)
{
    Predictions result;
    result.mean = query;
    result.variance = query;
    model.calculatePotential(result.mean);
    model.calculateVariance(result.variance);
    result.alpha = model.getAlpha();
    const auto factor = model.trainingLowerForTesting();
    EXPECT_GT(factor.rows(), 0);
    EXPECT_EQ(factor.rows(), factor.cols());
    result.logdet = 0.0;
    for (Eigen::Index i = 0; i < factor.rows(); ++i)
        result.logdet += std::log(factor(i, i));
    result.inverse_diagonal = model.trainingInverseDiagonalForTesting();
    const auto loo = model.calibrateLeaveOneOut(0.9);
    result.coverage = loo.empirical_coverage;
    result.residual = loo.rms_standardized_residual;
    result.covariance = model.trainingCovarianceForTesting();
    EXPECT_EQ(result.covariance.rows(), factor.rows());
    return result;
}

void expectPredictions(const Predictions& grown, const Predictions& fresh,
                       double relative)
{
    expectMatrix("energy", grown.mean.E, fresh.mean.E, relative);
    expectMatrix("gradient", grown.mean.G, fresh.mean.G, relative);
    expectMatrix("energy variance", grown.variance.E, fresh.variance.E,
                 relative);
    expectMatrix("gradient variance", grown.variance.G, fresh.variance.G,
                 relative);
    expectVector("alpha", grown.alpha, fresh.alpha, relative);
    expectClose("logdet", grown.logdet, fresh.logdet, relative);
    expectVector("inverse diagonal", grown.inverse_diagonal,
                 fresh.inverse_diagonal, relative);
    expectClose("loo coverage", grown.coverage, fresh.coverage, relative);
    expectClose("loo rms", grown.residual, fresh.residual, relative);
    expectMatrix("covariance", grown.covariance, fresh.covariance, relative);
}

// cond_2(K) = lambda_max / lambda_min of the training covariance. A
// backward-stable factorization moves a solved entry by about one unit
// of eps * cond_2(K) for each row of the factor, relative to that entry.
double toleranceFromCondition(const gpr::EigenMatrix& covariance)
{
    if (covariance.rows() == 0 || covariance.rows() != covariance.cols())
        throw std::logic_error("missing square training covariance");
    const gpr::EigenMatrix symmetric =
        0.5 * (covariance + covariance.transpose());
    Eigen::SelfAdjointEigenSolver<gpr::EigenMatrix> solver(symmetric);
    if (solver.info() != Eigen::Success)
        throw std::runtime_error("training covariance spectrum failed");
    const auto eigenvalues = solver.eigenvalues();
    const double lambda_min = eigenvalues(0);
    const double lambda_max = eigenvalues(eigenvalues.size() - 1);
    EXPECT_GT(lambda_min, 0.0);
    const double cond = lambda_max / lambda_min;
    const double tolerance = static_cast<double>(symmetric.rows()) *
                             std::numeric_limits<double>::epsilon() * cond;
    EXPECT_TRUE(std::isfinite(cond));
    EXPECT_GT(tolerance, 0.0);
    return tolerance;
}

gpr::Observation columnEnergyPrefix(const gpr::Observation& all, Eigen::Index n)
{
    gpr::Observation out = head(all, n);
    Eigen::VectorXd energy(n);
    for (Eigen::Index i = 0; i < n; ++i)
        energy(i) = all.E.rows() == 1 ? all.E(0, i) : all.E(i, 0);
    out.E = energy;
    return out;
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
        ASSERT_TRUE(model.appendFixedHyperparameters(head(all, n)))
            << "append to " << n;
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
    const auto query = queryNear(cfg);
    const auto appended = measure(grown, query);
    fresh.updateModelWithFullData(all);
    ASSERT_TRUE(fresh.isDecomposedSuccessfully());
    EXPECT_EQ(fresh.incrementalCholeskyUpdatesForTesting(), 0u);
    const auto reference = measure(fresh, query);
    expectPredictions(appended, reference, kFixedRelative);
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

#ifndef GPR_LINALG_SCALAPACK
// ScaLAPACK intentionally falls back to a fresh distributed factorization for
// geodesic heat kernels (Decompose.cpp) rather than bordered append.
TEST(IncrementalAppendProbe, StableGeodesicMatchesFreshFactor)
{
    compareGrowth(pairConfiguration(), "geodesic", true, false, false, false);
}
#endif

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
        const auto query = queryNear(cfg);
        const auto appended = measure(grown, query);
        fresh.updateModelWithFullData(all);
        ASSERT_TRUE(fresh.isDecomposedSuccessfully());
        const auto reference = measure(fresh, query);
        expectPredictions(appended, reference, kFixedRelative);
    }
}

TEST(IncrementalAppendProbe, RowEnergyOnColumnPrefixMatchesFreshFactor)
{
    static_assert(gpr::FieldMatrixd::IsRowMajor == 1);
    const auto cfg = pairConfiguration();
    for (const Eigen::Index old_n: {2, 3, 5, 8}) {
        SCOPED_TRACE(old_n);
        const Eigen::Index full_n = old_n + 1;
        const gpr::Observation all =
            makeObservation(cfg, full_n, 29, true, false, false);
        ASSERT_EQ(all.E.rows(), 1);
        ASSERT_EQ(all.E.cols(), full_n);
        const gpr::Observation prefix = columnEnergyPrefix(all, old_n);
        ASSERT_EQ(prefix.E.rows(), old_n);
        ASSERT_EQ(prefix.E.cols(), 1);
        for (Eigen::Index i = 0; i < old_n; ++i) {
            ASSERT_DOUBLE_EQ(prefix.E(i, 0), all.E(0, i));
            ASSERT_DOUBLE_EQ(prefix.E.data()[i], all.E.data()[i]);
        }

        gpr::GaussianProcessRegression grown;
        prepare(grown, cfg, false);
        grown.updateModelWithFullData(prefix);
        ASSERT_TRUE(grown.isDecomposedSuccessfully());
        ASSERT_EQ(grown.fullFitObservationCount(), old_n);
        const auto before = grown.incrementalCholeskyUpdatesForTesting();
        if (!grown.appendFixedHyperparameters(all)) {
            ADD_FAILURE() << "row " << all.E.rows() << "x" << all.E.cols()
                          << " onto column " << prefix.E.rows() << "x"
                          << prefix.E.cols();
            continue;
        }
        EXPECT_EQ(grown.incrementalCholeskyUpdatesForTesting(), before + 1);

        gpr::GaussianProcessRegression fresh;
        prepare(fresh, cfg, false);
        const auto query = queryNear(cfg);
        const auto appended = measure(grown, query);
        fresh.updateModelWithFullData(all);
        ASSERT_TRUE(fresh.isDecomposedSuccessfully());
        EXPECT_EQ(fresh.incrementalCholeskyUpdatesForTesting(), 0u);
        const auto reference = measure(fresh, query);
        const double tolerance = toleranceFromCondition(reference.covariance);
        SCOPED_TRACE(tolerance);
        expectPredictions(appended, reference, tolerance);
    }
}

TEST(IncrementalAppendProbe, ObservationAppendJoinsEitherEnergyShape)
{
    const auto cfg = pairConfiguration();
    for (const bool stored_row: {true, false}) {
        SCOPED_TRACE(stored_row);
        const gpr::Observation all =
            makeObservation(cfg, 5, 31, true, false, false);
        gpr::Observation stored =
            stored_row ? head(all, 3) : columnEnergyPrefix(all, 3);
        gpr::Observation added;
        added.R = all.R.bottomRows(2);
        added.G = all.G.bottomRows(2);
        if (stored_row) {
            added.E.resize(2, 1);
            added.E << all.E(0, 3), all.E(0, 4);
        } else {
            added.E = all.E.rightCols(2);
        }
        stored.append(added);
        ASSERT_EQ(stored.R.rows(), 5);
        ASSERT_EQ(stored.G.rows(), 5);
        ASSERT_EQ(stored.E.size(), 5);
        EXPECT_EQ(stored.E.rows() == 1, stored_row);
        for (Eigen::Index i = 0; i < 5; ++i)
            EXPECT_EQ(stored.E.data()[i], all.E(0, i)) << i;
    }

    gpr::Observation stored =
        columnEnergyPrefix(makeObservation(cfg, 3, 31, true, false, false), 3);
    gpr::Observation wide = stored;
    wide.E.resize(3, 2);
    wide.E.setZero();
    EXPECT_THROW(stored.append(wide), std::invalid_argument);
    EXPECT_EQ(stored.R.rows(), 3);
    EXPECT_EQ(stored.E.size(), 3);
}

TEST(IncrementalAppendProbe, ColumnRowsOnStoredRowEnergyMatchFreshFactor)
{
    const auto cfg = pairConfiguration();
    for (const Eigen::Index old_n: {2, 3, 5}) {
        SCOPED_TRACE(old_n);
        const gpr::Observation all =
            makeObservation(cfg, old_n + 2, 37, true, false, false);
        const gpr::Observation training = head(all, old_n);
        ASSERT_EQ(training.E.rows(), 1);
        gpr::Observation added;
        added.R = all.R.bottomRows(2);
        added.G = all.G.bottomRows(2);
        added.E.resize(2, 1);
        added.E << all.E(0, old_n), all.E(0, old_n + 1);

        gpr::GaussianProcessRegression grown;
        prepare(grown, cfg, false);
        grown.updateModelWithFullData(training);
        ASSERT_TRUE(grown.isDecomposedSuccessfully());
        gpr::Observation combined = training;
        combined.append(added);
        ASSERT_EQ(combined.E.size(), old_n + 2);
        const auto before = grown.incrementalCholeskyUpdatesForTesting();
        ASSERT_TRUE(grown.appendFixedHyperparameters(combined));
        EXPECT_EQ(grown.incrementalCholeskyUpdatesForTesting(), before + 1);

        gpr::GaussianProcessRegression fresh;
        prepare(fresh, cfg, false);
        const auto query = queryNear(cfg);
        const auto appended = measure(grown, query);
        fresh.updateModelWithFullData(all);
        ASSERT_TRUE(fresh.isDecomposedSuccessfully());
        const auto reference = measure(fresh, query);
        const double tolerance = toleranceFromCondition(reference.covariance);
        SCOPED_TRACE(tolerance);
        expectPredictions(appended, reference, tolerance);
    }
}

TEST(IncrementalAppendProbe, MismatchedPrefixRefusesFixedAppend)
{
    const auto cfg = pairConfiguration();
    for (const Eigen::Index old_n: {2, 3, 5, 8}) {
        SCOPED_TRACE(old_n);
        const gpr::Observation all =
            makeObservation(cfg, old_n + 1, 29, true, false, false);
        const gpr::Observation prefix = columnEnergyPrefix(all, old_n);
        ASSERT_EQ(all.E.rows(), 1);
        ASSERT_EQ(prefix.E.cols(), 1);

        gpr::Observation energy_off = all;
        energy_off.E(0, old_n - 1) += 0.25;
        ASSERT_NE(energy_off.E(0, old_n - 1), prefix.E(old_n - 1, 0));

        gpr::GaussianProcessRegression energy_model;
        prepare(energy_model, cfg, false);
        energy_model.updateModelWithFullData(prefix);
        ASSERT_TRUE(energy_model.isDecomposedSuccessfully());
        const Eigen::VectorXd energy_alpha = energy_model.getAlpha();
        ASSERT_FALSE(energy_model.appendFixedHyperparameters(energy_off));
        EXPECT_EQ(energy_model.fullFitObservationCount(), old_n);
        EXPECT_TRUE(energy_model.isDecomposedSuccessfully());
        EXPECT_EQ((energy_model.getAlpha() - energy_alpha).norm(), 0.0);

        gpr::Observation gradient_off = all;
        gradient_off.G(old_n - 1, 1) += 0.2;
        ASSERT_NE(gradient_off.G(old_n - 1, 1), prefix.G(old_n - 1, 1));
        for (Eigen::Index i = 0; i < old_n; ++i)
            ASSERT_DOUBLE_EQ(gradient_off.E.data()[i], prefix.E.data()[i]);

        gpr::GaussianProcessRegression gradient_model;
        prepare(gradient_model, cfg, false);
        gradient_model.updateModelWithFullData(prefix);
        ASSERT_TRUE(gradient_model.isDecomposedSuccessfully());
        const Eigen::VectorXd gradient_alpha = gradient_model.getAlpha();
        ASSERT_FALSE(gradient_model.appendFixedHyperparameters(gradient_off));
        EXPECT_EQ(gradient_model.fullFitObservationCount(), old_n);
        EXPECT_TRUE(gradient_model.isDecomposedSuccessfully());
        EXPECT_EQ((gradient_model.getAlpha() - gradient_alpha).norm(), 0.0);
    }
}

TEST(IncrementalAppendProbe, CoincidentEnergyRetainsKnownNoiseWithLargeOffset)
{
    // At equal geometries this kernel has zero energy-gradient covariance.
    // The scalar conditional variance is s * noise / (s + noise). The
    // reported energy variance also includes the fit's LOO calibration.
    const auto cfg = pairConfiguration();
    const auto train = makeObservation(cfg, 1, 43, true, false, false);
    gpr::GaussianProcessRegression model;
    prepare(model, cfg, false);
    constexpr double offset = 1.0e8;
    constexpr double noise = 1.0e-4;
    model.getConstantCovarianceFunction().setConstSigma2(offset);
    const double signal =
        offset + model.getSexpAtCovarianceFunction().getMagnSigma2();
    model.updateModelWithFullData(train);
    ASSERT_TRUE(model.isDecomposedSuccessfully());
    auto query = train;
    model.calculatePotential(query);
    const double gain = signal / (signal + noise);
    EXPECT_NEAR(query.E(0), gain * train.E(0), 1.0e-12);
    using Convention = gpr::GaussianProcessRegression::VarianceConvention;
    const double calibration = model.reportedVarianceCalibrationFactor();
    ASSERT_TRUE(std::isfinite(calibration));
    ASSERT_GT(calibration, 0.0);
    model.setVarianceConvention(Convention::Latent);
    model.calculateVariance(query);
    EXPECT_NEAR(query.E(0), calibration * gain * noise, 1.0e-12);
    model.setVarianceConvention(Convention::Predictive);
    model.calculateVariance(query);
    EXPECT_NEAR(query.E(0), calibration * (gain * noise + noise), 1.0e-12);
}

static void compareLargeConstant(int block_size)
{
    // A large constant covariance offset (1e8) introduces severe cancellation
    // in the Schur complement S = K_nn - B B^T during incremental bordering.
    // The certified Dot2 TRSM + exact residual + SpdFactor border path must
    // still agree tightly with a fresh full factorization.
    const auto cfg = pairConfiguration();
    const gpr::Observation all =
        makeObservation(cfg, 5, 43, true, false, false);

    gpr::GaussianProcessRegression grown;
    gpr::GaussianProcessRegression fresh;
    prepare(grown, cfg, false);
    prepare(fresh, cfg, false);
    grown.setScalapackBlockSize(block_size);
    fresh.setScalapackBlockSize(block_size);
    grown.getConstantCovarianceFunction().setConstSigma2(1.0e8);
    fresh.getConstantCovarianceFunction().setConstSigma2(1.0e8);

    grown.updateModelWithFullData(head(all, 2));
    ASSERT_TRUE(grown.isDecomposedSuccessfully());
    growOneByOne(grown, all);

    const gpr::Observation query = queryNear(cfg);
    gpr::Observation mean_grown = query;
    gpr::Observation var_grown = query;
    grown.calculatePotential(mean_grown);
    grown.calculateVariance(var_grown);

    fresh.updateModelWithFullData(all);
    ASSERT_TRUE(fresh.isDecomposedSuccessfully());
    gpr::Observation mean_fresh = query;
    gpr::Observation var_fresh = query;
    fresh.calculatePotential(mean_fresh);
    fresh.calculateVariance(var_fresh);
    expectMatrix("high-cancel energy", mean_grown.E, mean_fresh.E, 1e-6);
    expectMatrix("high-cancel gradient", mean_grown.G, mean_fresh.G, 1e-6);
    expectMatrix("high-cancel energy variance", var_grown.E, var_fresh.E, 1e-6);
}

TEST(IncrementalAppendProbe, HighCancellationConstantPriorMatchesFreshFactor)
{
    compareLargeConstant(0);
}

TEST(IncrementalAppendProbe, ConstantPriorWithRetainedTilesMatchesFreshFactor)
{
    // Each observation has ten rows. A tile of 16 retains the leading
    // factor and splits a geometry between the kept and new rows.
    compareLargeConstant(16);
}
