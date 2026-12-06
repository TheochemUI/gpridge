// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/// The predictive posterior is the training factor signature. Editing any
/// input of that signature, on the default HS-SVD backend or on Cholesky or
/// a random feature model, has to match a model conditioned at the new
/// values. The references come from that second fit.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <string>

#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/auxiliary/InternalCoordinates.h"
#include "gpr/covariance_functions/GeodesicHeatEnergyForceKernel.h"
#include "gpr/ml/GaussianProcessRegression.h"

namespace {

enum class Backend { Hssvd, Cholesky, Rff };

const char* backendName(Backend backend)
{
    switch (backend) {
        case Backend::Hssvd:
            return "Hssvd";
        case Backend::Cholesky:
            return "Cholesky";
        case Backend::Rff:
            return "Rff";
    }
    return "Backend";
}

gpr::AtomsConfiguration twoAtomConfig()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 2;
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

gpr::Observation trainingSet()
{
    const int n = 6;
    const double r[n] = {0.80, 0.90, 1.00, 1.10, 1.20, 1.30};
    gpr::Observation obs;
    obs.R.resize(n, 6);
    obs.E.resize(n, 1);
    obs.G.resize(n, 6);
    obs.G.setZero();
    for (int i = 0; i < n; ++i) {
        obs.R.row(i) << 0.0, 0.0, 0.0, r[i], 0.0, 0.0;
        const double d = r[i] - 1.0;
        obs.E(i, 0) = 0.5 * d * d;
        obs.G(i, 3) = d;
    }
    return obs;
}

void configure(gpr::GaussianProcessRegression& gp, const gpr::Observation& obs,
               gpr::AtomsConfiguration& cfg, Backend backend,
               double length_scale, double jitter, double magn_sigma2 = 1.0,
               double sigma2 = 1e-4)
{
    gpr::InputParameters params;
    params.gp_sigma2.value = sigma2;
    params.sigma2.value = sigma2;
    params.jitter_sigma2.value = jitter;
    params.magnSigma2.value = magn_sigma2;
    params.constSigma2.value = 0.0;
    params.report_level.value = 0;
    gp.initialize(params, cfg);
    if (backend == Backend::Cholesky || backend == Backend::Rff)
        gp.setHssvdBackend(false);
    else
        gp.setHssvdBackend(true);
    if (backend == Backend::Rff) gp.setRFFFeaturesRequested(8);
    gp.setHyperparameters(obs, cfg, false, false, false);
    gpr::GPRSetup setup;
    setup.sigma2 = sigma2;
    setup.jitter_sigma2 = jitter;
    gp.setParameters(setup);
    gp.getLikGaussian().setSigma2(sigma2);
    gp.getConstantCovarianceFunction().setConstSigma2(0.0);
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, cfg.n_pt);
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(
        length_scale);
    gp.getSexpAtCovarianceFunction().setMagnSigma2(magn_sigma2);
    gp.getSexpAtCovarianceFunction().setConfInfo(cfg);
    gp.updateModelWithFullData(obs);
}

gpr::EigenMatrix queryAt(double r)
{
    gpr::EigenMatrix q(1, 6);
    q << 0.0, 0.0, 0.0, r, 0.0, 0.0;
    return q;
}

struct Answer {
    double energy = 0.0;
    double force = 0.0;
    double energy_variance = 0.0;
    double force_variance = 0.0;
};

Answer predict(gpr::GaussianProcessRegression& gp, double r)
{
    gpr::Observation mean;
    mean.R = queryAt(r);
    gp.calculatePotentialDispatched(mean);
    gpr::Observation variance;
    variance.R = mean.R;
    gp.calculateVarianceDispatched(variance);
    Answer answer;
    answer.energy = mean.E(0, 0);
    answer.force = mean.G(0, 3);
    answer.energy_variance = variance.E(0, 0);
    answer.force_variance = variance.G(0, 3);
    return answer;
}

void expectNear(double got, double want)
{
    EXPECT_NEAR(got, want, 1e-8 * std::max(1.0, std::abs(want)));
}

void expectMatches(const Answer& actual, const Answer& expected)
{
    expectNear(actual.energy, expected.energy);
    expectNear(actual.force, expected.force);
    expectNear(actual.energy_variance, expected.energy_variance);
    expectNear(actual.force_variance, expected.force_variance);
}

struct Counts {
    std::size_t cholesky = 0;
    std::size_t hssvd = 0;
};

Counts countsOf(const gpr::GaussianProcessRegression& gp)
{
    return {gp.fullCholeskyFactorizationsForTesting(),
            gp.hssvdFullFactorizationsForTesting()};
}

void resetCounts(gpr::GaussianProcessRegression& gp)
{
    gp.resetIncrementalCholeskyCountersForTesting();
    gp.resetHssvdFactorizationCountersForTesting();
}

// The matrix overload of evaluateEnergy is protected. The objective tests
// call it the way INLA does, after setParameters.
class FactorProbe : public gpr::GaussianProcessRegression {
public:
    using GaussianProcessRegression::evaluateEnergy;
};

Eigen::VectorXd trainingTargets(const gpr::Observation& observation)
{
    Eigen::VectorXd targets;
    aux::AuxiliaryFunctionality{}.assembleVectorFromEnergyAndGradient(
        observation, targets);
    return targets;
}

void retuneLength(gpr::GaussianProcessRegression& gp, double length)
{
    gp.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(length);
}

double denseCholeskyEnergy(FactorProbe& gp, const gpr::Observation& training)
{
    const Eigen::VectorXd targets = trainingTargets(training);
    return gp.evaluateEnergy(gp.getRMatrix(), gp.getRIndices(), targets);
}

double packedEnergy(FactorProbe& gp, const gpr::Observation& training)
{
    const Eigen::VectorXd theta =
        gp.getSexpAtCovarianceFunction().combineParameters();
    const Eigen::VectorXd targets = trainingTargets(training);
    return gp.evaluateEnergy(theta, gp.getRMatrix(), gp.getRIndices(), targets);
}

// The first predict is the rebuild. The second predict, and a further query,
// must keep that posterior and add no factorization.
void expectPredictTwice(gpr::GaussianProcessRegression& edited,
                        gpr::GaussianProcessRegression& fresh,
                        std::size_t cholesky, std::size_t hssvd)
{
    resetCounts(edited);
    expectMatches(predict(edited, 1.55), predict(fresh, 1.55));
    const Counts once = countsOf(edited);
    EXPECT_EQ(once.cholesky, cholesky);
    EXPECT_EQ(once.hssvd, hssvd);
    resetCounts(edited);
    expectMatches(predict(edited, 1.55), predict(fresh, 1.55));
    expectMatches(predict(edited, 2.10), predict(fresh, 2.10));
    const Counts again = countsOf(edited);
    EXPECT_EQ(again.cholesky, 0u);
    EXPECT_EQ(again.hssvd, 0u);
}

std::shared_ptr<const gpr::geometry::InternalCoordinateChart> bondChart()
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    Eigen::VectorXd anchor(6);
    anchor << 0.0, 0.0, 0.0, 0.9, 0.0, 0.0;
    auto internals = std::make_shared<InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1)});
    return std::make_shared<InternalCoordinateChart>(internals, anchor);
}

double maxAbsDifference(const gpr::EigenMatrix& left,
                        const gpr::EigenMatrix& right)
{
    if (left.rows() != right.rows() || left.cols() != right.cols())
        return std::numeric_limits<double>::infinity();
    return (left - right).cwiseAbs().maxCoeff();
}

class PredictiveFactor : public ::testing::TestWithParam<Backend> { };

class DensePosterior : public ::testing::TestWithParam<Backend> { };

// Chart and heat setters call configureExactCompositeKernel, which turns
// the HS-SVD backend off. These cases start on either backend and then
// predict on the exact kernel. They are not HS-SVD posteriors.
class ExactKernelForced : public ::testing::TestWithParam<Backend> { };

TEST_P(PredictiveFactor, LengthScaleChangeMatchesARefit)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10);
    if (backend == Backend::Hssvd) {
        ASSERT_GT(fitted.hssvdBasisObservationCountForTesting(), 0);
        ASSERT_TRUE(fitted.hssvdDualKernelActiveForTesting());
    }
    if (backend == Backend::Rff) {
        ASSERT_TRUE(fitted.isRFFBuilt());
        ASSERT_EQ(fitted.getRFFFeatures(), 8);
    }
    resetCounts(fitted);
    const Answer before_near = predict(fitted, 1.55);
    const Answer before_far = predict(fitted, 2.40);
    predict(fitted, 1.55);
    const Counts quiet = countsOf(fitted);
    EXPECT_EQ(quiet.cholesky, 0u);
    EXPECT_EQ(quiet.hssvd, 0u);

    fitted.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(0.25);
    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 0.25, 1e-10);
    const Answer fresh_near = predict(fresh, 1.55);
    const Answer fresh_far = predict(fresh, 2.40);
    EXPECT_GT(std::abs(before_far.energy - fresh_far.energy), 1e-2);
    if (backend != Backend::Rff) {
        EXPECT_GT(
            std::abs(before_near.force_variance - fresh_near.force_variance),
            1e-6);
    }

    resetCounts(fitted);
    expectMatches(predict(fitted, 1.55), fresh_near);
    const Counts once = countsOf(fitted);
    if (backend == Backend::Cholesky) {
        EXPECT_EQ(once.cholesky, 1u);
        EXPECT_EQ(once.hssvd, 0u);
    } else if (backend == Backend::Hssvd) {
        EXPECT_EQ(once.cholesky, 0u);
        EXPECT_EQ(once.hssvd, 1u);
        EXPECT_GT(fitted.hssvdBasisObservationCountForTesting(), 0);
    } else {
        EXPECT_EQ(once.cholesky, 0u);
        EXPECT_EQ(once.hssvd, 0u);
        EXPECT_TRUE(fitted.isRFFBuilt());
        EXPECT_EQ(fitted.getRFFFeatures(), 8);
    }
    resetCounts(fitted);
    expectMatches(predict(fitted, 2.40), fresh_far);
    expectMatches(predict(fitted, 1.75), predict(fresh, 1.75));
    const Counts again = countsOf(fitted);
    EXPECT_EQ(again.cholesky, 0u);
    EXPECT_EQ(again.hssvd, 0u);
}

TEST_P(PredictiveFactor, JitterChangeMatchesARefit)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10);
    const Answer before = predict(fitted, 1.55);
    fitted.setJitterSigma2(1.0);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 1.0, 1.0);
    const Answer rebuilt = predict(fresh, 1.55);
    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 1e-3);
    expectMatches(predict(fitted, 1.55), rebuilt);
    expectMatches(predict(fitted, 2.10), predict(fresh, 2.10));
}

TEST_P(DensePosterior, PrincipledNuggetMatchesARefit)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10);
    const Answer before = predict(fitted, 1.55);
    fitted.setPrincipledNugget(true);
    fitted.setKappaMax(2.0);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 1.0, 1e-10);
    fresh.setPrincipledNugget(true);
    fresh.setKappaMax(2.0);
    fresh.updateModelWithFullData(training);
    const Answer rebuilt = predict(fresh, 1.55);
    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 1e-2);
    expectMatches(predict(fitted, 1.55), rebuilt);
    expectMatches(predict(fitted, 2.10), predict(fresh, 2.10));
}

TEST_P(DensePosterior, VirtualGeometryNoiseMatchesARefit)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10);
    const Answer before = predict(fitted, 1.55);
    fitted.getLikGaussian().setVirtualGeometryNoise(training.R, 1.0);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 1.0, 1e-10);
    fresh.getLikGaussian().setVirtualGeometryNoise(training.R, 1.0);
    fresh.updateModelWithFullData(training);
    const Answer rebuilt = predict(fresh, 1.55);
    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 1e-2);
    EXPECT_GT(std::abs(before.energy_variance - rebuilt.energy_variance), 1e-5);
    expectMatches(predict(fitted, 1.55), rebuilt);
}

TEST_P(DensePosterior, ObservationCovarianceMatchesARefit)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10);
    fitted.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(0.25);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 0.25, 1e-10);
    gpr::EigenMatrix rebuilt;
    fresh.calculateObservationPosteriorCovariance(training.R, rebuilt);
    gpr::EigenMatrix edited;
    fitted.calculateObservationPosteriorCovariance(training.R, edited);
    ASSERT_EQ(edited.rows(), rebuilt.rows());
    ASSERT_EQ(edited.cols(), rebuilt.cols());
    ASSERT_TRUE(edited.allFinite());
    // A stale factor on this training set disagrees with the refit by
    // several units. The two conditioned covariances agree.
    EXPECT_LT(maxAbsDifference(edited, rebuilt), 1e-6);
}

TEST_P(DensePosterior, HessianActionMatchesARefit)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10);
    const gpr::EigenMatrix query = queryAt(1.55);
    const Eigen::VectorXd direction = Eigen::VectorXd::Unit(6, 3);
    auto before_action = fitted.prepareMeanHessian(query);
    Eigen::VectorXd before;
    ASSERT_TRUE(before_action);
    ASSERT_TRUE(before_action(direction, before));
    fitted.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(0.25);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 0.25, 1e-10);
    auto fresh_action = fresh.prepareMeanHessian(query);
    Eigen::VectorXd rebuilt;
    ASSERT_TRUE(fresh_action);
    ASSERT_TRUE(fresh_action(direction, rebuilt));
    EXPECT_GT((before - rebuilt).cwiseAbs().maxCoeff(), 1e-2);
    auto edited_action = fitted.prepareMeanHessian(query);
    Eigen::VectorXd edited;
    ASSERT_TRUE(edited_action);
    ASSERT_TRUE(edited_action(direction, edited));
    EXPECT_LT((edited - rebuilt).cwiseAbs().maxCoeff(), 1e-8);
    gpr::EigenMatrix hessian;
    gpr::EigenMatrix fresh_hessian;
    ASSERT_TRUE(fitted.calculateMeanHessian(query, hessian));
    ASSERT_TRUE(fresh.calculateMeanHessian(query, fresh_hessian));
    EXPECT_LT(maxAbsDifference(hessian, fresh_hessian), 1e-8);
}

TEST_P(PredictiveFactor, NonFiniteOperatorStaysRetryable)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10);
    fitted.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(
        std::numeric_limits<double>::quiet_NaN());
    // Callers that already treat a non-finite surrogate as a stop, including
    // the minimizer, require a non-finite prediction rather than an exception.
    // Restoring a finite length has to rebuild instead of keeping that gap.
    gpr::Observation poisoned;
    poisoned.R = queryAt(1.55);
    EXPECT_NO_THROW(fitted.calculatePotentialDispatched(poisoned));
    ASSERT_EQ(poisoned.E.cols(), 1);
    EXPECT_FALSE(std::isfinite(poisoned.E(0, 0)));
    EXPECT_FALSE(poisoned.G.allFinite());

    fitted.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(0.25);
    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 0.25, 1e-10);
    expectMatches(predict(fitted, 1.55), predict(fresh, 1.55));
}

TEST(PredictiveFactorHyperparameters, CholeskyRebuildFailureStaysRetryable)
{
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, Backend::Cholesky, 1.0, 1e-10);
    // Negative likelihood noise is finite, so the rebuild discards the
    // factor and then the factorization fails. The next finite operator
    // has to be built again rather than left invalid.
    fitted.getLikGaussian().setSigma2(-1.0);
    EXPECT_THROW(predict(fitted, 1.55), std::runtime_error);

    fitted.getLikGaussian().setSigma2(1e-4);
    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, Backend::Cholesky, 1.0, 1e-10);
    expectMatches(predict(fitted, 1.55), predict(fresh, 1.55));
    expectMatches(predict(fitted, 2.10), predict(fresh, 2.10));
}

TEST_P(ExactKernelForced, ChartLengthForcesExactKernel)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10);
    auto& kernel = fitted.getSexpAtCovarianceFunction();
    const gpr::FieldMatrixd atomistic = kernel.getAtomisticLengthScaleRef();
    const Eigen::VectorXd theta = kernel.combineParameters();
    const Answer before = predict(fitted, 1.55);
    const auto chart = bondChart();
    ASSERT_TRUE(chart->valid());
    // The chart length matches the packed inverse-distance length, so
    // combineParameters is unchanged. The atomistic length vector is
    // not the chart length. The setter selects the exact kernel.
    fitted.setInternalCoordinateChart(chart, 1.0);
    EXPECT_FALSE(fitted.getHssvdBackend());
    EXPECT_EQ(fitted.getSexpAtCovarianceFunction().getAtomisticLengthScaleRef(),
              atomistic);
    const Eigen::VectorXd packed =
        fitted.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(packed.size(), theta.size());
    EXPECT_LT((packed - theta).cwiseAbs().maxCoeff(), 1e-15);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 1.0, 1e-10);
    fresh.setInternalCoordinateChart(chart, 1.0);
    EXPECT_FALSE(fresh.getHssvdBackend());
    fresh.updateModelWithFullData(training);
    const Answer rebuilt = predict(fresh, 1.55);
    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 1e-3);
    expectMatches(predict(fitted, 1.55), rebuilt);

    // Same chart, new chart length. The atomistic vector stays put.
    fitted.setInternalCoordinateChart(chart, 0.9);
    EXPECT_EQ(fitted.getSexpAtCovarianceFunction().getAtomisticLengthScaleRef(),
              atomistic);
    EXPECT_DOUBLE_EQ(
        fitted.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0), 0.9);
    gpr::GaussianProcessRegression retuned;
    gpr::AtomsConfiguration retuned_cfg = twoAtomConfig();
    configure(retuned, training, retuned_cfg, backend, 1.0, 1e-10);
    retuned.setInternalCoordinateChart(chart, 0.9);
    EXPECT_FALSE(retuned.getHssvdBackend());
    retuned.updateModelWithFullData(training);
    expectMatches(predict(fitted, 1.55), predict(retuned, 1.55));
}

TEST_P(ExactKernelForced, HeatKernelForcesExactKernel)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10);
    auto& kernel = fitted.getSexpAtCovarianceFunction();
    const gpr::FieldMatrixd lengths = kernel.getLengthScaleRef();
    const Eigen::VectorXd theta = kernel.combineParameters();
    const Answer before = predict(fitted, 1.55);
    const auto heat =
        std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
            training.R, cfg, lengths, 20.0);
    fitted.setGeodesicHeatPrior(heat);
    EXPECT_FALSE(fitted.getHssvdBackend());
    EXPECT_EQ(fitted.getSexpAtCovarianceFunction().getLengthScaleRef(),
              lengths);
    const Eigen::VectorXd packed =
        fitted.getSexpAtCovarianceFunction().combineParameters();
    ASSERT_EQ(packed.size(), theta.size());
    EXPECT_LT((packed - theta).cwiseAbs().maxCoeff(), 1e-15);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 1.0, 1e-10);
    fresh.setGeodesicHeatPrior(
        std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
            training.R, fresh_cfg, lengths, 20.0));
    EXPECT_FALSE(fresh.getHssvdBackend());
    fresh.updateModelWithFullData(training);
    const Answer rebuilt = predict(fresh, 1.55);
    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 1e-4);
    expectMatches(predict(fitted, 1.55), rebuilt);
}

TEST(PredictiveFactorHyperparameters, NondualHssvdEmptyWeightsAreNotCurrent)
{
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, Backend::Hssvd, 1.0, 1e-10);
    const Answer before = predict(fitted, 1.55);
    // Below the dual-kernel cutoff the factorize keeps a descriptor basis
    // and no dual weights. That basis is not a posterior: the rebuild may
    // mark itself current only after it has usable weights.
    constexpr double signal = 4e-12;
    fitted.getSexpAtCovarianceFunction().setMagnSigma2(signal);
    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, Backend::Hssvd, 1.0, 1e-10, signal);
    ASSERT_FALSE(fresh.hssvdDualKernelActiveForTesting());
    ASSERT_GT(fresh.hssvdBasisObservationCountForTesting(), 0);
    ASSERT_TRUE(fresh.hssvdBasisForTesting().hasCrossCovariance());
    const Answer rebuilt = predict(fresh, 1.55);
    ASSERT_TRUE(std::isfinite(rebuilt.energy));
    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 1e-3);
    const Answer edited = predict(fitted, 1.55);
    ASSERT_TRUE(std::isfinite(edited.energy));
    ASSERT_FALSE(fitted.hssvdDualKernelActiveForTesting());
    ASSERT_TRUE(fitted.hssvdBasisForTesting().hasCrossCovariance());
    expectMatches(edited, rebuilt);
    expectMatches(predict(fitted, 2.10), predict(fresh, 2.10));
}

TEST(PredictiveFactorHyperparameters, CholeskyMatrixEnergyThenPredict)
{
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    FactorProbe fitted;
    configure(fitted, training, cfg, Backend::Cholesky, 1.0, 1e-10);
    const Answer before = predict(fitted, 1.55);
    retuneLength(fitted, 0.25);
    fitted.setParameters(
        fitted.getSexpAtCovarianceFunction().combineParameters());
    ASSERT_TRUE(std::isfinite(denseCholeskyEnergy(fitted, training)));

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, Backend::Cholesky, 0.25, 1e-10);
    const Answer rebuilt = predict(fresh, 1.55);
    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 1e-3);
    // The objective factor is not the predictive posterior. The first
    // predict builds that posterior; the next one does not.
    expectPredictTwice(fitted, fresh, 1u, 0u);
}

TEST(PredictiveFactorHyperparameters, CholeskyPackedEnergyThenPredict)
{
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    FactorProbe fitted;
    configure(fitted, training, cfg, Backend::Cholesky, 1.0, 1e-10);
    const Answer before = predict(fitted, 1.55);
    retuneLength(fitted, 0.25);
    ASSERT_TRUE(std::isfinite(packedEnergy(fitted, training)));

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, Backend::Cholesky, 0.25, 1e-10);
    const Answer rebuilt = predict(fresh, 1.55);
    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 1e-3);
    expectPredictTwice(fitted, fresh, 1u, 0u);
}

TEST(PredictiveFactorHyperparameters, HssvdContractionsOffEnergyThenPredict)
{
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    FactorProbe fitted;
    configure(fitted, training, cfg, Backend::Hssvd, 1.0, 1e-10);
    ASSERT_TRUE(fitted.hssvdDualKernelActiveForTesting());
    const Answer before = predict(fitted, 1.55);
    fitted.setHssvdObjectiveContractions(false);
    retuneLength(fitted, 0.25);
    ASSERT_TRUE(std::isfinite(packedEnergy(fitted, training)));
    EXPECT_TRUE(fitted.getHssvdBackend());

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, Backend::Hssvd, 0.25, 1e-10);
    const Answer rebuilt = predict(fresh, 1.55);
    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 1e-3);
    expectPredictTwice(fitted, fresh, 0u, 1u);
    EXPECT_TRUE(fitted.getHssvdBackend());
    EXPECT_TRUE(fitted.hssvdDualKernelActiveForTesting());
}

TEST(PredictiveFactorHyperparameters, HssvdMatrixEnergyThenPredictTwice)
{
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    FactorProbe fitted;
    configure(fitted, training, cfg, Backend::Hssvd, 1.0, 1e-10);
    ASSERT_TRUE(fitted.hssvdDualKernelActiveForTesting());
    const Answer before = predict(fitted, 1.55);
    retuneLength(fitted, 0.25);
    fitted.setParameters(
        fitted.getSexpAtCovarianceFunction().combineParameters());
    ASSERT_TRUE(std::isfinite(denseCholeskyEnergy(fitted, training)));
    EXPECT_TRUE(fitted.getHssvdBackend());

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, Backend::Hssvd, 0.25, 1e-10);
    const Answer rebuilt = predict(fresh, 1.55);
    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 1e-3);
    expectPredictTwice(fitted, fresh, 0u, 1u);
    EXPECT_TRUE(fitted.getHssvdBackend());
    EXPECT_TRUE(fitted.hssvdDualKernelActiveForTesting());
}

TEST_P(DensePosterior, LikelihoodNoiseRoundTripWithoutFullObservationRebuilds)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10, 1.0, 1e-4);
    const double initial_physical_sigma2 = 1e-4;
    ASSERT_NE(
        fitted.setLikelihoodNoiseVariance(initial_physical_sigma2, &training),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Invalid);
    const Answer before_cached = predict(fitted, 1.55);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 1.0, 1e-10, 1.0, 1e-4);
    ASSERT_NE(
        fresh.setLikelihoodNoiseVariance(initial_physical_sigma2, &training),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Invalid);
    const Answer before_uncached = predict(fresh, 1.75);

    // Round-trip the likelihood noise without passing full_observation so the
    // training noise returns to the value already stamped in the signature.
    ASSERT_EQ(
        fitted.setLikelihoodNoiseVariance(1e-2),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);
    ASSERT_EQ(
        fitted.setLikelihoodNoiseVariance(initial_physical_sigma2),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);

    const Answer after_cached = predict(fitted, 1.55);
    ASSERT_TRUE(std::isfinite(after_cached.energy));
    ASSERT_TRUE(std::isfinite(after_cached.force));
    ASSERT_TRUE(std::isfinite(after_cached.energy_variance));
    ASSERT_TRUE(std::isfinite(after_cached.force_variance));
    expectMatches(after_cached, before_cached);

    const Answer after_uncached = predict(fitted, 1.75);
    ASSERT_TRUE(std::isfinite(after_uncached.energy));
    ASSERT_TRUE(std::isfinite(after_uncached.force));
    ASSERT_TRUE(std::isfinite(after_uncached.energy_variance));
    ASSERT_TRUE(std::isfinite(after_uncached.force_variance));
    expectMatches(after_uncached, before_uncached);
}

TEST_P(DensePosterior, RestoreOutputTransformRebuildsAndRestandardizesTargets)
{
    const Backend backend = GetParam();
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, backend, 1.0, 1e-10, 1.0, 1e-4);
    const Answer before = predict(fitted, 1.55);

    fitted.restoreOutputTransform(0.25, 2.5, true);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, backend, 1.0, 1e-10, 1.0, 1e-4);
    fresh.restoreOutputTransform(0.25, 2.5, true);
    fresh.updateModelWithFullData(training);

    const Answer rebuilt_a = predict(fresh, 1.55);
    const Answer rebuilt_b = predict(fresh, 1.75);
    EXPECT_GT(std::abs(before.energy_variance - rebuilt_a.energy_variance),
              1e-4);

    const Answer after_a = predict(fitted, 1.55);
    ASSERT_TRUE(std::isfinite(after_a.energy));
    ASSERT_TRUE(std::isfinite(after_a.force));
    ASSERT_TRUE(std::isfinite(after_a.energy_variance));
    ASSERT_TRUE(std::isfinite(after_a.force_variance));
    expectMatches(after_a, rebuilt_a);

    const Answer after_b = predict(fitted, 1.75);
    ASSERT_TRUE(std::isfinite(after_b.energy));
    ASSERT_TRUE(std::isfinite(after_b.force));
    ASSERT_TRUE(std::isfinite(after_b.energy_variance));
    ASSERT_TRUE(std::isfinite(after_b.force_variance));
    expectMatches(after_b, rebuilt_b);
}

TEST_P(DensePosterior,
       SetHyperparametersOutputTransformChangePreservesPhysicalPosterior)
{
    const Backend backend = GetParam();
    gpr::Observation scaled = trainingSet();
    scaled.E = 10.0 * scaled.E.array() + 3.0;
    scaled.G *= 10.0;

    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-4;
    params.sigma2.value = 1e-4;
    params.jitter_sigma2.value = 1e-10;
    params.magnSigma2.value = 4.0;
    params.constSigma2.value = 0.0;
    params.report_level.value = 0;
    fitted.initialize(params, cfg);
    fitted.setHssvdBackend(backend == Backend::Hssvd);
    fitted.setDisableOutputNormalization(true);
    fitted.setHyperparameters(scaled, cfg, false, false, false);
    gpr::GPRSetup setup;
    setup.sigma2 = 1e-4;
    setup.jitter_sigma2 = 1e-10;
    fitted.setParameters(setup);
    fitted.getLikGaussian().setSigma2(1e-4);
    fitted.getConstantCovarianceFunction().setConstSigma2(0.0);
    fitted.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1,
                                                                    cfg.n_pt);
    fitted.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.0);
    fitted.getSexpAtCovarianceFunction().setMagnSigma2(4.0);
    fitted.getSexpAtCovarianceFunction().setConfInfo(cfg);
    fitted.updateModelWithFullData(scaled);

    ASSERT_DOUBLE_EQ(fitted.outputScale(), 1.0);
    const Answer before_a = predict(fitted, 1.55);
    const Answer before_b = predict(fitted, 1.75);

    // Enabling output normalization rescales kernel and noise variances to the
    // new training coordinates; targets and cached factors must follow.
    fitted.setDisableOutputNormalization(false);
    fitted.setHyperparameters(scaled, cfg, false, false, false);
    ASSERT_NE(fitted.outputScale(), 1.0);

    gpr::AtomsConfiguration normalized_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression normalized;
    normalized.initialize(params, normalized_cfg);
    normalized.setHssvdBackend(backend == Backend::Hssvd);
    normalized.setDisableOutputNormalization(false);
    normalized.setHyperparameters(scaled, normalized_cfg, false, false, false);
    normalized.setParameters(setup);
    normalized.getLikGaussian().setSigma2(fitted.getLikGaussian().getSigma2());
    normalized.getConstantCovarianceFunction().setConstSigma2(0.0);
    normalized.getSexpAtCovarianceFunction().getLengthScaleRef().resize(
        1, normalized_cfg.n_pt);
    normalized.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(
        1.0);
    normalized.getSexpAtCovarianceFunction().setMagnSigma2(
        fitted.getSexpAtCovarianceFunction().getMagnSigma2());
    normalized.getSexpAtCovarianceFunction().setConfInfo(normalized_cfg);
    normalized.updateModelWithFullData(scaled);

    const Answer after_a = predict(fitted, 1.55);
    const Answer after_b = predict(fitted, 1.75);
    expectMatches(after_a, predict(normalized, 1.55));
    expectMatches(after_b, predict(normalized, 1.75));
    EXPECT_NEAR(after_a.energy, before_a.energy, 1e-6);
    EXPECT_NEAR(after_a.force, before_a.force, 1e-6);
    EXPECT_NEAR(after_b.energy, before_b.energy, 1e-6);
    EXPECT_NEAR(after_b.force, before_b.force, 1e-6);

    // Shifting only the output mean (same y_scale_) must also restandardize
    // targets and invalidate cached weights even when training noise matches.
    gpr::Observation shifted = scaled;
    shifted.E.array() += 5.0;
    const double scale_before_shift = fitted.outputScale();
    const double mean_before_shift = fitted.outputMean();
    fitted.setHyperparameters(shifted, cfg, false, false, false);
    ASSERT_NEAR(fitted.outputScale(), scale_before_shift, 1e-12);
    ASSERT_NEAR(fitted.outputMean(), mean_before_shift + 5.0, 1e-12);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    fresh.initialize(params, fresh_cfg);
    fresh.setHssvdBackend(backend == Backend::Hssvd);
    fresh.setDisableOutputNormalization(false);
    fresh.setHyperparameters(scaled, fresh_cfg, false, false, false);
    fresh.setParameters(setup);
    fresh.getLikGaussian().setSigma2(fitted.getLikGaussian().getSigma2());
    fresh.getConstantCovarianceFunction().setConstSigma2(0.0);
    fresh.getSexpAtCovarianceFunction().getLengthScaleRef().resize(
        1, fresh_cfg.n_pt);
    fresh.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(1.0);
    fresh.getSexpAtCovarianceFunction().setMagnSigma2(
        fitted.getSexpAtCovarianceFunction().getMagnSigma2());
    fresh.getSexpAtCovarianceFunction().setConfInfo(fresh_cfg);
    fresh.restoreOutputTransform(fitted.outputMean(), fitted.outputScale(),
                                 fitted.outputMeanFrozen());
    fresh.updateModelWithFullData(scaled);

    expectMatches(predict(fitted, 1.55), predict(fresh, 1.55));
    expectMatches(predict(fitted, 1.75), predict(fresh, 1.75));
}

TEST(PredictiveFactorHyperparameters,
     AutoSelectedStandardizedRffRebuildsStandardized)
{
    const int n = 64;
    gpr::Observation training;
    training.R.resize(n, 6);
    training.E.resize(n, 1);
    training.G.resize(n, 6);
    training.G.setZero();
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i);
        const double x = 1.1 + 0.18 * std::sin(0.17 * t);
        const double y = 0.04 * std::cos(0.13 * t);
        const double z = 0.03 * std::sin(0.11 * t + 0.4);
        const double radius = std::sqrt(x * x + y * y + z * z);
        const double delta = radius - 1.1;
        const double slope = delta / radius;
        training.R.row(i) << 0.0, 0.0, 0.0, x, y, z;
        training.E(i, 0) = 0.5 * delta * delta + 2.5;
        training.G.row(i) << -slope * x, -slope * y, -slope * z, slope * x,
            slope * y, slope * z;
    }

    auto make_auto_rff = [&](gpr::GaussianProcessRegression& gp,
                             gpr::AtomsConfiguration& cfg,
                             double length_scale) {
        gpr::InputParameters params;
        params.gp_sigma2.value = 1e-4;
        params.sigma2.value = 1e-4;
        params.jitter_sigma2.value = 1e-8;
        params.magnSigma2.value = 1.0;
        params.constSigma2.value = 0.0;
        params.report_level.value = 0;
        gp.initialize(params, cfg);
        gp.setHssvdBackend(false);
        gp.setDisableOutputNormalization(false);
        gp.enableRFFFeatureSelection(0.0);
        gp.setHyperparameters(training, cfg, false, false, false);
        gp.getConstantCovarianceFunction().setConstSigma2(0.0);
        gp.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1,
                                                                    cfg.n_pt);
        gp.getSexpAtCovarianceFunction().getLengthScaleRef().setConstant(
            length_scale);
        gp.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
        gp.getSexpAtCovarianceFunction().setConfInfo(cfg);
        gp.updateModelWithFullData(training);
    };

    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    make_auto_rff(fitted, cfg, 1.0);
    ASSERT_GT(fitted.getRFFFeatures(), 0);
    ASSERT_GT(std::abs(fitted.outputScale() - 1.0), 1e-2);
    const Answer before = predict(fitted, 1.55);

    retuneLength(fitted, 0.45);
    const Answer edited = predict(fitted, 1.55);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    make_auto_rff(fresh, fresh_cfg, 0.45);
    ASSERT_GT(fresh.getRFFFeatures(), 0);
    const Answer rebuilt = predict(fresh, 1.55);

    EXPECT_GT(std::abs(before.energy_variance - rebuilt.energy_variance), 1e-7);
    if (fresh.getRFFFeatures() == fitted.getRFFFeatures()) {
        expectMatches(edited, rebuilt);
    } else {
        // Even with a different power-of-two feature count, the standardized
        // rebuild keeps physical energy and variance scales matching fresh
        // (unstandardized buildRFFModel drops the y_scale_^2 factor).
        EXPECT_NEAR(edited.energy, rebuilt.energy, 5e-2);
        EXPECT_NEAR(edited.force, rebuilt.force, 1e-1);
        EXPECT_NEAR(edited.energy_variance, rebuilt.energy_variance,
                    0.5 * rebuilt.energy_variance);
    }
}

TEST(PredictiveFactorHyperparameters,
     LaplacePosteriorInvalidatesWhenPrincipledNuggetChanges)
{
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fitted;
    configure(fitted, training, cfg, Backend::Cholesky, 1.0, 1e-10, 1.0, 1e-4);
    fitted.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
    const Answer before = predict(fitted, 1.55);

    fitted.setPrincipledNugget(true);
    fitted.setKappaMax(10.0);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    gpr::GaussianProcessRegression fresh;
    configure(fresh, training, fresh_cfg, Backend::Cholesky, 1.0, 1e-10, 1.0,
              1e-4);
    fresh.setPrincipledNugget(true);
    fresh.setKappaMax(10.0);
    fresh.updateModelWithFullData(training);
    fresh.setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
    const Answer rebuilt = predict(fresh, 1.55);

    EXPECT_GT(std::abs(before.energy - rebuilt.energy), 5e-4);
    expectMatches(predict(fitted, 1.55), rebuilt);
}

INSTANTIATE_TEST_SUITE_P(Posterior, PredictiveFactor,
                         ::testing::Values(Backend::Hssvd, Backend::Cholesky,
                                           Backend::Rff),
                         [](const testing::TestParamInfo<Backend>& info) {
                             return backendName(info.param);
                         });

INSTANTIATE_TEST_SUITE_P(Posterior, DensePosterior,
                         ::testing::Values(Backend::Hssvd, Backend::Cholesky),
                         [](const testing::TestParamInfo<Backend>& info) {
                             return backendName(info.param);
                         });

INSTANTIATE_TEST_SUITE_P(StartedAs, ExactKernelForced,
                         ::testing::Values(Backend::Hssvd, Backend::Cholesky),
                         [](const testing::TestParamInfo<Backend>& info) {
                             return backendName(info.param);
                         });

}  // namespace
