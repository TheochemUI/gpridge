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

TEST(PredictiveFactorHyperparameters, ChartLengthEnergyMatchesARefit)
{
    const gpr::Observation training = trainingSet();
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    FactorProbe fitted;
    configure(fitted, training, cfg, Backend::Cholesky, 1.0, 1e-10);
    const auto chart = bondChart();
    ASSERT_TRUE(chart->valid());
    const gpr::FieldMatrixd atomistic =
        fitted.getSexpAtCovarianceFunction().getAtomisticLengthScaleRef();
    const Eigen::VectorXd theta =
        fitted.getSexpAtCovarianceFunction().combineParameters();
    fitted.setInternalCoordinateChart(chart, 1.0);
    // Attaching the chart at the same numeric length leaves the packed
    // theta unchanged. The atomistic length vector is not the chart length.
    EXPECT_LT((fitted.getSexpAtCovarianceFunction().combineParameters() - theta)
                  .cwiseAbs()
                  .maxCoeff(),
              1e-15);
    EXPECT_EQ(fitted.getSexpAtCovarianceFunction().getAtomisticLengthScaleRef(),
              atomistic);
    const double at_one = denseCholeskyEnergy(fitted, training);
    ASSERT_TRUE(std::isfinite(at_one));

    // Same chart object, new length. The atomistic vector stays put. The
    // objective must factor the new operator and match a model built at
    // that length, not the Cholesky it already holds.
    fitted.setInternalCoordinateChart(chart, 0.25);
    EXPECT_EQ(fitted.getSexpAtCovarianceFunction().getAtomisticLengthScaleRef(),
              atomistic);
    EXPECT_DOUBLE_EQ(
        fitted.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0), 0.25);
    resetCounts(fitted);
    const double edited = denseCholeskyEnergy(fitted, training);
    EXPECT_EQ(fitted.serialFactorReusesForTesting(), 0u);
    EXPECT_EQ(fitted.fullCholeskyFactorizationsForTesting(), 1u);

    gpr::AtomsConfiguration fresh_cfg = twoAtomConfig();
    FactorProbe fresh;
    configure(fresh, training, fresh_cfg, Backend::Cholesky, 1.0, 1e-10);
    fresh.setInternalCoordinateChart(chart, 0.25);
    const double rebuilt = denseCholeskyEnergy(fresh, training);
    EXPECT_GT(std::abs(at_one - rebuilt), 1e-3);
    expectNear(edited, rebuilt);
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
