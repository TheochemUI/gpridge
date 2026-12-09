// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// A NaN jitter used to fail the `jitter > 0` test and disappear from the
// Cholesky diagonal. The posterior then matched an independent solve that
// never added jitter. Non-finite jitter is now rejected at the setters.
// The optimization frame used to leave a scaled jitter and likelihood in
// place when the objective threw; it restores both on that path too.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/capi/gpridge_c.h"
#include "gpr/ml/GaussianProcessRegression.h"

namespace {

class Probe : public gpr::GaussianProcessRegression {
public:
    using gpr::GaussianProcessRegression::energy_and_gradient;
    using gpr::GaussianProcessRegression::evaluateTrainingCovarianceMatrix;
    using gpr::GaussianProcessRegression::R_indices;
    using gpr::GaussianProcessRegression::R_matrix;
};

class ObjectiveEscapes final : public Probe {
protected:
    double evaluateEnergy(const gpr::EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&) override
    {
        throw std::runtime_error("objective escaped");
    }
};

// The objective writes the model's Cholesky factor. Arm the deadline only
// after that write, so the fit aborts with a borrowed factor in place.
class ClockAfterObjective final : public Probe {
public:
    std::shared_ptr<std::atomic<bool>> factor_written =
        std::make_shared<std::atomic<bool>>(false);

protected:
    double evaluateEnergy(const gpr::EigenMatrix& x, const Eigen::VectorXd& ind,
                          const Eigen::VectorXd& y) override
    {
        const double value =
            gpr::GaussianProcessRegression::evaluateEnergy(x, ind, y);
        factor_written->store(true);
        return value;
    }
};

gpr::AtomsConfiguration h2Config()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type.setZero();
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs.setConstant(1);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

Eigen::RowVectorXd h2At(double distance)
{
    Eigen::RowVectorXd row(6);
    row << 0.0, 0.0, 0.0, distance, 0.0, 0.0;
    return row;
}

gpr::Observation harmonic()
{
    gpr::Observation obs;
    const std::vector<double> distances{0.6, 0.9, 1.3};
    const auto n = static_cast<Eigen::Index>(distances.size());
    obs.R.resize(n, 6);
    obs.E.resize(n, 1);
    obs.G.resize(n, 6);
    constexpr double spring = 4.0;
    constexpr double equilibrium = 0.74;
    for (Eigen::Index row = 0; row < n; ++row) {
        const double distance = distances[static_cast<std::size_t>(row)];
        obs.R.row(row) = h2At(distance);
        const double delta = distance - equilibrium;
        obs.E(row, 0) = 0.5 * spring * delta * delta;
        const double force = spring * delta;
        obs.G.row(row).setZero();
        obs.G(row, 0) = -force;
        obs.G(row, 3) = force;
    }
    return obs;
}

gpr::Observation scaledHarmonic(double scale)
{
    gpr::Observation obs = harmonic();
    obs.E *= scale;
    obs.G *= scale;
    return obs;
}

gpr::InputParameters finiteParameters()
{
    gpr::InputParameters params;
    params.magnSigma2.value = 1.0;
    params.sigma2.value = 1.0e-2;
    params.gp_sigma2.value = 1.0e-2;
    params.constSigma2.value = 0.0;
    params.jitter_sigma2.value = 0.0;
    params.prior_nu.value = 20.0;
    params.prior_s2.value = 1.0;
    return params;
}

void prepare(Probe& model, double jitter)
{
    model.initialize(finiteParameters(), h2Config());
    model.setHssvdBackend(false);
    model.setDisableOutputNormalization(true);
    model.setUseZBLPriorMean(false);
    model.setJitterSigma2(jitter);
    model.updateModelWithFullData(harmonic());
}

double libraryEnergy(Probe& model)
{
    gpr::Observation query;
    query.R = h2At(0.9);
    model.calculatePotential(query);
    return query.E(0, 0);
}

// Training-point posterior mean from the signal kernel. `diagonal_shift` is
// the likelihood plus the jitter the factor is supposed to invert. The
// shift is applied here, not by reading the model's jitter.
double independentTrainingEnergy(Probe& model, double diagonal_shift)
{
    Eigen::MatrixXd signal;
    model.evaluateTrainingCovarianceMatrix(model.R_matrix, model.R_indices,
                                           signal,
                                           /*serial_per_rank=*/true,
                                           /*include_constant=*/true,
                                           /*include_noise=*/false);
    Eigen::MatrixXd system = signal;
    system.diagonal().array() += diagonal_shift;
    const Eigen::VectorXd mean =
        signal * system.ldlt().solve(model.energy_and_gradient);
    Eigen::Index geometry = 0;
    for (Eigen::Index row = 0; row < model.R_indices.size(); ++row) {
        if (model.R_indices(row) != 0.0) continue;
        if (geometry == 1) return mean(row);
        ++geometry;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

void expectRejected(const std::function<void()>& call)
{
    try {
        call();
        FAIL() << "non-finite jitter was accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_STREQ(error.what(), "jitter_sigma2 must be finite");
    }
}

std::uint64_t bits(double value)
{
    std::uint64_t out = 0;
    static_assert(sizeof(out) == sizeof(value));
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

void expectSameBits(double actual, double expected, const char* what)
{
    EXPECT_EQ(bits(actual), bits(expected))
        << what << " actual 0x" << std::hex << bits(actual) << " expected 0x"
        << bits(expected) << std::dec;
}

void conditionRaw(Probe& model, const gpr::Observation& obs, double jitter)
{
    model.initialize(finiteParameters(), h2Config());
    model.setHssvdBackend(false);
    model.setDisableOutputNormalization(true);
    model.setUseZBLPriorMean(false);
    model.setJitterSigma2(jitter);
    model.getLikGaussian().setOptimizeSigma2(false);
    model.setHyperparameters(obs, h2Config());
    model.updateModelWithFullData(obs);
}

double dispatchedEnergy(gpr::GaussianProcessRegression& model,
                        const Eigen::RowVectorXd& position, bool variance)
{
    gpr::Observation query;
    query.R = position;
    if (variance)
        model.calculateVarianceDispatched(query);
    else
        model.calculatePotentialDispatched(query);
    return query.E(0, 0);
}

// Posterior energy variance from a fresh factorization of the kernel at the
// live hyperparameters. The solve is Eigen's LDLT and does not read the
// model's Cholesky factor.
double independentEnergyVariance(Probe& model,
                                 const Eigen::RowVectorXd& position)
{
    gpr::Coord query(1, position.size());
    query.row(0) = position;
    gpr::EigenMatrix query_rows;
    Eigen::VectorXd query_index;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        query, query_rows, query_index);

    Eigen::MatrixXd training;
    model.evaluateTrainingCovarianceMatrix(model.R_matrix, model.R_indices,
                                           training,
                                           /*serial_per_rank=*/true,
                                           /*include_constant=*/true,
                                           /*include_noise=*/true);
    training.diagonal().array() += model.getJitterSigma2();

    Eigen::MatrixXd cross;
    model.evaluateCovarianceMatrix(model.R_matrix, query_rows, model.R_indices,
                                   query_index, cross,
                                   /*serial_per_rank=*/true);

    Eigen::MatrixXd query_kernel;
    model.evaluateTrainingCovarianceMatrix(query_rows, query_index,
                                           query_kernel,
                                           /*serial_per_rank=*/true,
                                           /*include_constant=*/true,
                                           /*include_noise=*/false);
    const gpr::Coord query_coord = query_rows;
    const Eigen::VectorXd likelihood =
        model.getLikGaussian().evaluateTrainingVariance(query_coord);
    Eigen::VectorXd prior = query_kernel.diagonal() + likelihood;
    const Eigen::MatrixXd solved = training.ldlt().solve(cross);
    for (Eigen::Index column = 0; column < prior.size(); ++column)
        prior(column) -= cross.col(column).dot(solved.col(column));
    return prior(0);
}

struct CapiHandles {
    gpr_atoms_t atoms = nullptr;
    gpr_model_t model = nullptr;

    CapiHandles()
    {
        atoms = gpr_atoms_create_simple(2);
        model = gpr_model_create(GPR_MODEL_GP);
    }
    ~CapiHandles()
    {
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }
};

}  // namespace

TEST(NonFiniteJitter, CholeskyPosteriorUsesTheSuppliedFiniteJitter)
{
    constexpr double likelihood = 1.0e-2;
    Probe zero;
    prepare(zero, 0.0);
    const double energy0 = libraryEnergy(zero);
    const double reference0 = independentTrainingEnergy(zero, likelihood);
    EXPECT_TRUE(std::isfinite(energy0));
    EXPECT_NEAR(energy0, reference0, 1e-9);

    Probe shifted;
    prepare(shifted, 1.0e-2);
    const double energy_shifted = libraryEnergy(shifted);
    const double reference_shifted =
        independentTrainingEnergy(shifted, likelihood + 1.0e-2);
    EXPECT_TRUE(std::isfinite(energy_shifted));
    EXPECT_NEAR(energy_shifted, reference_shifted, 1e-9);
    EXPECT_GT(std::abs(energy_shifted - energy0), 1e-3);
}

TEST(NonFiniteJitter, SettersRejectNaNAndInfinity)
{
    Probe model;
    prepare(model, 0.0);
    const double before = libraryEnergy(model);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    expectRejected([&] { model.setJitterSigma2(nan); });
    expectRejected([&] { model.setJitterSigma2(inf); });
    EXPECT_DOUBLE_EQ(model.getJitterSigma2(), 0.0);
    EXPECT_NEAR(libraryEnergy(model), before, 1e-15);

    expectRejected([&] {
        Probe fresh;
        gpr::InputParameters params = finiteParameters();
        params.jitter_sigma2.value = nan;
        fresh.initialize(params, h2Config());
    });
    expectRejected([&] {
        Probe fresh;
        gpr::InputParameters params = finiteParameters();
        params.jitter_sigma2.value = inf;
        fresh.initialize(params, h2Config());
    });

    gpr::GPRSetup setup;
    setup.jitter_sigma2 = nan;
    expectRejected([&] { model.setParameters(setup); });
    EXPECT_DOUBLE_EQ(model.getJitterSigma2(), 0.0);
}

TEST(NonFiniteJitter, CApiInitRejectsNonFiniteJitter)
{
    const double bad[] = {std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity()};
    const int backends[] = {GPR_HSSVD_BACKEND_CHOLESKY,
                            GPR_HSSVD_BACKEND_DEFAULT};
    for (const double jitter: bad) {
        for (const int backend: backends) {
            CapiHandles handles;
            ASSERT_NE(handles.atoms, nullptr);
            ASSERT_NE(handles.model, nullptr);
            gpr_model_config_t config = gpr_model_config_defaults();
            config.jitter_sigma2 = jitter;
            config.use_hssvd_backend = backend;
            EXPECT_EQ(gpr_model_init(handles.model, &config, handles.atoms),
                      GPR_ERR_INVALID_ARG);

            config.jitter_sigma2 = 0.0;
            ASSERT_EQ(gpr_model_init(handles.model, &config, handles.atoms),
                      GPR_SUCCESS);
            double stored = -1.0;
            ASSERT_EQ(gpr_model_get_jitter(handles.model, &stored),
                      GPR_SUCCESS);
            EXPECT_DOUBLE_EQ(stored, 0.0);
        }
    }
}

// DBL_MAX with output normalization off overflows the frame's
// saved * 1/rms^2 write. The objective must return with the caller's
// jitter and likelihood bits, and an exception from the objective must
// do the same.
TEST(NonFiniteJitter, OptimizationFrameRestoresJitterAndLikelihood)
{
    const gpr::Observation obs = harmonic();
    const gpr::AtomsConfiguration cfg = h2Config();
    const double max_jitter = std::numeric_limits<double>::max();

    Probe model;
    prepare(model, max_jitter);
    model.setHyperparameters(obs, cfg);
    const double jitter_before = model.getJitterSigma2();
    const double likelihood_before = model.getLikGaussian().getSigma2();
    expectSameBits(jitter_before, max_jitter, "pre-optimize jitter");
    expectSameBits(likelihood_before, 1.0e-2, "pre-optimize likelihood");
    try {
        model.optimize(obs);
    } catch (const std::exception& error) {
        ADD_FAILURE() << "DBL_MAX optimize threw: " << error.what();
    }
    expectSameBits(model.getJitterSigma2(), jitter_before,
                   "jitter after DBL_MAX optimize");
    expectSameBits(model.getLikGaussian().getSigma2(), likelihood_before,
                   "likelihood after DBL_MAX optimize");

    ObjectiveEscapes throwing;
    prepare(throwing, 1.0e-2);
    throwing.setScgMaxIterationsForTesting(1);
    throwing.setHyperparameters(obs, cfg);
    const double throw_jitter = throwing.getJitterSigma2();
    const double throw_likelihood = throwing.getLikGaussian().getSigma2();
    bool escaped = false;
    try {
        throwing.optimize(obs);
    } catch (const std::runtime_error& error) {
        escaped = std::string(error.what()) == "objective escaped";
        EXPECT_TRUE(escaped) << error.what();
    }
    EXPECT_TRUE(escaped) << "objective exception did not escape optimize";
    expectSameBits(throwing.getJitterSigma2(), throw_jitter,
                   "jitter after an objective exception");
    expectSameBits(throwing.getLikGaussian().getSigma2(), throw_likelihood,
                   "likelihood after an objective exception");
}

// Output normalization is off, so the objective frame divides learned
// variances by the centered-target rms. getSigma2() is the physical
// output-noise variance, and the Sexpat parameters are in that same output
// unit. An objective that throws after installing the frame theta must
// leave both where they were.
TEST(NonFiniteJitter, OptimizationFrameRestoresPhysicalNoiseAndKernel)
{
    gpr::Observation obs = harmonic();
    obs.E *= 80.0;
    obs.G *= 80.0;
    const gpr::AtomsConfiguration cfg = h2Config();

    ObjectiveEscapes model;
    prepare(model, 1.0e-2);
    model.setScgMaxIterationsForTesting(1);
    model.setHyperparameters(obs, cfg);
    model.getLikGaussian().setOptimizeSigma2(true);
    const double sigma_before = model.getSigma2();
    const double likelihood_before = model.getLikGaussian().getSigma2();
    const Eigen::VectorXd kernel_before = model.fittedKernelParameters();
    ASSERT_GT(kernel_before.size(), 0);
    ASSERT_TRUE(std::isfinite(sigma_before));
    expectSameBits(sigma_before, 1.0e-2, "seeded physical noise");

    bool escaped = false;
    try {
        model.optimize(obs);
    } catch (const std::runtime_error& error) {
        escaped = std::string(error.what()) == "objective escaped";
    }
    EXPECT_TRUE(escaped) << "objective exception did not escape optimize";
    expectSameBits(model.getSigma2(), sigma_before,
                   "physical noise after an objective exception");
    expectSameBits(model.getLikGaussian().getSigma2(), likelihood_before,
                   "likelihood after an objective exception");
    const Eigen::VectorXd kernel_after = model.fittedKernelParameters();
    ASSERT_EQ(kernel_after.size(), kernel_before.size());
    for (Eigen::Index i = 0; i < kernel_before.size(); ++i) {
        expectSameBits(kernel_after(i), kernel_before(i),
                       "kernel parameter after an objective exception");
    }
}

gpr::Observation scaledHarmonic()
{
    gpr::Observation obs = harmonic();
    obs.E *= 80.0;
    obs.G *= 80.0;
    return obs;
}

void prepareSplit(Probe& model, double gp_sigma2, double likelihood)
{
    gpr::InputParameters params = finiteParameters();
    params.gp_sigma2.value = gp_sigma2;
    params.sigma2.value = likelihood;
    params.report_level.value = 0;
    model.initialize(params, h2Config());
    model.setHssvdBackend(false);
    model.setDisableOutputNormalization(true);
    model.setUseZBLPriorMean(false);
    model.setJitterSigma2(0.0);
    model.updateModelWithFullData(scaledHarmonic());
}

// Noise optimization is off, so the fit never writes getSigma2(). A budget
// stop must leave the gp_sigma2 seed. The likelihood seed is a different
// number.
TEST(NonFiniteJitter, BudgetStopKeepsSeededOutputNoise)
{
    const gpr::Observation obs = scaledHarmonic();
    Probe model;
    prepareSplit(model, 1.0e-4, 1.0e-2);
    model.setScgMaxIterationsForTesting(1);
    model.setHyperparameters(obs, h2Config());
    model.getLikGaussian().setOptimizeSigma2(false);
    expectSameBits(model.getSigma2(), 1.0e-4, "seeded physical noise");
    expectSameBits(model.getLikGaussian().getSigma2(), 1.0e-2,
                   "seeded likelihood");

    model.optimize(obs);
    EXPECT_TRUE(model.lastScgHitIterationBudgetForTesting());
    EXPECT_STREQ(model.lastFitStopReason(), "budget");
    expectSameBits(model.getSigma2(), 1.0e-4,
                   "physical noise after a budget stop");
    expectSameBits(model.getLikGaussian().getSigma2(), 1.0e-2,
                   "likelihood after a budget stop");
}

// A finished fit with noise learning off keeps gp_sigma2. Copying the
// likelihood into the member would replace 0.25 (0x3fd0000000000000)
// with 0.01.
TEST(NonFiniteJitter, FinishedFitKeepsSeededOutputNoise)
{
    const gpr::Observation obs = scaledHarmonic();
    Probe model;
    prepareSplit(model, 0.25, 0.01);
    model.setScgMaxIterationsForTesting(40);
    model.setHyperparameters(obs, h2Config());
    model.getLikGaussian().setOptimizeSigma2(false);
    expectSameBits(model.getSigma2(), 0.25, "seeded physical noise");
    expectSameBits(model.getLikGaussian().getSigma2(), 0.01,
                   "seeded likelihood");

    model.optimize(obs);
    EXPECT_FALSE(model.failedOptim());
    EXPECT_STREQ(model.lastFitStopReason(), "library");
    expectSameBits(model.getSigma2(), 0.25,
                   "physical noise after a finished fit");
    expectSameBits(model.getLikGaussian().getSigma2(), 0.01,
                   "likelihood after a finished fit");
}

// Equal seeds, noise learning on, normalization off. The wall clock expires
// after the objective has installed the scaled theta, and the fallback
// vector has no trailing noise entry. getSigma2() must return to the seeded
// 0.01 rather than 0.01/rms^2.
TEST(NonFiniteJitter, WallClockFallbackKeepsEqualSeedNoise)
{
    const gpr::Observation obs = scaledHarmonic();
    Probe model;
    prepare(model, 1.0e-2);
    model.setHyperparameters(obs, h2Config());
    model.getLikGaussian().setOptimizeSigma2(true);
    expectSameBits(model.getSigma2(), 1.0e-2, "seeded physical noise");
    expectSameBits(model.getLikGaussian().getSigma2(), 1.0e-2,
                   "seeded likelihood");

    auto reads = std::make_shared<int>(0);
    const auto start = gpr::WallClockLimit::Clock::now();
    model.setWallClockLimit(
        std::make_shared<const gpr::WallClockLimit>(1.0, [reads, start] {
            const int n = (*reads)++;
            return n < 11 ? start : start + std::chrono::hours(1);
        }));
    try {
        model.optimize(obs);
    } catch (const gpr::WallClockLimitReached& error) {
        ADD_FAILURE() << "wall clock escaped optimize: " << error.what();
    }
    EXPECT_STREQ(model.lastFitStopReason(), "wall-clock limit");
    EXPECT_GT(*reads, 11);
    expectSameBits(model.getSigma2(), 1.0e-2,
                   "physical noise after a wall-clock fallback");
    expectSameBits(model.getLikGaussian().getSigma2(), 1.0e-2,
                   "likelihood after a wall-clock fallback");
}

// A refit that hits the wall clock restores the entry hyperparameters and
// returns before rebuilding the posterior. The objective has already
// replaced the Cholesky factor with one built on the RMS-scaled targets.
// The predictive variance must stay the posterior of the restored kernel.
TEST(NonFiniteJitter, WallClockAbortKeepsPhysicalPosteriorVariance)
{
    constexpr double scale = 80.0;
    constexpr double jitter = 1.0e-8;
    const gpr::Observation obs = scaledHarmonic(scale);
    const Eigen::RowVectorXd query = h2At(1.05);

    Probe twin;
    conditionRaw(twin, obs, jitter);
    const double reference = independentEnergyVariance(twin, query);
    const double twin_variance = dispatchedEnergy(twin, query, true);
    const double twin_mean = dispatchedEnergy(twin, query, false);
    ASSERT_TRUE(std::isfinite(reference));
    ASSERT_TRUE(std::isfinite(twin_variance));
    ASSERT_NEAR(twin_variance, reference,
                1e-8 * std::max(1.0, std::abs(reference)));

    ClockAfterObjective model;
    conditionRaw(model, obs, jitter);
    const double rms =
        std::sqrt(model.energy_and_gradient.squaredNorm() /
                  static_cast<double>(model.energy_and_gradient.size()));
    ASSERT_GT(std::abs(rms - 1.0), 1.0);
    ASSERT_DOUBLE_EQ(model.outputScale(), 1.0);
    const double magn_before =
        model.getSexpAtCovarianceFunction().getMagnSigma2();
    const double sigma_before = model.getSigma2();
    const double lik_before = model.getLikGaussian().getSigma2();
    const double jitter_before = model.getJitterSigma2();
    const double length_before =
        model.getSexpAtCovarianceFunction().getLengthScaleRef()(0);

    const auto origin = gpr::WallClockLimit::Clock::now();
    model.setWallClockLimit(std::make_shared<const gpr::WallClockLimit>(
        1.0, [armed = model.factor_written, origin] {
            return armed->load() ? origin + std::chrono::hours(1) : origin;
        }));
    model.setScgMaxIterationsForTesting(30);
    model.optimize(obs);

    ASSERT_TRUE(model.factor_written->load());
    EXPECT_TRUE(model.failedOptim());
    EXPECT_STREQ(model.lastFitStopReason(), "wall-clock limit");
    expectSameBits(model.getSexpAtCovarianceFunction().getMagnSigma2(),
                   magn_before, "signal variance after the wall-clock abort");
    expectSameBits(model.getSigma2(), sigma_before,
                   "physical noise after the wall-clock abort");
    expectSameBits(model.getLikGaussian().getSigma2(), lik_before,
                   "likelihood noise after the wall-clock abort");
    expectSameBits(model.getJitterSigma2(), jitter_before,
                   "jitter after the wall-clock abort");
    expectSameBits(model.getSexpAtCovarianceFunction().getLengthScaleRef()(0),
                   length_before, "length scale after the wall-clock abort");

    const double variance = dispatchedEnergy(model, query, true);
    const double mean = dispatchedEnergy(model, query, false);
    const double again = independentEnergyVariance(model, query);
    EXPECT_NEAR(again, reference, 1e-8 * std::max(1.0, std::abs(reference)))
        << "restored kernel rms " << rms;
    EXPECT_NEAR(variance, reference, 1e-8 * std::max(1.0, std::abs(reference)))
        << "posterior energy variance " << variance << " reference "
        << reference << " twin " << twin_variance << " rms " << rms;
    EXPECT_NEAR(mean, twin_mean, 1e-8 * std::max(1.0, std::abs(twin_mean)))
        << "posterior energy " << mean << " twin " << twin_mean;
}

// Production refit: a classic profile turns normalization off and asks the
// stationarity probe before optimize. The probe is not stationary, so it
// leaves the objective frame with a warm start. The deadline is already
// spent when optimize begins. The variance must be the posterior of the
// hyperparameters that call publishes, not the probe's frame factor.
TEST(NonFiniteJitter, ClassicProfileProbeDeadlineKeepsPhysicalPosteriorVariance)
{
    constexpr double scale = 80.0;
    constexpr double jitter = 1.0e-8;
    const gpr::Observation obs = scaledHarmonic(scale);
    const Eigen::RowVectorXd query = h2At(1.05);

    Probe model;
    model.initialize(finiteParameters(), h2Config());
    model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    model.setHssvdBackend(false);
    model.setUseZBLPriorMean(false);
    model.setJitterSigma2(jitter);
    model.getLikGaussian().setOptimizeSigma2(false);
    model.setHyperparameters(obs, h2Config());
    model.updateModelWithFullData(obs);

    auto armed = std::make_shared<std::atomic<bool>>(false);
    const auto origin = gpr::WallClockLimit::Clock::now();
    model.setWallClockLimit(
        std::make_shared<const gpr::WallClockLimit>(1.0, [armed, origin] {
            return armed->load() ? origin + std::chrono::hours(1) : origin;
        }));

    double shift = std::numeric_limits<double>::quiet_NaN();
    ASSERT_FALSE(
        model.refreshFullDataPosteriorIfObjectiveStationary(obs, &shift))
        << "shift " << shift;
    ASSERT_TRUE(std::isfinite(shift)) << "shift " << shift;

    armed->store(true);
    model.optimize(obs);

    EXPECT_TRUE(model.failedOptim());
    EXPECT_STREQ(model.lastFitStopReason(), "wall-clock limit");
    const double variance = dispatchedEnergy(model, query, true);
    const double reference = independentEnergyVariance(model, query);
    ASSERT_TRUE(std::isfinite(reference));
    EXPECT_GT(variance, 0.0);
    EXPECT_NEAR(variance, reference, 1e-8 * std::max(1.0, std::abs(reference)))
        << "posterior energy variance " << variance << " reference "
        << reference << " shift " << shift;
}

// Same stationarity-probe handoff when the model uses INLA hyperparameter
// optimization and the deadline expires after entering optimizeLaplaceINLA.
// optimize() must still publish the dropped posterior before returning.
TEST(NonFiniteJitter,
     ClassicProfileProbeInlaDeadlineKeepsPhysicalPosteriorVariance)
{
    constexpr double scale = 80.0;
    constexpr double jitter = 1.0e-8;
    const gpr::Observation obs = scaledHarmonic(scale);
    const Eigen::RowVectorXd query = h2At(1.05);

    Probe model;
    model.initialize(finiteParameters(), h2Config());
    model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    model.setHyperparameterOptimizationMode(
        gpr::HyperparameterOptimizationMode::INLA);
    model.setHssvdBackend(false);
    model.setUseZBLPriorMean(false);
    model.setJitterSigma2(jitter);
    model.getLikGaussian().setOptimizeSigma2(false);
    model.setHyperparameters(obs, h2Config());
    model.updateModelWithFullData(obs);

    auto in_optimize = std::make_shared<std::atomic<bool>>(false);
    auto checks = std::make_shared<std::atomic<int>>(0);
    const auto origin = gpr::WallClockLimit::Clock::now();
    model.setWallClockLimit(std::make_shared<const gpr::WallClockLimit>(
        1.0, [in_optimize, checks, origin] {
            if (!in_optimize->load()) return origin;
            return checks->fetch_add(1) >= 1 ? origin + std::chrono::hours(1)
                                             : origin;
        }));

    double shift = std::numeric_limits<double>::quiet_NaN();
    ASSERT_FALSE(
        model.refreshFullDataPosteriorIfObjectiveStationary(obs, &shift))
        << "shift " << shift;
    ASSERT_TRUE(std::isfinite(shift)) << "shift " << shift;

    in_optimize->store(true);
    model.optimize(obs);

    EXPECT_TRUE(model.failedOptim());
    EXPECT_STREQ(model.lastFitStopReason(), "wall-clock limit");
    const double variance = dispatchedEnergy(model, query, true);
    const double reference = independentEnergyVariance(model, query);
    ASSERT_TRUE(std::isfinite(reference));
    EXPECT_GT(variance, 0.0);
    EXPECT_NEAR(variance, reference, 1e-8 * std::max(1.0, std::abs(reference)))
        << "posterior energy variance " << variance << " reference "
        << reference << " shift " << shift;
}
