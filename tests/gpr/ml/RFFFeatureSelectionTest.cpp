// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The automatic feature count is opt-in. These tests cover the doubling
// rule, the refusal paths, and a fit whose exact Gram sits against the
// 256 MiB validation cap. Defaults stay off.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "gpr/capi/gpridge_c.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/PosteriorDerivatives.h"
#include "gpr/ml/RFFFeatureSelection.h"
#include "gpr/ml/StudentTProcessRegression.h"
#include "structures/Structures.h"

namespace {

gpr::AtomsConfiguration pairConfig()
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.positions.resize(1, 6);
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setConstant(0);
    conf.atoms_froz_active.positions.resize(0, 0);
    conf.atoms_froz_active.type.resize(0, 0);
    conf.pairtype.resize(1, 1);
    conf.pairtype(0, 0) = 0;
    conf.n_pt = 1;
    conf.atomicNrs.resize(1, 2);
    conf.atomicNrs.setConstant(1);
    return conf;
}

gpr::Observation harmonicPair(int count)
{
    gpr::Observation observation;
    observation.R.resize(count, 6);
    observation.E.resize(count, 1);
    observation.G.resize(count, 6);
    for (int i = 0; i < count; ++i) {
        const double t = static_cast<double>(i);
        const double x = 1.1 + 0.18 * std::sin(0.17 * t);
        const double y = 0.04 * std::cos(0.13 * t);
        const double z = 0.03 * std::sin(0.11 * t + 0.4);
        const double radius = std::sqrt(x * x + y * y + z * z);
        const double delta = radius - 1.1;
        const double slope = delta / radius;
        observation.R.row(i) << 0.0, 0.0, 0.0, x, y, z;
        observation.E(i, 0) = 0.5 * delta * delta;
        observation.G.row(i) << -slope * x, -slope * y, -slope * z, slope * x,
            slope * y, slope * z;
    }
    return observation;
}

void prepare(gpr::GaussianProcessRegression& model,
             const gpr::AtomsConfiguration& conf)
{
    gpr::InputParameters parameters;
    parameters.report_level.value = 0;
    model.initialize(parameters, conf);
    model.setDisableOutputNormalization(true);
    model.setHssvdBackend(false);
    model.setDescriptorPredictor(false);
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    model.getSexpAtCovarianceFunction().setLengthScale(2.0);
    model.getConstantCovarianceFunction().setConstSigma2(0.0);
    ASSERT_EQ(
        model.setLikelihoodNoiseVariance(1e-6),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);
    model.setJitterSigma2(1e-4);
}

bool isPowerOfTwo(int value)
{
    return value > 0 && (value & (value - 1)) == 0;
}

void printResidentMemory()
{
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) == 0 || line.rfind("VmRSS:", 0) == 0)
            std::cout << line << "\n";
    }
}

// Three fit energies at -scale, 0, +scale. Their sample standard deviation
// is `scale`. The held-out energy stays out of that split.
gpr::Observation observationWithFitSplitScale(double scale)
{
    gpr::Observation observation = harmonicPair(4);
    const std::vector<int> order = gpr::rffFarthestPointOrder(observation.R);
    if (order.size() != 4) return observation;
    observation.E(order[0], 0) = -scale;
    observation.E(order[1], 0) = 0.0;
    observation.E(order[2], 0) = scale;
    observation.E(order[3], 0) = 40.0;
    return observation;
}

double fitSplitEnergyScale(const gpr::Observation& observation)
{
    const std::vector<int> order = gpr::rffFarthestPointOrder(observation.R);
    if (order.size() < 3) return std::numeric_limits<double>::quiet_NaN();
    double sum = 0.0;
    for (int i = 0; i < 3; ++i)
        sum += observation.E(order[static_cast<std::size_t>(i)], 0);
    const double mean = sum / 3.0;
    double sumsq = 0.0;
    for (int i = 0; i < 3; ++i) {
        const double delta =
            observation.E(order[static_cast<std::size_t>(i)], 0) - mean;
        sumsq += delta * delta;
    }
    return std::sqrt(sumsq / 2.0);
}

void prepareFitSplitSelection(gpr::GaussianProcessRegression& model,
                              double deployed_scale)
{
    gpr::InputParameters parameters;
    parameters.report_level.value = 0;
    model.initialize(parameters, pairConfig());
    model.setDisableOutputNormalization(false);
    model.setOutputScaleFloor(false);
    model.setHssvdBackend(false);
    model.setDescriptorPredictor(false);
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    model.getSexpAtCovarianceFunction().setLengthScale(2.0);
    model.getConstantCovarianceFunction().setConstSigma2(0.0);
    ASSERT_EQ(
        model.setLikelihoodNoiseVariance(gpr::kRFFGradientNoiseFloor),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);
    model.setJitterSigma2(gpr::kRFFGradientNoiseFloor);
    model.restoreOutputTransform(0.0, deployed_scale, true);
    model.enableRFFFeatureSelection(0.0);
}

gpr::RFFFeatureSelection selectOrCatch(gpr::GaussianProcessRegression& model,
                                       const gpr::Observation& observation,
                                       bool& threw)
{
    try {
        threw = false;
        return model.selectRFFFeatures(observation);
    } catch (const gpr::RFFFeatureSelectionError& error) {
        threw = true;
        return error.report();
    }
}

}  // namespace

TEST(RFFFeatureSelection, FarthestPointBreaksTiesByIndex)
{
    Eigen::MatrixXd positions(4, 2);
    positions << 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0;
    const std::vector<int> order = gpr::rffFarthestPointOrder(positions);
    ASSERT_EQ(order.size(), 4u);
    EXPECT_EQ(order[0], 0);
    EXPECT_EQ(order[1], 1);
    EXPECT_EQ(order[2], 3);
    EXPECT_EQ(order[3], 2);
}

TEST(RFFFeatureSelection, PlanForTheMeasuredGradientGpFitsUnderTheCap)
{
    // 811 geometries x 135 Cartesian coordinates is the gradient GP from
    // PR 223. The full Gram is 90.64 GiB. The validation prefix is the
    // longest one whose Gram stays inside 256 MiB.
    const gpr::RFFValidationPlan plan = gpr::planRFFFeatureValidation(811, 135);
    const long long full_rows = 811LL * 136LL;
    EXPECT_EQ(full_rows, 110296);
    EXPECT_EQ(plan.full_gram_bytes, full_rows * full_rows * 8);
    EXPECT_EQ(plan.full_gram_bytes, 97321660928LL);
    EXPECT_EQ(plan.fit_geometries, 42);
    EXPECT_EQ(plan.holdout_geometries, 811 - 42);
    EXPECT_EQ(plan.joint_rows, 42 * 136);
    EXPECT_EQ(plan.exact_gram_bytes, 5712LL * 5712LL * 8);
    EXPECT_LE(plan.exact_gram_bytes,
              static_cast<long long>(gpr::kRFFValidationMemoryCapBytes));
    EXPECT_GT(plan.exact_gram_bytes, 200LL * 1024 * 1024);
    EXPECT_EQ(plan.feature_start, 1);
    EXPECT_EQ(plan.feature_limit, 2048);
    EXPECT_TRUE(plan.admissible);
    EXPECT_FALSE(plan.deferred);
}

TEST(RFFFeatureSelection, DoublesUntilTheHeldOutPosteriorAgrees)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.enableRFFFeatureSelection(0.0);
    const gpr::Observation observation = harmonicPair(64);

    const gpr::RFFFeatureSelection first = model.selectRFFFeatures(observation);
    std::cout << gpr::formatRFFFeatureSelection(first) << "\n";
    EXPECT_TRUE(first.accepted);
    EXPECT_FALSE(first.deferred);
    EXPECT_TRUE(isPowerOfTwo(first.features));
    EXPECT_GE(first.joint_rows, 2 * first.features);
    EXPECT_GT(first.holdout_geometries, 0);
    EXPECT_LE(first.max_energy_error, first.energy_tolerance);
    EXPECT_LE(first.max_force_error, first.force_tolerance);
    EXPECT_NEAR(first.force_tol_fraction,
                std::sqrt(1e-4) / gpr::kRFFForceConvergenceTolerance, 1e-12);
    EXPECT_NEAR(first.force_tolerance, std::sqrt(1e-4), 1e-12);
    EXPECT_TRUE(std::isfinite(first.max_energy_oracle_error));
    EXPECT_TRUE(std::isfinite(first.max_force_oracle_error));
    EXPECT_TRUE(std::isfinite(first.exact_energy_oracle_error));
    EXPECT_TRUE(std::isfinite(first.exact_force_oracle_error));

    const gpr::RFFFeatureSelection second =
        model.selectRFFFeatures(observation);
    EXPECT_EQ(second.features, first.features);
    EXPECT_DOUBLE_EQ(second.max_energy_error, first.max_energy_error);
    EXPECT_DOUBLE_EQ(second.max_force_error, first.max_force_error);

    model.updateModelWithFullData(observation);
    EXPECT_EQ(model.getRFFFeatures(), first.features);
    EXPECT_TRUE(model.rffFeatureSelectionAuto());
}

TEST(RFFFeatureSelection, RefusesAFractionNoCountCanMeet)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.enableRFFFeatureSelection(1e-15);
    try {
        const gpr::RFFFeatureSelection discarded =
            model.selectRFFFeatures(harmonicPair(16));
        (void)discarded;
        FAIL() << "a 1e-15 fraction must exhaust the ladder";
    } catch (const gpr::RFFFeatureSelectionError& error) {
        EXPECT_FALSE(error.report().accepted);
        EXPECT_EQ(error.report().features, 0);
        EXPECT_NE(error.what(), nullptr);
        EXPECT_NE(std::string(error.what()).find("No feature count"),
                  std::string::npos);
    }
    EXPECT_EQ(model.getRFFFeatures(), 0);
    EXPECT_FALSE(model.rffFeatureSelection().accepted);
}

TEST(RFFFeatureSelection, RejectsAFractionThatCanFlipConvergence)
{
    gpr::GaussianProcessRegression model;
    EXPECT_THROW(model.enableRFFFeatureSelection(1.0), std::invalid_argument);
    EXPECT_FALSE(model.rffFeatureSelectionAuto());
}

TEST(RFFFeatureSelection, DefersBelowTwoGeometries)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.enableRFFFeatureSelection(0.0);
    const gpr::RFFFeatureSelection report =
        model.selectRFFFeatures(harmonicPair(1));
    EXPECT_FALSE(report.accepted);
    EXPECT_TRUE(report.deferred);
    EXPECT_EQ(report.features, 0);
    EXPECT_EQ(model.getRFFFeatures(), 0);
}

TEST(RFFFeatureSelection, RefusesACapThatCannotHoldOneFit)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.enableRFFFeatureSelection(0.0);
    EXPECT_THROW(
        {
            const gpr::RFFFeatureSelection discarded =
                model.selectRFFFeatures(harmonicPair(4), 64);
            (void)discarded;
        },
        gpr::RFFFeatureSelectionError);
    EXPECT_EQ(model.getRFFFeatures(), 0);
    EXPECT_FALSE(model.rffFeatureSelection().accepted);
}

TEST(RFFFeatureSelection, RefusesNoiseWiderThanTheForceTolerance)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.setJitterSigma2(0.01);
    model.enableRFFFeatureSelection(0.0);
    EXPECT_THROW(
        {
            const gpr::RFFFeatureSelection discarded =
                model.selectRFFFeatures(harmonicPair(4));
            (void)discarded;
        },
        gpr::RFFFeatureSelectionError);
    EXPECT_EQ(model.getRFFFeatures(), 0);
}

// The exact posterior puts the likelihood on gradient rows as well, so a
// likelihood above the gradient floor sets the selector's gradient noise
// and the tolerances drawn from it, whatever the nugget.
TEST(RFFFeatureSelection, GradientNoiseFollowsALikelihoodAboveTheFloor)
{
    constexpr double kLikelihood = 1.0e-3;
    constexpr double kNugget = 1.0e-8;
    ASSERT_GT(kLikelihood, gpr::kRFFGradientNoiseFloor);
    ASSERT_LT(kNugget, gpr::kRFFGradientNoiseFloor);
    ASSERT_LT(std::sqrt(kLikelihood), gpr::kRFFForceConvergenceTolerance);
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    ASSERT_EQ(
        model.setLikelihoodNoiseVariance(kLikelihood),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);
    model.setJitterSigma2(kNugget);
    model.enableRFFFeatureSelection(0.0);
    gpr::RFFFeatureSelection report;
    try {
        report = model.selectRFFFeatures(harmonicPair(64));
    } catch (const gpr::RFFFeatureSelectionError& error) {
        report = error.report();
    }
    EXPECT_DOUBLE_EQ(report.energy_noise, kLikelihood);
    EXPECT_DOUBLE_EQ(report.gradient_noise, kLikelihood);
    EXPECT_NEAR(report.force_tolerance, std::sqrt(kLikelihood), 1e-12);
    EXPECT_NEAR(report.energy_tolerance, std::sqrt(kLikelihood), 1e-12);
}

TEST(RFFFeatureSelection, RefusesALikelihoodWiderThanTheForceTolerance)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    ASSERT_EQ(
        model.setLikelihoodNoiseVariance(0.01),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);
    model.setJitterSigma2(1.0e-8);
    model.enableRFFFeatureSelection(0.0);
    try {
        const gpr::RFFFeatureSelection discarded =
            model.selectRFFFeatures(harmonicPair(4));
        (void)discarded;
        FAIL() << "a likelihood wider than the force tolerance must refuse";
    } catch (const gpr::RFFFeatureSelectionError& error) {
        EXPECT_DOUBLE_EQ(error.report().gradient_noise, 0.01);
        EXPECT_NE(std::string(error.what()).find("gradient noise standard"),
                  std::string::npos);
    }
    EXPECT_EQ(model.getRFFFeatures(), 0);
}

TEST(RFFFeatureSelection, FixedCountDoesNotRunTheSelector)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.setRFFFeaturesRequested(8);
    model.updateModelWithFullData(harmonicPair(4));
    EXPECT_FALSE(model.rffFeatureSelectionAuto());
    EXPECT_EQ(model.getRFFFeatures(), 8);
    EXPECT_FALSE(model.rffFeatureSelection().accepted);
}

TEST(RFFFeatureSelection, SelectsAgainstTheMemoryCap)
{
    // 831 pair geometries have 5817 joint rows. The 256 MiB cap keeps
    // 827 of them (5789 rows, 268100168 bytes, 99.9% of the cap).
    const gpr::RFFValidationPlan plan = gpr::planRFFFeatureValidation(831, 6);
    EXPECT_EQ(plan.fit_geometries, 827);
    EXPECT_EQ(plan.holdout_geometries, 4);
    EXPECT_EQ(plan.joint_rows, 5789);
    EXPECT_EQ(plan.exact_gram_bytes, 268100168LL);
    EXPECT_EQ(plan.feature_limit, 2048);
    EXPECT_GT(plan.full_gram_bytes, plan.memory_cap_bytes);

    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.enableRFFFeatureSelection(0.0);
    const gpr::RFFFeatureSelection report =
        model.selectRFFFeatures(harmonicPair(831));
    std::cout << gpr::formatRFFFeatureSelection(report) << "\n";
    printResidentMemory();
    EXPECT_TRUE(report.accepted);
    EXPECT_TRUE(isPowerOfTwo(report.features));
    EXPECT_LE(report.features, 2048);
    EXPECT_EQ(report.exact_gram_bytes, 268100168LL);
    EXPECT_LE(report.exact_gram_bytes, report.memory_cap_bytes);
    EXPECT_GT(report.exact_gram_bytes, 200LL * 1024 * 1024);
    EXPECT_LE(report.max_energy_error, report.energy_tolerance);
    EXPECT_LE(report.max_force_error, report.force_tolerance);
    EXPECT_GT(report.holdout_geometries, 0);
    EXPECT_TRUE(std::isfinite(report.max_force_oracle_error));
    EXPECT_TRUE(std::isfinite(report.exact_force_oracle_error));
}

TEST(RFFFeatureSelection, CApiExposesAutomaticSelection)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

    EXPECT_EQ(gpr_model_set_rff_features(model, -1, 0.0), GPR_SUCCESS);
    gpr_rff_selection_t report{};
    ASSERT_EQ(gpr_model_get_rff_selection(model, &report), GPR_SUCCESS);
    EXPECT_EQ(report.automatic, 1);
    EXPECT_EQ(report.accepted, 0);

    EXPECT_EQ(gpr_model_set_rff_features(model, -1, 2.0), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_set_rff_features(model, -2, 0.0), GPR_ERR_INVALID_ARG);

    EXPECT_EQ(gpr_model_set_rff_features(model, 8, 0.0), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_rff_selection(model, &report), GPR_SUCCESS);
    EXPECT_EQ(report.automatic, 0);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

TEST(RFFFeatureSelection, RefusesNonFiniteValidationPosteriorAndObservations)
{
    const gpr::RFFFeatureSelection empty{};
    EXPECT_TRUE(std::isnan(empty.max_energy_error));
    EXPECT_TRUE(std::isnan(empty.max_force_error));
    EXPECT_TRUE(std::isnan(empty.max_energy_oracle_error));
    EXPECT_TRUE(std::isnan(empty.max_force_oracle_error));
    EXPECT_TRUE(std::isnan(empty.exact_energy_oracle_error));
    EXPECT_TRUE(std::isnan(empty.exact_force_oracle_error));

    const gpr::RFFValidationPlan zero_dim = gpr::planRFFFeatureValidation(4, 0);
    EXPECT_FALSE(zero_dim.admissible);
    EXPECT_FALSE(zero_dim.deferred);

    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.enableRFFFeatureSelection(0.0);

    // Put a coincident-atom geometry at a close neighbor so farthest-point
    // ordering places it in the hold-out split: RFFModel predicts NaN (1/r =
    // inf, cos(inf) = NaN) while observations stay finite.
    gpr::Observation collapsed = harmonicPair(4);
    const std::vector<int> base_order = gpr::rffFarthestPointOrder(collapsed.R);
    ASSERT_EQ(base_order.size(), 4u);
    gpr::Observation singular_holdout = collapsed;
    singular_holdout.R.row(base_order.back()).setZero();
    // Verify a coincident hold-out geometry would never be accepted via
    // std::max(0.0, NaN) == 0.0.
    try {
        const gpr::RFFFeatureSelection bad =
            model.selectRFFFeatures(singular_holdout);
        FAIL() << "accepted non-finite posterior at D=" << bad.features
               << " energy=" << bad.max_energy_error
               << " force=" << bad.max_force_error;
    } catch (const gpr::RFFFeatureSelectionError& error) {
        EXPECT_FALSE(error.report().accepted);
        EXPECT_EQ(error.report().features, 0);
        EXPECT_TRUE(std::isnan(error.report().max_energy_error) ||
                    error.report().max_energy_error >
                        error.report().energy_tolerance);
    }

    gpr::Observation nan_energy = harmonicPair(4);
    nan_energy.E(base_order.back(), 0) =
        std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(
        {
            const auto discarded = model.selectRFFFeatures(nan_energy);
            (void)discarded;
        },
        gpr::RFFFeatureSelectionError);

    gpr::Observation matrix_energy = harmonicPair(4);
    matrix_energy.E.resize(2, 2);
    matrix_energy.E.setZero();
    EXPECT_THROW(
        {
            const auto discarded = model.selectRFFFeatures(matrix_energy);
            (void)discarded;
        },
        gpr::RFFFeatureSelectionError);

    // Non-finite kernel constant variance makes the exact validation energy NaN
    // while RFFModel stays finite; std::max(0.0, NaN) must not report 0 error.
    gpr::GaussianProcessRegression nan_const;
    prepare(nan_const, conf);
    nan_const.getConstantCovarianceFunction().setConstSigma2(
        std::numeric_limits<double>::quiet_NaN());
    nan_const.enableRFFFeatureSelection(0.0);
    EXPECT_THROW(
        {
            const auto discarded = nan_const.selectRFFFeatures(harmonicPair(4));
            (void)discarded;
        },
        gpr::RFFFeatureSelectionError);
    EXPECT_TRUE(std::isnan(nan_const.rffFeatureSelection().max_energy_error));
}

TEST(RFFFeatureSelection,
     IsolatesHoldOutTargetsPreservesOffsetAndFarFieldKernel)
{
    const gpr::AtomsConfiguration conf = pairConfig();

    // 1. Shifting every energy by -2500 eV (molecular total energy scale)
    // leaves forces and relative energies unchanged and must not distort the
    // validation posterior when setHyperparameters has not centered E.
    gpr::GaussianProcessRegression base_model;
    prepare(base_model, conf);
    base_model.enableRFFFeatureSelection(0.0);
    const gpr::Observation unshifted = harmonicPair(64);
    const gpr::RFFFeatureSelection base_sel =
        base_model.selectRFFFeatures(unshifted);
    ASSERT_TRUE(base_sel.accepted);

    gpr::Observation shifted = unshifted;
    shifted.E.array() -= 2500.0;
    gpr::GaussianProcessRegression shifted_model;
    prepare(shifted_model, conf);
    shifted_model.enableRFFFeatureSelection(0.0);
    const gpr::RFFFeatureSelection shifted_sel =
        shifted_model.selectRFFFeatures(shifted);
    EXPECT_EQ(shifted_sel.features, base_sel.features);
    EXPECT_NEAR(shifted_sel.max_energy_error, base_sel.max_energy_error, 1e-9);
    EXPECT_NEAR(shifted_sel.max_force_error, base_sel.max_force_error, 1e-9);

    // 2. Perturbing a held-out geometry's oracle energy must not leak into
    // fit standardization or change the RFF-vs-exact posterior discrepancy.
    const gpr::Observation clean = harmonicPair(32);
    const std::vector<int> order = gpr::rffFarthestPointOrder(clean.R);
    ASSERT_EQ(order.size(), 32u);
    gpr::Observation contaminated = clean;
    contaminated.E(order.back(), 0) += 1.0e6;

    auto run_normalized = [&](const gpr::Observation& obs) {
        gpr::GaussianProcessRegression m;
        gpr::InputParameters params;
        params.report_level.value = 0;
        m.initialize(params, conf);
        m.setDisableOutputNormalization(false);
        m.setHssvdBackend(false);
        m.setDescriptorPredictor(false);
        m.setHyperparameters(obs, conf, false, true, false);
        const double scale = m.outputScale();
        m.getSexpAtCovarianceFunction().setMagnSigma2(1.0 / (scale * scale));
        m.getSexpAtCovarianceFunction().setLengthScale(2.0);
        m.getConstantCovarianceFunction().setConstSigma2(0.0);
        EXPECT_EQ(m.setLikelihoodNoiseVariance(1e-6),
                  gpr::GaussianProcessRegression::
                      LikelihoodNoiseVarianceUpdate::Updated);
        m.setJitterSigma2(1e-4);
        m.enableRFFFeatureSelection(0.0);
        return m.selectRFFFeatures(obs);
    };
    const gpr::RFFFeatureSelection clean_sel = run_normalized(clean);
    const gpr::RFFFeatureSelection contam_sel = run_normalized(contaminated);
    EXPECT_EQ(contam_sel.features, clean_sel.features);
    EXPECT_NEAR(contam_sel.max_energy_error, clean_sel.max_energy_error, 1e-12);
    EXPECT_NEAR(contam_sel.max_force_error, clean_sel.max_force_error, 1e-12);

    // 3. Row-vector Observation.E (1 x N) and SexpatCF far-field radius > 0
    // must be preserved in both validation and installation.
    gpr::AtomsConfiguration ff_conf{};
    ff_conf.n_pt = 1;
    ff_conf.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    ff_conf.atoms_mov.type = gpr::FieldMatrixIdx::Zero(1, 1);
    ff_conf.atoms_mov.positions = gpr::Coord::Zero(1, 3);
    ff_conf.atoms_froz_active.type = gpr::FieldMatrixIdx::Zero(1, 1);
    ff_conf.atoms_froz_active.positions.resize(1, 3);
    ff_conf.atoms_froz_active.positions << 5.0, 0.0, 0.0;
    ff_conf.atomicNrs = Eigen::MatrixXi::Ones(1, 2);

    gpr::Observation row_obs;
    row_obs.R.resize(16, 3);
    row_obs.E.resize(1, 16);
    row_obs.G.resize(16, 3);
    for (int i = 0; i < 16; ++i) {
        const double x = -0.3 + 0.04 * static_cast<double>(i);
        row_obs.R.row(i) << x, 0.0, 0.0;
        row_obs.E(0, i) = 0.05 * x;
        row_obs.G.row(i) << 0.05, 0.0, 0.0;
    }

    gpr::GaussianProcessRegression ff_model;
    gpr::InputParameters ff_params;
    ff_params.report_level.value = 0;
    ff_model.initialize(ff_params, ff_conf);
    ff_model.setDisableOutputNormalization(true);
    ff_model.setHssvdBackend(false);
    ff_model.setDescriptorPredictor(false);
    ff_model.getSexpAtCovarianceFunction().setConfInfo(ff_conf);
    ff_model.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    ff_model.getSexpAtCovarianceFunction().setLengthScale(0.2);
    ff_model.getSexpAtCovarianceFunction().setFarFieldRadius(3.0);
    ff_model.getConstantCovarianceFunction().setConstSigma2(0.0);
    ASSERT_EQ(
        ff_model.setLikelihoodNoiseVariance(1e-6),
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);
    ff_model.setJitterSigma2(1e-4);
    ff_model.enableRFFFeatureSelection(0.0);

    const gpr::RFFFeatureSelection ff_sel = ff_model.selectRFFFeatures(row_obs);
    EXPECT_TRUE(ff_sel.accepted);
    ff_model.updateModelWithFullData(row_obs);
    EXPECT_EQ(ff_model.getRFFFeatures(), ff_sel.features);
}

TEST(RFFFeatureSelection, PlanGuardsLargeDesignOverflowAndConstantColumnBytes)
{
    // 1,000,000 x (2,500 + 1) = 2,501,000,000 > INT32_MAX while 2 fit
    // geometries (5,002 rows) fit inside 256 MiB: must not overflow full_design
    // to a negative 32-bit int and falsely mark the plan inadmissible.
    const gpr::RFFValidationPlan huge =
        gpr::planRFFFeatureValidation(1000000, 2500);
    EXPECT_TRUE(huge.admissible);
    EXPECT_FALSE(huge.deferred);
    EXPECT_EQ(huge.fit_geometries, 2);
    EXPECT_EQ(huge.feature_limit, 2048);

    // RFFModel allocates a (D_rff + 1) x (D_rff + 1) normal matrix (constant
    // feature included). At cap = 2048^2 * 8 bytes (32 MiB), (D + 1)^2 * 8
    // stays within the cap across admissible designs.
    constexpr std::uint64_t kExact2048SqBytes = 2048ull * 2048ull * 8ull;
    const gpr::RFFValidationPlan boundary =
        gpr::planRFFFeatureValidation(500, 7, kExact2048SqBytes);
    EXPECT_TRUE(boundary.admissible);
    const std::uint64_t normal_bytes =
        static_cast<std::uint64_t>(boundary.feature_limit + 1) *
        static_cast<std::uint64_t>(boundary.feature_limit + 1) * 8ull;
    EXPECT_LE(normal_bytes, kExact2048SqBytes);
    EXPECT_EQ(boundary.feature_limit, 1024);

    // UINT64_MAX cap must not wrap memory_cap_bytes to -1.
    const gpr::RFFValidationPlan uncapped = gpr::planRFFFeatureValidation(
        4, 6, std::numeric_limits<std::uint64_t>::max());
    EXPECT_TRUE(uncapped.admissible);
    EXPECT_GT(uncapped.memory_cap_bytes, 0);
    EXPECT_LE(uncapped.exact_gram_bytes, uncapped.memory_cap_bytes);
}

TEST(RFFFeatureSelection,
     RefusalPreservesPreviousModelClearsStaleHessianAndRejectsTP)
{
    const gpr::AtomsConfiguration conf = pairConfig();

    // 1. A refused automatic rebuild must leave the previously fitted RFF
    // posterior intact.
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.enableRFFFeatureSelection(0.0);
    const gpr::Observation obs64 = harmonicPair(64);
    model.updateModelWithFullData(obs64);
    ASSERT_EQ(model.getRFFFeatures(), 8);

    gpr::Observation before;
    before.R = obs64.R.topRows(1);
    before.R(0, 3) += 0.02;
    model.calculatePotentialDispatched(before);
    ASSERT_TRUE(before.E.allFinite());
    ASSERT_TRUE(before.G.allFinite());

    model.enableRFFFeatureSelection(1e-15);
    EXPECT_THROW(model.updateModelWithFullData(harmonicPair(16)),
                 gpr::RFFFeatureSelectionError);
    EXPECT_EQ(model.getRFFFeatures(), 8);

    gpr::Observation after;
    after.R = before.R;
    model.calculatePotentialDispatched(after);
    ASSERT_TRUE(after.E.allFinite());
    ASSERT_TRUE(after.G.allFinite());
    EXPECT_DOUBLE_EQ(after.E(0, 0), before.E(0, 0));
    EXPECT_TRUE(after.G.isApprox(before.G, 0.0));

    // 2. Switching an already-trained exact model to RFF at the same row count
    // must not evaluate prepareMeanHessian against stale exact weights `a`.
    gpr::GaussianProcessRegression hess_model;
    prepare(hess_model, conf);
    const gpr::Observation obs16 = harmonicPair(16);
    hess_model.updateModelWithFullData(obs16);

    gpr::Observation scaled16 = obs16;
    scaled16.E *= 3.0;
    scaled16.G *= 3.0;
    hess_model.getSexpAtCovarianceFunction().setMagnSigma2(9.0);
    hess_model.enableRFFFeatureSelection(0.0);
    hess_model.updateModelWithFullData(scaled16);
    ASSERT_GT(hess_model.getRFFFeatures(), 0);

    const gpr::Coord query_r = scaled16.R.topRows(1);
    auto action = hess_model.prepareMeanHessian(query_r);
    ASSERT_TRUE(static_cast<bool>(action));
    Eigen::VectorXd dir = Eigen::VectorXd::Zero(6);
    dir(3) = 1.0;
    Eigen::VectorXd hv;
    ASSERT_TRUE(action(dir, hv));
    constexpr double h = 1e-5;
    gpr::Observation plus_q, minus_q;
    plus_q.R = query_r;
    minus_q.R = query_r;
    plus_q.R(0, 3) += h;
    minus_q.R(0, 3) -= h;
    hess_model.calculatePotentialDispatched(plus_q);
    hess_model.calculatePotentialDispatched(minus_q);
    const Eigen::VectorXd fd_hv =
        (plus_q.G.row(0) - minus_q.G.row(0)).transpose() / (2.0 * h);
    EXPECT_NEAR(hv(3), fd_hv(3), 5e-3);

    // 3. C API gpr_model_update must not retain appended rows when automatic
    // selection refuses the retrain.
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t c_model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(c_model, nullptr);
    gpr_model_config_t c_cfg = gpr_model_config_defaults();
    c_cfg.max_iter = 1;
    c_cfg.report_level = 0;
    ASSERT_EQ(gpr_model_init(c_model, &c_cfg, atoms), GPR_SUCCESS);

    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        r_init = obs16.R.topRows(4);
    const Eigen::VectorXd e_init = obs16.E.topRows(4);
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        g_init = obs16.G.topRows(4);
    ASSERT_EQ(gpr_model_train(c_model, r_init.data(), e_init.data(),
                              g_init.data(), 4, 6),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_n_observations(c_model), 4);

    ASSERT_EQ(gpr_model_set_rff_features(c_model, -1, 1e-15), GPR_SUCCESS);
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        r_more = obs16.R.bottomRows(12);
    const Eigen::VectorXd e_more = obs16.E.bottomRows(12);
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        g_more = obs16.G.bottomRows(12);
    EXPECT_NE(gpr_model_update(c_model, r_more.data(), e_more.data(),
                               g_more.data(), 12, 6),
              GPR_SUCCESS);
    EXPECT_EQ(gpr_model_n_observations(c_model), 4);

    // 4. Student-t process models are not Gaussian RFF models and must reject
    // non-zero RFF configurations.
    gpr_model_t tp_handle = gpr_model_create(GPR_MODEL_TP);
    ASSERT_NE(tp_handle, nullptr);
    ASSERT_EQ(gpr_model_init(tp_handle, &c_cfg, atoms), GPR_SUCCESS);
    EXPECT_EQ(gpr_model_set_rff_features(tp_handle, -1, 0.0),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_set_rff_features(tp_handle, 8, 0.0),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_set_rff_features(tp_handle, 0, 0.0), GPR_SUCCESS);

    gpr_model_destroy(tp_handle);
    gpr_model_destroy(c_model);
    gpr_atoms_destroy(atoms);

    gpr::StudentTProcessRegression cpp_tp;
    prepare(cpp_tp, conf);
    EXPECT_THROW(
        {
            const auto discarded = cpp_tp.selectRFFFeatures(harmonicPair(4));
            (void)discarded;
        },
        gpr::RFFFeatureSelectionError);
}

TEST(RFFFeatureSelection,
     StoppingRuleRequiresSmallestPassingPowerOfTwoOnBothChannelsAndHoldout)
{
    const gpr::AtomsConfiguration conf = pairConfig();

    // 1. Must stop at the smallest passing power of two (D=8, not limit=128).
    {
        gpr::GaussianProcessRegression model;
        prepare(model, conf);
        model.enableRFFFeatureSelection(0.0);
        const gpr::Observation obs = harmonicPair(64);
        const gpr::RFFFeatureSelection sel = model.selectRFFFeatures(obs);
        EXPECT_EQ(sel.limit_features, 128);
        EXPECT_EQ(sel.features, 8);
        EXPECT_NE(sel.detail.find("D=4 "), std::string::npos);
        EXPECT_EQ(sel.detail.find("D=16 "), std::string::npos);
    }

    // 2a. Force channel already within tolerance at D=2 while energy channel
    // still exceeds energy_tolerance: dropping the energy check or replacing &&
    // with || would falsely accept D=2 with max_energy_error >
    // energy_tolerance.
    {
        gpr::GaussianProcessRegression energy_gated;
        prepare(energy_gated, conf);
        energy_gated.setJitterSigma2(2.0e-3);
        energy_gated.getSexpAtCovarianceFunction().setMagnSigma2(0.49);
        energy_gated.enableRFFFeatureSelection(0.0);
        gpr::Observation obs = harmonicPair(64);
        obs.E *= 0.7;
        obs.G *= 0.7;
        const gpr::RFFFeatureSelection sel =
            energy_gated.selectRFFFeatures(obs);
        EXPECT_TRUE(sel.accepted);
        EXPECT_LE(sel.max_energy_error, sel.energy_tolerance);
        EXPECT_LE(sel.max_force_error, sel.force_tolerance);
        EXPECT_EQ(sel.features, 4);
    }

    // 2b. Energy channel already within tolerance at D=2 while force channel
    // still exceeds force_tolerance: replacing && with || would falsely accept
    // D=2 with max_force_error > force_tolerance.
    {
        gpr::GaussianProcessRegression force_gated;
        prepare(force_gated, conf);
        force_gated.getSexpAtCovarianceFunction().setMagnSigma2(0.3025);
        force_gated.enableRFFFeatureSelection(0.0);
        gpr::Observation obs = harmonicPair(64);
        obs.E *= 0.55;
        obs.G *= 0.55;
        const gpr::RFFFeatureSelection sel = force_gated.selectRFFFeatures(obs);
        EXPECT_TRUE(sel.accepted);
        EXPECT_LE(sel.max_energy_error, sel.energy_tolerance);
        EXPECT_LE(sel.max_force_error, sel.force_tolerance);
        EXPECT_GE(sel.features, 8);
    }

    // 3. Hold-out geometry sits outside the fit set and has a distinct oracle
    // target: evaluating on fit instead of holdout would miss the held-out
    // oracle discrepancy.
    {
        gpr::Observation split_obs = harmonicPair(4);
        split_obs.R.setZero();
        split_obs.R(0, 3) = 1.0;
        split_obs.R(1, 3) = 2.0;
        split_obs.R(2, 3) = 3.0;
        split_obs.R(3, 3) = 1.35;  // nearest neighbor -> placed in holdout
        for (int i = 0; i < 4; ++i) {
            const double d = split_obs.R(i, 3) - 1.0;
            split_obs.E(i, 0) = 0.5 * d * d;
            split_obs.G.row(i) << -d, 0.0, 0.0, d, 0.0, 0.0;
        }
        split_obs.E(3, 0) += 0.25;
        gpr::GaussianProcessRegression holdout_model;
        prepare(holdout_model, conf);
        holdout_model.getSexpAtCovarianceFunction().setLengthScale(0.35);
        holdout_model.enableRFFFeatureSelection(0.05);
        try {
            const gpr::RFFFeatureSelection sel =
                holdout_model.selectRFFFeatures(split_obs);
            EXPECT_GT(sel.exact_energy_oracle_error, 0.1);
        } catch (const gpr::RFFFeatureSelectionError& err) {
            EXPECT_GT(err.report().exact_energy_oracle_error, 0.1);
        }
    }
}
TEST(RFFFeatureSelection, MeanHessianVectorIsExactAndMakesNoPredictions)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.enableRFFFeatureSelection(0.0);
    const gpr::Observation obs = harmonicPair(64);
    model.updateModelWithFullData(obs);
    ASSERT_GT(model.getRFFFeatures(), 0);

    gpr::Coord query = obs.R.topRows(1);
    query(0, 3) += 0.031;
    query(0, 4) -= 0.017;
    const auto action = model.prepareMeanHessian(query);
    ASSERT_TRUE(static_cast<bool>(action));
    Eigen::VectorXd u(6), v(6);
    u << 0.3, -0.2, 0.5, 0.9, -0.4, 0.1;
    v << -0.6, 0.1, 0.2, 0.4, 0.7, -0.3;
    Eigen::VectorXd hu, hv;
    // A finite-difference action evaluates four mean predictions.
    const auto calls = model.getNumberOfPotentialCalls();
    ASSERT_TRUE(action(u, hu));
    ASSERT_TRUE(action(v, hv));
    EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);

    const double scale = hu.cwiseAbs().maxCoeff() * v.cwiseAbs().maxCoeff();
    EXPECT_LE(std::abs(v.dot(hu) - u.dot(hv)), 1e-14 * scale);

    // Richardson-extrapolated central difference of the predicted gradient.
    const auto gradient_at = [&](double t) {
        gpr::Observation image;
        image.R = query + t * v.transpose();
        model.calculatePotentialDispatched(image);
        return Eigen::VectorXd(image.G.row(0).transpose());
    };
    const auto central = [&](double h) {
        return Eigen::VectorXd((gradient_at(h) - gradient_at(-h)) / (2.0 * h));
    };
    constexpr double h = 1e-3;
    const Eigen::VectorXd richardson =
        (4.0 * central(0.5 * h) - central(h)) / 3.0;
    EXPECT_LE((hv - richardson).cwiseAbs().maxCoeff(),
              1e-8 * hv.cwiseAbs().maxCoeff());
}

// The mean of an RFF-replaced model is the feature mean in every uncertainty
// mode, so its Hessian must be the derivative of that same gradient. The
// mixture modes once contracted the exact factors the fit had dropped.
TEST(RFFFeatureSelection, MeanHessianFollowsTheRffMeanInEveryUncertaintyMode)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    const gpr::Observation obs = harmonicPair(64);
    gpr::Coord query = obs.R.topRows(1);
    query(0, 3) += 0.031;
    query(0, 4) -= 0.017;
    Eigen::VectorXd v(6);
    v << -0.6, 0.1, 0.2, 0.4, 0.7, -0.3;

    const std::pair<const char*, gpr::UncertaintyMode> modes[] = {
        {"MAP", gpr::UncertaintyMode::MAP},
        {"EB", gpr::UncertaintyMode::EB},
        {"LAPLACE", gpr::UncertaintyMode::LAPLACE},
        {"LAPLACE_SLICE", gpr::UncertaintyMode::LAPLACE_SLICE},
        {"SVGD", gpr::UncertaintyMode::SVGD},
        {"BMA", gpr::UncertaintyMode::BMA},
    };
    for (const auto& [name, mode]: modes) {
        SCOPED_TRACE(name);
        gpr::GaussianProcessRegression model;
        prepare(model, conf);
        model.setUncertaintyMode(mode);
        model.enableRFFFeatureSelection(0.0);
        model.updateModelWithFullData(obs);
        ASSERT_GT(model.getRFFFeatures(), 0);

        const auto action = model.prepareMeanHessian(query);
        ASSERT_TRUE(static_cast<bool>(action));
        Eigen::VectorXd hv;
        ASSERT_TRUE(action(v, hv));
        ASSERT_EQ(hv.size(), 6);

        // Richardson-extrapolated central difference of the mean gradient.
        const auto gradient_at = [&](double t) {
            gpr::Observation image;
            image.R = query + t * v.transpose();
            model.calculatePotentialDispatched(image);
            return Eigen::VectorXd(image.G.row(0).transpose());
        };
        const auto central = [&](double h) {
            return Eigen::VectorXd((gradient_at(h) - gradient_at(-h)) /
                                   (2.0 * h));
        };
        constexpr double h = 1e-3;
        const Eigen::VectorXd richardson =
            (4.0 * central(0.5 * h) - central(h)) / 3.0;
        EXPECT_LE((hv - richardson).cwiseAbs().maxCoeff(),
                  1e-8 * hv.cwiseAbs().maxCoeff());
    }
}

// Replacing the exact factor drops its Cholesky. The published Hessian and
// the joint posterior still have to be the feature model: the batch Hessian
// is the derivative of that mean, and the joint diagonal is the marginal
// variance of that same posterior, not the unconditioned kernel.
TEST(RFFFeatureSelection, PosteriorDerivativesFollowTheFeatureModel)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.setRFFFeaturesRequested(16);
    const gpr::Observation obs = harmonicPair(64);
    model.updateModelWithFullData(obs);
    ASSERT_TRUE(model.isRFFBuilt());
    ASSERT_GT(model.getRFFFeatures(), 0);

    gpr::Coord query = obs.R.topRows(1);
    query(0, 3) += 0.031;
    query(0, 4) -= 0.017;
    Eigen::MatrixXd point(1, 6);
    point.row(0) = query.row(0);

    std::vector<Eigen::MatrixXd> hessians;
    const auto report =
        gpr::posterior::meanHessians(model, point, {}, hessians);
    EXPECT_TRUE(report.ok()) << report.message;
    if (report.ok()) {
        ASSERT_EQ(hessians.size(), 1u);
        EXPECT_LT((hessians[0] - hessians[0].transpose()).norm(), 1e-12);
        Eigen::VectorXd v(6);
        v << -0.6, 0.1, 0.2, 0.4, 0.7, -0.3;
        const auto gradient_at = [&](double t) {
            gpr::Observation image;
            image.R = query + t * v.transpose();
            model.calculatePotentialDispatched(image);
            return Eigen::VectorXd(image.G.row(0).transpose());
        };
        const auto central = [&](double h) {
            return Eigen::VectorXd((gradient_at(h) - gradient_at(-h)) /
                                   (2.0 * h));
        };
        constexpr double h = 1e-3;
        const Eigen::VectorXd richardson =
            (4.0 * central(0.5 * h) - central(h)) / 3.0;
        const Eigen::VectorXd hv = hessians[0] * v;
        EXPECT_LE((hv - richardson).cwiseAbs().maxCoeff(),
                  1e-8 * std::max(1.0, hv.cwiseAbs().maxCoeff()));
    }

    gpr::Observation variance;
    variance.R = query;
    // The joint feature covariance is the latent posterior. The default
    // convention is predictive, which adds the likelihood nugget only on
    // the reported marginal.
    model.setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    model.calculateVarianceDispatched(variance);
    gpr::EigenMatrix joint;
    model.calculateObservationPosteriorCovariance(point, joint);
    ASSERT_EQ(joint.rows(), 7);
    ASSERT_EQ(joint.cols(), 7);
    EXPECT_NEAR(variance.E(0, 0), joint(0, 0),
                1e-10 * std::max(1.0, std::abs(variance.E(0, 0))));
    for (int c = 0; c < 6; ++c)
        EXPECT_NEAR(variance.G(0, c), joint(c + 1, c + 1),
                    1e-10 * std::max(1.0, std::abs(variance.G(0, c))));

    Eigen::VectorXd direction(6);
    direction << 0.2, -0.5, 0.1, 0.4, 0.3, -0.7;
    direction.normalize();
    constexpr double step = 1e-3;
    gpr::posterior::DerivativeOptions options;
    options.variance_step = step;
    std::vector<Eigen::VectorXd> bilinear;
    const auto curved = gpr::posterior::hessianBilinearVariances(
        model, point, {direction.transpose()}, options, bilinear);
    EXPECT_TRUE(curved.ok()) << curved.message;
    if (curved.ok()) {
        gpr::EigenMatrix ends(2, 6);
        ends.row(0) = point.row(0) + step * direction.transpose();
        ends.row(1) = point.row(0) - step * direction.transpose();
        gpr::EigenMatrix stencil;
        model.calculateObservationPosteriorCovariance(ends, stencil);
        Eigen::VectorXd weights = Eigen::VectorXd::Zero(2 * 7);
        for (int c = 0; c < 6; ++c) {
            weights(2 + c * 2) = direction(c) / (2.0 * step);
            weights(3 + c * 2) = -weights(2 + c * 2);
        }
        const double independent = weights.dot(stencil * weights);
        EXPECT_NEAR(bilinear[0](0), independent,
                    1e-8 * std::max(1.0, std::abs(independent)));
    }
}

// --gp-variance-convention predictive adds the likelihood nugget to the
// reported variance. Latent leaves it off. The joint feature covariance
// stays the latent posterior, the same split the exact path uses. Above
// the design cutoff the reported variance is the feature model, so the
// convention still applies.
TEST(RFFFeatureSelection, PredictiveVarianceAddsTheLikelihoodNugget)
{
    const gpr::AtomsConfiguration conf = pairConfig();
    gpr::GaussianProcessRegression model;
    prepare(model, conf);
    model.setRFFFeaturesRequested(16);
    const gpr::Observation obs = harmonicPair(64);
    model.updateModelWithFullData(obs);
    ASSERT_TRUE(model.isRFFBuilt());
    ASSERT_EQ(model.getRFFFeatures(), 16);
    const Eigen::Index n_design = obs.R.rows() * (1 + obs.R.cols());
    ASSERT_GE(n_design, 2 * model.getRFFFeatures());

    gpr::Observation query;
    query.R = obs.R.topRows(1);
    query.R(0, 3) += 0.031;
    query.R(0, 4) -= 0.017;

    model.setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    gpr::Observation latent = query;
    model.calculateVarianceDispatched(latent);

    model.setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Predictive);
    gpr::Observation predictive = query;
    model.calculateVarianceDispatched(predictive);

    gpr::EigenMatrix joint;
    model.calculateObservationPosteriorCovariance(query.R, joint);
    ASSERT_EQ(joint.rows(), 7);
    ASSERT_EQ(joint.cols(), 7);

    const double nugget = model.getLikGaussian().getSigma2();
    ASSERT_GT(nugget, 0.0);
    EXPECT_DOUBLE_EQ(predictive.E(0, 0) - latent.E(0, 0), nugget);
    const auto near_joint = [](double reported, double latent_joint,
                               double noise) {
        const double expected = latent_joint + noise;
        EXPECT_NEAR(reported, expected,
                    1e-10 * std::max(1.0, std::abs(expected)));
    };
    near_joint(predictive.E(0, 0), joint(0, 0), nugget);
    ASSERT_EQ(predictive.G.rows(), 1);
    ASSERT_EQ(predictive.G.cols(), 6);
    for (int c = 0; c < 6; ++c) {
        EXPECT_DOUBLE_EQ(predictive.G(0, c) - latent.G(0, c), nugget);
        near_joint(predictive.G(0, c), joint(c + 1, c + 1), nugget);
        EXPECT_GE(predictive.G(0, c), 0.0);
    }
    EXPECT_GE(predictive.E(0, 0), 0.0);
}

// A zero fraction reads the fit-split frame. The stored output scale is a
// deployed frame whose gradient noise would sit outside the band tolerance.
// The report follows the fit split: the floor at a scale of 1 eV, and a
// tolerance that grows with the scale above that.
TEST(RFFFeatureSelection, SelectionNoiseFollowsTheFitSplitScale)
{
    constexpr double kDeployed = 10.0;
    const double deployed_gradient =
        gpr::kRFFGradientNoiseFloor * kDeployed * kDeployed;
    ASSERT_GT(std::sqrt(deployed_gradient), gpr::kRFFForceConvergenceTolerance);
    const gpr::RFFValidationPlan plan = gpr::planRFFFeatureValidation(4, 6);
    ASSERT_EQ(plan.fit_geometries, 3);
    ASSERT_EQ(plan.holdout_geometries, 1);

    const auto check = [&](double scale, double expected_tolerance) {
        gpr::GaussianProcessRegression model;
        prepareFitSplitSelection(model, kDeployed);
        ASSERT_DOUBLE_EQ(model.outputScale(), kDeployed);
        const gpr::Observation observation =
            observationWithFitSplitScale(scale);
        ASSERT_DOUBLE_EQ(fitSplitEnergyScale(observation), scale);

        bool threw = false;
        const gpr::RFFFeatureSelection report =
            selectOrCatch(model, observation, threw);
        const double gradient = gpr::kRFFGradientNoiseFloor * scale * scale;
        EXPECT_DOUBLE_EQ(report.energy_noise, gpr::kRFFGradientNoiseFloor);
        EXPECT_DOUBLE_EQ(report.gradient_noise, gradient);
        EXPECT_LT(report.gradient_noise, deployed_gradient);
        EXPECT_DOUBLE_EQ(report.force_tolerance, expected_tolerance);
        EXPECT_DOUBLE_EQ(report.force_tolerance, std::sqrt(gradient));
        EXPECT_DOUBLE_EQ(
            report.force_tol_fraction,
            expected_tolerance / gpr::kRFFForceConvergenceTolerance);
        EXPECT_NEAR(report.energy_tolerance, 0.01, 1e-12);
        EXPECT_TRUE(!threw || report.force_tolerance == expected_tolerance);
        EXPECT_EQ(report.detail.find("not strictly inside"), std::string::npos);
    };

    check(1.0, 0.01);
    check(2.0, 0.02);
}

// The strict gate refuses when the fit-split gradient noise reaches the
// band tolerance. With the driver defaults that scale is 5.14221 eV. The
// next smaller double still carries a derived tolerance.
TEST(RFFFeatureSelection, FitSplitScaleRefusesAtTheBandTolerance)
{
    const double refusal = gpr::kRFFForceConvergenceTolerance /
                           std::sqrt(gpr::kRFFGradientNoiseFloor);
    EXPECT_NEAR(refusal, 5.14221, 1e-12);

    {
        const double scale = std::nextafter(refusal, 0.0);
        gpr::GaussianProcessRegression model;
        prepareFitSplitSelection(model, 10.0);
        const gpr::Observation observation =
            observationWithFitSplitScale(scale);
        ASSERT_DOUBLE_EQ(fitSplitEnergyScale(observation), scale);
        bool threw = false;
        const gpr::RFFFeatureSelection report =
            selectOrCatch(model, observation, threw);
        EXPECT_DOUBLE_EQ(report.gradient_noise,
                         gpr::kRFFGradientNoiseFloor * scale * scale);
        EXPECT_LT(std::sqrt(report.gradient_noise),
                  gpr::kRFFForceConvergenceTolerance);
        EXPECT_DOUBLE_EQ(report.force_tolerance,
                         std::sqrt(report.gradient_noise));
        EXPECT_GT(report.force_tolerance, 0.05);
        EXPECT_LT(report.force_tolerance, gpr::kRFFForceConvergenceTolerance);
        EXPECT_TRUE(!threw || report.force_tolerance > 0.05);
        EXPECT_EQ(report.detail.find("not strictly inside"), std::string::npos);
    }
    {
        gpr::GaussianProcessRegression model;
        prepareFitSplitSelection(model, 10.0);
        const gpr::Observation observation =
            observationWithFitSplitScale(refusal);
        ASSERT_DOUBLE_EQ(fitSplitEnergyScale(observation), refusal);
        bool threw = false;
        const gpr::RFFFeatureSelection report =
            selectOrCatch(model, observation, threw);
        EXPECT_TRUE(threw);
        EXPECT_EQ(report.features, 0);
        EXPECT_EQ(model.getRFFFeatures(), 0);
        EXPECT_DOUBLE_EQ(report.force_tolerance, 0.0);
        EXPECT_DOUBLE_EQ(std::sqrt(report.gradient_noise),
                         gpr::kRFFForceConvergenceTolerance);
        EXPECT_DOUBLE_EQ(report.gradient_noise,
                         gpr::kRFFGradientNoiseFloor * refusal * refusal);
        EXPECT_NE(report.detail.find("not strictly inside"), std::string::npos);
    }
}
