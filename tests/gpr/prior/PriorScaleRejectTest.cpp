// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/capi/gpr_optim_c.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/prior/PriorGaussian.h"
#include "gpr/prior/PriorLogNormal.h"
#include "gpr/prior/PriorSqrtt.h"
#include "gpr/prior/PriorT.h"

namespace {

gpr::FieldMatrixd point(double value)
{
    gpr::FieldMatrixd x(1, 1);
    x(0, 0) = value;
    return x;
}

gpr::AtomsConfiguration twoAtoms()
{
    gpr::AtomsConfiguration cfg;
    constexpr int n = 2;
    cfg.positions.resize(1, 3 * n);
    cfg.positions << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    cfg.is_frozen.resize(1, n);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n);
    cfg.atomicNrs.setConstant(18);
    cfg.type.resize(1, n);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n);
    cfg.atoms_mov.type.setZero();
    cfg.atoms_mov.positions = cfg.positions;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype.setConstant(EMPTY);
    cfg.n_pt = 0;
    aux::ProblemSetUp setup;
    setup.setPairtypeForMovingAtoms(cfg.atoms_mov.type, cfg.n_pt, cfg.pairtype);
    return cfg;
}

gpr::Observation twoEnergies(const gpr::AtomsConfiguration& cfg)
{
    gpr::Observation observation;
    observation.R.resize(2, cfg.positions.cols());
    observation.R.row(0) = cfg.positions;
    observation.R.row(1) = cfg.positions;
    observation.R(1, 3) = 1.6;
    observation.E.resize(2, 1);
    observation.E << 0.0, 1.0;
    observation.G = gpr::FieldMatrixd::Zero(2, cfg.positions.cols());
    return observation;
}

class NanMarginalRegression : public gpr::GaussianProcessRegression {
protected:
    double evaluateEnergy(const gpr::EigenMatrix&, const Eigen::VectorXd&,
                          const Eigen::VectorXd&) override
    {
        return std::numeric_limits<double>::quiet_NaN();
    }
};

}  // namespace

TEST(PriorScale, SqrttRejectsNonPositiveOrNonFiniteScale)
{
    gpr::PriorSqrtt prior;
    prior.setMu(0.0);
    prior.setS2(1.0);
    const gpr::FieldMatrixd x = point(1.0);
    for (double nu: {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                     std::numeric_limits<double>::infinity()}) {
        prior.setNu(nu);
        EXPECT_THROW(prior.calculateLogPrior(x), std::invalid_argument);
        EXPECT_THROW(prior.calculateLogPriorGradient(x), std::invalid_argument);
    }
    prior.setNu(20.0);
    prior.setS2(0.0);
    EXPECT_THROW(prior.calculateLogPrior(x), std::invalid_argument);
    prior.setS2(1.0);
    prior.setMu(std::numeric_limits<double>::quiet_NaN());
    EXPECT_THROW(prior.calculateLogPrior(x), std::invalid_argument);
    prior.setMu(0.0);
    EXPECT_TRUE(std::isfinite(prior.calculateLogPrior(x)));
}

TEST(PriorScale, StudentTRejectsNonPositiveOrNonFiniteScale)
{
    gpr::PriorT prior;
    prior.setMu(0.0);
    prior.setNu(20.0);
    prior.setS2(std::numeric_limits<double>::quiet_NaN());
    const gpr::FieldMatrixd x = point(0.5);
    EXPECT_THROW(prior.calculateLogPrior(x), std::invalid_argument);
    EXPECT_THROW(prior.calculateLogPriorGradient(x), std::invalid_argument);
    prior.setS2(1.0);
    prior.setNu(0.0);
    EXPECT_THROW(prior.calculateLogPrior(x), std::invalid_argument);
    prior.setNu(20.0);
    EXPECT_TRUE(std::isfinite(prior.calculateLogPrior(x)));
}

TEST(PriorScale, GaussianRejectsNonPositiveOrNonFiniteScale)
{
    gpr::PriorGaussian prior;
    prior.setMu(0.0);
    const gpr::FieldMatrixd x = point(0.25);
    for (double s2: {0.0, -2.0, std::numeric_limits<double>::quiet_NaN()}) {
        prior.setS2(s2);
        EXPECT_THROW(prior.calculateLogPrior(x), std::invalid_argument);
        EXPECT_THROW(prior.calculateLogPriorGradient(x), std::invalid_argument);
    }
    prior.setS2(1.0);
    EXPECT_TRUE(std::isfinite(prior.calculateLogPrior(x)));
}

TEST(PriorScale, LogNormalRejectsABadScaleAndKeepsABadAmplitudeNonFinite)
{
    gpr::PriorLogNormal prior;
    prior.setMu(0.0);
    prior.setS2(0.0);
    const gpr::FieldMatrixd legal = point(1.0);
    EXPECT_THROW(prior.calculateLogPrior(legal), std::invalid_argument);
    EXPECT_THROW(prior.calculateLogPriorGradient(legal), std::invalid_argument);
    prior.setS2(1.0);
    prior.setMu(std::numeric_limits<double>::infinity());
    EXPECT_THROW(prior.calculateLogPrior(legal), std::invalid_argument);

    prior.setMu(0.0);
    const gpr::FieldMatrixd amplitude = point(0.0);
    EXPECT_FALSE(std::isfinite(prior.calculateLogPrior(amplitude)));
    EXPECT_FALSE(
        std::isfinite(prior.calculateLogPriorGradient(amplitude)(0, 0)));
    EXPECT_TRUE(std::isnan(prior.calculateLogPriorGradient(amplitude)(0, 0)));
}

TEST(PriorScale, CanonicalDimerDefaultsPublishThePrior)
{
    gpr::InputParameters parameters;
    parameters.prior_nu.value = 0.0;
    parameters.prior_s2.value = 0.0;
    parameters.prior_mu.value = 4.0;
    gpr::CanonicalDimerDefaultOptions options;
    options.report_level = 0;
    gpr::applyCanonicalReadconDimerDefaults(parameters, options);
    EXPECT_DOUBLE_EQ(parameters.prior_mu.value, 0.0);
    EXPECT_DOUBLE_EQ(parameters.prior_nu.value, 20.0);
    EXPECT_DOUBLE_EQ(parameters.prior_s2.value, 1.0);

    parameters.prior_nu.value = 0.0;
    parameters.prior_s2.value = -1.0;
    gpr::applyGprdDimerDefaults(parameters, options);
    EXPECT_DOUBLE_EQ(parameters.prior_nu.value, 20.0);
    EXPECT_DOUBLE_EQ(parameters.prior_s2.value, 1.0);
}

TEST(PriorScale, InitializeRejectsANonPositivePrior)
{
    const gpr::AtomsConfiguration cfg = twoAtoms();
    gpr::InputParameters parameters;
    parameters.prior_nu.value = 0.0;
    parameters.prior_s2.value = 1.0;

    // Extended profile does not evaluate the Student-t prior, so nu = 0 is
    // permitted there, while switching into a classic profile rejects it.
    gpr::GaussianProcessRegression extended_model;
    EXPECT_NO_THROW(extended_model.initialize(parameters, cfg));
    EXPECT_THROW(extended_model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL),
                 std::invalid_argument);

    // Classic profile evaluates Student-t, so initialize rejects nu <= 0.
    gpr::GaussianProcessRegression classic_model;
    classic_model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    EXPECT_THROW(classic_model.initialize(parameters, cfg),
                 std::invalid_argument);

    parameters.prior_nu.value = 20.0;
    parameters.prior_s2.value = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(classic_model.initialize(parameters, cfg),
                 std::invalid_argument);
    EXPECT_THROW(extended_model.initialize(parameters, cfg),
                 std::invalid_argument);
}

TEST(PriorScale, SetHyperparametersLeavesNuAndRejectsANonPositiveOne)
{
    const gpr::AtomsConfiguration cfg = twoAtoms();
    const gpr::Observation observation = twoEnergies(cfg);
    gpr::InputParameters parameters;
    parameters.prior_mu.value = 0.0;
    parameters.prior_nu.value = 20.0;
    parameters.prior_s2.value = 1.0;
    parameters.sigma2.value = 1e-4;
    parameters.jitter_sigma2.value = 1e-4;
    parameters.gp_sigma2.value = 1e-4;

    gpr::GaussianProcessRegression model;
    model.initialize(parameters, cfg);
    model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    model.setHyperparameters(observation, cfg);
    const gpr::PriorBase kept =
        model.getSexpAtCovarianceFunction().getPriorParametersSqrtt();
    EXPECT_DOUBLE_EQ(kept.getNu(), 20.0);
    EXPECT_GT(kept.getS2(), 0.0);
    EXPECT_TRUE(std::isfinite(kept.getS2()));

    gpr::PriorBase corrupted = kept;
    corrupted.setNu(0.0);
    model.getSexpAtCovarianceFunction().setPriorParametersSqrtt(corrupted);
    EXPECT_THROW(model.setHyperparameters(observation, cfg),
                 std::invalid_argument);
    EXPECT_DOUBLE_EQ(
        model.getSexpAtCovarianceFunction().getPriorParametersSqrtt().getNu(),
        0.0);

    // Under a log-normal magnitude prior, the Student-t prior is inactive even
    // in a classic profile, so setHyperparameters matches initialize() and
    // setModelProfile() by allowing a non-positive nu.
    model.getSexpAtCovarianceFunction().setUseLogNormalMagnPrior(true);
    EXPECT_NO_THROW(model.setHyperparameters(observation, cfg));
}

TEST(PriorScale, SetHyperparametersRejectsNonPositiveNuWhereverItIsConsumed)
{
    const gpr::AtomsConfiguration cfg = twoAtoms();
    gpr::InputParameters parameters;
    parameters.prior_mu.value = 0.0;
    parameters.prior_nu.value = 20.0;
    parameters.prior_s2.value = 1.0;
    parameters.sigma2.value = 1e-4;
    parameters.jitter_sigma2.value = 1e-4;
    parameters.gp_sigma2.value = 1e-4;

    // Identical energies leave target variance at zero, so the s2 rescale
    // does not run. The classic density still divides by the stored nu.
    gpr::Observation flat = twoEnergies(cfg);
    flat.E.setConstant(1.0);
    gpr::GaussianProcessRegression flat_model;
    flat_model.initialize(parameters, cfg);
    flat_model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    gpr::PriorBase corrupted =
        flat_model.getSexpAtCovarianceFunction().getPriorParametersSqrtt();
    corrupted.setNu(0.0);
    flat_model.getSexpAtCovarianceFunction().setPriorParametersSqrtt(corrupted);
    EXPECT_THROW(flat_model.setHyperparameters(flat, cfg),
                 std::invalid_argument);
    EXPECT_DOUBLE_EQ(flat_model.getSexpAtCovarianceFunction()
                         .getPriorParametersSqrtt()
                         .getNu(),
                     0.0);

    // A call that does not ask to rescale the sqrt prior still consumes nu
    // on a classic profile.
    const gpr::Observation observation = twoEnergies(cfg);
    gpr::GaussianProcessRegression held;
    held.initialize(parameters, cfg);
    held.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    held.getSexpAtCovarianceFunction().setPriorParametersSqrtt(corrupted);
    EXPECT_THROW(held.setHyperparameters(observation, cfg, false, false, false),
                 std::invalid_argument);
}

TEST(PriorScale, SetHyperparametersRejectsAMissingCovarianceFunction)
{
    const gpr::AtomsConfiguration cfg = twoAtoms();
    const gpr::Observation observation = twoEnergies(cfg);
    gpr::InputParameters parameters;
    parameters.prior_nu.value = 20.0;
    parameters.prior_s2.value = 1.0;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, cfg);
    model.sexpat_cov_func.reset();
    EXPECT_THROW(model.setHyperparameters(observation, cfg),
                 std::invalid_argument);
}

TEST(PriorScale, NonFiniteMarginalLikelihoodRefitIsReported)
{
    NanMarginalRegression model;
    const gpr::AtomsConfiguration cfg = twoAtoms();
    gpr::GPRSetup settings;
    settings.jitter_sigma2 = 0.0;
    model.setParameters(settings);
    auto& covariance = model.getSexpAtCovarianceFunction();
    covariance.getLengthScaleRef().resize(1, cfg.n_pt);
    covariance.getLengthScaleRef().setConstant(1.0);
    covariance.setMagnSigma2(1e-3);
    covariance.setConfInfo(cfg);
    model.getConstantCovarianceFunction().setConstSigma2(1.0);
    model.getLikGaussian().setSigma2(1e-8);
    const Eigen::VectorXd initial = covariance.combineParameters();

    model.optimize(twoEnergies(cfg));
    EXPECT_GE(model.nonfiniteMarginalLikelihoodRejections(), 1u);
    EXPECT_STREQ(model.lastFitStopReason(), "non-finite marginal likelihood");
    EXPECT_EQ(covariance.combineParameters(), initial);
}

TEST(PriorScale, ClassicKernelPriorRejectsANonPositiveNu)
{
    // The classic profile's log prior is the density a refit adds. A stored
    // nu of 0 throws there, so the marginal likelihood cannot become NaN.
    const gpr::AtomsConfiguration cfg = twoAtoms();
    gpr::InputParameters parameters;
    parameters.prior_mu.value = 0.0;
    parameters.prior_nu.value = 20.0;
    parameters.prior_s2.value = 1.0;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, cfg);
    model.setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    gpr::PriorBase prior =
        model.getSexpAtCovarianceFunction().getPriorParametersSqrtt();
    prior.setNu(0.0);
    model.getSexpAtCovarianceFunction().setPriorParametersSqrtt(prior);
    EXPECT_THROW(model.getSexpAtCovarianceFunction().calculateLogPrior(),
                 std::invalid_argument);
}

TEST(PriorScaleCapi, ModelInitRejectsNonPositivePrior)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.prior_nu = 0.0;
    EXPECT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);

    atoms = gpr_atoms_create_simple(2);
    model = gpr_model_create(GPR_MODEL_GP);
    config = gpr_model_config_defaults();
    config.prior_s2 = -1.0;
    EXPECT_EQ(gpr_model_init(model, &config, atoms), GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("s2"), std::string::npos)
        << gpr_last_error();
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

// The optimizer stores report_level in a uint8_t. 256 used to become 0 and
// -1 used to become 255, so the requested level never ran.
TEST(PriorScaleCapi, ModelInitRejectsReportLevelOutsideUint8)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();

    config.report_level = 255;
    EXPECT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    gpr_model_destroy(model);

    model = gpr_model_create(GPR_MODEL_GP);
    config.report_level = 256;
    EXPECT_EQ(gpr_model_init(model, &config, atoms), GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("report_level"),
              std::string::npos)
        << gpr_last_error();
    gpr_model_destroy(model);

    model = gpr_model_create(GPR_MODEL_GP);
    config.report_level = -1;
    EXPECT_EQ(gpr_model_init(model, &config, atoms), GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("report_level"),
              std::string::npos)
        << gpr_last_error();
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}
