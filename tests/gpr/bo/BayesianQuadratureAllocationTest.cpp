// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Every BQ call that refits keeps the strong exception guarantee when any one
// allocation fails. The executable replaces malloc, which needs glibc and no
// sanitizer runtime (see tests/meson.build). The sweeps stay in the modes
// without a hyperparameter optimizer: built with rgmin, L-BFGS keeps its
// history in Rust, which aborts the process when an allocation fails.

#include <gtest/gtest.h>

#include <cerrno>
#include <cstddef>
#include <functional>
#include <new>
#include <string>
#include <vector>

#include "gpr/bo/BayesianQuadrature.h"
#include "gpr/capi/gpr_optim_c.h"

extern "C" void* __libc_malloc(std::size_t size);

namespace {

// Allocations that succeed before the next one fails; negative never fails.
long long allocations_before_failure = -1;
bool allocation_failed = false;

}  // namespace

extern "C" void* malloc(std::size_t size) noexcept
{
    if (allocations_before_failure == 0) {
        allocations_before_failure = -1;
        allocation_failed = true;
        errno = ENOMEM;
        return nullptr;
    }
    if (allocations_before_failure > 0) --allocations_before_failure;
    return __libc_malloc(size);
}

namespace {

using gpr::bo::BayesianQuadratureBasis;
using gpr::bo::BayesianQuadratureConfig;
using gpr::bo::BayesianQuadratureHyperMode;
using gpr::bo::BayesianQuadratureModel;

struct State {
    bool trained = false;
    int observations = 0;
    int basis = 0;
    double extra_noise = 0.0;
    double signal = 0.0;
    std::vector<double> lengthscales;
    std::vector<double> mean;
    std::vector<double> variance;
    std::vector<double> integral;
};

std::vector<double> entries(const Eigen::VectorXd& vector)
{
    return {vector.data(), vector.data() + vector.size()};
}

State capture(const BayesianQuadratureModel& model)
{
    State state;
    state.trained = model.trained();
    state.observations = model.observationCount();
    state.basis = static_cast<int>(model.basis());
    state.extra_noise = model.extraNoiseVariance();
    state.signal = model.signalVariance();
    state.lengthscales = entries(model.lengthscales());
    if (!state.trained) return state;
    Eigen::MatrixXd queries(3, 1);
    queries << 0.1, 0.45, 0.95;
    Eigen::VectorXd mean;
    Eigen::VectorXd variance;
    model.predict(queries, mean, &variance);
    state.mean = entries(mean);
    state.variance = entries(variance);
    const auto report = model.integrateReport(Eigen::VectorXd::Zero(1),
                                              Eigen::VectorXd::Ones(1));
    state.integral = {report.mean,
                      report.variance,
                      report.condition_number,
                      report.loo_calibration_scale,
                      report.tp_variance_scale,
                      static_cast<double>(report.quadrature_models)};
    return state;
}

void expectState(const State& actual, const State& expected)
{
    EXPECT_EQ(actual.trained, expected.trained);
    EXPECT_EQ(actual.observations, expected.observations);
    EXPECT_EQ(actual.basis, expected.basis);
    EXPECT_EQ(actual.extra_noise, expected.extra_noise);
    EXPECT_EQ(actual.signal, expected.signal);
    EXPECT_EQ(actual.lengthscales, expected.lengthscales);
    EXPECT_EQ(actual.mean, expected.mean);
    EXPECT_EQ(actual.variance, expected.variance);
    EXPECT_EQ(actual.integral, expected.integral);
}

BayesianQuadratureConfig config(BayesianQuadratureHyperMode mode)
{
    BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = mode;
    if (mode == BayesianQuadratureHyperMode::Fixed) {
        config.lengthscale = 0.3;
        config.magn_sigma2 = 1.0;
    }
    return config;
}

Eigen::MatrixXd trainingPoints()
{
    Eigen::MatrixXd points(4, 1);
    points << 0.0, 0.3, 0.7, 1.0;
    return points;
}

Eigen::VectorXd trainingValues()
{
    Eigen::VectorXd values(4);
    values << 0.2, 0.9, 0.4, -0.3;
    return values;
}

BayesianQuadratureModel trained(BayesianQuadratureHyperMode mode)
{
    BayesianQuadratureModel model(config(mode));
    model.train(trainingPoints(), trainingValues(),
                Eigen::VectorXd::Constant(4, 1e-4));
    return model;
}

/// Fails each allocation of `change` in turn, on a model fresh from `build`.
/// A failure must surface as std::bad_alloc and leave the model as it was;
/// the first run that allocates freely must end where an undisturbed change
/// does.
void sweepAllocations(
    const std::function<BayesianQuadratureModel()>& build,
    const std::function<void(BayesianQuadratureModel&)>& change)
{
    BayesianQuadratureModel reference = build();
    const State before = capture(reference);
    change(reference);
    const State after = capture(reference);
    ASSERT_NE(after.integral, before.integral)
        << "the change must move the integral for a partial refit to show";
    for (long long failing = 0;; ++failing) {
        BayesianQuadratureModel model = build();
        allocation_failed = false;
        allocations_before_failure = failing;
        bool threw = false;
        try {
            change(model);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        allocations_before_failure = -1;
        if (!allocation_failed) {
            EXPECT_FALSE(threw);
            expectState(capture(model), after);
            return;
        }
        SCOPED_TRACE("allocation " + std::to_string(failing) + " failed");
        EXPECT_TRUE(threw);
        expectState(capture(model), before);
        if (::testing::Test::HasFailure()) return;
    }
}

}  // namespace

TEST(BayesianQuadratureAllocation, ExtraNoiseVariance)
{
    for (const auto mode: {BayesianQuadratureHyperMode::Marginalized,
                           BayesianQuadratureHyperMode::Fixed}) {
        SCOPED_TRACE(static_cast<int>(mode));
        sweepAllocations([mode] { return trained(mode); },
                         [](BayesianQuadratureModel& model) {
                             model.setExtraNoiseVariance(5e-2);
                         });
    }
}

TEST(BayesianQuadratureAllocation, FitHyperparameters)
{
    sweepAllocations(
        [] { return trained(BayesianQuadratureHyperMode::Marginalized); },
        [](BayesianQuadratureModel& model) {
            (void)model.fitHyperparameters(BayesianQuadratureHyperMode::Fixed);
        });
}

TEST(BayesianQuadratureAllocation, Basis)
{
    sweepAllocations(
        [] { return trained(BayesianQuadratureHyperMode::Marginalized); },
        [](BayesianQuadratureModel& model) {
            model.setBasis(BayesianQuadratureBasis::Affine);
        });
}

TEST(BayesianQuadratureAllocation, LengthscalesAndSignalVariance)
{
    sweepAllocations(
        [] { return trained(BayesianQuadratureHyperMode::Marginalized); },
        [](BayesianQuadratureModel& model) {
            model.setLengthscales(Eigen::VectorXd::Constant(1, 0.2));
        });
    sweepAllocations(
        [] { return trained(BayesianQuadratureHyperMode::Marginalized); },
        [](BayesianQuadratureModel& model) { model.setSignalVariance(3.0); });
}

TEST(BayesianQuadratureAllocation, Append)
{
    for (const bool refit: {true, false}) {
        SCOPED_TRACE(refit);
        sweepAllocations(
            [] { return trained(BayesianQuadratureHyperMode::Marginalized); },
            [refit](BayesianQuadratureModel& model) {
                model.append(Eigen::MatrixXd::Constant(1, 1, 0.5),
                             Eigen::VectorXd::Constant(1, 0.7),
                             Eigen::VectorXd::Constant(1, 1e-4), refit);
            });
    }
}

TEST(BayesianQuadratureAllocation, TrainReplacesTheBox)
{
    sweepAllocations(
        [] { return trained(BayesianQuadratureHyperMode::Marginalized); },
        [](BayesianQuadratureModel& model) {
            model.train(trainingPoints(), trainingValues(),
                        Eigen::VectorXd::Constant(4, 1e-4),
                        Eigen::VectorXd::Constant(1, -1.0),
                        Eigen::VectorXd::Constant(1, 2.0));
        });
    sweepAllocations(
        [] {
            BayesianQuadratureModel model(
                config(BayesianQuadratureHyperMode::Marginalized));
            model.train(trainingPoints(), trainingValues(),
                        Eigen::VectorXd::Constant(4, 1e-4),
                        Eigen::VectorXd::Constant(1, -1.0),
                        Eigen::VectorXd::Constant(1, 2.0));
            return model;
        },
        [](BayesianQuadratureModel& model) {
            model.train(trainingPoints(), trainingValues(),
                        Eigen::VectorXd::Constant(4, 1e-4));
        });
}

TEST(BayesianQuadratureAllocation, Reset)
{
    BayesianQuadratureConfig ard;
    ard.dimension = 2;
    ard.ard = true;
    sweepAllocations(
        [] { return trained(BayesianQuadratureHyperMode::Marginalized); },
        [&ard](BayesianQuadratureModel& model) { model.reset(ard); });
}

TEST(BayesianQuadratureAllocation, CApiExtraNoiseReportsAllocAndKeepsTheModel)
{
    const double x[4] = {0.0, 0.3, 0.7, 1.0};
    const double y[4] = {0.2, 0.9, 0.4, -0.3};
    const double noise[4] = {1e-4, 1e-4, 1e-4, 1e-4};
    const double lower = 0.0;
    const double upper = 1.0;
    const auto build = [&] {
        const gpr_bq_config_t defaults = gpr_bq_config_defaults();
        gpr_bq_t bq = gpr_bq_create(&defaults);
        EXPECT_EQ(gpr_bq_train_checked(bq, x, 4, y, 4, noise, 4, 4, 1),
                  GPR_SUCCESS);
        return bq;
    };
    const auto integral = [&](gpr_bq_t bq) {
        std::vector<double> result(3, 0.0);
        EXPECT_EQ(gpr_bq_integrate_checked(bq, &lower, 1, &upper, 1, 1,
                                           &result[0], &result[1]),
                  GPR_SUCCESS);
        EXPECT_EQ(gpr_bq_get_extra_sigma2(bq, &result[2]), GPR_SUCCESS);
        return result;
    };
    gpr_bq_t reference = build();
    const std::vector<double> before = integral(reference);
    ASSERT_EQ(gpr_bq_set_extra_sigma2(reference, 5e-2), GPR_SUCCESS);
    const std::vector<double> after = integral(reference);
    gpr_bq_destroy(reference);
    ASSERT_NE(after, before);
    for (long long failing = 0;; ++failing) {
        gpr_bq_t bq = build();
        allocation_failed = false;
        allocations_before_failure = failing;
        const int status = gpr_bq_set_extra_sigma2(bq, 5e-2);
        allocations_before_failure = -1;
        const bool failed = allocation_failed;
        const std::vector<double> state = integral(bq);
        gpr_bq_destroy(bq);
        if (!failed) {
            EXPECT_EQ(status, GPR_SUCCESS);
            EXPECT_EQ(state, after);
            return;
        }
        SCOPED_TRACE("allocation " + std::to_string(failing) + " failed");
        EXPECT_EQ(status, GPR_ERR_ALLOC);
        EXPECT_EQ(state, before);
        if (HasFailure()) return;
    }
}
