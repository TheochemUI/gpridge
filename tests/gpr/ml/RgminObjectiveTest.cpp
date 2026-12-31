// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../../gpr/ml/RgminOpt.h"

namespace {

struct TrackedObjective {
    int calls = 0;
    int work = 1;
    int other_work = -1;
    int throw_on_call = 0;
    bool nonstandard_exception = false;
    bool invalid_energy = false;
    bool invalid_gradient = false;
    Eigen::Vector2d center = Eigen::Vector2d::Zero();
    double offset = 0.0;
    Eigen::VectorXd physical_theta;
    std::vector<Eigen::VectorXd> visits;

    void evaluate(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& result)
    {
        ++calls;
        gpr::PhaseTimers::objective_count +=
            other_work >= 0 && w(0) > 1.0 ? other_work : work;
        physical_theta = w;
        visits.push_back(w);
        if (calls == throw_on_call) {
            if (nonstandard_exception) throw 17;
            throw std::runtime_error("rejected objective sample");
        }
        const Eigen::Vector2d delta = w - center;
        result.energy =
            offset + delta(0) * delta(0) + 3.0 * delta(1) * delta(1);
        result.gradient = Eigen::Vector2d(2.0 * delta(0), 6.0 * delta(1));
        if (calls == 1 && invalid_energy)
            result.energy = std::numeric_limits<double>::infinity();
        if (calls == 1 && invalid_gradient)
            result.gradient(0) = std::numeric_limits<double>::quiet_NaN();
    }
};

using Context = funcmin::RgminNlmlCtx<TrackedObjective,
                                      decltype(&TrackedObjective::evaluate)>;

struct CallbackSample {
    double value = 0.0;
    Eigen::VectorXd gradient;
    rgmin_status_t value_status;
    rgmin_status_t gradient_status;
};

template <typename Ctx>
CallbackSample request(Ctx& context, Eigen::VectorXd theta)
{
    CallbackSample sample;
    sample.gradient.resize(theta.size());
    const rgmin::TensorHandle point(
        rgmin::borrow_cpu_f64(theta.data(), theta.size()));
    const rgmin::TensorHandle gradient(
        rgmin::borrow_cpu_f64(sample.gradient.data(), sample.gradient.size()));
    if (!point || !gradient)
        throw std::runtime_error("cannot borrow objective test tensors");
    sample.value_status =
        funcmin::rgminEval<Ctx>(&context, point.get(), &sample.value);
    sample.gradient_status =
        funcmin::rgminGrad<Ctx>(&context, point.get(), gradient.get());
    return sample;
}

void expectSample(const CallbackSample& sample, double energy,
                  const Eigen::Vector2d& gradient)
{
    EXPECT_EQ(sample.value_status, RGMIN_SUCCESS);
    EXPECT_EQ(sample.gradient_status, RGMIN_SUCCESS);
    EXPECT_EQ(sample.value, energy);
    EXPECT_EQ(sample.gradient, gradient);
}

struct ObjectiveInputs {
    gpr::EigenMatrix x{0, 0};
    Eigen::VectorXd empty;
    funcmin::MapObjectiveConfig config;
};

TEST(RgminObjectiveTest, RetainsBothStartAndTrialWithoutBoundaryEvaluations)
{
    for (const int work: {1, 2}) {
        SCOPED_TRACE(work);
        ObjectiveInputs inputs;
        TrackedObjective objective;
        objective.work = work;
        Context context(inputs.x, inputs.empty, inputs.empty, objective,
                        &TrackedObjective::evaluate, inputs.config, false,
                        true);
        const Eigen::Vector2d a(1.0, 1.0), b(2.0, 3.0);
        const int before = gpr::PhaseTimers::objective_count;
        context.pinAt(a);
        EXPECT_EQ(objective.calls, 0);
        expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
        context.pinAt(a);
        expectSample(request(context, b), 31.0, Eigen::Vector2d(4.0, 18.0));
        expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
        expectSample(request(context, b), 31.0, Eigen::Vector2d(4.0, 18.0));
        context.pinAt(b);
        context.pinAt(b);
        EXPECT_EQ(objective.calls, 2);
        EXPECT_EQ(objective.physical_theta, b);
        EXPECT_EQ(gpr::PhaseTimers::objective_count - before, 2 * work);
        EXPECT_EQ(context.physicalObjectiveWork(), 2u * work);
        EXPECT_EQ(context.logicalObjectiveWork(), 4u * work);
    }
}

TEST(RgminObjectiveTest, EachRetainedSampleKeepsItsMeasuredWork)
{
    for (const int work: {0, 1}) {
        SCOPED_TRACE(work);
        ObjectiveInputs inputs;
        TrackedObjective objective;
        objective.work = work;
        objective.other_work = 2;
        Context context(inputs.x, inputs.empty, inputs.empty, objective,
                        &TrackedObjective::evaluate, inputs.config, false,
                        true);
        const Eigen::Vector2d a(1.0, 1.0), b(2.0, 3.0);
        expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
        expectSample(request(context, b), 31.0, Eigen::Vector2d(4.0, 18.0));
        expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
        expectSample(request(context, b), 31.0, Eigen::Vector2d(4.0, 18.0));
        EXPECT_EQ(objective.calls, 2);
        EXPECT_EQ(context.physicalObjectiveWork(), 2u + work);
        EXPECT_EQ(context.logicalObjectiveWork(), 4u + 2u * work);
    }
}

TEST(RgminObjectiveTest, RepresentedKeysDistinguishAdjacentValuesAndZeroSigns)
{
    ObjectiveInputs inputs;
    TrackedObjective objective;
    Context context(inputs.x, inputs.empty, inputs.empty, objective,
                    &TrackedObjective::evaluate, inputs.config, false, true);
    const Eigen::Vector2d a(1.0, 1.0);
    const Eigen::Vector2d adjacent(std::nextafter(1.0, 2.0), 1.0);
    expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
    const auto nearby = request(context, adjacent);
    EXPECT_EQ(nearby.gradient(0), 2.0 * adjacent(0));
    expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
    EXPECT_EQ(objective.calls, 2);
    EXPECT_EQ(context.logicalObjectiveWork(), 3u);

    TrackedObjective zero_objective;
    Context zeros(inputs.x, inputs.empty, inputs.empty, zero_objective,
                  &TrackedObjective::evaluate, inputs.config, false, true);
    const Eigen::Vector2d positive(0.0, 1.0), negative(-0.0, 1.0);
    expectSample(request(zeros, positive), 3.0, Eigen::Vector2d(0.0, 6.0));
    expectSample(request(zeros, negative), 3.0, Eigen::Vector2d(0.0, 6.0));
    expectSample(request(zeros, positive), 3.0, Eigen::Vector2d(0.0, 6.0));
    EXPECT_EQ(zero_objective.calls, 2);
    EXPECT_TRUE(std::signbit(zero_objective.physical_theta(0)));
    EXPECT_EQ(zeros.physicalObjectiveWork(), 2u);
    EXPECT_EQ(zeros.logicalObjectiveWork(), 1u);
    EXPECT_EQ(zeros.restoreHolderAt(positive), RGMIN_SUCCESS);
    EXPECT_FALSE(std::signbit(zero_objective.physical_theta(0)));
    EXPECT_EQ(zeros.physicalObjectiveWork(), 3u);
    EXPECT_EQ(zeros.logicalObjectiveWork(), 1u);
}

TEST(RgminObjectiveTest, DomainRejectionsAdvanceOnlyTheRequestKey)
{
    for (const double invalid: {4.0, std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::quiet_NaN()}) {
        SCOPED_TRACE(invalid);
        ObjectiveInputs inputs;
        inputs.config.parameter_upper = Eigen::Vector2d(3.0, 4.0);
        TrackedObjective objective;
        Context context(inputs.x, inputs.empty, inputs.empty, objective,
                        &TrackedObjective::evaluate, inputs.config, false,
                        true);
        const Eigen::Vector2d a(1.0, 1.0), b(2.0, 3.0);
        expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
        const auto rejected = request(context, Eigen::Vector2d(invalid, 1.0));
        EXPECT_EQ(rejected.value_status, RGMIN_SUCCESS);
        EXPECT_EQ(rejected.gradient_status, RGMIN_SUCCESS);
        EXPECT_TRUE(std::isinf(rejected.value));
        EXPECT_TRUE(rejected.gradient.array().isNaN().all());
        EXPECT_EQ(objective.calls, 1);
        expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
        expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
        expectSample(request(context, b), 31.0, Eigen::Vector2d(4.0, 18.0));
        expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
        EXPECT_EQ(objective.calls, 2);
        EXPECT_EQ(context.physicalObjectiveWork(), 2u);
        EXPECT_EQ(context.logicalObjectiveWork(), 4u);
    }
}

struct InternallyCachedObjective : TrackedObjective {
    static constexpr std::size_t objective_cache_miss_work = 1;
    bool reject_negative = false;
    bool cache_valid = false;
    Eigen::VectorXd cached_theta;
    Eigen::VectorXd cached_gradient;
    double cached_energy = 0.0;

    const Eigen::VectorXd* cachedObjectiveParameters() const
    {
        return cache_valid ? &cached_theta : nullptr;
    }

    void evaluate(const Eigen::VectorXd& w, const gpr::EigenMatrix& x,
                  const Eigen::VectorXd& indices,
                  const Eigen::VectorXd& targets,
                  gpr::EnergyAndGradient& result)
    {
        if (cache_valid && cached_theta == w) {
            result.energy = cached_energy;
            result.gradient = cached_gradient;
            return;
        }
        cache_valid = false;
        TrackedObjective::evaluate(w, x, indices, targets, result);
        if (reject_negative && w(0) < 0.0)
            result.energy = std::numeric_limits<double>::infinity();
        if (std::isfinite(result.energy) && result.gradient.allFinite()) {
            cached_theta = w;
            cached_gradient = result.gradient;
            cached_energy = result.energy;
            cache_valid = true;
        }
    }
};

using InnerCacheContext =
    funcmin::RgminNlmlCtx<InternallyCachedObjective,
                          decltype(&InternallyCachedObjective::evaluate)>;

TEST(RgminObjectiveTest, NestedCacheBudgetMatchesTheSingleEntryAdapter)
{
    for (const bool preconditioned: {false, true}) {
        SCOPED_TRACE(preconditioned);
        ObjectiveInputs inputs;
        inputs.config.parameter_upper = Eigen::Vector2d(3.0, 4.0);
        InternallyCachedObjective objective, reference;
        const Eigen::Vector2d a(1.0, 1.0), b(2.0, 3.0), rejected(4.0, 1.0);
        if (preconditioned) {
            double energy;
            Eigen::VectorXd gradient;
            gpr::EnergyAndGradient sample(energy, gradient);
            objective.evaluate(a, inputs.x, inputs.empty, inputs.empty, sample);
            reference.evaluate(a, inputs.x, inputs.empty, inputs.empty, sample);
        }
        InnerCacheContext retained(
            inputs.x, inputs.empty, inputs.empty, objective,
            &InternallyCachedObjective::evaluate, inputs.config, false, true);
        InnerCacheContext single(
            inputs.x, inputs.empty, inputs.empty, reference,
            &InternallyCachedObjective::evaluate, inputs.config, false);
        const std::vector<Eigen::VectorXd> requests{a, b, a, rejected, a};
        std::size_t reference_work = 0;
        for (const auto& theta: requests) {
            const auto actual = request(retained, theta);
            const int before = gpr::PhaseTimers::objective_count;
            const auto expected = request(single, theta);
            reference_work += gpr::PhaseTimers::objective_count - before;
            EXPECT_EQ(actual.value, expected.value);
            if (std::isfinite(expected.value))
                EXPECT_EQ(actual.gradient, expected.gradient);
            else
                EXPECT_TRUE(actual.gradient.array().isNaN().all());
        }
        EXPECT_EQ(retained.logicalObjectiveWork(), reference_work);
        EXPECT_EQ(reference_work, preconditioned ? 2u : 3u);
        EXPECT_EQ(retained.physicalObjectiveWork(), preconditioned ? 1u : 2u);
        EXPECT_EQ(objective.physical_theta, b);
        EXPECT_EQ(retained.restoreHolderAt(a), RGMIN_SUCCESS);
        EXPECT_EQ(objective.physical_theta, a);
        EXPECT_EQ(retained.logicalObjectiveWork(), reference_work);
        EXPECT_EQ(retained.physicalObjectiveWork(), reference_work);
    }
}

TEST(RgminObjectiveTest, NonfiniteNestedResultsInvalidateTheLogicalHolderCache)
{
    ObjectiveInputs inputs;
    InternallyCachedObjective objective;
    objective.reject_negative = true;
    InnerCacheContext context(inputs.x, inputs.empty, inputs.empty, objective,
                              &InternallyCachedObjective::evaluate,
                              inputs.config, false, true);
    const Eigen::Vector2d a(1.0, 1.0);
    expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
    EXPECT_TRUE(std::isinf(request(context, Eigen::Vector2d(-1.0, 1.0)).value));
    expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
    EXPECT_EQ(objective.calls, 2);
    EXPECT_EQ(context.logicalObjectiveWork(), 3u);
    EXPECT_EQ(context.physicalObjectiveWork(), 2u);
}

TEST(RgminObjectiveTest, RetainedGradientsRemainRawUnderMasksAndPenalties)
{
    ObjectiveInputs inputs;
    inputs.config.active_parameters = {true, false};
    inputs.config.use_magn_ceiling = true;
    inputs.config.max_log_magnSigma2 = 4.0;
    inputs.config.barrier_strength = 0.5;
    TrackedObjective objective;
    Context context(inputs.x, inputs.empty, inputs.empty, objective,
                    &TrackedObjective::evaluate, inputs.config, false, true);
    const Eigen::Vector2d a(1.0, 1.0), b(2.0, 3.0);
    const auto first = request(context, a);
    const auto trial = request(context, b);
    const auto repeated = request(context, a);
    EXPECT_EQ(first.value_status, RGMIN_SUCCESS);
    EXPECT_EQ(first.gradient_status, RGMIN_SUCCESS);
    EXPECT_EQ(first.gradient(1), 0.0);
    EXPECT_NE(first.value, 4.0);
    EXPECT_NE(first.gradient(0), 2.0);
    EXPECT_EQ(repeated.value, first.value);
    EXPECT_EQ(repeated.gradient, first.gradient);
    EXPECT_EQ(request(context, b).gradient, trial.gradient);
    EXPECT_EQ(objective.calls, 2);
}

TEST(RgminObjectiveTest, CallbackFailureCannotReviveARetainedSample)
{
    for (const bool nonstandard: {false, true}) {
        ObjectiveInputs inputs;
        TrackedObjective objective;
        objective.throw_on_call = 2;
        objective.nonstandard_exception = nonstandard;
        Context context(inputs.x, inputs.empty, inputs.empty, objective,
                        &TrackedObjective::evaluate, inputs.config, false,
                        true);
        const Eigen::Vector2d a(1.0, 1.0), b(2.0, 3.0);
        expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
        const auto failed = request(context, b);
        EXPECT_EQ(failed.value_status, RGMIN_INTERNAL_ERROR);
        EXPECT_EQ(failed.gradient_status, RGMIN_INTERNAL_ERROR);
        context.pinAt(a);
        const auto retained = request(context, a);
        EXPECT_EQ(retained.value_status, RGMIN_INTERNAL_ERROR);
        EXPECT_EQ(retained.gradient_status, RGMIN_INTERNAL_ERROR);
        EXPECT_TRUE(std::isinf(retained.value));
        EXPECT_TRUE(retained.gradient.array().isNaN().all());
        EXPECT_EQ(context.restoreHolderAt(a), RGMIN_INTERNAL_ERROR);
        EXPECT_EQ(objective.calls, 2);
        EXPECT_EQ(context.physicalObjectiveWork(), 2u);
        EXPECT_EQ(context.logicalObjectiveWork(), 2u);
    }
}

TEST(RgminObjectiveTest, NonfiniteSamplesCannotBecomeTheRetainedStart)
{
    for (const bool bad_gradient: {false, true}) {
        ObjectiveInputs inputs;
        TrackedObjective objective;
        objective.invalid_energy = !bad_gradient;
        objective.invalid_gradient = bad_gradient;
        Context context(inputs.x, inputs.empty, inputs.empty, objective,
                        &TrackedObjective::evaluate, inputs.config, false,
                        true);
        const Eigen::Vector2d a(1.0, 1.0), b(2.0, 3.0);
        request(context, a);
        context.pinAt(a);
        expectSample(request(context, b), 31.0, Eigen::Vector2d(4.0, 18.0));
        expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
        EXPECT_EQ(objective.calls, 3);
        EXPECT_EQ(context.logicalObjectiveWork(), 3u);
    }
}

TEST(RgminObjectiveTest, RestoresPublishedStateWithoutAnotherLogicalRequest)
{
    ObjectiveInputs inputs;
    TrackedObjective objective;
    Context context(inputs.x, inputs.empty, inputs.empty, objective,
                    &TrackedObjective::evaluate, inputs.config, false, true);
    const Eigen::Vector2d a(1.0, 1.0), b(2.0, 3.0);
    const int before = gpr::PhaseTimers::objective_count;
    expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
    expectSample(request(context, b), 31.0, Eigen::Vector2d(4.0, 18.0));
    expectSample(request(context, a), 4.0, Eigen::Vector2d(2.0, 6.0));
    EXPECT_EQ(objective.physical_theta, b);
    EXPECT_EQ(context.restoreHolderAt(a), RGMIN_SUCCESS);
    EXPECT_EQ(objective.physical_theta, a);
    EXPECT_EQ(objective.calls, 3);
    EXPECT_EQ(gpr::PhaseTimers::objective_count - before, 3);
    EXPECT_EQ(context.physicalObjectiveWork(), 3u);
    EXPECT_EQ(context.logicalObjectiveWork(), 3u);
    EXPECT_EQ(context.restoreHolderAt(a), RGMIN_SUCCESS);
    EXPECT_EQ(objective.calls, 3);
}

TEST(RgminObjectiveTest, RestorationFailureLatchesBothCallbacks)
{
    ObjectiveInputs inputs;
    TrackedObjective objective;
    objective.throw_on_call = 3;
    Context context(inputs.x, inputs.empty, inputs.empty, objective,
                    &TrackedObjective::evaluate, inputs.config, false, true);
    const Eigen::Vector2d a(1.0, 1.0), b(2.0, 3.0);
    request(context, a);
    request(context, b);
    request(context, a);
    EXPECT_EQ(context.restoreHolderAt(a), RGMIN_INTERNAL_ERROR);
    const auto sample = request(context, a);
    EXPECT_EQ(sample.value_status, RGMIN_INTERNAL_ERROR);
    EXPECT_EQ(sample.gradient_status, RGMIN_INTERNAL_ERROR);
    EXPECT_EQ(objective.calls, 3);
    EXPECT_EQ(context.physicalObjectiveWork(), 3u);
    EXPECT_EQ(context.logicalObjectiveWork(), 3u);
}

TEST(RgminObjectiveTest, DefaultAndExactCurvatureContextsUseOneSample)
{
    ObjectiveInputs inputs;
    const Eigen::Vector2d a(1.0, 1.0), b(2.0, 3.0);
    TrackedObjective default_objective;
    Context default_context(inputs.x, inputs.empty, inputs.empty,
                            default_objective, &TrackedObjective::evaluate,
                            inputs.config, false);
    request(default_context, a);
    default_context.pinAt(a);
    request(default_context, b);
    request(default_context, a);
    EXPECT_EQ(default_objective.calls, 3);
    EXPECT_EQ(default_objective.physical_theta, a);

    TrackedObjective curvature_objective;
    Context curvature_context(inputs.x, inputs.empty, inputs.empty,
                              curvature_objective, &TrackedObjective::evaluate,
                              inputs.config, true, true);
    request(curvature_context, a);
    curvature_context.pinAt(a);
    request(curvature_context, b);
    request(curvature_context, a);
    EXPECT_EQ(curvature_objective.calls, 3);
    EXPECT_EQ(curvature_objective.physical_theta, a);
}

TEST(RgminOptTest, PersistentRefitAtTheSamePointObservesTheChangedObjective)
{
    ObjectiveInputs inputs;
    TrackedObjective objective;
    funcmin::RgminOpt optimizer;
    optimizer.setPersistentSession(true);
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 200;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = Eigen::Vector2d(2.0, 3.0);
    const auto fit = [&] {
        const int before = gpr::PhaseTimers::objective_count;
        optimizer.optimize(inputs.x, inputs.empty, inputs.empty, theta,
                           &TrackedObjective::evaluate, objective, 0.0,
                           inputs.empty, &inputs.config);
        EXPECT_FALSE(optimizer.failedOptim);
        EXPECT_EQ(objective.physical_theta, theta);
        EXPECT_EQ(optimizer.physicalObjectiveWork(),
                  gpr::PhaseTimers::objective_count - before);
        EXPECT_GT(optimizer.logicalObjectiveWork(), 0u);
    };
    fit();
    ASSERT_LT(theta.norm(), 1e-9);
    const Eigen::VectorXd start = theta;
    const std::size_t visits = objective.visits.size();
    objective.center = Eigen::Vector2d(1.0, -1.0);
    objective.offset = 7.0;
    fit();
    ASSERT_GT(objective.visits.size(), visits);
    EXPECT_EQ(objective.visits[visits], start);
    EXPECT_EQ(optimizer.warmStarts(), 1u);
    EXPECT_LT((theta - objective.center).norm(), 1e-9);
}

TEST(RgminOptTest, ColdSessionFirstTrialMovesAtMostTheInitialLogDistance)
{
    ObjectiveInputs inputs;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 200;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    // The gradient at the start is large, so the unit step along the
    // negative gradient lands far from the start.
    const Eigen::Vector2d start(30.0, 40.0);
    const auto fit = [&](rgmin::Method method, double distance,
                         std::vector<Eigen::VectorXd>& visits,
                         Eigen::VectorXd& theta) {
        TrackedObjective objective;
        funcmin::RgminOpt optimizer;
        optimizer.setMethod(static_cast<rgmin_method_t>(method));
        optimizer.setInitialLogMove(distance);
        optimizer.setInitialLogMoveWholeSession(false);
        optimizer.setAlgorithmSettings(settings);
        theta = start;
        optimizer.optimize(inputs.x, inputs.empty, inputs.empty, theta,
                           &TrackedObjective::evaluate, objective, 0.0,
                           inputs.empty, &inputs.config);
        visits = objective.visits;
        return optimizer.failedOptim;
    };
    // Every method that opens a line search or a trust step from the
    // gradient honours the bound on its first move.
    for (const auto method:
         {rgmin::Method::Lbfgs, rgmin::Method::Bfgs,
          rgmin::Method::PolakRibiere, rgmin::Method::Steepest}) {
        SCOPED_TRACE(static_cast<int>(method));
        std::vector<Eigen::VectorXd> bounded, unbounded;
        Eigen::VectorXd bounded_theta, unbounded_theta;
        fit(method, 1.0, bounded, bounded_theta);
        fit(method, 0.0, unbounded, unbounded_theta);
        ASSERT_GE(bounded.size(), 2u);
        ASSERT_GE(unbounded.size(), 2u);
        EXPECT_EQ(bounded.front(), start);
        EXPECT_LE((bounded[1] - start).norm(), 1.0 + 1e-12);
        EXPECT_GT((unbounded[1] - start).norm(), 100.0);
    }
    std::vector<Eigen::VectorXd> bounded, unbounded;
    Eigen::VectorXd bounded_theta, unbounded_theta;
    EXPECT_FALSE(fit(rgmin::Method::Lbfgs, 1.0, bounded, bounded_theta));
    EXPECT_FALSE(fit(rgmin::Method::Lbfgs, 0.0, unbounded, unbounded_theta));
    EXPECT_LT(bounded_theta.norm(), 1e-6);
    EXPECT_LT((bounded_theta - unbounded_theta).norm(), 1e-6);
    // The cap belongs to the first step only: a later trial of the same fit
    // moves farther than the bound.
    double largest_later_move = 0.0;
    for (std::size_t i = 2; i < bounded.size(); ++i)
        largest_later_move =
            std::max(largest_later_move, (bounded[i] - bounded[i - 1]).norm());
    EXPECT_GT(largest_later_move, 1.0);
}

TEST(RgminOptTest, SessionScopeIsTheDefaultAndLowersTheOpeningStep)
{
    ObjectiveInputs inputs;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 400;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    const Eigen::Vector2d start(30.0, 40.0);
    TrackedObjective objective;
    funcmin::RgminOpt optimizer;
    optimizer.setInitialLogMove(1.0);
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = start;
    optimizer.optimize(inputs.x, inputs.empty, inputs.empty, theta,
                       &TrackedObjective::evaluate, objective, 0.0,
                       inputs.empty, &inputs.config);
    ASSERT_GE(objective.visits.size(), 2u);
    EXPECT_EQ(objective.visits.front(), start);
    EXPECT_LE((objective.visits[1] - start).norm(), 1.0 + 1e-12);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_LT(theta.norm(), 1e-6);
}

struct RoundedQuadratic {
    static constexpr double opening = 1.0 / 4096.0;
    int calls = 0;

    void evaluate(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& result)
    {
        ++calls;
        ++gpr::PhaseTimers::objective_count;
        result.energy = w(0) == opening
                            ? 100.0
                            : 100.0 + 1.0 / 16777216.0 + 0.5 * w.squaredNorm();
        result.gradient = w;
    }
};

TEST(RgminOptTest, UnsetMemoryUsesTheRgminLbfgsPairCap)
{
    // The unset cap is rgmin's published default, not a local literal.
    // A fit records that cap on the session: leaving memory at 0 used
    // to store 0 and keep a separate fallback for the warm-start record.
    EXPECT_EQ(funcmin::RgminOpt{}.lbfgsPairCap(),
              rgmin::OptimizeControl{}.memory);
    EXPECT_GT(rgmin::OptimizeControl{}.memory, 0u);
    funcmin::RgminOpt configured;
    configured.setMemory(0);
    EXPECT_EQ(configured.lbfgsPairCap(), rgmin::OptimizeControl{}.memory);
    configured.setMemory(4);
    EXPECT_EQ(configured.lbfgsPairCap(), 4u);

    ObjectiveInputs inputs;
    TrackedObjective objective;
    funcmin::RgminOpt optimizer;
    optimizer.setInitialLogMove(0.0);
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 1;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-12;
    settings.common.tolerance_sol = 1e-12;
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = Eigen::Vector2d(2.0, -3.0);
    optimizer.optimize(inputs.x, inputs.empty, inputs.empty, theta,
                       &TrackedObjective::evaluate, objective, 0.0,
                       inputs.empty, &inputs.config);
    EXPECT_EQ(optimizer.appliedLbfgsMemoryForTesting(),
              rgmin::OptimizeControl{}.memory);
}

struct Rosenbrock {
    void evaluate(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& result)
    {
        const double x = w(0);
        const double y = w(1);
        const double a = 1.0 - x;
        const double b = y - x * x;
        result.energy = a * a + 100.0 * b * b;
        result.gradient = Eigen::Vector2d(-2.0 * a - 400.0 * x * b, 200.0 * b);
    }
};

TEST(RgminOptTest, ConfiguredMemoryCapsTheWarmStartRecord)
{
    ObjectiveInputs inputs;
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 80;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    Rosenbrock objective;
    funcmin::RgminOpt optimizer;
    optimizer.setPersistentSession(true);
    optimizer.setInitialLogMove(0.0);
    optimizer.setMemory(3);
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = Eigen::Vector2d(-1.2, 1.0);
    optimizer.optimize(inputs.x, inputs.empty, inputs.empty, theta,
                       &Rosenbrock::evaluate, objective, 0.0, inputs.empty,
                       &inputs.config);
    ASSERT_FALSE(optimizer.failedOptim);
    ASSERT_EQ(optimizer.appliedLbfgsMemoryForTesting(), 3u);
    // The next fit opens at the solution. The new gradient is then small,
    // so the record stays inside the opening trust and the transplanted
    // pair count is the cap rather than a dropped history.
    optimizer.optimize(inputs.x, inputs.empty, inputs.empty, theta,
                       &Rosenbrock::evaluate, objective, 0.0, inputs.empty,
                       &inputs.config);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_EQ(optimizer.warmStarts(), 1u);
    // Three pairs, not the old unset fallback and not an unbounded record.
    EXPECT_EQ(optimizer.warmPairs(), 3u);
}

TEST(RgminOptTest, InertialOptimizeWithObjectiveValuesRecordsOpeningValue)
{
    ObjectiveInputs inputs;
    RoundedQuadratic objective;
    for (rgmin::Method method: {rgmin::Method::Fire, rgmin::Method::Fire2}) {
        funcmin::RgminOpt optimizer;
        optimizer.setMethod(method);
        gpr::ScgOptimizationSettings settings;
        settings.common.max_iter = 5;
        settings.common.report_level = 0;
        settings.common.tolerance_func = 1e-10;
        settings.common.tolerance_sol = 1e-10;
        optimizer.setAlgorithmSettings(settings);
        Eigen::VectorXd theta = Eigen::Vector2d(RoundedQuadratic::opening, 0.0);
        double expected_opening = 0.0;
        Eigen::VectorXd opening_grad(2);
        gpr::EnergyAndGradient opening_eg(expected_opening, opening_grad);
        objective.evaluate(theta, inputs.x, inputs.empty, inputs.empty,
                           opening_eg);
        funcmin::applyMapPenalty(theta, inputs.config, expected_opening,
                                 &opening_grad);

        double opening_value = std::numeric_limits<double>::quiet_NaN();
        double last_value = std::numeric_limits<double>::quiet_NaN();
        optimizer.optimizeWithObjectiveValues(
            inputs.x, inputs.empty, inputs.empty, theta,
            &RoundedQuadratic::evaluate, objective, 0.0, inputs.empty,
            &inputs.config, &opening_value, &last_value);
        EXPECT_TRUE(std::isfinite(opening_value));
        EXPECT_DOUBLE_EQ(opening_value, expected_opening);
        EXPECT_TRUE(std::isfinite(last_value));
    }
}

// The value at the opening is rounded below the origin. The fit requests
// the roundoff window. A 0.6 session left on its energy-acceptance default
// stays at the opening.
TEST(RgminOptTest, ResolvesStationarityWhenRoundedValuesObscureTheDecrease)
{
    ObjectiveInputs inputs;
    RoundedQuadratic objective;
    funcmin::RgminOpt optimizer;
    optimizer.setMethod(rgmin::Method::Lbfgs);
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 20;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-10;
    settings.common.tolerance_sol = 1e-10;
    optimizer.setAlgorithmSettings(settings);
    Eigen::VectorXd theta = Eigen::Vector2d(RoundedQuadratic::opening, 0.0);
    optimizer.optimize(inputs.x, inputs.empty, inputs.empty, theta,
                       &RoundedQuadratic::evaluate, objective, 0.0,
                       inputs.empty, &inputs.config);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_EQ(theta.norm(), 0.0);
    EXPECT_LE(objective.calls, 4);
}

// Recorded Baker 03_h2co GFN2 training row and the fitted kernel. An
// unlimited L-BFGS step loop whose accepted steps stay inside the 1e-6
// roundoff window, with a gradient that does not leave the sqrt(eps)
// band, used to walk forever in steps of about 7e-11. The plateau stop
// ends that loop. A missed stop throws from the objective so the test
// fails instead of hanging.
struct H2coPlateau {
    static constexpr double training_energy = -193.31848842;
    int calls = 0;

    void evaluate(const Eigen::VectorXd& w, const gpr::EigenMatrix&,
                  const Eigen::VectorXd&, const Eigen::VectorXd&,
                  gpr::EnergyAndGradient& result)
    {
        ++calls;
        if (calls > 40)
            throw std::runtime_error("H2CO rotation refit did not stop");
        // Drift is above a 1e-12 flat test and inside the 1e-6 window
        // of the recorded energy, so only the plateau stop can end it.
        result.energy = training_energy - 1e-8 * static_cast<double>(calls);
        result.gradient = Eigen::VectorXd::Constant(w.size(), 1e-4);
    }
};

TEST(RgminOptTest, H2coRotationRefitStopsOnTheUnlimitedPlateau)
{
    ObjectiveInputs inputs;
    H2coPlateau objective;
    funcmin::RgminOpt optimizer;
    optimizer.setMethod(rgmin::Method::Lbfgs);
    gpr::ScgOptimizationSettings settings;
    settings.common.max_iter = 0;
    settings.common.report_level = 0;
    settings.common.tolerance_func = 1e-12;
    settings.common.tolerance_sol = 1e-12;
    optimizer.setAlgorithmSettings(settings);
    // magnSigma2 and the four length scales from the recorded kernel.
    Eigen::VectorXd theta(5);
    theta << 2.6123578526975808, 0.27391010377022407, 0.30741059854346164,
        0.37450407247530498, 0.40754666699319597;
    optimizer.optimize(inputs.x, inputs.empty, inputs.empty, theta,
                       &H2coPlateau::evaluate, objective, 0.0, inputs.empty,
                       &inputs.config);
    EXPECT_FALSE(optimizer.failedOptim);
    EXPECT_LE(objective.calls, 40);
    EXPECT_GT(objective.calls, 0);
}

struct NamedMethod {
    const char* name;
    rgmin_method_t method;
};

constexpr std::array<NamedMethod, 19> admittedMethods{{
    {"lbfgs", RGMIN_LBFGS},
    {"bfgs", RGMIN_BFGS},
    {"sr1", RGMIN_SR1},
    {"sr2", RGMIN_SR2},
    {"steepest", RGMIN_STEEPEST},
    {"adam", RGMIN_ADAM},
    {"bb", RGMIN_BB},
    {"fire", RGMIN_FIRE},
    {"fire2", RGMIN_FIRE2},
    {"dogleg", RGMIN_DOGLEG},
    {"pso", RGMIN_PSO},
    {"polak-ribiere", RGMIN_POLAK_RIBIERE},
    {"fletcher-reeves", RGMIN_FLETCHER_REEVES},
    {"hestenes-stiefel", RGMIN_HESTENES_STIEFEL},
    {"dai-yuan", RGMIN_DAI_YUAN},
    {"conjugate-descent", RGMIN_CONJUGATE_DESCENT},
    {"hager-zhang", RGMIN_HAGER_ZHANG},
    {"liu-storey", RGMIN_LIU_STOREY},
    {"fr-pr", RGMIN_FR_PR},
}};

void expectMethod(const std::string& name, rgmin_method_t expected)
{
    rgmin_method_t out = expected == RGMIN_LBFGS ? RGMIN_BFGS : RGMIN_LBFGS;
    EXPECT_TRUE(funcmin::RgminOpt::methodFromName(name.c_str(), out)) << name;
    EXPECT_EQ(out, expected) << name;
}

void expectRefused(const char* name)
{
    rgmin_method_t out = RGMIN_ADAM;
    EXPECT_FALSE(funcmin::RgminOpt::methodFromName(name, out))
        << (name ? name : "(null)");
    EXPECT_EQ(out, RGMIN_ADAM) << (name ? name : "(null)");
}

TEST(RgminOptTest, MethodFromNameAdmitsEachGradientMethod)
{
    static_assert(noexcept(funcmin::RgminOpt::methodFromName(
        "", std::declval<rgmin_method_t&>())));
    for (const auto& entry: admittedMethods)
        expectMethod(entry.name, entry.method);
}

TEST(RgminOptTest, MethodFromNameAcceptsRgminAliases)
{
    const NamedMethod aliases[] = {
        {"sd", RGMIN_STEEPEST},         {"steepest_descent", RGMIN_STEEPEST},
        {"cg", RGMIN_POLAK_RIBIERE},    {"pr", RGMIN_POLAK_RIBIERE},
        {"fr", RGMIN_FLETCHER_REEVES},  {"hs", RGMIN_HESTENES_STIEFEL},
        {"dy", RGMIN_DAI_YUAN},         {"cd", RGMIN_CONJUGATE_DESCENT},
        {"hz", RGMIN_HAGER_ZHANG},      {"ls", RGMIN_LIU_STOREY},
        {"barzilai_borwein", RGMIN_BB},
    };
    for (const auto& entry: aliases)
        expectMethod(entry.name, entry.method);
}

TEST(RgminOptTest, MethodFromNameIgnoresCaseAndSeparator)
{
    for (const auto& entry: admittedMethods) {
        std::string upper = entry.name;
        std::string underscore = entry.name;
        std::string spaced = entry.name;
        for (std::size_t i = 0; i < upper.size(); ++i) {
            upper[i] = static_cast<char>(
                std::toupper(static_cast<unsigned char>(upper[i])));
            if (underscore[i] == '-') {
                underscore[i] = '_';
                spaced[i] = ' ';
            }
        }
        expectMethod(upper, entry.method);
        expectMethod(underscore, entry.method);
        expectMethod(spaced, entry.method);
    }
}

TEST(RgminOptTest, MethodFromNameRefusesNewtonAndRfo)
{
    for (const char* name: {"newton", "rfo", "Newton", "RFO"}) {
        rgmin_method_t known{};
        ASSERT_EQ(rgmin_method_from_name(name, &known), RGMIN_SUCCESS) << name;
        expectRefused(name);
    }
}

TEST(RgminOptTest, MethodFromNameRefusesOtherRgminMethods)
{
    for (const char* name:
         {"quickmin", "diis", "ode12r", "newton-cg", "newton-pcg", "pr-plus",
          "eon-cg", "gromacs-steep", "gromacs-cg", "gromacs-lbfgs", "rcg"}) {
        rgmin_method_t known{};
        ASSERT_EQ(rgmin_method_from_name(name, &known), RGMIN_SUCCESS) << name;
        expectRefused(name);
    }
}

TEST(RgminOptTest, MethodFromNameRefusesNullAndUnknownInput)
{
    expectRefused(nullptr);
    expectRefused("");
    expectRefused("not-a-method");
    expectRefused("lbfgs2");
    expectRefused("\xff");
}

}  // namespace
