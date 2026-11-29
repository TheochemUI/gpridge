// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "../../../gpr/optimization/RgminStep.h"

TEST(RgminStepTest, OneEvalOutersReachTheQuadraticBowl)
{
    gpr::optim::RgminStep stepper;
    Eigen::VectorXd x(2);
    x << 1.0, 1.0;
    for (int i = 0; i < 40; ++i) {
        const Eigen::VectorXd g = 2.0 * x;
        if (g.norm() < 1e-8) break;
        ASSERT_TRUE(stepper.step(x, g, 0.2, 1.0)) << "outer " << i;
    }
    EXPECT_LT(x.norm(), 1e-4) << x.transpose();
}

TEST(RgminStepTest, ForgetRestartsEmptyScale)
{
    gpr::optim::RgminStep stepper;
    Eigen::VectorXd x(2);
    x << 1.0, 0.0;
    const Eigen::VectorXd g = 2.0 * x;
    ASSERT_TRUE(stepper.step(x, g, 10.0, 0.01));
    EXPECT_NEAR((x - Eigen::VectorXd::Zero(2)).norm(), 0.98, 1e-8)
        << "empty dest direction is -g; 0.01 scale from (1,0) with g=(2,0) "
           "moves 0.02";
}

TEST(RgminStepTest, RejectedCurvatureRetainsTheEmptyMemoryScale)
{
    for (const bool negative_curvature: {false, true}) {
        gpr::optim::RgminStep stepper;
        Eigen::VectorXd x = Eigen::VectorXd::Ones(2);
        for (int iteration = 0; iteration < 3; ++iteration) {
            const Eigen::VectorXd gradient =
                negative_curvature ? Eigen::VectorXd(-2.0 * x)
                                   : Eigen::VectorXd::Constant(2, 2.0);
            const Eigen::VectorXd expected = x - 0.01 * gradient;
            ASSERT_TRUE(stepper.step(x, gradient, 10.0, 0.01));
            EXPECT_NEAR((x - expected).norm(), 0.0, 1e-12)
                << "negative curvature=" << negative_curvature
                << " iteration=" << iteration;
        }
    }
}

TEST(RgminStepTest, DimChangeDropsThePreviousPair)
{
    gpr::optim::RgminStep stepper;
    Eigen::VectorXd x2(2);
    x2 << 1.0, 0.0;
    ASSERT_TRUE(stepper.step(x2, 2.0 * x2, 10.0, 0.01));
    Eigen::VectorXd x3(3);
    x3 << 1.0, 0.0, 0.0;
    ASSERT_TRUE(stepper.step(x3, 2.0 * x3, 10.0, 0.01));
    EXPECT_NEAR(x3.norm(), 0.98, 1e-8);
}

namespace {

struct PairTraceGuard {
    std::vector<gpr::optim::RgminStep::PairRecord> records;
    PairTraceGuard()
    {
        gpr::optim::RgminStep::pairTrace() = &records;
    }
    ~PairTraceGuard()
    {
        gpr::optim::RgminStep::pairTrace() = nullptr;
    }
};

}  // namespace

// A gradient with varying curvature, so that a Newton-like step from a
// secant pair does not land on the minimum and end the sequence.
Eigen::VectorXd surrogateGradient(const Eigen::VectorXd& x)
{
    return x + x.array().cube().matrix();
}

Eigen::VectorXd exactGradient(const Eigen::VectorXd& x)
{
    return 3.0 * x + 0.5 * x.array().cube().matrix();
}

TEST(RgminStepTest, ObjectiveChangeDropsTheHistoryAndFormsNoCrossObjectivePair)
{
    using Objective = gpr::optim::RgminStep::Objective;
    PairTraceGuard trace;
    gpr::optim::RgminStep stepper;
    Eigen::VectorXd x(2);
    x << 1.0, 0.5;

    // Two surrogate steps build one surrogate pair.
    ASSERT_TRUE(stepper.step(x, surrogateGradient(x), 10.0, 0.01,
                             Objective::Surrogate));
    ASSERT_TRUE(stepper.step(x, surrogateGradient(x), 10.0, 0.01,
                             Objective::Surrogate));
    EXPECT_EQ(stepper.pairCount(), 1u);
    ASSERT_EQ(trace.records.size(), 1u);

    // A step from an exact gradient does not pair with the surrogate point it
    // follows, and the surrogate pair is dropped with it.
    ASSERT_TRUE(
        stepper.step(x, exactGradient(x), 10.0, 0.01, Objective::Exact));
    EXPECT_EQ(stepper.pairCount(), 0u);
    EXPECT_EQ(trace.records.size(), 1u);

    // The surrogate step that follows does not pair with the exact point.
    ASSERT_TRUE(stepper.step(x, surrogateGradient(x), 10.0, 0.01,
                             Objective::Surrogate));
    EXPECT_EQ(stepper.pairCount(), 0u);
    EXPECT_EQ(trace.records.size(), 1u);

    // Same-objective steps pair again.
    ASSERT_TRUE(stepper.step(x, surrogateGradient(x), 10.0, 0.01,
                             Objective::Surrogate));
    EXPECT_EQ(stepper.pairCount(), 1u);
    ASSERT_EQ(trace.records.size(), 2u);
    for (const auto& record: trace.records) {
        EXPECT_EQ(record.from, record.to);
    }
}

TEST(RgminStepTest, UnnamedObjectiveKeepsOneHistory)
{
    PairTraceGuard trace;
    gpr::optim::RgminStep stepper;
    Eigen::VectorXd x(2);
    x << 1.0, 0.5;
    for (int i = 0; i < 4; ++i) {
        ASSERT_TRUE(stepper.step(x, surrogateGradient(x), 10.0, 0.01))
            << "step " << i;
    }
    EXPECT_EQ(trace.records.size(), 3u);
    EXPECT_EQ(stepper.pairCount(), 3u);
}

TEST(RgminStepTest, RefusedStepDropsThePushedPairAndLeavesX)
{
    gpr::optim::RgminStep stepper;
    Eigen::VectorXd x(2);
    x << 1.0, 0.0;
    ASSERT_TRUE(stepper.step(x, 2.0 * x, 10.0, 0.01));
    const Eigen::VectorXd accepted = x;

    // A zero gradient has no direction. The pair for the step that
    // reached this point was pushed before that refusal; keeping it
    // makes the next call two-loop a gradient the step did not take.
    EXPECT_FALSE(stepper.step(x, Eigen::VectorXd::Zero(2), 10.0, 0.01));
    EXPECT_TRUE((x.array() == accepted.array()).all());
    EXPECT_EQ(stepper.pairCount(), 0u);

    const Eigen::VectorXd gradient = 2.0 * x;
    const Eigen::VectorXd expected = x - 0.01 * gradient;
    ASSERT_TRUE(stepper.step(x, gradient, 10.0, 0.01));
    EXPECT_NEAR((x - expected).norm(), 0.0, 1e-12);
    EXPECT_EQ(stepper.pairCount(), 0u);
}

TEST(RgminStepTest, OverflowingFiniteStepLeavesXUntouched)
{
    gpr::optim::RgminStep stepper;
    Eigen::VectorXd x(1);
    // 1.7e308 and 1e308 are finite, and their sum is not.
    x << 1.7e308;
    const Eigen::VectorXd offered = x;
    Eigen::VectorXd slope(1);
    slope << -1.0e308;
    EXPECT_FALSE(stepper.step(x, slope, 0.0, 1.0));
    EXPECT_EQ(std::memcmp(x.data(), offered.data(),
                          sizeof(double) * static_cast<std::size_t>(x.size())),
              0);
    EXPECT_EQ(stepper.pairCount(), 0u);
}
