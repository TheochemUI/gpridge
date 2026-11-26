// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// The per-thread request that gpr_minimize_request_max_inner_steps sets:
//  - a gpr_minimize call takes it when it starts, so it is not pending while
//    the call runs;
//  - a gpr_minimize call made from an oracle callback therefore does not
//    inherit the request of the call that is running it, and the outer call
//    keeps the request it took;
//  - a request made inside a callback applies to the next call after it, and
//    is still pending after the outer call returns when no call took it.

#include <gtest/gtest.h>

#include <functional>

#include "gpr/capi/gpr_optim_c.h"
#include "gpr/capi/minimize_request.hpp"

namespace {

using gpr::capi::detail::pending_minimize_request;
using gpr::capi::detail::take_minimize_request;

constexpr int kNone = -1;

struct Probe {
    long calls = 0;
    int pending_at_first_call = -2;
    std::function<void()> on_first_call;
};

void lj_oracle(int n_coords, const double* x, double* energy, double* gradient,
               void* user_data)
{
    auto* probe = static_cast<Probe*>(user_data);
    if (probe->calls++ == 0) {
        probe->pending_at_first_call = pending_minimize_request();
        if (probe->on_first_call) probe->on_first_call();
    }
    gpr_potential_lj(x, n_coords / 3, 1.0, 1.0, energy, gradient);
}

class MinimizeRequestTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        atoms_ = gpr_atoms_create_simple(2);
        ASSERT_NE(atoms_, nullptr);
        (void)take_minimize_request();
    }

    void TearDown() override
    {
        (void)take_minimize_request();
        gpr_atoms_destroy(atoms_);
    }

    // One outer cycle without initial perturbations: with a cap of one inner
    // step the surrogate never reaches the trust boundary or its own minimum,
    // so the only oracle call is the initial point; the default cap of 200
    // steps does reach one of them and measures again.
    int run(Probe& probe)
    {
        gpr_minimize_config_t config = gpr_minimize_config_defaults();
        config.verbose = 0;
        config.n_initial_perturb = 0;
        config.max_iter = 1;
        config.conv_tol = 1.0e-3;
        const double start[6] = {0.0, 0.0, 0.0, 1.4, 0.0, 0.0};
        double x[6];
        double e = 0.0;
        double g[6];
        int converged = 0;
        int n_calls = 0;
        const int status =
            gpr_minimize(lj_oracle, &probe, start, 6, atoms_, &config, x, &e, g,
                         &converged, &n_calls);
        EXPECT_EQ(status, GPR_SUCCESS);
        EXPECT_EQ(n_calls, probe.calls);
        return n_calls;
    }

    gpr_atoms_t atoms_ = nullptr;
};

TEST_F(MinimizeRequestTest, ACallTakesTheRequestWhenItStarts)
{
    Probe probe;
    ASSERT_EQ(gpr_minimize_request_max_inner_steps(1), GPR_SUCCESS);
    EXPECT_EQ(pending_minimize_request(), 1);
    EXPECT_EQ(run(probe), 1);
    EXPECT_EQ(probe.pending_at_first_call, kNone);
    EXPECT_EQ(pending_minimize_request(), kNone);
}

TEST_F(MinimizeRequestTest, NestedCallDoesNotInheritTheCallersRequest)
{
    Probe nested;
    Probe outer;
    int nested_calls = -1;
    outer.on_first_call = [&] { nested_calls = run(nested); };
    ASSERT_EQ(gpr_minimize_request_max_inner_steps(1), GPR_SUCCESS);
    // The outer call keeps the request it took: one inner step, one call.
    EXPECT_EQ(run(outer), 1);
    EXPECT_EQ(outer.pending_at_first_call, kNone);
    // The nested call asked for nothing, so it runs with the default cap.
    EXPECT_EQ(nested.pending_at_first_call, kNone);
    EXPECT_GT(nested_calls, 1);
    EXPECT_EQ(pending_minimize_request(), kNone);
}

TEST_F(MinimizeRequestTest, RequestMadeInACallbackReachesTheNestedCallAfterIt)
{
    Probe nested;
    Probe outer;
    int nested_calls = -1;
    outer.on_first_call = [&] {
        ASSERT_EQ(gpr_minimize_request_max_inner_steps(1), GPR_SUCCESS);
        EXPECT_EQ(pending_minimize_request(), 1);
        nested_calls = run(nested);
        // The nested call took it.
        EXPECT_EQ(pending_minimize_request(), kNone);
    };
    run(outer);
    EXPECT_EQ(nested.pending_at_first_call, kNone);
    EXPECT_EQ(nested_calls, 1);
    EXPECT_EQ(pending_minimize_request(), kNone);
}

TEST_F(MinimizeRequestTest, RequestMadeInACallbackSurvivesTheOuterReturn)
{
    Probe outer;
    outer.on_first_call = [&] {
        ASSERT_EQ(gpr_minimize_request_max_inner_steps(7), GPR_SUCCESS);
    };
    run(outer);
    EXPECT_EQ(pending_minimize_request(), 7);

    // The next call after the outer one takes it.
    Probe next;
    run(next);
    EXPECT_EQ(next.pending_at_first_call, kNone);
    EXPECT_EQ(pending_minimize_request(), kNone);
}

TEST_F(MinimizeRequestTest, RejectedRequestLeavesThePendingOneAlone)
{
    ASSERT_EQ(gpr_minimize_request_max_inner_steps(4), GPR_SUCCESS);
    EXPECT_EQ(gpr_minimize_request_max_inner_steps(0), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(pending_minimize_request(), 4);
}

}  // namespace
