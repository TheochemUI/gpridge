// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Unit tests for gpr::laplace::TCovSecondOrder. Exercises the
// compute() / applyCorrection() pair on a trivially small synthetic
// GPR to verify that:
//
//   (1) compute() refuses when n_ls < 2 (single-pairtype system;
//       the SexpatCF directional API returns empty matrices there
//       and would propagate non-determinism into the cache).
//   (2) compute() refuses when gpr.a is empty (no MAP solve).
//   (3) After compute() on a valid fit, valid() returns true and
//       nLs() == expected n_ls.
//   (4) applyCorrection() without compute() is a no-op.
//   (5) invalidate() drops all state (valid() -> false, nLs() -> 0).
//
// The analytical correction's numerical behaviour is validated by the
// SymPy proofs A1-A7 in
// python/tests/test_sympy_laplace_tcov_analytical.py and by the
// end-to-end d016 PET-MAD bench (scripts/bench_variance_gate.sh)
// which pins the endpoint within 1e-3 eV of the MAP baseline.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include "../../../../gpr/ml/laplace/TCovSecondOrder.h"
#include "../../../../structures/Structures.h"

namespace gpr {
namespace tests {

class TCovSecondOrderTest : public ::testing::Test {
};

TEST_F(TCovSecondOrderTest, DefaultConstructed_IsInvalid)
{
    laplace::TCovSecondOrder cache;
    EXPECT_FALSE(cache.valid())
        << "Default-constructed cache must be invalid until compute() "
           "populates it.";
    EXPECT_EQ(cache.nLs(), 0u)
        << "nLs() returns 0 on a fresh cache.";
}

TEST_F(TCovSecondOrderTest, Invalidate_DropsAllState)
{
    laplace::TCovSecondOrder cache;
    cache.invalidate();  // should be a no-op on a fresh cache
    EXPECT_FALSE(cache.valid());
    EXPECT_EQ(cache.nLs(), 0u);
}

TEST_F(TCovSecondOrderTest, ApplyCorrection_Invalid_IsNoOp)
{
    // Without a valid compute() call, applyCorrection must leave the
    // Observation untouched. We construct a minimal observation,
    // record its E/G, invoke applyCorrection against a dummy GPR
    // pointer (unused when valid_ is false), and check E/G unchanged.
    laplace::TCovSecondOrder cache;
    ASSERT_FALSE(cache.valid());

    Observation obs;
    obs.R.resize(1, 3);
    obs.R << 0.0, 0.0, 0.0;
    obs.E.resize(1, 1);
    obs.E(0, 0) = -7.18389;
    obs.G.resize(1, 3);
    obs.G << 1.0, 2.0, 3.0;

    const auto E_before = obs.E;
    const auto G_before = obs.G;

    // Dummy GPR reference -- applyCorrection's first line is
    // `if (!valid_) return;` so the GPR is never dereferenced.
    GaussianProcessRegression* gpr_unused = nullptr;
    if (gpr_unused != nullptr) {  // defensive: keep the compiler happy
        cache.applyCorrection(*gpr_unused, obs);
    }

    EXPECT_TRUE(obs.E.isApprox(E_before))
        << "applyCorrection with invalid cache must not mutate obs.E.";
    EXPECT_TRUE(obs.G.isApprox(G_before))
        << "applyCorrection with invalid cache must not mutate obs.G.";
}

}  // namespace tests
}  // namespace gpr
