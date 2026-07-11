// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Smoke test: gpr_dimer_config_t defaults expose every uncertainty
// mode and PSIS / INLA-Delta switch the C-API surface promises. This
// is not a full FFI integration test (no real PET-MAD model is loaded
// here -- that would require the metatomic backend), but it pins:
//   - the version is in sync with meson.build's project() block
//   - the defaults helper writes to every documented field with the
//     promised values (production-safe MAP / no-gate, opt-in PSIS /
//     delta toggles)
//   - the gpr_uncertainty_mode_t enum has the LAPLACE_SLICE = 5 entry
//     that the rebuild added and that the C++ enum now defines
//
// Mirrors the eOn / Python ctypes consumer pattern: callers always
// initialise via gpr_dimer_config_defaults() then mutate fields,
// never zero-init manually. Fields added at the end of the struct are
// ABI-compatible only when the caller follows that pattern.

#include <gtest/gtest.h>

#include "gpr/capi/gpr_optim_c.h"
#include "gpr/neb/GPNEB.h"

namespace {

TEST(CapiUqDispatch, VersionMatchesMesonProjectVersion)
{
    int major = 0, minor = 0, patch = 0;
    gpr_version_components(&major, &minor, &patch);
    // Bumped to 0.3.0 with the LAPLACE_SLICE / PSIS / INLA-Delta FFI
    // surface; downstream callers querying gpr_version_components()
    // can gate on minor >= 3 to know GPR_UQ_LAPLACE_SLICE +
    // use_delta_method are wired.
    EXPECT_EQ(major, 0);
    EXPECT_EQ(minor, 3);
    EXPECT_EQ(patch, 0);
    EXPECT_STREQ(gpr_version(), "0.3.0");
}

TEST(CapiUqDispatch, DimerConfigDefaultsAreMapAndNoGate)
{
    const gpr_dimer_config_t c = gpr_dimer_config_defaults();
    EXPECT_EQ(c.uncertainty_mode, GPR_UQ_MAP);
    EXPECT_EQ(c.uncertainty_mode, 0);
    // Both gate thresholds default to 0.0 (gate off, MAP-equivalent).
    EXPECT_DOUBLE_EQ(c.variance_accept_tau, 0.0);
    EXPECT_DOUBLE_EQ(c.variance_accept_tau_relative, 0.0);
    // PSIS / INLA-Delta toggles default to off so LAPLACE_SLICE
    // (when selected explicitly) runs the doubling slice sampler --
    // the validated baseline. use_psis_deterministic defaults to
    // true but only fires when use_psis_laplace is also set, so
    // the default state is bit-identical to the slice path.
    EXPECT_EQ(c.use_psis_laplace, 0);
    EXPECT_EQ(c.use_psis_deterministic, 1);
    EXPECT_EQ(c.use_delta_method, 0);
    EXPECT_EQ(c.use_zbl_prior_mean, 0);
    EXPECT_EQ(c.report_level, 0);
}

TEST(CapiUqDispatch, ModelConfigDefaultsDisableZblPriorMean)
{
    const gpr_model_config_t c = gpr_model_config_defaults();
    EXPECT_EQ(c.use_zbl_prior_mean, 0);
}

TEST(CapiUqDispatch, DimerConfigDefaultsUseFixedEmdTrust)
{
    const gpr_dimer_config_t c = gpr_dimer_config_defaults();
    EXPECT_EQ(c.es_use_adaptive_threshold, 0);
    EXPECT_DOUBLE_EQ(c.es_threshold, 1.2);
    EXPECT_DOUBLE_EQ(c.es_adaptive_A, 1.3);
    EXPECT_DOUBLE_EQ(c.es_adaptive_floor, 0.25);
    EXPECT_DOUBLE_EQ(c.es_t_min, 0.15);
    EXPECT_DOUBLE_EQ(c.es_delta_explore, 0.35);
    EXPECT_EQ(c.es_half_life, 50);
}

TEST(CapiUqDispatch, UncertaintyModeEnumIncludesLaplaceSlice)
{
    // Pin the enum values: callers depend on the integer encoding to
    // pass via gpr_dimer_config_t.uncertainty_mode (a plain int).
    EXPECT_EQ(static_cast<int>(GPR_UQ_MAP), 0);
    EXPECT_EQ(static_cast<int>(GPR_UQ_BMA), 1);
    EXPECT_EQ(static_cast<int>(GPR_UQ_LAPLACE), 2);
    EXPECT_EQ(static_cast<int>(GPR_UQ_EB), 3);
    EXPECT_EQ(static_cast<int>(GPR_UQ_SVGD), 4);
    EXPECT_EQ(static_cast<int>(GPR_UQ_LAPLACE_SLICE), 5);
}

TEST(CapiUqDispatch, NebConfigDefaultsUseAdaptiveEmdTrust)
{
    const gpr_neb_config_t c = gpr_neb_config_defaults();
    EXPECT_EQ(c.trust_metric, GPR_DIST_EMD);
    EXPECT_EQ(c.use_adaptive_trust, 1);
    EXPECT_DOUBLE_EQ(c.trust_radius, 0.5);
    EXPECT_DOUBLE_EQ(c.trust_adaptive_A, 1.3);
    EXPECT_DOUBLE_EQ(c.trust_adaptive_floor, 0.25);
    EXPECT_DOUBLE_EQ(c.trust_t_min, 0.15);
    EXPECT_DOUBLE_EQ(c.trust_delta_explore, 0.35);
    EXPECT_EQ(c.trust_half_life, 50);
    EXPECT_DOUBLE_EQ(c.trust_ratio_at_limit, 0.4);
    EXPECT_EQ(c.scalapack_block_size, 0);
    EXPECT_EQ(c.scalapack_nprow, 0);
    EXPECT_EQ(c.use_zbl_prior_mean, 0);
}

TEST(CapiUqDispatch, NebConfigDefaultCiActivationMatchesNativeConfig)
{
    const gpr_neb_config_t c = gpr_neb_config_defaults();
    const gpr::neb::GPNEBConfig native;
    EXPECT_DOUBLE_EQ(c.ci_activation_tol, native.ci_activation_tol);
    EXPECT_EQ(c.max_inner_iter_gp, native.max_inner_iter_gp);
}

}  // namespace
