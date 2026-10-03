// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Construct an rgpot-style PotentialWrapper through the C ABI without
// running a dimer or loading a heavy PES. The C callback is the
// documented stand-in for PotentialWrapper::from_rgpot.

#include <gtest/gtest.h>

#include "gpr/capi/gpr_optim_c.h"

namespace {

void constant_force_with_uncertainty(long n_atoms, const double* /*R*/,
                                     const int* /*atomic_nrs*/, double* F,
                                     double* energy, double* energy_noise_rms,
                                     double* force_noise_rms,
                                     const double* /*box*/, void* user_data)
{
    int* calls = static_cast<int*>(user_data);
    if (calls) ++(*calls);
    if (energy) *energy = 2.5;
    if (F) {
        for (long i = 0; i < 3 * n_atoms; ++i)
            F[i] = 1.5;
    }
    if (energy_noise_rms) *energy_noise_rms = 0.03;
    if (force_noise_rms) *force_noise_rms = 0.07;
}

}  // namespace

TEST(CapiPotential, FromForceWithUncertaintyConstructAndEval)
{
    int calls = 0;
    gpr_potential_t pot = gpr_potential_from_force_with_uncertainty(
        constant_force_with_uncertainty, &calls);
    ASSERT_NE(pot, nullptr);

    const long n_atoms = 2;
    const double R[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const int atomic_nrs[2] = {1, 1};
    const double box[9] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    double F[6] = {};
    double energy = 0.0;
    double energy_noise = -1.0;
    double force_noise = -1.0;

    ASSERT_EQ(gpr_potential_force_with_uncertainty(pot, n_atoms, R, atomic_nrs,
                                                   F, &energy, &energy_noise,
                                                   &force_noise, box),
              GPR_SUCCESS);
    EXPECT_EQ(calls, 1);
    EXPECT_DOUBLE_EQ(energy, 2.5);
    EXPECT_DOUBLE_EQ(energy_noise, 0.03);
    EXPECT_DOUBLE_EQ(force_noise, 0.07);
    for (double value: F) {
        EXPECT_DOUBLE_EQ(value, 1.5);
    }

    double legacy_variance = -1.0;
    ASSERT_EQ(gpr_potential_force(pot, n_atoms, R, atomic_nrs, F, &energy,
                                  &legacy_variance, box),
              GPR_SUCCESS);
    EXPECT_EQ(calls, 2);
    EXPECT_DOUBLE_EQ(legacy_variance, 0.03);

    gpr_potential_destroy(pot);
    gpr_potential_destroy(nullptr);
}

TEST(CapiPotential, NullCallbackReturnsNull)
{
    EXPECT_EQ(gpr_potential_from_force_with_uncertainty(nullptr, nullptr),
              nullptr);
    EXPECT_STREQ(gpr_last_error(), "null force-with-uncertainty callback");
}

TEST(CapiPotential, NullHandleRejected)
{
    const double R[3] = {0.0, 0.0, 0.0};
    const int z[1] = {1};
    const double box[9] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    double F[3] = {};
    double energy = 0.0;
    EXPECT_EQ(gpr_potential_force(nullptr, 1, R, z, F, &energy, nullptr, box),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_potential_force_with_uncertainty(nullptr, 1, R, z, F, &energy,
                                                   nullptr, nullptr, box),
              GPR_ERR_NULL_HANDLE);
}

TEST(CapiPotential, DimerSearchPotentialRejectsNullHandle)
{
    gpr_dimer_config_t config = gpr_dimer_config_defaults();
    double R[3] = {0.0, 0.0, 0.0};
    double orient[3] = {1.0, 0.0, 0.0};
    double E = 0.0;
    EXPECT_EQ(gpr_dimer_search_potential(nullptr, nullptr, R, orient, &config,
                                         nullptr, nullptr, nullptr, 0, R, &E,
                                         nullptr, nullptr, nullptr, nullptr),
              GPR_ERR_INVALID_ARG);
}

TEST(CapiPotential, NebSearchPotentialRejectsNullHandle)
{
    gpr_neb_config_t config = gpr_neb_config_defaults();
    double R[3] = {0.0, 0.0, 0.0};
    int z[1] = {1};
    double box[9] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    EXPECT_EQ(gpr_neb_search_potential(nullptr, z, box, R, R, 3, 1, &config),
              nullptr);
}
