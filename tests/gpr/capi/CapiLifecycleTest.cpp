// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Create/destroy matrix for the public C API. Not algorithm coverage:
// only that every documented construct pair can be called without
// crashing and that destroy(nullptr) is safe.

#include <gtest/gtest.h>

#include "gpr/capi/gpr_optim_c.h"

TEST(CapiLifecycle, AtomsCreateDestroySimple)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(3);
    ASSERT_NE(atoms, nullptr);
    gpr_atoms_destroy(atoms);
    gpr_atoms_destroy(nullptr);
}

TEST(CapiLifecycle, ModelCreateDestroyUninitialized)
{
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_destroy(model);
    gpr_model_destroy(nullptr);
}

TEST(CapiLifecycle, ModelInitThenDestroy)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

TEST(CapiLifecycle, RepeatedCreateDestroyNoCrash)
{
    for (int i = 0; i < 32; ++i) {
        gpr_atoms_t atoms = gpr_atoms_create_simple(4);
        ASSERT_NE(atoms, nullptr);
        gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
        ASSERT_NE(model, nullptr);
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }
}

TEST(CapiLifecycle, VersionCallable)
{
    ASSERT_NE(gpr_version(), nullptr);
    int major = -1, minor = -1, patch = -1;
    gpr_version_components(&major, &minor, &patch);
    EXPECT_GE(major, 0);
    EXPECT_GE(minor, 0);
    EXPECT_GE(patch, 0);
}
