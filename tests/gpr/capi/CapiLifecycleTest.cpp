// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Create/destroy matrix for the public C API. Not algorithm coverage:
// only that every documented construct pair can be called without
// crashing and that destroy(nullptr) is safe.

#include <gtest/gtest.h>

#include <string>

#include "gpr/capi/gpr_optim_c.h"

TEST(CapiLifecycle, AtomsCreateDestroySimple)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(3);
    ASSERT_NE(atoms, nullptr);
    gpr_atoms_destroy(atoms);
    gpr_atoms_destroy(nullptr);
}

// atom_types is a dense index (0, 1, ...); the pairtype enumeration is dense
// over [0, max_type]. Atomic numbers there would build a (Z+1)^2 pairtype
// matrix and silently degenerate the kernel to a constant, so they must be
// refused rather than accepted.
TEST(CapiLifecycle, AtomsRejectAtomicNumbersAsTypes)
{
    const int atomic_numbers[3] = {1, 1, 78};  // H, H, Pt
    gpr_atoms_config_t cfg = gpr_atoms_config_defaults();
    cfg.n_atoms_total = 3;
    cfg.atom_types = atomic_numbers;

    EXPECT_EQ(gpr_atoms_create(&cfg), nullptr);
    EXPECT_NE(std::string(gpr_last_error()).find("atomic_nrs"),
              std::string::npos)
        << "error should point the caller at the atomic_nrs field, got: "
        << gpr_last_error();
}

TEST(CapiLifecycle, AtomsRejectNegativeTypes)
{
    const int bad_types[2] = {0, -1};
    gpr_atoms_config_t cfg = gpr_atoms_config_defaults();
    cfg.n_atoms_total = 2;
    cfg.atom_types = bad_types;

    EXPECT_EQ(gpr_atoms_create(&cfg), nullptr);
}

// The documented dense form still works: n atoms may carry indices 0..n-1.
TEST(CapiLifecycle, AtomsAcceptDenseTypeIndices)
{
    const int dense_types[3] = {0, 1, 1};
    gpr_atoms_config_t cfg = gpr_atoms_config_defaults();
    cfg.n_atoms_total = 3;
    cfg.atom_types = dense_types;

    gpr_atoms_t atoms = gpr_atoms_create(&cfg);
    ASSERT_NE(atoms, nullptr);
    EXPECT_EQ(gpr_atoms_n_pairtypes(atoms), 3);  // (0,0) (0,1) (1,1)
    gpr_atoms_destroy(atoms);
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

TEST(CapiLifecycle, ModelInitRejectsUnimplementedOptimizer)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;

    // The default selects the one optimizer the C API exposes.
    EXPECT_EQ(config.optim_alg, GPR_OPT_SCG);
    EXPECT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

    // GPR_OPT_FACTORIZED names no optimizer the library implements. It has to
    // be refused rather than quietly resolved to SCG.
    config.optim_alg = GPR_OPT_FACTORIZED;
    EXPECT_EQ(gpr_model_init(model, &config, atoms), GPR_ERR_INVALID_ARG);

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
