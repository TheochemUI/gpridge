// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Minimized inputs from the C API and readcon frame fuzzers.
// Each case is a crash on the unfixed library: an int coordinate count
// that overflows, a second destroy, a call through a destroyed model,
// or a .con frame whose atom pointer does not match its count.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>

#include "gpr/capi/gpr_optim_c.h"

#ifdef USE_READCON
#include "managers/io/ReadConLoader.h"
#include "readcon-core.h"
#endif

extern "C" void gpr_fuzz_regression_zero_force(long, const double*, const int*,
                                               double* forces, double* energy,
                                               double*, const double*, void*)
{
    if (energy) *energy = 0.0;
    if (forces) forces[0] = 0.0;
}

extern "C" void gpr_fuzz_regression_zero_oracle(int n_coords,
                                                const double* positions,
                                                double* energy,
                                                double* gradient, void*)
{
    if (!positions || !energy || !gradient) return;
    *energy = 0.0;
    for (int i = 0; i < n_coords; ++i)
        gradient[i] = 0.0;
}

extern "C" void gpr_fuzz_regression_nan_force(long, const double*, const int*,
                                              double* forces, double* energy,
                                              double*, const double*, void*)
{
    if (energy) *energy = std::numeric_limits<double>::quiet_NaN();
    if (forces) forces[0] = 0.0;
}

namespace {

constexpr int kUnrepresentableAtoms = std::numeric_limits<int>::max() / 3 + 1;

}  // namespace

TEST(CapiFuzzRegression, AtomsRejectUnrepresentableCoordinateCount)
{
    gpr_atoms_config_t config = gpr_atoms_config_defaults();
    config.n_atoms_total = kUnrepresentableAtoms;
    double coordinate = 0.0;
    config.positions = &coordinate;

    EXPECT_EQ(gpr_atoms_create(&config), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_SIZE_LIMIT);
}

TEST(CapiFuzzRegression, LjRejectsUnrepresentableAtomCount)
{
    double coordinate = 0.0;
    double energy = 0.0;
    double gradient = 0.0;

    EXPECT_EQ(gpr_potential_lj(&coordinate, kUnrepresentableAtoms, 1.0, 1.0,
                               &energy, &gradient),
              GPR_ERR_SIZE_LIMIT);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_SIZE_LIMIT);
}

TEST(CapiFuzzRegression, DoubleDestroyAtomsIsAnError)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);

    gpr_atoms_destroy(atoms);
    gpr_atoms_destroy(atoms);

    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(gpr_last_error()[0], '\0');
}

TEST(CapiFuzzRegression, DestroyNullClearsStaleStatus)
{
    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);

    gpr_atoms_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);

    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    gpr_model_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);

    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    gpr_potential_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);

    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    gpr_neb_result_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);

    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    gpr_bq_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
}

TEST(CapiFuzzRegression, DestroyLiveHandleClearsStaleStatus)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    gpr_atoms_destroy(atoms);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);

    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    gpr_model_destroy(model);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);

    gpr_potential_t potential =
        gpr_potential_from_force(gpr_fuzz_regression_zero_force, nullptr);
    ASSERT_NE(potential, nullptr);
    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    gpr_potential_destroy(potential);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);

    gpr_bq_t bq = gpr_bq_create(nullptr);
    ASSERT_NE(bq, nullptr);
    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    gpr_bq_destroy(bq);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
}

TEST(CapiFuzzRegression, DestroyLiveNebClearsStatusAndRetiresHandle)
{
    const double initial[6] = {0.0, 0.0, 0.0, 1.2, 0.0, 0.0};
    const double final_state[6] = {0.0, 0.0, 0.0, 1.4, 0.0, 0.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_STANDARD;
    gpr_neb_t result = gpr_neb_search(gpr_fuzz_regression_zero_oracle, nullptr,
                                      initial, final_state, 6, 1, &config);
    ASSERT_NE(result, nullptr) << gpr_last_error();

    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    gpr_neb_result_destroy(result);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    EXPECT_STREQ(gpr_last_error(), "");

    EXPECT_EQ(gpr_neb_result_n_images(result), 0);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_NULL_HANDLE);
}

TEST(CapiFuzzRegression, DoubleDestroyModelIsAnError)
{
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);

    gpr_model_destroy(model);
    gpr_model_destroy(model);

    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
}

TEST(CapiFuzzRegression, DoubleDestroyPotentialIsAnError)
{
    gpr_potential_t potential =
        gpr_potential_from_force(gpr_fuzz_regression_zero_force, nullptr);
    ASSERT_NE(potential, nullptr);

    gpr_potential_destroy(potential);
    gpr_potential_destroy(potential);

    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
}

TEST(CapiFuzzRegression, OracleErrorDoesNotMaskDoubleDestroy)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(1);
    ASSERT_NE(atoms, nullptr);
    gpr_potential_t potential =
        gpr_potential_from_force(gpr_fuzz_regression_nan_force, nullptr);
    ASSERT_NE(potential, nullptr);

    const double positions[3] = {};
    const int atomic_nrs[1] = {1};
    const double box[9] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    double forces[3] = {};
    double energy = 0.0;
    ASSERT_EQ(gpr_potential_force(potential, 1, positions, atomic_nrs, forces,
                                  &energy, nullptr, box),
              GPR_ERR_ORACLE);

    gpr_atoms_destroy(atoms);
    ASSERT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    gpr_atoms_destroy(atoms);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(gpr_last_error()[0], '\0');

    gpr_potential_destroy(potential);
}

TEST(CapiFuzzRegression, OracleErrorDoesNotMaskUnrelatedDeadHandle)
{
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_destroy(model);

    gpr_potential_t potential =
        gpr_potential_from_force(gpr_fuzz_regression_nan_force, nullptr);
    ASSERT_NE(potential, nullptr);
    const double positions[3] = {};
    const int atomic_nrs[1] = {1};
    const double box[9] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    double forces[3] = {};
    double energy = 0.0;
    ASSERT_EQ(gpr_potential_force(potential, 1, positions, atomic_nrs, forces,
                                  &energy, nullptr, box),
              GPR_ERR_ORACLE);

    gpr_model_destroy(model);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(gpr_last_error()[0], '\0');

    gpr_potential_destroy(potential);
}

TEST(CapiFuzzRegression, PredictAfterDestroyIsAnError)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(1);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

    gpr_model_destroy(model);
    double query[3] = {0.1, 0.2, 0.3};
    double energy = 0.0;
    double gradient[3] = {};

    EXPECT_EQ(gpr_model_predict(model, query, &energy, gradient, 3),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_atoms_n_moving(atoms), 1);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_NULL_HANDLE);

    gpr_atoms_destroy(atoms);
    EXPECT_EQ(gpr_atoms_n_moving(atoms), 0);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_NULL_HANDLE);
}

TEST(CapiFuzzRegression, AccessorsClearNullAndPreserveLiveErrorState)
{
    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    EXPECT_EQ(gpr_atoms_n_moving(nullptr), 0);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    EXPECT_STREQ(gpr_last_error(), "");

    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_NE(gpr_last_status(), GPR_SUCCESS);
    EXPECT_EQ(gpr_bq_dimension(nullptr), 0);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    EXPECT_STREQ(gpr_last_error(), "");

    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_bq_t bq = gpr_bq_create(nullptr);
    ASSERT_NE(bq, nullptr);

    (void)gpr_model_init(nullptr, nullptr, nullptr);
    ASSERT_EQ(gpr_last_status(), GPR_ERR_NULL_HANDLE);
    const std::string expected_error = gpr_last_error();
    ASSERT_FALSE(expected_error.empty());

    EXPECT_EQ(gpr_model_type(model), GPR_MODEL_GP);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_NULL_HANDLE);
    EXPECT_STREQ(gpr_last_error(), expected_error.c_str());

    EXPECT_EQ(gpr_atoms_n_moving(atoms), 2);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_NULL_HANDLE);
    EXPECT_STREQ(gpr_last_error(), expected_error.c_str());

    EXPECT_GE(gpr_bq_dimension(bq), 1);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_NULL_HANDLE);
    EXPECT_STREQ(gpr_last_error(), expected_error.c_str());

    (void)gpr_training_product_configured();
    EXPECT_EQ(gpr_last_status(), GPR_ERR_NULL_HANDLE);
    EXPECT_STREQ(gpr_last_error(), expected_error.c_str());

    gpr_bq_destroy(bq);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

TEST(CapiFuzzRegression, DestroyCleanupPreservesOracleErrorAcrossAllHandleTypes)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_bq_t bq = gpr_bq_create(nullptr);
    ASSERT_NE(bq, nullptr);

    const double initial[6] = {0.0, 0.0, 0.0, 1.2, 0.0, 0.0};
    const double final_state[6] = {0.0, 0.0, 0.0, 1.4, 0.0, 0.0};
    gpr_neb_config_t neb_config = gpr_neb_config_defaults();
    neb_config.mode = GPR_NEB_STANDARD;
    gpr_neb_t neb = gpr_neb_search(gpr_fuzz_regression_zero_oracle, nullptr,
                                   initial, final_state, 6, 1, &neb_config);
    ASSERT_NE(neb, nullptr) << gpr_last_error();

    gpr_potential_t failing_pot =
        gpr_potential_from_force(gpr_fuzz_regression_nan_force, nullptr);
    ASSERT_NE(failing_pot, nullptr);

    const double positions[3] = {0.0, 0.0, 0.0};
    const int atomic_nrs[1] = {1};
    const double box[9] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    double forces[3] = {};
    double energy = 0.0;
    ASSERT_EQ(gpr_potential_force(failing_pot, 1, positions, atomic_nrs, forces,
                                  &energy, nullptr, box),
              GPR_ERR_ORACLE);
    ASSERT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    const std::string oracle_error = gpr_last_error();
    ASSERT_FALSE(oracle_error.empty());

    gpr_atoms_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    gpr_atoms_destroy(atoms);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    gpr_model_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    gpr_model_destroy(model);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    gpr_bq_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    gpr_bq_destroy(bq);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    EXPECT_EQ(gpr_neb_result_n_images(neb), 3);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    gpr_neb_result_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    gpr_neb_result_destroy(neb);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    gpr_potential_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    gpr_potential_destroy(failing_pot);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_STREQ(gpr_last_error(), oracle_error.c_str());

    EXPECT_EQ(gpr_set_linalg_threads(1), GPR_SUCCESS);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    EXPECT_STREQ(gpr_last_error(), "");
}

TEST(CapiFuzzRegression, NestedGpNebCleanupRestoresInvalidArgument)
{
    const double initial[3] = {0.0, 0.0, 0.0};
    const double final_state[3] = {0.1, 0.0, 0.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_GP_OIE;
    config.rff_features = -2;

    EXPECT_EQ(gpr_neb_search(gpr_fuzz_regression_zero_oracle, nullptr, initial,
                             final_state, 3, 1, &config),
              nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("rff feature"),
              std::string::npos);
}

TEST(CapiFuzzRegression, NestedPotentialGpNebCleanupRestoresInvalidArgument)
{
    const double initial[3] = {0.0, 0.0, 0.0};
    const double final_state[3] = {0.1, 0.0, 0.0};
    const int atomic_nrs[1] = {1};
    const double box[9] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_GP_OIE;
    config.rff_features = -2;
    gpr_potential_t potential =
        gpr_potential_from_force(gpr_fuzz_regression_zero_force, nullptr);
    ASSERT_NE(potential, nullptr);

    EXPECT_EQ(gpr_neb_search_potential(potential, atomic_nrs, box, initial,
                                       final_state, 3, 1, &config),
              nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("rff feature"),
              std::string::npos);
    gpr_potential_destroy(potential);
}

TEST(CapiFuzzRegression, GpNebRejectsExtremeCoordinateCounts)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    const double initial[6] = {0.0, 0.0, 0.0, 1.2, 0.0, 0.0};
    const double final_state[6] = {0.0, 0.0, 0.0, 1.4, 0.0, 0.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_GP_OIE;

    EXPECT_EQ(gpr_neb_search_gp(gpr_fuzz_regression_zero_oracle, nullptr, atoms,
                                nullptr, initial, final_state,
                                std::numeric_limits<int>::max(), 3, &config),
              nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_neb_search_gp(gpr_fuzz_regression_zero_oracle, nullptr, atoms,
                                nullptr, initial, final_state,
                                std::numeric_limits<int>::min(), 3, &config),
              nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);

    gpr_atoms_destroy(atoms);
}

#ifdef USE_READCON
TEST(CapiFuzzRegression, ReadConRejectsNullAtomPointer)
{
    readcon::CFrame frame{};
    frame.num_atoms = 1;
    frame.atoms = nullptr;
    frame.cell[0] = frame.cell[1] = frame.cell[2] = 10.0;
    frame.angles[0] = frame.angles[1] = frame.angles[2] = 90.0;
    gpr::AtomsConfiguration atoms;
    gpr::Coord positions;
    gpr::InputParameters parameters;

    EXPECT_THROW(gpr::io::loadAtomsConfigurationFromFrame(
                     frame, atoms, positions, parameters),
                 std::invalid_argument);
}

TEST(CapiFuzzRegression, ReadConRejectsUnrepresentableAtomCount)
{
    readcon::CFrame frame{};
    frame.num_atoms =
        static_cast<uintptr_t>(std::numeric_limits<int>::max() / 3 + 1);
    frame.atoms = nullptr;
    frame.cell[0] = frame.cell[1] = frame.cell[2] = 10.0;
    frame.angles[0] = frame.angles[1] = frame.angles[2] = 90.0;
    gpr::AtomsConfiguration atoms;
    gpr::Coord positions;
    gpr::InputParameters parameters;

    EXPECT_THROW(gpr::io::loadAtomsConfigurationFromFrame(
                     frame, atoms, positions, parameters),
                 std::invalid_argument);
}

TEST(CapiFuzzRegression, ReadConRejectsOutOfRangeAtomFields)
{
    readcon::CFrame frame{};
    frame.num_atoms = 1;
    readcon::CAtom atom{};
    atom.x = atom.y = atom.z = 0.0;
    atom.mass = 1.0;
    atom.atomic_number =
        static_cast<uint64_t>(std::numeric_limits<gpr::Index_t>::max()) + 1ULL;
    atom.atom_id = 0;
    frame.atoms = &atom;
    frame.cell[0] = frame.cell[1] = frame.cell[2] = 10.0;
    frame.angles[0] = frame.angles[1] = frame.angles[2] = 90.0;
    gpr::AtomsConfiguration atoms;
    gpr::Coord positions;
    gpr::InputParameters parameters;

    EXPECT_THROW(gpr::io::loadAtomsConfigurationFromFrame(
                     frame, atoms, positions, parameters),
                 std::invalid_argument);

    atom.atomic_number = 1;
    atom.atom_id =
        static_cast<uint64_t>(std::numeric_limits<gpr::Index_t>::max()) + 1ULL;
    EXPECT_THROW(gpr::io::loadAtomsConfigurationFromFrame(
                     frame, atoms, positions, parameters),
                 std::invalid_argument);
}
#endif
