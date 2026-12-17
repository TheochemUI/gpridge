// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Dimer searches through the C ABI on a two-atom bond whose energy has a
// maximum at a known length: the report carries the outcome, a failed
// evaluation is a rejected trial, and an oracle that never recovers comes
// back as GPR_ERR_ORACLE.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>

#include "gpr/capi/gpridge_c.h"

namespace {

constexpr double kBarrierLength = 3.0;

// E(r) = d^4 / 4 - d^2 / 2 with d = r - kBarrierLength: minima at d = +-1,
// a maximum (the saddle along the bond) at d = 0 with curvature -1.
struct BondState {
    long calls = 0;
    long fail_from = -1;   // first failing call, or -1
    long fail_until = -1;  // first call after the failures, or -1 for never
};

void bond_force(long n_atoms, const double* R, const int* /*atomic_nrs*/,
                double* F, double* energy, double* energy_noise_rms,
                double* force_noise_rms, const double* /*box*/, void* user_data)
{
    auto* state = static_cast<BondState*>(user_data);
    const long call = state->calls++;
    const double dx = R[3] - R[0];
    const double dy = R[4] - R[1];
    const double dz = R[5] - R[2];
    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    const double d = r - kBarrierLength;
    *energy = 0.25 * d * d * d * d - 0.5 * d * d;
    const double dE_dr = d * d * d - d;
    const double scale = -dE_dr / r;
    F[0] = -scale * dx;
    F[1] = -scale * dy;
    F[2] = -scale * dz;
    F[3] = scale * dx;
    F[4] = scale * dy;
    F[5] = scale * dz;
    for (long i = 6; i < 3 * n_atoms; ++i)
        F[i] = 0.0;
    if (energy_noise_rms) *energy_noise_rms = 0.0;
    if (force_noise_rms) *force_noise_rms = 0.0;
    if (state->fail_from >= 0 && call >= state->fail_from &&
        (state->fail_until < 0 || call < state->fail_until))
        *energy = std::numeric_limits<double>::quiet_NaN();
}

class CapiDimerSearch : public ::testing::Test {
protected:
    void SetUp() override
    {
        atoms = gpr_atoms_create_simple(2);
        ASSERT_NE(atoms, nullptr) << gpr_last_error();
        config = gpr_dimer_config_defaults();
        config.T_dimer = 1e-3;
        report.struct_size = sizeof(report);
    }
    void TearDown() override
    {
        gpr_atoms_destroy(atoms);
    }

    int run(BondState& state)
    {
        gpr_potential_t pot =
            gpr_potential_from_force_with_uncertainty(bond_force, &state);
        EXPECT_NE(pot, nullptr) << gpr_last_error();
        // Start 0.3 A past the maximum, oriented along the bond.
        const double R[6] = {0.0, 0.0, 0.0, 0.0, 0.0, kBarrierLength + 0.3};
        const double orient[6] = {0.0, 0.0, -std::sqrt(0.5),
                                  0.0, 0.0, std::sqrt(0.5)};
        const int status = gpr_dimer_search_report(
            pot, atoms, R, orient, &config, nullptr, nullptr, nullptr, 0,
            saddle, &energy, orientation, &report);
        gpr_potential_destroy(pot);
        return status;
    }

    double bondLength() const
    {
        const double dx = saddle[3] - saddle[0];
        const double dy = saddle[4] - saddle[1];
        const double dz = saddle[5] - saddle[2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    gpr_atoms_t atoms = nullptr;
    gpr_dimer_config_t config{};
    gpr_dimer_report_t report{};
    double saddle[6] = {};
    double orientation[6] = {};
    double energy = 0.0;
};

TEST_F(CapiDimerSearch, ConvergesToTheBondMaximum)
{
    BondState state;
    ASSERT_EQ(run(state), GPR_SUCCESS) << gpr_last_error();
    EXPECT_EQ(report.converged, 1);
    EXPECT_EQ(report.stop, GPR_DIMER_STOP_FORCE_CONVERGED);
    EXPECT_NEAR(bondLength(), kBarrierLength, 0.02);
    // E_saddle is relative to the zero level; the maximum is at E = 0, and
    // the start (d = 0.3) sits at 0.3^4 / 4 - 0.3^2 / 2 = -0.042975.
    EXPECT_NEAR(energy + report.energy_zero_level, 0.0, 1e-4);
    EXPECT_NEAR(report.energy_zero_level, -0.042975, 1e-6);
    EXPECT_LT(report.curvature, 0.0);
    EXPECT_LE(report.final_force_norm, config.T_dimer);
    EXPECT_EQ(report.certified, 1);
    EXPECT_GT(report.n_certificate_calls, 0);
    EXPECT_EQ(report.n_force_calls + report.n_certificate_calls, state.calls);
    EXPECT_GT(report.n_iterations, 0);
}

// One failed evaluation is a rejected trial: the search continues and still
// finds the maximum, having spent the failed call.
TEST_F(CapiDimerSearch, ARejectedTrialDoesNotEndTheSearch)
{
    BondState state;
    state.fail_from = 2;
    state.fail_until = 3;
    ASSERT_EQ(run(state), GPR_SUCCESS) << gpr_last_error();
    EXPECT_EQ(report.converged, 1);
    EXPECT_NEAR(bondLength(), kBarrierLength, 0.02);
    EXPECT_GE(state.calls, 3);
}

TEST_F(CapiDimerSearch, AnOracleThatNeverRecoversReturnsOracleError)
{
    BondState state;
    state.fail_from = 1;
    EXPECT_EQ(run(state), GPR_ERR_ORACLE);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_ORACLE);
    EXPECT_NE(std::string(gpr_last_error()).find("oracle"), std::string::npos)
        << gpr_last_error();
}

TEST_F(CapiDimerSearch, TheOracleBudgetStopsTheSearchUnconverged)
{
    BondState state;
    report.max_oracle_calls = 2;
    ASSERT_EQ(run(state), GPR_SUCCESS) << gpr_last_error();
    EXPECT_EQ(report.converged, 0);
    EXPECT_EQ(report.stop, GPR_DIMER_STOP_ORACLE_BUDGET);
    EXPECT_LE(state.calls, 2);
}

TEST_F(CapiDimerSearch, AShortReportStructIsRefused)
{
    BondState state;
    report.struct_size = sizeof(size_t);
    EXPECT_EQ(run(state), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(state.calls, 0);
}

// A user row selection through the C ABI (gpr_dimer_search_training).
struct RetainState {
    int calls = 0;
    int last_rows = 0;
    int last_coords = 0;
    int keep_newest = 0;  // 0 keeps every row
};

int retain_rows(int n_rows, int n_coords, const double* positions, int* keep,
                int* n_keep, void* user_data)
{
    auto* state = static_cast<RetainState*>(user_data);
    ++state->calls;
    state->last_rows = n_rows;
    state->last_coords = n_coords;
    for (int i = 0; i < n_rows * n_coords; ++i)
        if (!std::isfinite(positions[i])) return 1;
    const int first = state->keep_newest > 0 && n_rows > state->keep_newest
                          ? n_rows - state->keep_newest
                          : 0;
    *n_keep = 0;
    for (int i = first; i < n_rows; ++i)
        keep[(*n_keep)++] = i;
    return 0;
}

class CapiDimerTraining : public CapiDimerSearch {
protected:
    int runTraining(BondState& state, const gpr_training_config_t* training)
    {
        gpr_potential_t pot =
            gpr_potential_from_force_with_uncertainty(bond_force, &state);
        EXPECT_NE(pot, nullptr) << gpr_last_error();
        const double R[6] = {0.0, 0.0, 0.0, 0.0, 0.0, kBarrierLength + 0.3};
        const double orient[6] = {0.0, 0.0, -std::sqrt(0.5),
                                  0.0, 0.0, std::sqrt(0.5)};
        const int status = gpr_dimer_search_training(
            pot, atoms, R, orient, &config, training, nullptr, nullptr, nullptr,
            0, saddle, &energy, orientation, &report);
        gpr_potential_destroy(pot);
        return status;
    }
};

TEST_F(CapiDimerTraining, TheUserSelectionSeesEveryRowAndTheSearchConverges)
{
    BondState state;
    RetainState retain;
    gpr_training_config_t training = gpr_training_config_defaults();
    EXPECT_EQ(training.struct_size, sizeof(training));
    EXPECT_EQ(training.max_observations, 0);
    training.retain_rows = retain_rows;
    training.retain_user_data = &retain;
    ASSERT_EQ(runTraining(state, &training), GPR_SUCCESS) << gpr_last_error();
    EXPECT_EQ(report.converged, 1);
    EXPECT_NEAR(bondLength(), kBarrierLength, 0.02);
    EXPECT_GT(retain.calls, 0);
    EXPECT_EQ(retain.last_coords, 6);
    EXPECT_GT(retain.last_rows, 0);
}

TEST_F(CapiDimerTraining, KeepingOnlyTheNewestRowsStillConverges)
{
    BondState state;
    RetainState retain;
    retain.keep_newest = 3;
    gpr_training_config_t training = gpr_training_config_defaults();
    training.retain_rows = retain_rows;
    training.retain_user_data = &retain;
    ASSERT_EQ(runTraining(state, &training), GPR_SUCCESS) << gpr_last_error();
    EXPECT_EQ(report.converged, 1);
    EXPECT_NEAR(bondLength(), kBarrierLength, 0.02);
}

TEST_F(CapiDimerTraining, NullTrainingIsTheReportSearch)
{
    BondState state;
    ASSERT_EQ(runTraining(state, nullptr), GPR_SUCCESS) << gpr_last_error();
    EXPECT_EQ(report.converged, 1);
}

TEST_F(CapiDimerTraining, ANegativeBoundOrAShortStructIsRefused)
{
    BondState state;
    gpr_training_config_t training = gpr_training_config_defaults();
    training.max_observations = -1;
    EXPECT_EQ(runTraining(state, &training), GPR_ERR_INVALID_ARG);
    training = gpr_training_config_defaults();
    training.struct_size = sizeof(size_t);
    EXPECT_EQ(runTraining(state, &training), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(state.calls, 0);
}

// The direct evaluation reports a non-finite energy as an oracle error.
TEST(CapiPotentialFailure, NonFiniteEnergyIsAnOracleError)
{
    BondState state;
    state.fail_from = 0;
    gpr_potential_t pot =
        gpr_potential_from_force_with_uncertainty(bond_force, &state);
    ASSERT_NE(pot, nullptr);
    const double R[6] = {0, 0, 0, 0, 0, 3.2};
    const int z[2] = {1, 1};
    const double box[9] = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    double F[6];
    double e = 0.0;
    EXPECT_EQ(gpr_potential_force(pot, 2, R, z, F, &e, nullptr, box),
              GPR_ERR_ORACLE);
    state.fail_from = -1;
    EXPECT_EQ(gpr_potential_force(pot, 2, R, z, F, &e, nullptr, box),
              GPR_SUCCESS);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    gpr_potential_destroy(pot);
}

}  // namespace
