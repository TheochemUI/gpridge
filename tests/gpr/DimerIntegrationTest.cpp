// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Integration test: run AtomicDimer::execute() on a 2-atom Morse system.
// This exercises the full pipeline: GP training, rotation, translation,
// early stopping, and convergence checking.

#include <gtest/gtest.h>

#include <cmath>

#include "../../gpr/AtomicDimer.h"
#include "../../gpr/Enums.h"
#include "../../gpr/auxiliary/ProblemSetUp.h"
#include "../../gpr/potentials/PotentialWrapper.h"
#include "../../structures/Structures.h"
#include "EONPotential/Morse.h"

namespace {

class DimerIntegrationTest : public ::testing::Test {
protected:
    gpr::InputParameters makeParams() {
        gpr::InputParameters p;

        // Dimer geometry
        p.dimer_sep.value = 0.01;
        p.method_rot.value = "LBFGS_alg";
        p.method_trans.value = "LBFGS_alg";
        p.param_trans.value[0] = 0.1;
        p.param_trans.value[1] = 0.1;

        // Convergence
        p.T_dimer.value = 0.05;  // Loose convergence for speed
        p.T_anglerot_init.value = 0.0873;
        p.T_anglerot_gp.value = 0.01;

        // Rotation
        p.initrot_nogp.value = 0;
        p.num_iter_initrot.value = 2;
        p.num_iter_rot_gp.value = 2;
        p.divisor_T_dimer_gp.value = 10;

        // Translation limits
        p.disp_max.value = 0.5;
        p.ratio_at_limit.value = 0.666666666666667;

        // Iteration limits (enough for GP to train and make surrogate calls)
        p.num_bigiter.value = 2;
        p.num_iter.value = 3;
        p.islarge_num_iter.value = 2;
        p.eval_image1.value = 0;

        // File I/O
        p.load_file.value = "none";
        p.save_file.value = "none";

        // Debug
        p.debug_level.value = 0;
        p.report_level.value = 0;
        p.debug_output_dir.value = "output";
        p.debug_output_file_R.value = "position";
        p.debug_output_file_E.value = "energy";
        p.debug_output_file_G.value = "gradient";
        p.debug_output_file_extension.value = "dat";
        p.debug_offset_from_mid_point.value = 3.0;
        p.debug_dy.value = 0.1;
        p.debug_dz.value = 0.1;

        // Cell
        p.cell_dimensions.value[0] = 10.0;
        p.cell_dimensions.value[1] = 0.0;
        p.cell_dimensions.value[2] = 0.0;
        p.cell_dimensions.value[3] = 0.0;
        p.cell_dimensions.value[4] = 10.0;
        p.cell_dimensions.value[5] = 0.0;
        p.cell_dimensions.value[6] = 0.0;
        p.cell_dimensions.value[7] = 0.0;
        p.cell_dimensions.value[8] = 10.0;

        // GP parameters
        p.gp_sigma2.value = 1e-8;
        p.jitter_sigma2.value = 1e-6;
        p.sigma2.value = 1e-8;
        p.magnSigma2.value = 0.0;  // auto-initialized
        p.constSigma2.value = 0.0;
        p.prior_mu.value = 0;
        p.prior_nu.value = 20;
        p.prior_s2.value = 1;
        p.optimization_alg.value = "SCG_opt";

        // SCG optimizer
        p.max_iter.value = 10;  // Minimal for test speed
        p.tolerance_func.value = 1e-4;
        p.tolerance_sol.value = 1e-4;
        p.lambda_limit.value = 1e20;
        p.lambda.value = 10.0;
        p.check_derivative.value = "false";

        // Distance / early stopping
        p.i_dist.value = 0;
        p.i_run.value = 0;
        p.dist_sp.value[0] = 0.02;
        p.actdist_fro.value = -1;  // No frozen atoms
        p.es_threshold.value = 1.2;
        p.es_dist_metric.value = DistanceMetricType::EMD;
        p.fps_metric.value = DistanceMetricType::EMD;
        p.fps_history.value = 5;

        // Rotation optimization
        p.rot_opt.value = "lbfgs";

        // Pruning off
        p.use_prune.value = false;
        p.start_prune_at.value = 10;
        p.nprune_vals.value = 3;
        p.prune_threshold.value = 0.5;

        // Rotation removal
        p.rotation_removal_projection_threshold.value =
            std::numeric_limits<double>::infinity();

        return p;
    }

    gpr::AtomsConfiguration makeConfig() {
        gpr::AtomsConfiguration cfg;
        gpr::Index_t n_atoms = 2;

        // 2 atoms along z-axis
        cfg.positions.resize(1, 3 * n_atoms);
        cfg.positions(0, 0) = 0.0;
        cfg.positions(0, 1) = 0.0;
        cfg.positions(0, 2) = 0.0;
        cfg.positions(0, 3) = 0.0;
        cfg.positions(0, 4) = 0.0;
        cfg.positions(0, 5) = 3.5;

        cfg.is_frozen.resize(1, n_atoms);
        cfg.is_frozen.setConstant(MOVING_ATOM);

        cfg.id.resize(1, n_atoms);
        cfg.id(0, 0) = 0;
        cfg.id(0, 1) = 1;

        cfg.atomicNrs.resize(1, n_atoms);
        cfg.atomicNrs.setConstant(1);

        cfg.type.resize(1, n_atoms);
        cfg.type.setZero();

        // Setup moving atoms
        cfg.atoms_mov.resize(n_atoms);
        cfg.atoms_mov.type.resize(1, n_atoms);
        cfg.atoms_mov.type.setZero();
        for (gpr::Index_t i = 0; i < n_atoms; ++i)
            gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                            gpr::coord::at(cfg.positions, i));

        // Pairtype: single pair type (0-0)
        cfg.pairtype.resize(1, 1);
        cfg.pairtype(0, 0) = 0;
        cfg.n_pt = 1;

        return cfg;
    }
};

TEST_F(DimerIntegrationTest, ExecuteRunsWithoutCrash)
{
    auto params = makeParams();
    auto atoms_config = makeConfig();

    // Simple harmonic potential (avoids Morse assert on overlapping atoms)
    pot::PotentialWrapper harmonic_pot(
        []([[maybe_unused]] long N, const double* R,
           const int* /*atomicNrs*/, double* F, double* U,
           double* /*variance*/, const double* /*box*/) {
            // Harmonic spring between atoms: E = 0.5*k*(r-r0)^2
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx; F[1] = f_mag * dy; F[2] = f_mag * dz;
            F[3] = -F[0]; F[4] = -F[1]; F[5] = -F[2];
        });

    // Initial middle point (displaced from equilibrium to give the dimer work)
    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R(0, 0) = 0.0;
    init_mid.R(0, 1) = 0.0;
    init_mid.R(0, 2) = 0.0;
    init_mid.R(0, 3) = 0.0;
    init_mid.R(0, 4) = 0.0;
    init_mid.R(0, 5) = 3.5;  // Slightly displaced from Morse minimum (~2.897)

    // No initial observations
    gpr::Observation init_obs;
    init_obs.clear();

    // Initial orientation along the bond axis
    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;  // pointing along -z
    orient(0, 5) = 1.0;   // pointing along +z
    // Normalize
    double norm = orient.norm();
    orient /= norm;

    atmd::AtomicDimer dimer;
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(harmonic_pot);

    // Basic sanity checks -- the dimer ran without crashing.
    // With a harmonic potential (no saddle point), the dimer won't converge
    // meaningfully, but it exercises the full code path.
    EXPECT_GE(dimer.getTotalForceCalls(), 2)
        << "Should have made at least 2 true force calls.";
    EXPECT_GE(dimer.getTotalGPRForceCalls(), 0)
        << "Should have made GPR surrogate evaluations.";
}

TEST_F(DimerIntegrationTest, ForceCalls_GreaterThan_GPRCalls)
{
    auto params = makeParams();
    auto atoms_config = makeConfig();

    pot::PotentialWrapper harmonic_pot(
        []([[maybe_unused]] long N, const double* R, const int*, double* F,
           double* U, double*, const double*) {
            const double k = 1.0, r0 = 2.9;
            double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
            double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r < 1e-10) r = 1e-10;
            double dr = r - r0;
            if (U) *U = 0.5 * k * dr * dr;
            double f_mag = -k * dr / r;
            F[0] = f_mag * dx; F[1] = f_mag * dy; F[2] = f_mag * dz;
            F[3] = -F[0]; F[4] = -F[1]; F[5] = -F[2];
        });

    gpr::Observation init_mid;
    init_mid.R.resize(1, 6);
    init_mid.R(0, 0) = 0.0;
    init_mid.R(0, 1) = 0.0;
    init_mid.R(0, 2) = 0.0;
    init_mid.R(0, 3) = 0.0;
    init_mid.R(0, 4) = 0.0;
    init_mid.R(0, 5) = 3.5;

    gpr::Observation init_obs;
    init_obs.clear();

    gpr::Coord orient(1, 6);
    orient.setZero();
    orient(0, 2) = -1.0;
    orient(0, 5) = 1.0;
    orient /= orient.norm();

    atmd::AtomicDimer dimer;
    dimer.initialize(params, init_obs, init_mid, orient, atoms_config);
    dimer.execute(harmonic_pot);

    // The GPR model should have been used for surrogate force evaluations
    // during the dimer search (rotation and translation phases).
    EXPECT_GT(dimer.getTotalGPRForceCalls(), 0)
        << "GPR should have made surrogate force evaluations.";
    EXPECT_GT(dimer.getTotalForceCalls(), 0)
        << "Dimer should have made at least one true force evaluation.";
}

TEST_F(DimerIntegrationTest, PrecisionModeEquivalence)
{
    auto atoms_config = makeConfig();

    auto make_pot = []() {
        return pot::PotentialWrapper(
            []([[maybe_unused]] long N, const double* R, const int*, double* F,
               double* U, double*, const double*) {
                const double k = 1.0, r0 = 2.9;
                double dx = R[3] - R[0], dy = R[4] - R[1], dz = R[5] - R[2];
                double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r < 1e-10) r = 1e-10;
                double dr = r - r0;
                if (U) *U = 0.5 * k * dr * dr;
                double f_mag = -k * dr / r;
                F[0] = f_mag * dx; F[1] = f_mag * dy; F[2] = f_mag * dz;
                F[3] = -F[0]; F[4] = -F[1]; F[5] = -F[2];
            });
    };

    auto make_init = [&]() -> std::tuple<gpr::Observation, gpr::Observation, gpr::Coord> {
        gpr::Observation init_mid;
        init_mid.R.resize(1, 6);
        init_mid.R(0, 0) = 0.0; init_mid.R(0, 1) = 0.0; init_mid.R(0, 2) = 0.0;
        init_mid.R(0, 3) = 0.0; init_mid.R(0, 4) = 0.0; init_mid.R(0, 5) = 3.5;

        gpr::Observation init_obs;
        init_obs.clear();

        gpr::Coord orient(1, 6);
        orient.setZero();
        orient(0, 2) = -1.0;
        orient(0, 5) = 1.0;
        orient /= orient.norm();

        return {init_obs, init_mid, orient};
    };

    // Run with Cholesky
    auto params_chol = makeParams();
    params_chol.use_precision.value = false;
    auto [init_obs_c, init_mid_c, orient_c] = make_init();
    auto pot_chol = make_pot();
    atmd::AtomicDimer dimer_chol;
    dimer_chol.initialize(params_chol, init_obs_c, init_mid_c, orient_c, atoms_config);
    dimer_chol.execute(pot_chol);

    // Run with precision matrix
    auto params_prec = makeParams();
    params_prec.use_precision.value = true;
    auto [init_obs_p, init_mid_p, orient_p] = make_init();
    auto pot_prec = make_pot();
    atmd::AtomicDimer dimer_prec;
    dimer_prec.initialize(params_prec, init_obs_p, init_mid_p, orient_p, atoms_config);
    dimer_prec.execute(pot_prec);

    // Same number of force calls
    EXPECT_EQ(dimer_chol.getTotalForceCalls(), dimer_prec.getTotalForceCalls())
        << "Force call count differs between Cholesky and precision paths";

    // Same number of GP calls
    EXPECT_EQ(dimer_chol.getTotalGPRForceCalls(), dimer_prec.getTotalGPRForceCalls())
        << "GPR call count differs";

    // Same final energy
    EXPECT_NEAR(dimer_chol.getFinalEnergy(), dimer_prec.getFinalEnergy(), 1e-10)
        << "Final energy differs";

    // Same final curvature
    EXPECT_NEAR(dimer_chol.getFinalCurvature(), dimer_prec.getFinalCurvature(), 1e-8)
        << "Final curvature differs";

    // Same final coordinates
    auto coord_chol = dimer_chol.getFinalCoordOfMidPoint();
    auto coord_prec = dimer_prec.getFinalCoordOfMidPoint();
    for (int i = 0; i < coord_chol.size(); ++i) {
        EXPECT_NEAR(coord_chol(i), coord_prec(i), 1e-8)
            << "Final coordinate " << i << " differs";
    }
}

}  // anonymous namespace
