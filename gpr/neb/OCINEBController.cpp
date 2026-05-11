// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "OCINEBController.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iostream>

#include "NEBOraclePotential.h"
#include "gpr/AtomicDimer.h"

namespace gpr {
namespace neb {

namespace {

/// Build a flat-row gpr::Coord (RowMajor, 1 x D) from an
/// Eigen::VectorXd.
gpr::Coord flatToCoord1xD(const Eigen::VectorXd& v)
{
    gpr::Coord c(1, v.size());
    for (Eigen::Index j = 0; j < v.size(); ++j) c(0, j) = v(j);
    return c;
}

/// NEB tangent at image i, normalised. Uses neighbour positions
/// directly (i+1 - i-1).
Eigen::VectorXd ciTangent(const NEBPath& path, int ci_idx)
{
    const int n = path.numImages();
    if (ci_idx <= 0 || ci_idx >= n - 1) {
        return Eigen::VectorXd::Zero(path.image(0).positions.size());
    }
    Eigen::VectorXd tau =
        path.image(ci_idx + 1).positions - path.image(ci_idx - 1).positions;
    const double n_tau = tau.norm();
    if (n_tau > 1e-12) tau /= n_tau;
    return tau;
}

/// Build a fresh ~gpr::InputParameters~ for a dimer instance:
///  - run the session's gp_setup callback to seed the GP-side
///    fields (kernel hyperparams, priors, prune knobs the GP uses)
///  - overlay the dimer-side defaults that gp_setup does not touch
///    (LBFGS rot/trans, T_dimer, dimer_sep, ...). Mirrors the gprd
///    binary's setUpProblemFromCon defaults (main.cpp:525-590).
gpr::InputParameters buildDimerParameters(
    const GPNEBConfig& neb_config, const OCINEBConfig& oci_config,
    gpr::AtomsConfiguration& tmp_atoms_config)
{
    gpr::InputParameters parameters;
    neb_config.gp_setup(parameters, tmp_atoms_config);

    parameters.dimer_sep.value = 0.01;
    parameters.method_rot.value = "LBFGS_alg";
    parameters.method_trans.value = "LBFGS_alg";
    parameters.param_trans.value[0] = 0.1;
    parameters.param_trans.value[1] = 0.05;
    parameters.T_dimer.value = neb_config.conv_tol;
    parameters.T_anglerot_init.value = 0.0873;
    parameters.T_anglerot_gp.value = 0.01;
    parameters.initrot_nogp.value = 0;
    parameters.num_iter_initrot.value = 6;
    parameters.num_iter_rot_gp.value = 10;
    parameters.divisor_T_dimer_gp.value = 10;
    parameters.disp_max.value = 0.5;
    parameters.ratio_at_limit.value = 0.666666666666667;
    parameters.num_bigiter.value = oci_config.dimer_max_phases;
    parameters.num_iter.value =
        std::max(oci_config.dimer_max_rot_iter,
                 oci_config.dimer_max_trans_iter);
    parameters.islarge_num_iter.value = 2;
    parameters.eval_image1.value = 0;
    parameters.load_file.value = "none";
    parameters.save_file.value = "none";
    parameters.debug_level.value = 0;
    parameters.report_level.value = 1;
    parameters.debug_output_dir.value = "output";
    parameters.debug_output_file_R.value = "position";
    parameters.debug_output_file_E.value = "energy";
    parameters.debug_output_file_G.value = "gradient";
    parameters.debug_output_file_extension.value = "dat";
    parameters.debug_offset_from_mid_point.value = 3.0;
    parameters.debug_dy.value = 0.1;
    parameters.debug_dz.value = 0.1;
    parameters.check_derivative.value = "false";
    parameters.i_dist.value = 0;
    parameters.i_run.value = 0;
    parameters.dist_sp.value[0] = 0.02;
    parameters.actdist_fro.value = 30.3;
    parameters.es_threshold.value = 1.2;
    parameters.es_dist_metric.value = DistanceMetricType::EMD;
    parameters.fps_metric.value = DistanceMetricType::EMD;
    parameters.fps_history.value = 10;
    parameters.rot_opt.value = "lbfgs";
    parameters.use_prune.value = false;
    parameters.start_prune_at.value = 10;
    parameters.nprune_vals.value = 4;
    parameters.prune_threshold.value = 0.5;
    parameters.rotation_removal_projection_threshold.value = 50000;

    return parameters;
}

/// Run a short MMF (dimer) burst on the CI image and write its
/// translated coord back into ~path.image(ci_idx)~. Returns the
/// number of oracle calls the dimer made (excluding the pre-oracle
/// of the kick'd starting position which we count separately).
///
/// Mirrors the eOn ~OCINEBController::run~ pattern: small kick
/// along path tangent, dimer rotates + translates uphill,
/// converged-mode is cached on the controller across calls.
int runMmfBurst(NEBPath& path, int ci_idx, NEBOracle& oracle,
                const GPNEBConfig& neb_config,
                const OCINEBConfig& oci_config,
                ActiveLearningSession& session,
                Eigen::VectorXd& cached_mode,
                bool& positive_curvature_detected)
{
    positive_curvature_detected = false;

    // Initial dimer axis: caller override -> cached mode (warm
    // start from previous burst) -> path tangent at ci_idx.
    Eigen::VectorXd init_orient_vec;
    if (oci_config.initial_orient.size() > 0) {
        init_orient_vec = oci_config.initial_orient;
    } else if (cached_mode.size() > 0) {
        init_orient_vec = cached_mode;
    } else {
        init_orient_vec = ciTangent(path, ci_idx);
    }
    if (init_orient_vec.size() == 0) return 0;
    gpr::Coord init_orient = flatToCoord1xD(init_orient_vec);

    // Kick the CI position by oci_config.perturb_along_tangent
    // (along the current axis). Saves the pre-kick coord so the
    // controller can revert on PositiveCurvature.
    Eigen::VectorXd pre_kick = path.image(ci_idx).positions;
    Eigen::VectorXd ci_pos = pre_kick;
    if (oci_config.perturb_along_tangent != 0.0) {
        ci_pos += oci_config.perturb_along_tangent * init_orient_vec;
    }
    auto [e_seed, g_seed] = oracle(ci_pos);
    session.appendObservation(ci_pos, e_seed, g_seed);
    int oracle_calls = 1;

    gpr::Observation middle_point;
    middle_point.R = flatToCoord1xD(ci_pos);
    middle_point.E.resize(1, 1);
    middle_point.E(0, 0) = e_seed;
    middle_point.G = flatToCoord1xD(g_seed);

    // init_observations: the session's training_obs gives the
    // dimer a warm GP. The dimer's setHyperparameters/
    // optimizeGPRModel inside execute() will refit on this set.
    gpr::Observation init_observations = session.training_obs;

    // Build dimer params from session gp_setup + dimer-side
    // defaults.
    gpr::AtomsConfiguration tmp_atoms_config;
    gpr::InputParameters parameters =
        buildDimerParameters(neb_config, oci_config, tmp_atoms_config);

    atmd::AtomicDimer dimer;
    dimer.initialize(parameters, init_observations, middle_point,
                     init_orient, session.atoms_config);

    pot::PotentialWrapper potential = makePotentialWrapperFromOracle(oracle);
    dimer.execute(potential);
    oracle_calls += static_cast<int>(dimer.getTotalForceCalls());

    // Harvest dimer state.
    Eigen::VectorXd dimer_final_pos = dimer.getFinalCoordOfMidPoint();
    if (dimer_final_pos.size() == 0) return oracle_calls;
    const double dimer_curvature = dimer.getFinalCurvature();

    // PositiveCurvature backoff: the dimer says the CI image sat
    // at a minimum (not a saddle). Revert the CI position to the
    // pre-kick value; do NOT cache the mode.
    if (dimer_curvature > 0.0) {
        positive_curvature_detected = true;
        path.image(ci_idx).positions = pre_kick;
        return oracle_calls;
    }

    // Cache the converged mode for next burst.
    gpr::Coord orient_final_coord = dimer.getFinalOrientation();
    if (orient_final_coord.size() > 0) {
        cached_mode.resize(orient_final_coord.cols());
        for (Eigen::Index j = 0; j < orient_final_coord.cols(); ++j) {
            cached_mode(j) = orient_final_coord(0, j);
        }
    }

    // Oracle the dimer's translated coord for an absolute energy +
    // gradient (the dimer's getFinalEnergy is zero-level-shifted),
    // then write into the CI image. This is the *feedback step*
    // that the old one-shot post-NEB controller was missing.
    auto [e_final, g_final] = oracle(dimer_final_pos);
    oracle_calls += 1;
    session.appendObservation(dimer_final_pos, e_final, g_final);
    path.image(ci_idx).positions = dimer_final_pos;
    path.image(ci_idx).energy = e_final;
    path.image(ci_idx).gradient = g_final;
    path.image(ci_idx).evaluated = true;

    return oracle_calls;
}

}  // namespace

OCINEBResult runOCINEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                       const Eigen::VectorXd& final_state, int n_images,
                       const GPNEBConfig& neb_config,
                       const OCINEBConfig& oci_config,
                       ActiveLearningSession& session)
{
    OCINEBResult result;

    if (!oci_config.use_mmf || !neb_config.gp_setup) {
        // Bare NEB path. Session still threaded through so the
        // caller can inspect training_obs.
        result.neb_result = gpNEB(oracle, initial, final_state, n_images,
                                  neb_config, &session);
        result.barrier_energy = result.neb_result.barrier_energy;
        if (result.neb_result.path) {
            result.ci_final_position =
                result.neb_result.path
                    ->image(result.neb_result.max_energy_image)
                    .positions;
        }
        return result;
    }

    // Per-outer-iter MMF hook. Fires only every
    // oci_config.mmf_stride iters once ci_active and only after
    // ci_stability_count consecutive iters with the same CI index.
    int mmf_oracle_calls_total = 0;
    Eigen::VectorXd cached_mode;
    int previous_ci_idx = -1;
    int ci_stability_counter = 0;

    GPNEBConfig neb_cfg_with_hook = neb_config;
    neb_cfg_with_hook.outer_iter_hook =
        [&oracle, &neb_config, &oci_config, &mmf_oracle_calls_total,
         &cached_mode, &previous_ci_idx, &ci_stability_counter](
            NEBPath& path, int ci_image_idx, int outer_iter,
            ActiveLearningSession& session_in, bool& converged) {
            // Stability tracking: how many consecutive iters has the
            // CI marker stayed on the same image?
            if (ci_image_idx == previous_ci_idx) {
                ++ci_stability_counter;
            } else {
                ci_stability_counter = 0;
                previous_ci_idx = ci_image_idx;
                cached_mode.resize(0);  // CI moved, invalidate mode
            }

            // Trigger conditions: CI has been stable for at least
            // ci_stability_count iters AND we're on an mmf_stride
            // boundary (so we don't fire every iter).
            if (ci_stability_counter < oci_config.ci_stability_count) return;
            if (oci_config.mmf_stride > 1 &&
                (outer_iter - oci_config.phase1_min_iter_hint) %
                        oci_config.mmf_stride !=
                    0) {
                return;
            }

            bool positive_curvature = false;
            int n_oracle = runMmfBurst(path, ci_image_idx, oracle, neb_config,
                                       oci_config, session_in, cached_mode,
                                       positive_curvature);
            mmf_oracle_calls_total += n_oracle;

            if (positive_curvature) {
                // PositiveCurvature: CI was at a minimum. Position
                // already restored inside runMmfBurst. Don't claim
                // convergence; let NEB continue.
                return;
            }

            // After the dimer has translated the CI image, ask the
            // oracle whether we're force-converged at that point.
            const double f_norm = path.image(ci_image_idx).gradient.norm();
            if (f_norm < neb_config.conv_tol) converged = true;
        };

    result.neb_result =
        gpNEB(oracle, initial, final_state, n_images, neb_cfg_with_hook,
              &session);
    result.barrier_energy = result.neb_result.barrier_energy;
    result.dimer_ran = (mmf_oracle_calls_total > 0);
    result.dimer_oracle_calls = mmf_oracle_calls_total;
    result.dimer_converged = result.neb_result.converged;

    if (result.neb_result.path) {
        result.ci_final_position =
            result.neb_result.path
                ->image(result.neb_result.max_energy_image)
                .positions;
    }

    return result;
}

}  // namespace neb
}  // namespace gpr
