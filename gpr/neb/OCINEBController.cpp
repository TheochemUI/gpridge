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

/// Build a row-major (1, D) gpr::Coord from an Eigen::VectorXd.
gpr::Coord flatToCoord1xD(const Eigen::VectorXd& v)
{
    gpr::Coord c(1, v.size());
    for (Eigen::Index j = 0; j < v.size(); ++j) c(0, j) = v(j);
    return c;
}

Eigen::VectorXd coordToFlat(const gpr::Coord& c)
{
    Eigen::VectorXd v(c.cols());
    for (Eigen::Index j = 0; j < c.cols(); ++j) v(j) = c(0, j);
    return v;
}

/// Construct an InputParameters tuned for one MMF burst on a CI
/// image. Mirrors the gprd binary's setUpProblemFromCon defaults
/// (main.cpp:525-590) plus the burst-size overrides from the
/// controller config.
gpr::InputParameters buildDimerParameters(const GPNEBConfig& neb_config,
                                          const OCINEBConfig& oci_config,
                                          gpr::AtomsConfiguration& tmp)
{
    gpr::InputParameters parameters;
    neb_config.gp_setup(parameters, tmp);

    parameters.dimer_sep.value = 0.01;
    parameters.method_rot.value = "LBFGS_alg";
    parameters.method_trans.value = "LBFGS_alg";
    parameters.param_trans.value[0] = 0.1;
    parameters.param_trans.value[1] = 0.05;
    parameters.T_dimer.value = oci_config.force_tolerance;
    parameters.T_anglerot_init.value = 0.0873;
    parameters.T_anglerot_gp.value = 0.01;
    // OCINEB refinement: skip the initial-rotation phase. That
    // phase is designed for from-scratch saddle searches where
    // the initial dimer axis is just an educated guess; here the
    // axis is the path tangent (or cached mode), which is
    // already aligned with the reaction coordinate. Running
    // initial rotations from this seed can flip the mode into a
    // perpendicular direction and walk the dimer off the saddle.
    parameters.initrot_nogp.value = 1;
    parameters.num_iter_initrot.value = 0;
    parameters.num_iter_rot_gp.value = 10;
    parameters.divisor_T_dimer_gp.value = 10;
    // Tight translation cap for MMF bursts. The standalone dimer
    // uses disp_max = 0.5 A on a from-scratch saddle search; an
    // OCINEB burst is meant to *refine* a near-saddle CI image,
    // not start a new saddle search, so the cap shrinks by ~10x
    // to keep the dimer near the chain's CI position. Similarly
    // tighten actdist_fro (the "active distance for FRO" trigger
    // used by the early-stop gate) -- the standalone 30.3 lets
    // the dimer wander dozens of Angstroms; for OCINEB we cap at
    // 1 A so any rotation/translation that runs that far away
    // triggers an early stop.
    parameters.disp_max.value = 0.05;
    parameters.ratio_at_limit.value = 0.666666666666667;
    parameters.actdist_fro.value = 1.0;
    parameters.num_bigiter.value = oci_config.dimer_max_phases;
    parameters.num_iter.value = oci_config.dimer_max_inner_iter;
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
    // Early-stop threshold tightened too: the eOn standalone
    // dimer uses 1.2 (in EMD units) but OCINEB bursts should
    // stay tight on the CI image; 0.3 EMD ~ a localized refine.
    parameters.es_threshold.value = 0.3;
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

bool isRank0()
{
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        return rank == 0;
    }
#endif
    return true;
}

}  // namespace

OCINEBController::OCINEBController(OCINEBConfig cfg) : cfg_(std::move(cfg)) {}

void OCINEBController::initBaseline(double baseline_force)
{
    baseline_force_ = baseline_force;
    current_threshold_ = baseline_force_ * cfg_.trigger_factor;
}

bool OCINEBController::shouldTrigger(double convForce, bool ci_active,
                                     long climbingImage, long numImages) const
{
    if (!cfg_.use_mmf || !ci_active) return false;
    if (climbingImage <= 0 || climbingImage > numImages) return false;
    // eOn comparator: > not >=. So ciStabilityCounter has to
    // EXCEED ci_stability_count, not just match.
    if (ciStabilityCounter_ <= cfg_.ci_stability_count) return false;
    if (convForce <= cfg_.force_tolerance) return false;
    return (convForce < current_threshold_ ||
            convForce < cfg_.trigger_force);
}

void OCINEBController::updateStability(long climbingImage)
{
    if (climbingImage == previousClimbingImage_) {
        ++ciStabilityCounter_;
    } else {
        ciStabilityCounter_ = 0;
        previousClimbingImage_ = climbingImage;
        has_cached_mode_ = false;
    }
}

void OCINEBController::updateThresholdSuccess(double convForce,
                                              double newForce)
{
    current_threshold_ = newForce * (0.5 + 0.4 * (newForce / convForce));
    const double max_threshold = baseline_force_ * cfg_.trigger_factor;
    current_threshold_ = std::min(current_threshold_, max_threshold);
}

void OCINEBController::updateThresholdBackoff(double alignment)
{
    double alpha = std::max(0.0, std::min(1.0, alignment));
    double penalty_factor = 0.5 + 0.5 * alpha;
    current_threshold_ =
        baseline_force_ * cfg_.trigger_factor * penalty_factor;
    const double min_threshold = std::min(
        cfg_.force_tolerance * 2.0, baseline_force_ * cfg_.trigger_factor);
    current_threshold_ = std::max(current_threshold_, min_threshold);
}

MMFRunResult OCINEBController::run(NEBPath& path, int ci_image_idx,
                                   NEBOracle& oracle,
                                   const GPNEBConfig& neb_config,
                                   ActiveLearningSession& session)
{
    MMFRunResult result;

    // Save pre-MMF position so PositiveCurvature can restore it.
    Eigen::VectorXd savedPositions = path.image(ci_image_idx).positions;
    const double pre_force = path.image(ci_image_idx).gradient.size() > 0
                                 ? path.image(ci_image_idx).gradient.norm()
                                 : 0.0;

    // ---- Build initial mode (cached_mode_ -> path tangent) ----
    Eigen::VectorXd initialMode;
    if (cfg_.initial_orient.size() > 0) {
        initialMode = cfg_.initial_orient;
    } else if (has_cached_mode_ && cached_mode_.size() > 0) {
        initialMode = cached_mode_;
    } else {
        initialMode = path.tangentAt(ci_image_idx);
    }
    const double init_norm = initialMode.norm();
    if (init_norm < 1e-8) {
        result.status = MMFStatus::Skipped;
        result.newForce = pre_force;
        result.alignment = 0.0;
        return result;
    }
    initialMode /= init_norm;

    // ---- Kick CI position along the mode ----
    Eigen::VectorXd ci_pos = savedPositions;
    if (cfg_.perturb_along_tangent != 0.0) {
        ci_pos += cfg_.perturb_along_tangent * initialMode;
    }
    auto [e_seed, g_seed] = oracle(ci_pos);
    session.appendObservation(ci_pos, e_seed, g_seed);
    result.oracle_calls += 1;

    // ---- Construct dimer ----
    gpr::Observation middle_point;
    middle_point.R = flatToCoord1xD(ci_pos);
    middle_point.E.resize(1, 1);
    middle_point.E(0, 0) = e_seed;
    middle_point.G = flatToCoord1xD(g_seed);

    gpr::Observation init_observations = session.training_obs;
    gpr::Coord init_orient_coord = flatToCoord1xD(initialMode);

    gpr::AtomsConfiguration tmp;
    gpr::InputParameters parameters =
        buildDimerParameters(neb_config, cfg_, tmp);

    atmd::AtomicDimer dimer;
    dimer.initialize(parameters, init_observations, middle_point,
                     init_orient_coord, session.atoms_config);
    pot::PotentialWrapper potential = makePotentialWrapperFromOracle(oracle);
    dimer.execute(potential);

    result.oracle_calls += static_cast<int>(dimer.getTotalForceCalls());
    mmf_iterations_used_ += static_cast<long>(dimer.getIterations());

    // ---- Status decision (mirror eOn runDimer) ----
    const double eigenvalue = dimer.getFinalCurvature();
    Eigen::VectorXd dimer_final_pos = dimer.getFinalCoordOfMidPoint();
    gpr::Coord final_orient_coord = dimer.getFinalOrientation();
    const Eigen::VectorXd finalMode =
        final_orient_coord.cols() > 0
            ? coordToFlat(final_orient_coord).normalized()
            : Eigen::VectorXd();

    Eigen::VectorXd currentTangent = path.tangentAt(ci_image_idx).normalized();
    result.alignment =
        (finalMode.size() == currentTangent.size() && finalMode.size() > 0)
            ? std::abs(finalMode.dot(currentTangent))
            : 0.0;

    // Displacement-cap check: if the dimer walked further than
    // cfg_.max_burst_displacement from the pre-burst CI position,
    // it landed in a different basin (not a refinement of the
    // current saddle). Treat as Skipped + restore.
    const double burst_displacement =
        (dimer_final_pos.size() == savedPositions.size() &&
         dimer_final_pos.size() > 0)
            ? (dimer_final_pos - savedPositions).norm()
            : 0.0;
    const bool walked_too_far =
        (cfg_.max_burst_displacement > 0.0 &&
         burst_displacement > cfg_.max_burst_displacement);

    if (eigenvalue > 0.0) {
        // PositiveCurvature: CI was a minimum, not a saddle.
        // Restore the pre-MMF position; do NOT cache the mode.
        path.image(ci_image_idx).positions = savedPositions;
        path.image(ci_image_idx).evaluated = true;
        has_cached_mode_ = false;
        result.status = MMFStatus::PositiveCurvature;
        result.newForce = pre_force;
        if (isRank0()) {
            std::cout << "[ocineb] burst @ outer hook: PositiveCurvature "
                      << "(eig=" << eigenvalue << "), restored CI position"
                      << std::endl;
        }
    } else if (walked_too_far) {
        path.image(ci_image_idx).positions = savedPositions;
        path.image(ci_image_idx).evaluated = true;
        has_cached_mode_ = false;
        result.status = MMFStatus::Skipped;
        result.newForce = pre_force;
        if (isRank0()) {
            std::cout << "[ocineb] burst @ outer hook: walked too far ("
                      << burst_displacement << " > "
                      << cfg_.max_burst_displacement
                      << " A), restored CI position" << std::endl;
        }
    } else if (dimer.getIterations() >= static_cast<gpr::Index_t>(cfg_.max_steps)) {
        // Hit max iterations: keep the dimer's translated coord
        // (it MAY still be closer to the saddle than savedPos)
        // but don't trust the mode for the next burst.
        if (dimer_final_pos.size() > 0) {
            auto [e_final, g_final] = oracle(dimer_final_pos);
            result.oracle_calls += 1;
            session.appendObservation(dimer_final_pos, e_final, g_final);
            path.image(ci_image_idx).positions = dimer_final_pos;
            path.image(ci_image_idx).energy = e_final;
            path.image(ci_image_idx).gradient = g_final;
            path.image(ci_image_idx).evaluated = true;
            result.newForce = g_final.norm();
        } else {
            result.newForce = pre_force;
        }
        result.status = MMFStatus::MaxIterations;
    } else if (result.alignment < cfg_.angle_tol) {
        // Skipped: dimer converged but mode drifted outside tol.
        // Keep dimer's translated position too (may have helped
        // by accumulating samples near saddle), don't cache mode.
        if (dimer_final_pos.size() > 0) {
            auto [e_final, g_final] = oracle(dimer_final_pos);
            result.oracle_calls += 1;
            session.appendObservation(dimer_final_pos, e_final, g_final);
            path.image(ci_image_idx).positions = dimer_final_pos;
            path.image(ci_image_idx).energy = e_final;
            path.image(ci_image_idx).gradient = g_final;
            path.image(ci_image_idx).evaluated = true;
            result.newForce = g_final.norm();
        } else {
            result.newForce = pre_force;
        }
        result.status = MMFStatus::Skipped;
        has_cached_mode_ = false;
    } else {
        // Helped: cache the mode, oracle the translated coord
        // for the absolute energy (dimer's getFinalEnergy is
        // zero-level-shifted), write into CI image.
        cached_mode_ = finalMode;
        has_cached_mode_ = true;
        auto [e_final, g_final] = oracle(dimer_final_pos);
        result.oracle_calls += 1;
        session.appendObservation(dimer_final_pos, e_final, g_final);
        path.image(ci_image_idx).positions = dimer_final_pos;
        path.image(ci_image_idx).energy = e_final;
        path.image(ci_image_idx).gradient = g_final;
        path.image(ci_image_idx).evaluated = true;
        result.newForce = g_final.norm();
        result.status = MMFStatus::Helped;
    }

    if (isRank0()) {
        std::cout << "[ocineb] burst: status="
                  << static_cast<int>(result.status)
                  << " force " << pre_force << " -> " << result.newForce
                  << " alignment=" << result.alignment
                  << " threshold=" << current_threshold_
                  << " oracle+=" << result.oracle_calls << std::endl;
    }

    // ---- Adaptive threshold update ----
    const bool mmfHelped = (result.newForce < pre_force) &&
                           result.status != MMFStatus::PositiveCurvature;
    if (mmfHelped) {
        updateThresholdSuccess(pre_force, result.newForce);
    } else {
        updateThresholdBackoff(result.alignment);
    }

    // ---- Final convergence + reset-optimizer decision ----
    if (result.newForce < cfg_.force_tolerance) {
        result.convergedAfterMMF = true;
    }
    // Heuristic from eOn: if the chain moved more than
    // max_move * image_count, downstream QuickMin momentum is
    // stale. We don't have direct access to the optimizer state
    // here, but the next inner relaxation in gpNEB will reset
    // velocities at the start of each outer iter anyway, so this
    // flag is informational for the caller's logging.
    const double total_disp =
        (savedPositions - path.image(ci_image_idx).positions).norm();
    if (total_disp > 0.04 * path.numIntermediate()) {
        result.shouldResetOptimizer = true;
    }

    // Reset the stability counter so the next burst requires
    // another ci_stability_count consecutive iters.
    ciStabilityCounter_ = 0;

    // Restore the session GP's distributed-covariance cache before
    // returning to the NEB outer loop. AtomicDimer trained its own
    // internal ~gpr_model~ on ~all_obs~ (a copy of
    // ~session.training_obs~ at burst start plus the seed); that
    // factorisation overwrote the singleton ~ScalapackState~ cache
    // (cached_n = dimer training size, cached_L = dimer's
    // distributed L). Meanwhile ~session.gp~'s dense ~L~ is 0x0 by
    // design (~cholesky_distributed~ resizes it post-factorise) and
    // its ~R_matrix~ does not yet include the OCINEB-appended
    // observations. The next NEB outer iter starts with the
    // inner-GP relaxation (mean predict, uses ~a~ -- safe) and
    // then probes per-image posterior variance via
    // ~calculateVarianceDispatched~ -> ~calculateVariance~ ->
    // ~forward_solve_mat_colwise_squared_norm_distributed(this->L, ...)~.
    // That solve's recovery branch (cache invalid OR cached_n !=
    // m) tries to re-scatter the dense ~L~ into ScaLAPACK's
    // block-cyclic layout, sees ~this->L~ at 0x0, and Cpdgemr2d
    // walks off the rank-0 stack-allocated ~&dummy~ scratch
    // pointer -- segfault inside the distributed redistribution.
    // Rebuilding the session GP's full-data model here reassembles
    // R_matrix from the appended training_obs and calls
    // ~decomposeCovarianceMatrix~ -> ~cholesky_distributed~, which
    // repopulates the singleton cache pointing at ~session.gp~'s
    // factor at the new training size. The next outer iter's
    // hyperparameter refit (GPNEB.cpp setHyperparameters +
    // gp.optimize after the per-iter oracle eval) still runs as
    // usual; this call only restores cache + model state so that
    // the variance probe between burst and refit does not crash.
    session.refreshCovarianceCache();

    return result;
}

OCINEBResult runOCINEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                       const Eigen::VectorXd& final_state, int n_images,
                       const GPNEBConfig& neb_config,
                       const OCINEBConfig& oci_config_in,
                       ActiveLearningSession& session)
{
    OCINEBResult result;

    if (!oci_config_in.use_mmf || !neb_config.gp_setup) {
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

    // Wire force_tolerance to neb conv_tol if caller did not set
    // it. Mirrors eOn: force_tolerance is the NEB's convergence
    // criterion, NOT a separate MMF setting.
    OCINEBConfig oci_config = oci_config_in;
    if (oci_config.force_tolerance <= 0.0) {
        oci_config.force_tolerance = neb_config.conv_tol;
    }

    auto controller = std::make_shared<OCINEBController>(oci_config);
    int total_oracle_calls = 0;
    int bursts_fired = 0;

    GPNEBConfig neb_cfg_with_hook = neb_config;
    neb_cfg_with_hook.outer_iter_hook =
        [controller, &oracle, &neb_config, &total_oracle_calls,
         &bursts_fired](NEBPath& path, int ci_image_idx, int /*outer_iter*/,
                        ActiveLearningSession& sess, bool& converged) {
            // Compute conv_force = oracle force at CI image.
            const double conv_force =
                path.image(ci_image_idx).gradient.size() > 0
                    ? path.image(ci_image_idx).gradient.norm()
                    : std::numeric_limits<double>::infinity();

            // Track stability (mirrors eOn).
            controller->updateStability(static_cast<long>(ci_image_idx));

            // Seed adaptive threshold on the first valid call.
            if (!controller->baselineSet() &&
                std::isfinite(conv_force) && conv_force > 0.0) {
                controller->initBaseline(conv_force);
            }

            if (!controller->shouldTrigger(
                    conv_force, /*ci_active=*/true,
                    static_cast<long>(ci_image_idx),
                    static_cast<long>(path.numImages() - 2))) {
                return;
            }

            auto burst =
                controller->run(path, ci_image_idx, oracle, neb_config, sess);
            total_oracle_calls += burst.oracle_calls;
            ++bursts_fired;
            if (burst.convergedAfterMMF) converged = true;
        };

    result.neb_result =
        gpNEB(oracle, initial, final_state, n_images, neb_cfg_with_hook,
              &session);
    result.barrier_energy = result.neb_result.barrier_energy;
    result.dimer_ran = (bursts_fired > 0);
    result.dimer_oracle_calls = total_oracle_calls;
    result.mmf_bursts = bursts_fired;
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
