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
/// Eigen::VectorXd. AtomicDimer's initialize() expects
/// (n_observations, D) shaped Coords; for a single observation we
/// emit a 1xD row.
gpr::Coord flatToCoord1xD(const Eigen::VectorXd& v)
{
    gpr::Coord c(1, v.size());
    for (Eigen::Index j = 0; j < v.size(); ++j) c(0, j) = v(j);
    return c;
}

/// NEB tangent at image i, normalised. Uses neighbour positions
/// directly (i+1 - i-1); simpler than the energy-weighted improved
/// tangent we use inside computeNEBForces because we only need an
/// initial dimer axis seed, not a force computation.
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

}  // namespace

OCINEBResult runOCINEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                       const Eigen::VectorXd& final_state, int n_images,
                       const GPNEBConfig& neb_config,
                       const OCINEBConfig& oci_config,
                       ActiveLearningSession& session)
{
    OCINEBResult result;

    // Phase 1+2: NEB explore + climb. Session carries the GP and
    // training_obs out the other side.
    result.neb_result = gpNEB(oracle, initial, final_state, n_images,
                              neb_config, &session);
    result.barrier_energy = result.neb_result.barrier_energy;
    if (result.neb_result.path) {
        result.ci_final_position =
            result.neb_result.path
                ->image(result.neb_result.max_energy_image)
                .positions;
    }

    // Bail-out: dimer phase off, or NEB already converged.
    if (!oci_config.use_mmf || result.neb_result.converged) {
        return result;
    }
    if (!neb_config.gp_setup) {
        return result;  // no way to build the dimer's parameters
    }
    if (!result.neb_result.path) return result;

    NEBPath& path = *result.neb_result.path;
    const int ci_idx = path.highestEnergyImageIndex();
    if (!(ci_idx > 0 && ci_idx < path.numImages() - 1)) return result;

    // Build the dimer's parameters. The session's gp_setup callback
    // only seeds the GP-side fields; the dimer also needs its own
    // method / threshold / iteration knobs that the NEB does not use.
    // Mirror the gprd binary's setUpProblemFromCon defaults
    // (main.cpp:525-590).
    gpr::InputParameters parameters;
    gpr::AtomsConfiguration tmp_atoms_config;  // discarded; session owns one
    neb_config.gp_setup(parameters, tmp_atoms_config);

    parameters.dimer_sep.value = 0.01;
    parameters.method_rot.value = "LBFGS_alg";
    parameters.method_trans.value = "LBFGS_alg";
    parameters.param_trans.value[0] = 0.1;
    parameters.param_trans.value[1] = 0.05;
    parameters.T_dimer.value = neb_config.conv_tol;       // saddle force tol
    parameters.T_anglerot_init.value = 0.0873;             // ~5 deg
    parameters.T_anglerot_gp.value = 0.01;
    parameters.initrot_nogp.value = 0;                     // USE GP for init rot
    parameters.num_iter_initrot.value = 6;
    parameters.num_iter_rot_gp.value = 10;
    parameters.divisor_T_dimer_gp.value = 10;
    parameters.disp_max.value = 0.5;
    parameters.ratio_at_limit.value = 0.666666666666667;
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

    // Hand the dimer the same training data the NEB built up. The
    // dimer's setup() will combine this with its starting
    // middle_point.
    gpr::Observation init_observations = session.training_obs;

    // Initial dimer axis: caller override if supplied, otherwise the
    // path tangent at the CI image.
    Eigen::VectorXd init_orient_vec =
        (oci_config.initial_orient.size() > 0
             ? oci_config.initial_orient
             : ciTangent(path, ci_idx));
    if (init_orient_vec.size() == 0) return result;  // degenerate
    gpr::Coord init_orient = flatToCoord1xD(init_orient_vec);

    // Middle point = CI image *perturbed by perturb_along_tangent
    // along the path tangent*. Without the perturbation the dimer
    // starts at the chain's GP+oracle joint fixed point where the
    // GP gradient is essentially zero, so the rotation phase finds
    // no useful negative-curvature direction and translation
    // produces zero net displacement. A small kick along tangent
    // gives the dimer a non-zero gradient to mode-follow, which
    // is what lets it find the true saddle as it accumulates
    // oracle samples near the kick'd position.
    Eigen::VectorXd ci_pos = path.image(ci_idx).positions;
    if (oci_config.perturb_along_tangent != 0.0) {
        ci_pos += oci_config.perturb_along_tangent * init_orient_vec;
    }
    // Oracle the (possibly-perturbed) position so middle_point.E
    // and .G are properly sized and filled before the dimer's
    // ELSE branch in evaluateAccurateEnergyAndForceAtMidPoint
    // (AtomicDimer.cpp:969) reads them as middle_point_init.
    auto [e_seed, g_seed] = oracle(ci_pos);
    result.dimer_oracle_calls += 1;
    session.appendObservation(ci_pos, e_seed, g_seed);
    gpr::Observation middle_point;
    middle_point.R = flatToCoord1xD(ci_pos);
    middle_point.E.resize(1, 1);
    middle_point.E(0, 0) = e_seed;
    middle_point.G = flatToCoord1xD(g_seed);

    // Cap the dimer's outer-iteration budget. AtomicDimer reads
    // num_bigiter (outer cap) and num_iter (inner cap) from
    // parameters; the controller's dimer_max_phases maps to outer,
    // dimer_max_rot_iter / dimer_max_trans_iter share the inner cap
    // (we take the larger).
    parameters.num_bigiter.value = oci_config.dimer_max_phases;
    parameters.num_iter.value =
        std::max(oci_config.dimer_max_rot_iter,
                 oci_config.dimer_max_trans_iter);

    atmd::AtomicDimer dimer;
    dimer.initialize(parameters, init_observations, middle_point, init_orient,
                     session.atoms_config);

    // Adapt the NEB oracle into a PotentialWrapper for the dimer.
    pot::PotentialWrapper potential = makePotentialWrapperFromOracle(oracle);

    int log_rank = 0;
#ifdef GPR_HAVE_MPI
    {
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) MPI_Comm_rank(MPI_COMM_WORLD, &log_rank);
    }
#endif
    if (log_rank == 0) {
        std::cout << "[ocineb] starting dimer at CI image " << ci_idx
                  << " with " << init_observations.R.rows()
                  << " pre-seeded observations" << std::endl;
    }

    dimer.execute(potential);

    result.dimer_ran = true;
    result.dimer_converged = dimer.getConverged();
    // getTotalForceCalls is the general-potential (oracle) count;
    // that IS the oracle-call count we want to report.
    result.dimer_oracle_calls =
        static_cast<int>(dimer.getTotalForceCalls());

    // Harvest: pull the final CI position from the dimer. The
    // dimer's getFinalEnergy() returns a zero-level-shifted value
    // (AtomicDimer.cpp:963 subtracts E_zero_level when its
    // middle_point_init.E was non-empty, which our seeding makes
    // it). To report an absolute barrier, oracle the dimer's
    // final coordinate one more time and use that energy directly.
    Eigen::VectorXd final_pos = dimer.getFinalCoordOfMidPoint();
    double final_E = 0.0;
    if (final_pos.size() > 0) {
        result.ci_final_position = final_pos;
        auto [e_final, g_final] = oracle(final_pos);
        final_E = e_final;
        result.dimer_oracle_calls += 1;
        // Append this oracle observation to the session too so a
        // subsequent NEB/Dimer cycle picks it up.
        session.appendObservation(final_pos, e_final, g_final);
    } else {
        // Degenerate: fall back to NEB-reported barrier.
        result.barrier_energy = result.neb_result.barrier_energy;
        return result;
    }

    const double endpoint_min = std::min(path.image(0).energy,
                                         path.image(path.numImages() - 1).energy);
    result.barrier_energy = final_E - endpoint_min;

    // Do NOT copy dimer.all_obs back into session.training_obs:
    // the dimer keeps a zero-level-shifted energy scale internally
    // (E_zero_level subtraction in evaluateAccurateEnergyAndForce
    // AtMidPoint), so its energies are not absolute. The dimer's
    // final-coord oracle call above is the absolute-energy point
    // that we appended to session.training_obs explicitly.

    if (log_rank == 0) {
        std::cout << "[ocineb] dimer done: converged="
                  << (result.dimer_converged ? "yes" : "no")
                  << " barrier=" << result.barrier_energy
                  << " oracle_calls(dimer)=" << result.dimer_oracle_calls
                  << " ntrain=" << session.training_obs.R.rows() << std::endl;
    }

    return result;
}

}  // namespace neb
}  // namespace gpr
