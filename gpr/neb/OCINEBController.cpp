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

    // Build the dimer's parameters from the same gp_setup callback
    // the session used. We re-run it to get a fresh
    // gpr::InputParameters; atoms_config is the session's.
    gpr::InputParameters parameters;
    gpr::AtomsConfiguration tmp_atoms_config;  // discarded; session owns one
    neb_config.gp_setup(parameters, tmp_atoms_config);

    // Hand the dimer the same training data the NEB built up. The
    // dimer's setup() will combine this with its starting
    // middle_point.
    gpr::Observation init_observations = session.training_obs;

    // Middle point = CI image. Use the path's current oracle data
    // for E and G (the latched CI image was oracle'd at least once
    // during the NEB CI phase).
    gpr::Observation middle_point;
    middle_point.R = flatToCoord1xD(path.image(ci_idx).positions);
    middle_point.E.resize(1, 1);
    middle_point.E(0, 0) = path.image(ci_idx).energy;
    middle_point.G = flatToCoord1xD(path.image(ci_idx).gradient);

    // Initial dimer axis: caller override if supplied, otherwise the
    // path tangent at the CI image.
    Eigen::VectorXd init_orient_vec =
        (oci_config.initial_orient.size() > 0
             ? oci_config.initial_orient
             : ciTangent(path, ci_idx));
    if (init_orient_vec.size() == 0) return result;  // degenerate
    gpr::Coord init_orient = flatToCoord1xD(init_orient_vec);

    // Cap the dimer's outer iteration budget per controller config.
    // AtomicDimer reads max_iter_new_pairs / max_iter_init_rot /
    // max_iter_relax_rot from parameters; override here.
    parameters.outer_iterations_init_rot.value = oci_config.dimer_max_phases;
    parameters.inner_iterations_init_rot.value = oci_config.dimer_max_rot_iter;
    parameters.outer_iterations_new_pairs.value = oci_config.dimer_max_phases;
    parameters.inner_iterations_new_pairs.value =
        oci_config.dimer_max_trans_iter;
    parameters.outer_iterations_relax_rot.value =
        oci_config.dimer_max_phases;
    parameters.inner_iterations_relax_rot.value =
        oci_config.dimer_max_rot_iter;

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
    result.dimer_oracle_calls =
        static_cast<int>(dimer.getTotalForceCalls()) -
        static_cast<int>(dimer.getTotalGPRForceCalls());

    // Harvest: pull the final CI position + energy from the dimer.
    Eigen::VectorXd final_pos = dimer.getFinalCoordOfMidPoint();
    if (final_pos.size() > 0) {
        result.ci_final_position = final_pos;
    }
    const double final_E = dimer.getFinalEnergy();

    // Update the reported barrier from the dimer's final energy
    // (more accurate than the GP-predicted one).
    const double endpoint_min = std::min(path.image(0).energy,
                                         path.image(path.numImages() - 1).energy);
    result.barrier_energy = final_E - endpoint_min;

    // Update the session's training_obs from the dimer's final
    // observation set. The dimer keeps its accumulated samples in
    // its all_obs accessors.
    session.training_obs.R = dimer.getMidPointCoordForAllObservationPointsRef();
    session.training_obs.E = dimer.getEnergyForAllObservationPointsRef();
    session.training_obs.G = dimer.getGradientForAllObservationPointsRef();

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
