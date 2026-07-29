// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

//
//  AtomicDimerInit.cpp
//  gpr_dimer
//
//  Created by Maxim Masterov on 16/12/2020.
//

#include <algorithm>
#include <cmath>
#include <limits>

#include "AtomicDimer.h"
#include "gpr/Enums.h"

namespace atmd {

void AtomicDimer::initialize(const gpr::InputParameters& parameters,
                             const gpr::Observation& init_observations,
                             const gpr::Observation& init_middle_point,
                             const gpr::Coord& init_orientation,
                             const gpr::AtomsConfiguration& init_atoms_config)
{
    phase_history_.clear();

    if (parameters.method_rot.value == "LBFGS_alg") method_rot = LBFGS_alg;
    if (parameters.method_trans.value == "LBFGS_alg") method_trans = LBFGS_alg;

    stop_citeria_dimer.force = parameters.T_dimer.value;
    stop_citeria_dimer.angle_rotation = parameters.T_anglerot_init.value;

    convergence_force_norm = static_cast<ConvergenceNormType>(
        parameters.convergence_force_norm.value);

    stop_citeria_gpr.angle_rotation = parameters.T_anglerot_gp.value;
    stop_citeria_gpr.force = parameters.T_dimer.value;
    divisor_stop_criteria_gpr = parameters.divisor_T_dimer_gp.value;
    // disp_max is declared and documented in the reference parameter set but
    // never read by its dimer, so the rail it describes has never run. The
    // bound stays available as max_displacement_from_data_ and defaults off;
    // it is not fed from the configuration.

    max_iter_init_rot.outer = parameters.num_iter_initrot.value;
    max_iter_init_rot.inner = parameters.num_iter.value;
    // The published stage is GP-inner/oracle-outer regardless of the nogp
    // flag: each outer iteration refits on the data, rotates on the GP,
    // then evaluates the ORACLE at the rotated image and adds that
    // observation, until the true rotational force converges. Zeroing the
    // stage on the nogp flag silently dropped the oracle-refined
    // orientation and the extra pre-phase observation the published runs
    // start from, and the first relaxation phase then walks the raw input
    // orientation (measured: phase-1 handback at force 12.6 against the
    // published 3.7 from identical inputs).

    max_iter_new_pairs.outer = parameters.num_bigiter.value;
    max_iter_new_pairs.inner = parameters.num_iter.value;

    max_iter_relax_rot.outer = 1;
    max_iter_relax_rot.inner = parameters.num_iter_rot_gp.value;

    if (parameters.islarge_num_iter.value == 1)
        assume_many_iterations = true;
    else
        assume_many_iterations = false;
    evaluate_image1_each_phase_ = parameters.eval_image1.value != 0;

    dimer_sep = parameters.dimer_sep.value;
    ratio_at_limit = parameters.ratio_at_limit.value;
    actdist_fro = parameters.actdist_fro.value;
    num_bigiter_initloc = parameters.num_bigiter_initloc.value;

    // ====================================================================== //
    // ====================================================================== //
    gpr::Coord atoms_coords;
    gpr::FieldMatrixIdx freezed_atoms;
    cell_dimensions[0] = gpr::vector3_reg(parameters.cell_dimensions.value[0],
                                          parameters.cell_dimensions.value[1],
                                          parameters.cell_dimensions.value[2]);
    cell_dimensions[1] = gpr::vector3_reg(parameters.cell_dimensions.value[3],
                                          parameters.cell_dimensions.value[4],
                                          parameters.cell_dimensions.value[5]);
    cell_dimensions[2] = gpr::vector3_reg(parameters.cell_dimensions.value[6],
                                          parameters.cell_dimensions.value[7],
                                          parameters.cell_dimensions.value[8]);

    orient_init = init_orientation;

    middle_point_init = init_middle_point;
    all_obs = init_observations;
    markObservedDataChanged();

    atoms_config = init_atoms_config;

    // Self-owned path: build the GP descriptor here. External-GP path
    // (~attachExternalGP~ was called before this): the caller has
    // already initialised the GP from their session, and re-running
    // ~initialize~ here would reset SCG/Cholesky scratch and the
    // hyperparameter state the caller has been accumulating across
    // outer iterations. Skip in that case.
    if (!uses_external_gp_) {
        if (gpr_model == nullptr) {
            owned_gpr_model_ =
                std::make_unique<gpr::GaussianProcessRegression>();
            gpr_model = owned_gpr_model_.get();
        }
        gpr_model->initialize(parameters, atoms_config);
        gpr_model->setModelProfile(self_owned_model_profile_);
        gpr_model->setUseZBLPriorMean(self_owned_use_zbl_prior_mean_);
    }

    transition_param.step_length = parameters.param_trans.value[0];
    transition_param.max_step_length = parameters.param_trans.value[1];
    transition_param.rotrem_thresh =
        parameters.rotation_removal_projection_threshold.value;

    early_params._dist_metric = parameters.es_dist_metric.value;
    early_params._threshold = parameters.es_threshold.value;

    // A midpoint inside the dimer finite-difference stencil diameter is
    // local re-sampling, not a distinct training geometry. If the configured
    // stencil is unusable, fall back to machine coordinate resolution.
    emd_dedup_threshold_ =
        std::isfinite(dimer_sep) && dimer_sep > 0.0
            ? 2.0 * dimer_sep
            : std::sqrt(std::numeric_limits<double>::epsilon());

    // The stencil diameter is also the finest PES structure the dimer's
    // sampling resolves: floor the kernel length scale there so the MAP
    // projection cannot keep a collapsed delta-comb fit whose relaxation
    // endpoints scatter into EMD-distinct probes every phase. Only the
    // self-owned GP takes the dimer's floor; an attached session GP
    // carries the chain-derived controls of its owner.
    if (!uses_external_gp_ && gpr_model != nullptr &&
        std::isfinite(dimer_sep) && dimer_sep > 0.0) {
        gpr_model->setLengthscaleFloor(emd_dedup_threshold_);
    }

    early_params._use_adaptive_threshold =
        parameters.es_use_adaptive_threshold.value;
    early_params._adaptive_A = parameters.es_adaptive_A.value;
    early_params._adaptive_floor = parameters.es_adaptive_floor.value;
    early_params._adaptive_t_min = parameters.es_t_min.value;
    early_params._adaptive_delta_explore = parameters.es_delta_explore.value;
    early_params._adaptive_half_life = parameters.es_half_life.value;

    debug_output_info.out_dir = parameters.debug_output_dir.value;
    debug_output_info.file_name_E = parameters.debug_output_file_E.value;
    debug_output_info.file_name_R = parameters.debug_output_file_R.value;
    debug_output_info.file_name_G = parameters.debug_output_file_G.value;
    debug_output_info.file_extension =
        parameters.debug_output_file_extension.value;
    debug_output_info.offset = parameters.debug_offset_from_mid_point.value;
    debug_output_info.dy = parameters.debug_dy.value;
    debug_output_info.dz = parameters.debug_dz.value;
    debug_level = parameters.debug_level.value;
    profile_phase_timing_ = parameters.profile_dimer_times.value;
}

} /* namespace atmd */
