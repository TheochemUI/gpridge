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
#include <numbers>
#include <stdexcept>

#include "AtomicDimer.h"
#include "gpr/Enums.h"
#include "gpr/auxiliary/MinImage.h"

namespace atmd {

namespace {

bool handedRowsMatchBandFactor(const gpr::GaussianProcessRegression& model,
                               const gpr::Observation& observations)
{
    if (observations.R.rows() <= 0 || observations.R.cols() <= 0 ||
        !observations.R.allFinite())
        return false;
    const auto& design = model.getRMatrix();
    const Eigen::Index rows = observations.R.rows();
    const Eigen::Index dimension = observations.R.cols();
    if (design.rows() != rows * (dimension + 1) ||
        design.cols() != dimension + 1)
        return false;
    if (!(design.block(0, 0, rows, dimension).array() == observations.R.array())
             .all())
        return false;
    return (design.col(dimension).head(rows).array() == 0.0).all();
}

}  // namespace

void AtomicDimer::initialize(const gpr::InputParameters& parameters,
                             const gpr::Observation& init_observations,
                             const gpr::Observation& init_middle_point,
                             const gpr::Coord& init_orientation,
                             const gpr::AtomsConfiguration& init_atoms_config)
{
    // A non-positive separation is not a dimer stencil. Initialization
    // refuses it instead of installing a machine-epsilon dedup width.
    if (!(std::isfinite(parameters.dimer_sep.value) &&
          parameters.dimer_sep.value > 0.0)) {
        throw std::invalid_argument("dimer_sep must be finite and positive");
    }
    const auto rotation_tolerance_in_range = [](const double value) {
        return std::isfinite(value) && value > 0.0 &&
               value < std::numbers::pi_v<double>;
    };
    if (!rotation_tolerance_in_range(parameters.T_anglerot_init.value) ||
        !rotation_tolerance_in_range(parameters.T_anglerot_gp.value)) {
        throw std::invalid_argument("rotation tolerance must lie in (0, pi)");
    }

    phase_history_.clear();
    higher_order_restart_ = false;
    index_search_directions_.resize(0, 0);
    last_certificate_hessian_.resize(0, 0);
    last_certificate_positions_.resize(0, 0);
    last_certificate_force_target_ = std::numeric_limits<double>::infinity();
    curvature_requires_full_refit_ = false;
#ifdef USE_RGMIN
    rgmin_trans_.forget();
#endif
    preserve_seed_kernel_ = false;

    if (parameters.method_rot.value == "LBFGS_alg") method_rot = LBFGS_alg;
    if (parameters.method_trans.value == "LBFGS_alg") method_trans = LBFGS_alg;

    stop_citeria_dimer.force = parameters.T_dimer.value;
    configured_force_criterion_ = parameters.T_dimer.value;
    stop_citeria_dimer.angle_rotation = parameters.T_anglerot_init.value;

    convergence_force_norm = static_cast<ConvergenceNormType>(
        parameters.convergence_force_norm.value);

    stop_citeria_gpr.angle_rotation = parameters.T_anglerot_gp.value;
    // The live surrogate force stop is surrogateForceTolerance: the current
    // oracle force divided by divisor_T_dimer_gp, and not below 0.1 * T_dimer.
    // A non-positive divisor uses that floor alone. stop_citeria_gpr.force is
    // not that stop.
    divisor_stop_criteria_gpr = parameters.divisor_T_dimer_gp.value;

    max_iter_init_rot.outer = parameters.num_iter_initrot.value;
    max_iter_init_rot.inner = parameters.num_iter.value;
    use_gpr_initial_rotations_ = parameters.initrot_nogp.value == 0;

    max_iter_new_pairs.outer = parameters.num_bigiter.value;
    max_iter_new_pairs.inner = parameters.num_iter.value;

    max_iter_relax_rot.outer = 1;
    max_iter_relax_rot.inner = parameters.num_iter_rot_gp.value;

    // A positive value assumes num_iter exceeds what accurate-surface
    // convergence needs, so a capped inner loop does not resume from the
    // current geometry. The canonical readcon default 2 and the C default 1
    // are both on.
    assume_many_iterations = parameters.islarge_num_iter.value > 0;
    evaluate_image1_each_phase_ = parameters.eval_image1.value != 0;

    dimer_sep = parameters.dimer_sep.value;
    ratio_at_limit = parameters.ratio_at_limit.value;
    actdist_fro = parameters.actdist_fro.value;
    num_bigiter_initloc = parameters.num_bigiter_initloc.value;
    num_bigiter_initparam = parameters.num_bigiter_initparam.value;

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
    refit_oracle_batch_.clear();
    N_obs_init = all_obs.R.rows();
    markObservedDataChanged();

    atoms_config = init_atoms_config;
    if (parameters.gp_nonperiodic.value) {
        std::fill(std::begin(atoms_config.cell), std::end(atoms_config.cell),
                  0.0);
    } else {
        gpr::geometry::copyMicLattice(atoms_config.cell,
                                      parameters.cell_dimensions.value);
    }

    // The oracle box stays parameters.cell_dimensions, including a 25 angstrom
    // vacuum box. copyMicLattice does not install that box on the GP cell, and
    // gp_nonperiodic zeros only the GP cell. Log the split; do not retarget
    // the oracle.
    {
        const auto oracle_component = [&](const int index) {
            return cell_dimensions[index / 3](index % 3);
        };
        bool cells_differ = false;
        for (int index = 0; index < 9; ++index) {
            if (atoms_config.cell[index] != oracle_component(index)) {
                cells_differ = true;
                break;
            }
        }
        if (cells_differ) {
            log_man << "Oracle cell and GP cell differ: oracle";
            for (int index = 0; index < 9; ++index)
                log_man << " " << oracle_component(index);
            log_man << "; GP";
            for (int index = 0; index < 9; ++index)
                log_man << " " << atoms_config.cell[index];
            log_man << ".\n";
        }
    }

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
        gpr_model->setUseFFPriorMean(self_owned_use_ff_prior_mean_);
    }

    transition_param.step_length = parameters.param_trans.value[0];
    transition_param.max_step_length = parameters.param_trans.value[1];
    transition_param.rotrem_thresh =
        parameters.rotation_removal_projection_threshold.value;

    early_params._dist_metric = parameters.es_dist_metric.value;
    early_params._threshold = parameters.es_threshold.value;
    // disp_max is the fixed midpoint displacement cap from the nearest
    // observation. A positive finite cap tightens the fixed trust threshold.
    // es_threshold keeps its own default; a non-positive disp_max leaves that
    // threshold unchanged. The adaptive schedule does not read this value.
    if (std::isfinite(parameters.disp_max.value) &&
        parameters.disp_max.value > 0.0) {
        if (std::isfinite(early_params._threshold)) {
            early_params._threshold =
                std::min(early_params._threshold, parameters.disp_max.value);
        } else {
            early_params._threshold = parameters.disp_max.value;
        }
    }

    // The midpoint dedup threshold is the dimer finite-difference stencil
    // diameter. Initialization refuses a non-positive separation, so this
    // width is not replaced by machine epsilon.
    emd_dedup_threshold_ = 2.0 * dimer_sep;

    // The stencil diameter is also the finest PES structure the dimer's
    // sampling resolves: floor the kernel length scale there so the MAP
    // projection cannot keep a collapsed delta-comb fit whose relaxation
    // endpoints scatter into EMD-distinct probes every phase. Only the
    // self-owned GP takes the dimer's floor; an attached session GP
    // carries the chain-derived controls of its owner.
    if (!uses_external_gp_ && gpr_model != nullptr) {
        gpr_model->setLengthscaleFloor(emd_dedup_threshold_);
    }
    if (uses_external_gp_ && gpr_model != nullptr) {
        const bool adopted = gpr_model->adoptBandPosteriorForDimer();
        // The attached factor and alpha stay. A first refit would rebuild
        // them. The handed rows are that factor's design.
        if (handedRowsMatchBandFactor(*gpr_model, all_obs) &&
            (adopted || gpr_model->hasReusableHssvdPosterior()))
            markGPRModelOptimizedForObservedData();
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
