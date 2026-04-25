// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * GPR.cpp
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimer.h"

#include <cmath>
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <limits>

#include "../managers/io/FileManager.h"
#include "Enums.h"
#include "auxiliary/Distance.h"
#include "dimer/Dimer.h"
#include "ml/GaussianProcessRegression.h"
#include "potentials/PotentialWrapper.h"
#include "structures/Structures.h"

#ifdef WITH_HDF5

#define H5_USE_EIGEN
#include "../managers/io/H5Dump.h"

#ifdef H5_USE_EIGEN
#include <Eigen/Eigen>
#endif

#endif

namespace atmd {

bool is_subsystem(const gpr::AtomsConfiguration& atoms_config)
{
    return atoms_config.atoms_froz_active.positions.size() > 0 ||
           atoms_config.atoms_froz_inactive.positions.size() > 0;
}

AtomicDimer::AtomicDimer()
{
    clear();

    // Assume cubic cell
    cell_dimensions[0] = {15.3455999999999992, 0., 0.};
    cell_dimensions[1] = {0., 21.7020000000000017, 0.};
    cell_dimensions[2] = {0., 0., 100.0000000000000000};

    gpr_model = std::make_unique<gpr::GaussianProcessRegression>();

    num_of_gen_potential_calls = 0;
    profile_phase_timing_ = std::getenv("GPR_PROFILE_DIMER_TIMES") != nullptr;
    early_params._threshold = 0.4;
    early_params._use_adaptive_threshold = true;
    early_params._adaptive_A = 1.3;
    early_params._adaptive_floor = 0.25;
    early_params._dist_metric = DistanceMetricType::EMD;
}

AtomicDimer::~AtomicDimer()
{
    gpr_model.reset();
    clear();
}

void AtomicDimer::clear()
{
    atoms_config.clear();
    cell_dimensions[0].setZero();
    cell_dimensions[1].setZero();
    cell_dimensions[2].setZero();
    orient_init.resize(0, 0);

    middle_point_init.clear();
    image1.clear();
    all_obs.clear();

    E_zero_level.resize(0, 0);
    stop_citeria_dimer.clear();
    stop_citeria_gpr.clear();

    dimer_sep = 0.;

    max_iter_init_rot.setZero();
    max_iter_new_pairs.setZero();
    max_iter_relax_rot.setZero();

    ratio_at_limit = 0;
    actdist_fro = 0.;
    num_bigiter_initparam = 0;
    num_bigiter_initloc = 0;

    curvature_final = 0.;

    gpr_model.reset();
    accurate_potential_seconds_ = 0.0;
    gp_optimize_seconds_ = 0.0;
    gp_predict_seconds_ = 0.0;
    accurate_potential_calls_ = 0;
    gp_optimize_calls_ = 0;
    gp_predict_calls_ = 0;
}

void AtomicDimer::optimizeGPRModel()
{
    const auto start = std::chrono::steady_clock::now();
    gpr_model->optimize(all_obs);
    if (!profile_phase_timing_) return;

    gp_optimize_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    ++gp_optimize_calls_;
}

void AtomicDimer::calculateApproximatePotential(gpr::Observation& obs)
{
    const auto start = std::chrono::steady_clock::now();
    gpr_model->calculatePotential(obs);
    if (!profile_phase_timing_) return;

    gp_predict_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    ++gp_predict_calls_;
}

void AtomicDimer::logPhaseTimingSummary(double elapsed_seconds)
{
    if (!profile_phase_timing_) return;

    const double other_seconds = std::max(
        0.0, elapsed_seconds - accurate_potential_seconds_ -
                 gp_optimize_seconds_ - gp_predict_seconds_);

    log_man << "Phase timing summary:\n";
    log_man << " Accurate potential: " << accurate_potential_seconds_ << "s"
            << " across " << accurate_potential_calls_ << " calls\n";
    log_man << " GP optimize: " << gp_optimize_seconds_ << "s"
            << " across " << gp_optimize_calls_ << " calls\n";
    log_man << " GP predict: " << gp_predict_seconds_ << "s"
            << " across " << gp_predict_calls_ << " calls\n";
    log_man << " Other/control: " << other_seconds << "s\n";
}

bool AtomicDimer::isAtomsConfigurationCorrect()
{
    bool res = true;

    if (atoms_config.atoms_froz_active.type.size() == 0) {
        res = false;
    }
    if (atoms_config.atoms_mov.positions.size() ==
        atoms_config.positions.size()) {
        res = true;
    }

    return res;
}

void AtomicDimer::updateLocation(const gpr::Coord orient,
                                 const gpr::Coord& middle_point,
                                 gpr::Coord& new_point)
{
    new_point = middle_point + orient * dimer_sep;
}

bool AtomicDimer::isFinalConvergenceReached(
    const gpr::Observation& middle_point, const double stop_criteria)
{
    double max_value = 0.0;

    switch (convergence_force_norm) {
        case ConvergenceNormType::LINF_NORM:
            max_value = middle_point.G.cwiseAbs().maxCoeff();
            break;
        case ConvergenceNormType::MAX_FORCE_ON_ATOM: {
            // Reshape G (1 x D) into (num_atoms x 3) and take max row-wise norm
            Eigen::Index num_atoms = middle_point.G.size() / 3;
            Eigen::Map<
                const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>
                forces(middle_point.G.data(), num_atoms, 3);
            max_value = forces.rowwise().norm().maxCoeff();
            break;
        }
        case ConvergenceNormType::L2_NORM:
        default:
            max_value = middle_point.G.norm();
            break;
    }

    if (max_value < stop_criteria) return true;
    log_man << "Current Max is " << max_value << "\n";

    return false;
}

bool AtomicDimer::isRotationalConvergenceReached(const gpr::Coord& orient,
                                                 gpr::Observation& middle_point)
{
    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    gpr::Coord F_rot;
    gpr::Coord G01_loc;
    bool is_convergence_rached = false;

    G01_loc = middle_point.G;
    gpr::field::appendRows(G01_loc, image1.G);

    dimer.rotateForce(G01_loc, orient, F_rot);

    double omega = dimer.estimateRotationalAngle(orient, G01_loc, F_rot);

    if (omega <= stop_citeria_dimer.angle_rotation)
        is_convergence_rached = true;
    else
        is_convergence_rached = false;

    return is_convergence_rached;
}

bool AtomicDimer::rotateDimer(const double stop_criteria, gpr::Coord& orient,
                              gpr::LBFGSInfo& rot_info,
                              gpr::Observation& middle_point,
                              gpr::Observation& approx_obs)
{
    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    gpr::Observation observed{
        middle_point};  // observed coordinates, energy and gradient of
                        // the middle point and the image 1
                        // For starters it can just be the approx_obs
    gpr::Observation reduced_obs;
    gpr::Coord orient_old;
    double curv_dummy = 0;  // dummy variable
    bool terminate_loop = false;

    // if necessary, rotate the dimer and re-calculate approximated energy and
    // gradient at image 1
    orient_old = orient;

    dimer.rotate(middle_point.R, orient_old, approx_obs.G, POTENTIAL_GP,
                 stop_criteria, false, all_obs, gpr_model.get(), rot_info,
                 orient, curv_dummy, observed);

    if (observed.R.size() != 0) {
        // NOTE: inline updateLocation for image 1
        for (gpr::Index_t n = 0; n < approx_obs.R.cols(); ++n) {
            approx_obs.R(1, n) =
                middle_point.R(0, n) + orient(0, n) * dimer_sep;
        }

        // PERF: This copy is unnecessary — we extract a single row into
        // reduced_obs only because calculatePotential() requires a full
        // Observation. Could be avoided by adding a row-index overload.
        gpr::field::appendRow(reduced_obs.R, approx_obs.R, 1);

        // G and E are also copied for the Observation interface
        gpr::field::appendRow(reduced_obs.G, approx_obs.G, 1);
        reduced_obs.E.resize(1, 1);
        reduced_obs.E(0, 0) = approx_obs.E(0, 1);

        gpr_model->calculatePotentialDispatched(reduced_obs);

        for (gpr::Index_t j = 0; j < approx_obs.R.cols(); ++j) {
            approx_obs.R(1, j) = reduced_obs.R(0, j);
            approx_obs.G(1, j) = reduced_obs.G(0, j);
        }
        approx_obs.E(0, 1) = reduced_obs.E(0, 0);

        terminate_loop =
            checkRotationalConvergence(orient, orient_old, stop_criteria);
    } else {
        terminate_loop = true;
        log_man << "Dimer rotation converged (omega < T_anglerot); "
                   "skipping image-1 update\n";
    }

    return terminate_loop;
}

bool AtomicDimer::checkRotationalConvergence(const gpr::Coord& orient,
                                             const gpr::Coord& orient_old,
                                             const double stop_criteria)
{
    if (acos(Eigen::Map<const Eigen::VectorXd>(orient.data(), orient.size())
                 .dot(Eigen::Map<const Eigen::VectorXd>(
                     orient_old.data(), orient_old.size()))) < stop_criteria) {
        return true;
    }
    return false;
}

void AtomicDimer::translateDimer(const gpr::Observation& middle_point,
                                 const gpr::Coord& orient,
                                 const gpr::Observation& approx_obs,
                                 const double curvature,
                                 gpr::LBFGSInfo& trans_info, gpr::Coord& R_new)
{
    dimer::Dimer dimer(dimer_sep, is_subsystem(atoms_config));
    gpr::Coord G01_approx_negative;

    gpr::field::appendRow(G01_approx_negative, approx_obs.G, 0);
    G01_approx_negative *= -1.;

    dimer.translate(middle_point.R, orient, G01_approx_negative, curvature,
                    transition_param, trans_info, R_new);
}

bool AtomicDimer::updateActiveFrozenAtoms(const gpr::Coord& R_new,
                                          gpr::LBFGSInfo& rot_info,
                                          gpr::LBFGSInfo& trans_info)
{
    aux::ProblemSetUp setup;
    bool atoms_were_updated = false;

    if (debug_level == DEBUG_L1 || debug_level == DEBUG_L2 ||
        debug_level == DEBUG_L3) {
        log_man << "Frozen:: "
                << atoms_config.atoms_froz_active.positions.size()
                << " active, "
                << atoms_config.atoms_froz_inactive.positions.size()
                << " inactive\n"
                << "Moving:: " << atoms_config.atoms_mov.positions.size()
                << " Total:: " << atoms_config.positions.size() << "\n";
    }

    if (std::isfinite(actdist_fro)) {
        atoms_were_updated =
            setup.activateFrozenAtoms(R_new, actdist_fro, atoms_config);
        if (atoms_were_updated) {
            log_man << "More frozen atoms activated. Syncing GPR.\n";

            // --- FIX START ---
            // Propagate the updated configuration to the GPR model
            gpr_model->updateConfiguration(atoms_config);
            // --- FIX END ---

            // Existing logic to reset optimizer history
            rot_info.clear();
            trans_info.clear();

            // Re-optimize hyperparameters with new neighborhood
            // (This is already called in performRotationAndTranslationWithGPR,
            // but ensuring the config is correct beforehand is key).
        }
    }
    return atoms_were_updated;
}

bool AtomicDimer::limitTranslation(const gpr::Coord& R,
                                   gpr::LBFGSInfo& trans_info,
                                   gpr::Coord& R_new)
{
    aux::Distance distance;
    gpr::FieldMatrixd R_diff;
    gpr::FieldMatrixd dist;
    gpr::FieldMatrixd step_length_atomwise;
    double tmp = 0.;
    double step_coeff = 0.;
    gpr::FieldMatrixd steplength_atomwise_limit;
    bool step_length_is_larger_than_limit = false;

    R_diff = R_new - R;

    // atom-wise step lengths
    step_length_atomwise.resize(R.rows(), R.cols() / 3);
    step_length_atomwise.setZero();
    for (gpr::Index_t i = 0; i < R_new.rows(); ++i) {
        for (gpr::Index_t j = 0; j < R_new.cols(); j += 3) {
            double x = R_new(i, j) - R(i, j);
            double y = R_new(i, j + 1) - R(i, j + 1);
            double z = R_new(i, j + 2) - R(i, j + 2);
            *(step_length_atomwise.data() + j / 3) +=
                sqrt(x * x + y * y + z * z);
        }
    }

    distance.mindist_interatomic(R, atoms_config, dist);
    steplength_atomwise_limit.resize(1, dist.size());
    tmp = 0.5 * (1. - ratio_at_limit);
    for (gpr::Index_t n = 0; n < steplength_atomwise_limit.size(); ++n) {
        *(steplength_atomwise_limit.data() + n) = tmp * *(dist.data() + n);
    }

    for (gpr::Index_t n = 0; n < steplength_atomwise_limit.size(); ++n) {
        if (*(step_length_atomwise.data() + n) >
            0.99 * *(steplength_atomwise_limit.data() + n)) {
            step_length_is_larger_than_limit = true;
            break;
        }
    }

    if (step_length_is_larger_than_limit) {
        step_coeff = std::numeric_limits<double>::max();
        for (gpr::Index_t n = 0; n < steplength_atomwise_limit.size(); ++n) {
            tmp = *(steplength_atomwise_limit.data() + n) /
                  *(step_length_atomwise.data() + n);
            if (tmp < step_coeff) {
                step_coeff = tmp;
            }
        }
        step_coeff *= 0.99;

        R_new = R + (R_new - R) * step_coeff;

        trans_info.clear();
    }

    return step_length_is_larger_than_limit;
}

bool AtomicDimer::isInterAtomicDistanceTooBig(const gpr::Coord& R_new,
                                              const gpr::Coord& R_all,
                                              gpr::Index_t& num_es1)
{
    bool res = false;
    aux::Distance distance;
    gpr::FieldMatrixd dist;
    double __dist{0};
    double thresh{0};
    if (early_params._use_adaptive_threshold) {
        // thresh = std::max(early_params._adaptive_floor,
        //                   early_params._adaptive_A / sqrt(num_atoms));

        // This block implements an adaptive threshold that grows with the
        // number of data points but is capped by a physically motivated,
        // size-dependent upper limit. This prevents the step from becoming too
        // large, even with many data points, and enforces a stricter learning
        // curve at the beginning of the search.

        // Assumption: Get the current number of data points in the history.
        const int num_data_points = static_cast<int>(all_obs.E.size());

        // Unpack parameters for clarity.
        const double t_min = 0.15;
        // early_params._adaptive_t_min;  // e.g., 0.2
        const double delta_t_explore = 0.35;  // 0.35
        // early_params._adaptive_delta_t_explore;           // e.g., 0.4
        const int n_half = 50;  // early_params._adaptive_n_half;  // e.g., 20.0
        // used to be 50

        // Calculate the rate constant k from N_half.
        const double k = std::log(2.0) / n_half;
        const double earned_thresh =
            t_min + delta_t_explore * (1.0 - std::exp(-k * num_data_points));

        const int num_atoms =
            static_cast<int>(atoms_config.atoms_mov.type.size());
        const double adaptive_A = early_params._adaptive_A;  // e.g., 1.3
        const double adaptive_floor =
            early_params._adaptive_floor;  // e.g., 0.2
        const double physical_limit =
            std::max(adaptive_floor, adaptive_A / std::sqrt(num_atoms));
        // const double physical_limit = 10000;

        // Part 3: The final threshold is the minimum of the two.
        // The step can be as large as the data allows, but never larger than
        // the physical limit.
        thresh = std::min(earned_thresh, physical_limit);

    } else {
        thresh = early_params._threshold;
    }
    // Now get the actual distance
    switch (early_params._dist_metric) {
        case DistanceMetricType::MAX_1D_LOG: {
            distance.dist_max1Dlog(R_new, R_all, atoms_config, dist);
            // NOTE(rg): This restores MATLAB/JCTC settings
            thresh = fabs(log(ratio_at_limit));
            break;
        }
        case DistanceMetricType::EMD: {
            distance.dist_emd(R_new, R_all, atoms_config, dist);
            break;
        }
        case DistanceMetricType::RMSD: {
            distance.dist_rmsd(R_new, R_all, atoms_config, dist);
            break;
        }
        default:
            throw("Shouldn't be here");
    }
    __dist = dist.minCoeff();

    if (__dist > thresh) {
        ++num_es1;
        res = true;
    }

    log_man << "NOTE: got " << __dist << " compared to " << thresh << ".\n";
    return res;
}

gpr::Index_t AtomicDimer::getNumEvaluations()
{
    // size(E_all,1) - N_obs_init
    return (gpr::Index_t)(all_obs.E.rows() - N_obs_init);
}

void AtomicDimer::checkIfMaxIterReachedAndPrintWarning(
    const gpr::Index_t iter_counter, const gpr::Index_t iter_limit,
    const std::string& message)
{
    if (iter_counter == iter_limit - 1) {
        log_man << "WARNING: Maximum number of iterations " << iter_counter
                << " was reached during the " << message << ".\n";
    }
}

void AtomicDimer::defineStartPath(const gpr::Coord& R_latest_conv,
                                  const gpr::Coord& orient_latest_conv,
                                  const gpr::Coord& orient_init_gpr,
                                  const gpr::Index_t outer_iter_idx,
                                  gpr::Coord& R_previous,
                                  gpr::Coord& orient_previous,
                                  gpr::Observation& middle_point,
                                  gpr::Coord& orient)
{
    if (outer_iter_idx < num_bigiter_initloc) {
        middle_point.R = middle_point_init.R;
        orient = orient_init_gpr;
        log_man << "Started relaxation phase from the initial location.\n";
        return;
    }

    if (assume_many_iterations || R_previous.size() == 0) {
        if (R_latest_conv.size() != 0) {
            middle_point.R = R_latest_conv;
            orient = orient_latest_conv;
            log_man << "Started relaxation phase from the latest converged "
                       "dimer.\n";
        } else {
            middle_point.R = middle_point_init.R;
            orient = orient_init_gpr;
            log_man << "Started relaxation phase from the initial location.\n";
        }
    } else {
        middle_point.R = R_previous;
        orient = orient_previous;
        log_man << "Started relaxation phase where the previous one stopped.\n";
        R_previous.resize(0, 0);
        orient_previous.resize(0, 0);
    }
}

double AtomicDimer::performRotationAndTranslationWithGPR(
    const double stop_dimer_gp, gpr::Observation& middle_point,
    gpr::Coord& orient, gpr::Coord& R_latest_conv, gpr::Coord& R_previous,
    gpr::Coord& orient_latest_conv, gpr::Coord& orient_previous,
    gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
    const size_t& outer_iter_idx)
{
    //    gpr::LBFGSInfo rot_info;               // Information on rotation
    //    gpr::LBFGSInfo trans_info;           // Information on translation
    gpr::LBFGSInfo rot_info;
    gpr::LBFGSInfo trans_info;
    gpr::Observation approx_obs;
    gpr::Coord temp;
    gpr::Index_t inner_iter;
    double curvature = 0.;

    rot_info.clear();
    rot_info.num_cg_iter = middle_point.R.cols();
    rot_info.num_lbfgs_iter = middle_point.R.cols();

    trans_info.clear();
    trans_info.num_cg_iter = middle_point.R.cols();
    trans_info.num_lbfgs_iter = middle_point.R.cols();

    for (inner_iter = 0; inner_iter < max_iter_new_pairs.inner; ++inner_iter) {
        log_man << " Inner relaxation iteration: " << inner_iter << "\n";

        // Calculate approximated energy and gradient at the middle point
        // and image 1 of the dimer
        approx_obs.R = middle_point.R;
        updateLocation(orient, middle_point.R, temp);
        gpr::field::appendRows(approx_obs.R, temp);
        gpr_model->calculatePotentialDispatched(approx_obs);

        // Stop the relaxation phase if converged
        // IMPROVE: move this convergence check to a method like
        // isFinalConvergenceReached to avoid duplicated logic
        if (approx_obs.G.row(0).cwiseAbs().maxCoeff() < stop_dimer_gp) {
            R_latest_conv = middle_point.R;
            orient_latest_conv = orient;
            log_man << "Stopped relaxation phase: converged after "
                    << inner_iter + 1 << " inner iterations.\n";
            break;
        }

        //        E_R_gp.appendScalarAsSlice(approx_obs.E(0, 0));
        //        maxF_R_gp.push_back(middle_point.G.getMaxAbsElt());

        // Stop the relaxation phase if maximum number of inner iterations
        // reached
        if (inner_iter == max_iter_new_pairs.inner - 1) {
            if (!assume_many_iterations) {
                R_previous = middle_point.R;
                orient_previous = orient;
            }
            log_man << "Stopped relaxation phase: maximum number of inner "
                       "iterations "
                    << inner_iter + 1 << " reached.\n";
            ++num_esmax;
            break;
        }

        // Use LBFGS to rotate and translate the dimer
        curvature = performRotationAndTranslationPure(
            middle_point, approx_obs, orient, R_new, rot_info, trans_info);

        // Bail out cleanly on degenerate GP states. A non-finite curvature
        // (e.g. harmonic-no-saddle test fixtures, or a near-singular GP
        // Hessian on tiny training sets) cascades into NaN R_new via the
        // LBFGS rotor/translator, which then hangs the Hungarian-algorithm
        // EMD solve in isInterAtomicDistanceTooBig (std::abs(NaN) < 1e-9
        // is false, so the Kuhn-Munkres `match` lambda never returns true
        // and `delta = min(delta, NaN)` stays NaN forever). Treat as if
        // the relaxation phase reached its iteration cap.
        if (!std::isfinite(curvature) || !R_new.allFinite()) {
            log_man << "Stopped relaxation phase: non-finite curvature ("
                    << curvature << ") or non-finite step from the GP "
                       "surrogate after "
                    << inner_iter + 1 << " inner iterations.\n";
            if (!assume_many_iterations) {
                R_previous = middle_point.R;
                orient_previous = orient;
            }
            ++num_esmax;
            break;
        }

        // Check if new active frozen atoms and update 'atoms_config' and
        // 'atoms_config'
        if (updateActiveFrozenAtoms(R_new, rot_info, trans_info)) {
            log_man << "updateActiveFrozenAtoms\n";
            optimizeGPRModel();
        }

        // Limit the move if any atom-wise step length is larger than
        // 99 % of 0.5*(1-'ratio_at_limit') times the minimum inter-atomic
        // distance
        if (limitTranslation(middle_point.R, trans_info, R_new)) {
            log_man << "Warning: the step length of inner iteration "
                    << inner_iter + 1 << " limited.\n";
        }

        // STOPPING CRITERION FOR INTER-ATOMIC DISTANCES
        // reject the step and stop the relaxation phase if the following
        // does not hold:
        // there is an observed data point so that all inter-atomic distances
        // of the current image are more than 'ratio_at_limit' (by default 2/3)
        // but less than 1/'ratio_at_limit' (3/2) times the corresponding
        // inter-atomic distance of the observed data point, i.e.,
        // |log(r_im/r_nearobs)| < |log(ratio_at_limit)| ( = |log(2/3)| = 0.4055
        // )
        if (inner_iter > 0) {
            if (isInterAtomicDistanceTooBig(R_new, all_obs.R, num_es1)) {
                if (!assume_many_iterations) {
                    R_previous = middle_point.R;
                    orient_previous = orient;
                }
                log_man
                    << "Stopped the relaxation phase after " << inner_iter + 1
                    << " inner iterations: inter-atomic distance changes too"
                       " much compared to 'nearest' observed data point.\n";
                break;
            }
        }

        // Otherwise accept the step and continue the relaxation
        middle_point.R = R_new;

        if (debug_level == DEBUG_L3) writeLatticeData(middle_point);
#ifdef WITH_HDF5
        writeHDF5(
            middle_point,
            "outer_loop/" + std::to_string(outer_iter_idx) + "/inner_loop",
            inner_iter);
#endif
    }
    if (debug_level == DEBUG_L2) writeLatticeData(middle_point);
#ifdef WITH_HDF5
    // NOTE: debug_levels not yet wired to HDF5 output
    writeHDF5(middle_point, "outer_loop", outer_iter_idx);
#endif

    return curvature;
}

#ifdef WITH_HDF5
// NOTE: openFlags currently hardcoded to OpenOrCreate
void AtomicDimer::writeHDF5(const gpr::Observation& middle_point,
                            const std::string& addl_group, const size_t& idx)
{
    gpr::io::H5Dumper file("gpr_optim_out.h5",
                           gpr::io::H5Dumper::Mode::OpenOrCreate);
    const std::string base = "/" + addl_group + "/" + std::to_string(idx);
    file.dump(base + "/positions", middle_point.R.data(),
              middle_point.R.size());
    file.dump(base + "/gradients", middle_point.G.data(),
              middle_point.G.size());
    file.dump(base + "/energy", middle_point.E.data(),
              middle_point.E.size());
}
#endif

void AtomicDimer::writeLatticeData(gpr::Observation& middle_point)
{
    // Print the lattice (forget about the last point if they are falling
    // beyond the cell)
    gpr::Observation tmp_obs;
    gpr::io::FileManager file_man;
    std::string full_file_name_E;
    std::string full_file_name_R;
    std::string full_file_name_G;
    gpr::vector3_reg orig_coord = gpr::coord::at(middle_point.R, 0);
    gpr::vector3_reg current_coord;
    gpr::Index_t Jmax;
    gpr::Index_t Kmax;

    orig_coord = gpr::coord::at(middle_point.R, 0);
    orig_coord(1) -= debug_output_info.offset;
    orig_coord(2) -= debug_output_info.offset;
    current_coord = orig_coord;

    // NOTE: Debug output assumes a 2D grid around a single moving atom
    Jmax = debug_output_info.offset * 2. / debug_output_info.dy + 1;
    Kmax = debug_output_info.offset * 2. / debug_output_info.dz + 1;

    // Make sure the output folder exists (portable, no shell dependency)
    std::filesystem::create_directories(debug_output_info.out_dir);

    log_man << "...Writing output files: " << file_counter << "\n";

    gpr::FieldMatrixd loc_E;
    gpr::Coord loc_R, loc_G;
    gpr::Coord loc_grid;

    loc_grid.resize(Jmax, 3 * Kmax);
    loc_E.resize(Jmax, Kmax);
    loc_R.resize(Jmax * Kmax, middle_point.R.cols());
    loc_G.resize(Jmax * Kmax, middle_point.G.cols());

    // Assuming only 1 moving atom!
    gpr::Index_t counter = 0;
    for (gpr::Index_t j = 0; j < Jmax; ++j) {
        current_coord(1) = orig_coord(1) + j * debug_output_info.dy;
        current_coord(2) = orig_coord(2);
        for (gpr::Index_t k = 0; k < Kmax; ++k) {
            tmp_obs = middle_point;
            current_coord(2) = orig_coord(2) + k * debug_output_info.dz;
            gpr::coord::set(tmp_obs.R, 0, 0, current_coord);

            gpr_model->calculatePotentialDispatched(tmp_obs);

            loc_R.row(counter) = Eigen::Map<Eigen::RowVectorXd>(
                tmp_obs.R.data(), tmp_obs.R.size());
            loc_G.row(counter) = Eigen::Map<Eigen::RowVectorXd>(
                tmp_obs.G.data(), tmp_obs.G.size());
            *(loc_E.data() + counter) = *(tmp_obs.E.data());
            gpr::coord::set(loc_grid, j, k, current_coord);
            ++counter;
        }
    }

    full_file_name_E =
        debug_output_info.out_dir + "/" + debug_output_info.file_name_E +
        std::to_string(file_counter) + "." + debug_output_info.file_extension;

    full_file_name_R =
        debug_output_info.out_dir + "/" + debug_output_info.file_name_R +
        std::to_string(file_counter) + "." + debug_output_info.file_extension;

    full_file_name_G =
        debug_output_info.out_dir + "/" + debug_output_info.file_name_G +
        std::to_string(file_counter) + "." + debug_output_info.file_extension;

    file_man.writeXYZFile(full_file_name_R, loc_grid, std::ios::app);
    //    file_man.writeXYZFile(full_file_name_R, loc_R, std::ios::app);
    file_man.writeXYZFile(full_file_name_G, loc_G, std::ios::app);
    file_man.writePlainFile(full_file_name_E, loc_E, std::ios::app);

    ++file_counter;
}

double AtomicDimer::performRotationAndTranslationPure(
    gpr::Observation& middle_point, gpr::Observation& approx_obs,
    gpr::Coord& orient, gpr::Coord& R_new, gpr::LBFGSInfo& rot_info,
    gpr::LBFGSInfo& trans_info)
{
    double curvature = 0.;

    rot_info.deltaOrient.resize(0, 0);
    rot_info.deltaF.resize(0, 0);

    // If necessary, rotate the dimer and re-calculate approximated
    // energy and gradient at image 1
    for (gpr::Index_t inner_iter_rot = 0;
         inner_iter_rot < max_iter_relax_rot.inner; ++inner_iter_rot) {
        log_man << "  Inner rotational iteration: " << inner_iter_rot << "\n";
        bool terminate_loop =
            rotateDimer(stop_citeria_gpr.angle_rotation, orient, rot_info,
                        middle_point, approx_obs);

        if (terminate_loop) {
            break;
        }
    }

    // Translate the dimer
    curvature = calculateCurvature(orient, approx_obs);
    translateDimer(middle_point, orient, approx_obs, curvature, trans_info,
                   R_new);

    return curvature;
}

void AtomicDimer::pruneObservedData()
{
    if (use_prune == true) {
        // NOTE: hardcoded threshold doubling for 2-atom dimer
        if (all_obs.E.size() > start_prune_at * 2) {
            log_man << "Reached twice pruning size at " << start_prune_at * 2
                    << "\n";
            prune_threshold = prune_threshold / 10;
            log_man << "Reduced prune threshold to " << prune_threshold << "\n";
            start_prune_at = start_prune_at * 2;
            log_man << "Updated pruning start point " << start_prune_at << "\n";
        }
        if (all_obs.E.size() > start_prune_at) {
            log_man << "Dropping values (max " << nprune_vals << ")\n";
            std::vector<double> allMax;
            allMax.resize(all_obs.E.size());
            for (gpr::Index_t i = 0; i < all_obs.E.size(); ++i) {
                allMax[i] = all_obs.G.row(i).cwiseAbs().maxCoeff();
            }
            for (gpr::Index_t i = 0; i < nprune_vals; ++i) {
                auto k = std::max_element(allMax.begin(), allMax.end() - 1);
                if (all_obs.G
                        .row((gpr::Index_t)std::distance(allMax.begin(), k))
                        .cwiseAbs()
                        .maxCoeff() > prune_threshold) {
                    log_man << "Size is " << all_obs.E.size() << "\n";
                    log_man << all_obs.G
                                   .row((gpr::Index_t)std::distance(
                                       allMax.begin(), k))
                                   .cwiseAbs()
                                   .maxCoeff()
                            << " at " << std::distance(allMax.begin(), k)
                            << " is bad; dropping\n";
                    gpr::field::deleteRow(
                        all_obs.E,
                        (gpr::Index_t)std::distance(allMax.begin(), k));
                    gpr::field::deleteRow(
                        all_obs.R,
                        (gpr::Index_t)std::distance(allMax.begin(), k));
                    gpr::field::deleteRow(
                        all_obs.G,
                        (gpr::Index_t)std::distance(allMax.begin(), k));
                    allMax.erase(k);
                } else {
                    log_man << all_obs.G.row(i).cwiseAbs().maxCoeff() << " for "
                            << i << " is good; keeping\n";
                    log_man << "Size is now " << all_obs.E.size() << "\n";
                }
            }
        }
    }
}

void AtomicDimer::callGeneralPotentialFromEON(
    const gpr::vector3_reg (&cell_dimensions)[3], gpr::Observation& mid_point,
    pot::PotentialWrapper& potential)
{
    long N;
    const double* R;
    const int* atomicNrs;
    double* F;
    double* U;
    const double box[9] = {
        cell_dimensions[0](0), cell_dimensions[0](1), cell_dimensions[0](2),
        cell_dimensions[1](0), cell_dimensions[1](1), cell_dimensions[1](2),
        cell_dimensions[2](0), cell_dimensions[2](1), cell_dimensions[2](2)};

    // One energy per configuration, gradient same shape as coordinates
    mid_point.E.resize(mid_point.R.rows(), 1);
    mid_point.G.resize(mid_point.R.rows(), mid_point.R.cols());

    // Total number of moving atoms
    N = gpr::coord::numPoints(mid_point.R);

    // Position at middle point
    R = mid_point.R.data();

    // Force at middle point
    F = mid_point.G.data();

    // Energy at middle point
    U = mid_point.E.data();

    // Atom types: use the proper atomicNrs field (FieldMatrixi) instead of
    // reinterpret_cast from is_frozen (uint8_t), which was undefined behavior.
    atomicNrs = atoms_config.atomicNrs.data();

    // Call for the potential calculations
    potential.force(N, R, atomicNrs, F, U, nullptr /*variance*/, box);
}

void AtomicDimer::evaluateAccurateEnergyAndForceAtMidPoint(
    gpr::Observation& middle_point, pot::PotentialWrapper& general_potential)
{
    aux::ProblemSetUp problem_setup;

    // Helper: call potential on rank 0 only, broadcast result
    auto callPotentialBcast = [&](gpr::Observation& obs) {
#ifdef GPR_LINALG_SCALAPACK
        int rank = 0, nprocs = 1;
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        }
        if (mpi_up && nprocs > 1) {
            if (rank == 0) {
                problem_setup.calculateGeneralPotential(
                    atoms_config, cell_dimensions, obs, general_potential,
                    num_of_gen_potential_calls);
            } else {
                Eigen::Index nr = obs.R.rows(), nc = obs.R.cols();
                obs.E.resize(nr, 1);
                obs.G.resize(nr, nc);
                ++num_of_gen_potential_calls;
            }
            MPI_Bcast(obs.E.data(), static_cast<int>(obs.E.size()),
                      MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Bcast(obs.G.data(), static_cast<int>(obs.G.size()),
                      MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else
#endif
        {
            problem_setup.calculateGeneralPotential(
                atoms_config, cell_dimensions, obs, general_potential,
                num_of_gen_potential_calls);
        }
    };

    if (middle_point_init.E.size() == 0) {
        const auto start = std::chrono::steady_clock::now();
        callPotentialBcast(middle_point);
        if (profile_phase_timing_) {
            accurate_potential_seconds_ +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start)
                    .count();
            ++accurate_potential_calls_;
        }

        // Set zero level of biased potential to the energy of the middle point
        // of the initial dimer
        E_zero_level = middle_point.E;
        middle_point.E.setZero();
        problem_setup.cutOffEnergy(E_zero_level, all_obs.E);

        // Assemble coordinates, energy and gradients of all Observation& points
        all_obs.append(middle_point);
    } else {
        E_zero_level = middle_point_init.E;

        const auto start = std::chrono::steady_clock::now();
        callPotentialBcast(middle_point);
        if (profile_phase_timing_) {
            accurate_potential_seconds_ +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start)
                    .count();
            ++accurate_potential_calls_;
        }

        middle_point.E = middle_point_init.E;
        middle_point.G = middle_point_init.G;
        problem_setup.cutOffEnergy(E_zero_level, middle_point.E);

        all_obs.R = middle_point_init.R;
        all_obs.E = middle_point_init.E;
        all_obs.G = middle_point_init.G;
        problem_setup.cutOffEnergy(E_zero_level, all_obs.E);
    }
}

bool AtomicDimer::maybeSkipAccurateViaVariance(gpr::Observation& obs)
{
    // Returns true iff the GPR posterior variance at obs.R is below
    // the configured acceptance threshold. On skip, the obs is filled
    // with the GPR mean prediction (so the caller sees a valid
    // middle_point / image1 Observation without having invoked the
    // true potential). Non-skip preserves obs unchanged.
    //
    // A zero/negative threshold disables the gate entirely.
    const double tau = variance_gate_.accept_tau;
    if (tau <= 0.0) return false;
    if (gpr_model == nullptr) return false;

    // Probe variance at the query. calculateVarianceDispatched writes
    // variance (not mean) into the Observation's E / G fields -- MAP
    // writes the point-estimate variance, LAPLACE writes the mixture
    // variance (calibrated posterior including hyperparameter
    // uncertainty). We only gate on the energy-variance max over the
    // image(s); gradient variance is a higher-moment contribution and
    // currently not consumed by the gate.
    //
    // Uses a reusable member scratch buffer (`variance_probe_scratch_`)
    // to avoid per-call heap allocations for .R / .E / .G on the hot
    // dimer path.
    variance_probe_scratch_.R = obs.R;
    gpr_model->calculateVarianceDispatched(variance_probe_scratch_);
    if (variance_probe_scratch_.E.size() == 0) return false;

    const double var_max = variance_probe_scratch_.E.cwiseAbs().maxCoeff();
    if (var_max >= tau) return false;

    // GP is confident; install the GPR mean prediction into obs (in
    // place of the true potential call).
    gpr_model->calculatePotentialDispatched(obs);
    ++variance_skipped_accurate_calls_;
    return true;
}

void AtomicDimer::evaluateAccurateEnergyAndForce(
    gpr::Observation& obs, pot::PotentialWrapper& general_potential)
{
    aux::ProblemSetUp problem_setup;

    // Force eval: rank 0 only, broadcast to all ranks
    auto callPotBcast = [&](gpr::Observation& o) {
#ifdef GPR_LINALG_SCALAPACK
        int rank = 0, nprocs = 1;
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        }
        if (mpi_up && nprocs > 1) {
            if (rank == 0) {
                problem_setup.calculateGeneralPotential(
                    atoms_config, cell_dimensions, o, general_potential,
                    num_of_gen_potential_calls);
            } else {
                Eigen::Index nr = o.R.rows(), nc = o.R.cols();
                o.E.resize(nr, 1);
                o.G.resize(nr, nc);
                ++num_of_gen_potential_calls;
            }
            MPI_Bcast(o.E.data(), static_cast<int>(o.E.size()),
                      MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Bcast(o.G.data(), static_cast<int>(o.G.size()),
                      MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else
#endif
        {
            problem_setup.calculateGeneralPotential(
                atoms_config, cell_dimensions, o, general_potential,
                num_of_gen_potential_calls);
        }
    };

    const auto start = std::chrono::steady_clock::now();
    callPotBcast(obs);
    if (profile_phase_timing_) {
        accurate_potential_seconds_ +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
        ++accurate_potential_calls_;
    }
    problem_setup.cutOffEnergy(E_zero_level, obs.E);
    all_obs.append(obs);
}

void AtomicDimer::performInitialRotations(gpr::Observation& middle_point,
                                          gpr::Coord& orient,
                                          pot::PotentialWrapper& potential)
{
    gpr::Coord temp;
    gpr::Index_t outer_iter;
    gpr::Coord orient_old;
    gpr::LBFGSInfo rot_info;  // Information on rotation
    gpr::Observation approx_obs;
    double stop_citeria_gpr_init;

    stop_citeria_gpr_init =
        std::min(0.01, stop_citeria_dimer.angle_rotation * 0.1);

#ifdef WITH_HDF5
    gpr::io::H5Dumper file("gpr_optim_out.h5",
                           gpr::io::H5Dumper::Mode::Overwrite);
#endif
    for (outer_iter = 0; outer_iter < max_iter_init_rot.outer; ++outer_iter) {
        log_man << "Outer rotational iteration: " << outer_iter << "\n";

        if (isRotationalConvergenceReached(orient, middle_point)) {
            log_man << "Rotated the initial dimer in " << outer_iter + 1
                    << " outer"
                       " iterations (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            break;
        }

        // Under LAPLACE uncertainty mode: skip the SCG hyperparameter
        // re-fit once the initial optimize() has run. The Laplace CCD
        // mixture integrates out the hyperparameter posterior around the
        // first MAP, so subsequent dimer iterations reuse that mixture
        // instead of paying ~15 Cholesky factorisations per SCG to
        // reconverge a point estimate. We MUST still refresh the
        // training-data state (R_matrix, R_indices, energy_and_gradient,
        // L, b, a) because all_obs grew since the last call -- otherwise
        // calculatePotentialLaplace would predict against a frozen GP
        // that knows nothing about the new observations and the dimer
        // wanders into the wrong basin. invalidateLaplaceFit() forces
        // ensureLaplaceFit() to rebuild the CCD grid and Hessian from the
        // updated training set on the next predict.
        // MAP mode preserves the original behaviour (full SCG re-fit
        // every outer iteration) for bit-identical comparability.
        // All non-MAP uncertainty modes anchor at theta_star and don't
        // strictly need a per-outer-iter SCG re-fit:
        //   - LAPLACE: CCD mixture integrates over a frozen theta_star
        //   - EB: MAP point estimate at theta_star + LAPLACE variance
        //   - SVGD: particles initialised at theta_star, evolved by
        //     the SVGD oracle (which still uses the latest training data
        //     via the grad oracle's R_matrix capture)
        // BMA / MAP keep the full SCG re-fit because they don't have an
        // alternative anchoring strategy.
        const auto mode = gpr_model->getUncertaintyMode();
        // Skip SCG re-fit only for modes that genuinely marginalise the
        // hyperparameter posterior: LAPLACE (CCD mixture over theta_star)
        // and SVGD (particle posterior). EB *predicts* with MAP -- it
        // would freeze theta_star at iter-0 cold-start, which on small-
        // data fixtures (CuH2 init n_obs=2) is far from converged and
        // the predictive mean's gradient never reaches stop_dimer_gp ->
        // dimer runs to num_bigiter=300, ~75x slower than MAP. EB stays
        // on the full SCG path to keep theta_star refined; the only EB
        // vs MAP delta on the predict path is the LAPLACE variance,
        // which is gated off by default (variance_accept_tau=0).
        const bool nonmap_skip_refit =
            (mode == gpr::UncertaintyMode::LAPLACE ||
             mode == gpr::UncertaintyMode::SVGD) &&
            gpr_model->hasBeenOptimized();
        const bool laplace_skip_refit = nonmap_skip_refit;
        if (!laplace_skip_refit) {
            gpr_model->setHyperparameters(all_obs, atoms_config);
            optimizeGPRModel();
        } else {
            gpr_model->updateModelWithFullData(all_obs);
            // Skip-SCG means theta_star is unchanged across this outer
            // iter; the Hessian + CCD grid built at theta_star are
            // therefore still valid (only mildly stale w.r.t. the grown
            // training set, which the design accepts -- empirically the
            // Hessian curvature is dominated by hyperparameter geometry,
            // not the marginal contribution of one new observation).
            // Avoiding invalidate here saves the dominant
            // assembleExactHessian rebuild (10 directional curvature
            // probes x ~5 N x N ScaLAPACK collective solves each =
            // ~125s/run on d016 PET-MAD np=8).
        }

        orient_old = orient;
        orient = orient_init;

        approx_obs.R = middle_point.R;
        updateLocation(orient, middle_point.R, temp);
        gpr::field::appendRows(approx_obs.R, temp);
        gpr_model->calculatePotentialDispatched(approx_obs);
#ifdef WITH_HDF5
        {
            const std::string base =
                "/initial_rotations/" + std::to_string(outer_iter);
            file.dump(base + "/positions", approx_obs.R.data(),
                      approx_obs.R.size());
            file.dump(base + "/gradients", approx_obs.G.data(),
                      approx_obs.G.size());
            file.dump(base + "/energy", approx_obs.E.data(),
                      approx_obs.E.size());
        }
#endif

        rot_info.clear();
        rot_info.num_cg_iter = middle_point.R.cols();
        rot_info.num_lbfgs_iter = middle_point.R.cols();

        gpr::Index_t inner_iter;
        for (inner_iter = 0; inner_iter < max_iter_init_rot.inner;
             ++inner_iter) {
            log_man << " Inner rotational iteration: " << inner_iter << "\n";
            bool terminate_loop =
                rotateDimer(stop_citeria_gpr_init, orient, rot_info,
                            middle_point, approx_obs);
            if (terminate_loop) break;
        }
        checkIfMaxIterReachedAndPrintWarning(
            inner_iter, max_iter_init_rot.inner, "dimer rotation");

        if (inner_iter == 0) {
            log_man << "Rotated the initial dimer in " << outer_iter + 1
                    << " outer iterations (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            log_man << "WARNING: Dimer orientation converged on the GP surface "
                       "(stop criteria = "
                    << stop_citeria_gpr_init
                    << "), but not on the true PES (stop criteria = "
                    << stop_citeria_dimer.angle_rotation << ").\n";
            break;
        } else {
            if (outer_iter > 0) {
                if (checkRotationalConvergence(
                        orient, orient_old,
                        stop_citeria_dimer.angle_rotation)) {
                    log_man << "Rotated the initial dimer in " << outer_iter + 1
                            << " outer iterations (total number of image "
                               "evaluations: "
                            << getNumEvaluations() << ".\n";
                    break;
                }
            }
            updateLocation(orient, middle_point.R, image1.R);
            if (!maybeSkipAccurateViaVariance(image1)) {
                evaluateAccurateEnergyAndForce(image1, potential);
            }
        }
    }
    checkIfMaxIterReachedAndPrintWarning(outer_iter, max_iter_init_rot.outer,
                                         "initial rotations");
}

std::pair<double, gpr::Coord> AtomicDimer::performGPRIterations(
    gpr::Observation& middle_point, gpr::Coord& orient,
    pot::PotentialWrapper& potential)
{
    gpr::Coord orient_init_gpr;
    gpr::Coord R_previous;
    gpr::Coord R_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord R_new;
    gpr::Observation approx_obs;
    double stop_dimer_gp = 0.;
    gpr::Index_t outer_iter;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;
    double curvature = 0.;

    orient_init_gpr = orient;

    for (outer_iter = 0; outer_iter < max_iter_new_pairs.outer; ++outer_iter) {
        log_man << "Outer relaxation iteration: " << outer_iter << "\n";

        pruneObservedData();

        const bool reinitialize_hyperparameters =
            outer_iter < num_bigiter_initparam ||
            atoms_config.n_pt > gpr_model->getSexpAtCovarianceFunction()
                                    .getLengthScaleRef()
                                    .cols();
        // Same skip-rule as the outer rotation loop: under LAPLACE keep
        // the initial hyperparameter fit + rely on the CCD mixture to
        // marginalise remaining posterior uncertainty as the training
        // set grows. See the comment at the sibling call site above for
        // why we still need updateModelWithFullData + invalidateLaplaceFit
        // (the GP training-data state and the CCD grid Hessian are both
        // a function of all_obs, which grew since the last call).
        // Skip SCG re-fit only for modes that genuinely marginalise the
        // hyperparameter posterior (see sibling-site comment ~line 1145
        // for why EB cannot ride this fast path). MAP / BMA / EB fall
        // through to the full SCG re-fit; LAPLACE / SVGD reuse the
        // theta_star anchor.
        const auto mode_relax = gpr_model->getUncertaintyMode();
        const bool laplace_skip_refit_relax =
            (mode_relax == gpr::UncertaintyMode::LAPLACE ||
             mode_relax == gpr::UncertaintyMode::SVGD) &&
            gpr_model->hasBeenOptimized();
        if (!laplace_skip_refit_relax) {
            gpr_model->setHyperparameters(
                all_obs, atoms_config, reinitialize_hyperparameters,
                reinitialize_hyperparameters, reinitialize_hyperparameters);
            optimizeGPRModel();
        } else {
            gpr_model->updateModelWithFullData(all_obs);
            // See sibling site (~line 1115): keep the LaplaceFit cached
            // across outer iters when SCG is skipped (theta_star is
            // unchanged), avoiding the dominant assembleExactHessian
            // rebuild cost.
        }

        if (divisor_stop_criteria_gpr > 0) {
            stop_dimer_gp = std::max(middle_point.G.cwiseAbs().maxCoeff() /
                                         divisor_stop_criteria_gpr,
                                     stop_citeria_dimer.force * 0.1);
        } else {
            stop_dimer_gp = stop_citeria_dimer.force * 0.1;
        }

        middle_point.R = middle_point_init.R;
        orient = orient_init_gpr;

        defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr,
                        outer_iter, R_previous, orient_previous, middle_point,
                        orient);

        curvature = performRotationAndTranslationWithGPR(
            stop_dimer_gp, middle_point, orient, R_latest_conv, R_previous,
            orient_latest_conv, orient_previous, R_new, num_esmax, num_es1,
            outer_iter);

        if (!maybeSkipAccurateViaVariance(middle_point)) {
            evaluateAccurateEnergyAndForce(middle_point, potential);
        }

        if (isFinalConvergenceReached(middle_point, stop_citeria_dimer.force)) {
            log_man << "Final convergence obtained after " << outer_iter + 1
                    << " relaxation phases (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            break;
        }
    }

    if (outer_iter == max_iter_new_pairs.outer) {
        log_man << "Maximum number of outer iterations ("
                << max_iter_new_pairs.outer << ") reached.\n";
    }
    totalIterations = outer_iter + 1;

    return {curvature, orient};
}

void AtomicDimer::execute(pot::PotentialWrapper& general_potential)
{
    gpr::Observation middle_point;

    gpr::FieldMatrixd E_gp;
    gpr::Coord orient;
    gpr::Coord orient_old;
    std::chrono::duration<double> elp_time;
    auto start = std::chrono::steady_clock::now();
    std::pair<double, gpr::Coord> eigen_data;

    if (!isAtomsConfigurationCorrect()) {
        log_man
            << "Error! The structure of atoms configuration is incorrect!\n";
        return;
    }

    gpr::coord::normalizeRow(orient_init, 0);
    middle_point.R = middle_point_init.R;
    orient = orient_init;

    // 1) Evaluate accurate energy E0 and force F0 at the middle point R0
    evaluateAccurateEnergyAndForceAtMidPoint(middle_point, general_potential);

    // 2) Check final convergence using accurate force F0
    if (isFinalConvergenceReached(middle_point, stop_citeria_dimer.force)) {
        log_man << "Final convergence obtained in the beginning ("
                << getNumEvaluations() << " image evaluations).\n";
        eigen_data.first = 0;
        eigen_data.second = orient_init;
        assignFinalResults(middle_point, eigen_data);
        const double elapsed_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          start)
                .count();
        logPhaseTimingSummary(elapsed_seconds);
        return;
    }

    if (max_iter_init_rot.outer > 0) {
        // 3) Evaluate energy E1 and force F1 at R1
        updateLocation(orient, middle_point.R, image1.R);
        evaluateAccurateEnergyAndForce(image1, general_potential);

        // 5) Repeat initial rotations until rotational convergence
        performInitialRotations(middle_point, orient, general_potential);
    }

    if (all_obs.R.rows() < 2) {
        updateLocation(orient, middle_point.R, image1.R);
        evaluateAccurateEnergyAndForce(image1, general_potential);
        log_man << "Evaluated image 1 of the dimer for the initial GP model.\n";
    }

    // 6) Repeat GPR iterations until final convergence
    eigen_data = performGPRIterations(middle_point, orient, general_potential);

    assignFinalResults(middle_point, eigen_data);

    if (debug_level == DEBUG_L1) {
        log_man << "\n";
        log_man << "Call statistics:\n";
        log_man << " General potential: " << getTotalForceCalls() << "\n";
        log_man << " GPR     potential: " << getTotalGPRForceCalls() << "\n";
        log_man << "\n";
    }

    elp_time = std::chrono::steady_clock::now() - start;
    log_man << "Elapsed time: " << elp_time.count() << "s\n";
    logPhaseTimingSummary(elp_time.count());

    log_man << middle_point.R << '\n';
    log_man << middle_point.E << '\n';
    log_man << middle_point.G << '\n';
}

} /* namespace atmd */
