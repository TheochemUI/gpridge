/*
 * AtomicDimer.inl
 *
 *  Created on: 18 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ATOMICDIMER_INL_
#define GPR_ATOMICDIMER_INL_

#define H5_USE_EIGEN
#include <highfive/H5Easy.hpp>

#ifdef H5_USE_EIGEN
#include <Eigen/Eigen>
#endif

namespace atmd {

inline double AtomicDimer::calculateCurvature(
    const gpr::Coord& orient, const gpr::Observation& approx_obs)
{
    double curvature = 0.;

    for (gpr::Index_t j = 0; j < approx_obs.G.getNumCols(); ++j) {
        curvature += (approx_obs.G(1, j) - approx_obs.G(0, j)) * orient(0, j);
    }
    curvature /= dimer_sep;

    return curvature;
}

inline Eigen::VectorXd AtomicDimer::getFinalForceAtMidPoint()
{
    Eigen::VectorXd force(middle_point_final.G.getNumCols());

    for (gpr::Index_t n = 0; n < force.rows(); ++n)
        force(n) = middle_point_final.G(0, n);

    return force;
}

inline Eigen::VectorXd AtomicDimer::getFinalCoordOfMidPoint()
{
    Eigen::VectorXd coord(middle_point_final.R.getNumCols());

    for (gpr::Index_t n = 0; n < coord.rows(); ++n)
        coord(n) = middle_point_final.R(0, n);

    return coord;
}

inline gpr::Index_t AtomicDimer::getTotalForceCalls()
{
    return num_of_gen_potential_calls;
}

inline gpr::Index_t AtomicDimer::getTotalGPRForceCalls()
{
    return num_of_gpr_potential_calls;
}

inline gpr::Index_t AtomicDimer::getIterations()
{
    return totalIterations;
}

inline double AtomicDimer::getFinalEnergy()
{
    return middle_point_final.E(0, 0);
}

inline double AtomicDimer::getFinalCurvature()
{
    return curvature_final;
}

inline gpr::Coord* AtomicDimer::getFinalOrientation()
{
    return &orient_final;
}

inline gpr::Coord& AtomicDimer::getMidPointCoordForAllObservationPointsRef()
{
    return all_obs.R;
}

/**
 * @brief Return energies for all observation points.
 */
inline gpr::Field<double>& AtomicDimer::getEnergyForAllObservationPointsRef()
{
    return all_obs.E;
}

/**
 * @brief Return gradients for all observation points.
 */
inline gpr::Coord& AtomicDimer::getGradientForAllObservationPointsRef()
{
    return all_obs.G;
}

/**
 * @brief Get GPR model.
 */
inline gpr::GaussianProcessRegression* AtomicDimer::getGPRModel()
{
    return gpr_model;
}

inline void AtomicDimer::setAtomsConfiguration(
    const gpr::AtomsConfiguration& _atoms_config)
{
    atoms_config = _atoms_config;
}

inline void AtomicDimer::assignFinalResults(
    const gpr::Observation& middle_point,
    const std::pair<double, gpr::Coord>& eigen_data)
{
    middle_point_final.R = middle_point.R;
    middle_point_final.E = middle_point.E;
    middle_point_final.G = middle_point.G;
    curvature_final = eigen_data.first;
    orient_final = eigen_data.second;
}

template <typename T>
void AtomicDimer::callGeneralPotentialFromEON(
    const gpr::vector3_reg (&cell_dimensions)[3], gpr::Observation& mid_point,
    T& potential)
{
    long N;
    const double* R;
    const int* atomicNrs;
    double* F;
    double* U;
    double variance_dummy = 0.0;
    const double box[9] = {
        cell_dimensions[0].x, cell_dimensions[0].y, cell_dimensions[0].z,
        cell_dimensions[1].x, cell_dimensions[1].y, cell_dimensions[1].z,
        cell_dimensions[2].x, cell_dimensions[2].y, cell_dimensions[2].z};

    // FIXME: check if the size is correct!!!
    mid_point.E.resize(mid_point.R.getNumRows(), 1);
    mid_point.G.resize(mid_point.R.getNumRows(), mid_point.R.getNumCols());

    // Total number of moving atoms
    N = mid_point.R.getNumPoints();

    // Position at middle point
    R = mid_point.R.getInternalVector().data();

    // Force at middle point
    F = mid_point.G.getInternalVector().data();

    // Energy at middle point
    U = mid_point.E.getInternalVector().data();

    // FIXME: Maybe ditch atomicNrs altogether?
    // Atom types
    atomicNrs = reinterpret_cast<const int*>(
        atoms_config.is_frozen.getInternalVector().data());

    // Call for the potential calculations
    potential.force(N, R, atomicNrs, F, U, &variance_dummy, box);
}

template <typename TargetPot, typename BasePot>
void AtomicDimer::evaluateAccurateEnergyAndForceAtMidPoint(
    gpr::Observation& middle_point)
{
    TargetPot& tpot = *static_cast<TargetPot*>(tpot_ptr);
    BasePot& bpot = *static_cast<BasePot*>(bpot_ptr);
    aux::ProblemSetUp problem_setup;

    if (middle_point_init.E.isEmpty()) {
        // Calculate energy and gradient at the middle point of the dimer
        problem_setup.calculateGeneralPotential(atoms_config, cell_dimensions,
                                                middle_point, tpot,
                                                num_of_gen_potential_calls);
        log_man << "Target Potential @ midpoint\n E=" << middle_point.E.norm()
                << ", |F|=" << middle_point.G.norm() << "\n";

        E_target_zero_level = middle_point.E;
        middle_point.E.setZero();
        // problem_setup.cutOffEnergy(E_zero_level, all_obs.E);
        gpr::Observation base = middle_point;

        problem_setup.calculateGeneralPotential(atoms_config, cell_dimensions,
                                                base, bpot,
                                                num_of_gen_potential_calls);
        log_man << "Base Potential @ midpoint\n E=" << base.E.norm()
                << ", |F|=" << base.G.norm() << "\n";
        E_base_zero_level = base.E;

        // Start working on the difference
        middle_point.E.setZero();
        middle_point.G -= base.G;

        // Assemble coordinates, energy and gradients of all Observation& points
        all_obs.append(middle_point);
    }
}

template <typename Pot>
void AtomicDimer::evaluateAccurateEnergyAndForce(gpr::Observation& obs,
                                                 Pot& general_potential)
{
    aux::ProblemSetUp problem_setup;

    problem_setup.calculateGeneralPotential(atoms_config, cell_dimensions, obs,
                                            general_potential,
                                            num_of_gen_potential_calls);

    // OR call for
    // callGeneralPotentialFromEON(...);

    problem_setup.cutOffEnergy(E_target_zero_level, obs.E);

    all_obs.append(obs);
}

template <typename TargetPot, typename BasePot>
void AtomicDimer::evaluateAccurateEnergyAndForce(gpr::Observation& obs)
{
    TargetPot& tpot = *static_cast<TargetPot*>(tpot_ptr);
    BasePot& bpot = *static_cast<BasePot*>(bpot_ptr);

    aux::ProblemSetUp problem_setup;

    problem_setup.calculateGeneralPotential(atoms_config, cell_dimensions, obs,
                                            tpot, num_of_gen_potential_calls);
    log_man << "Target Potential E=" << obs.E.norm() << ", |F|=" << obs.G.norm()
            << "\n";

    gpr::Observation base = obs;

    problem_setup.calculateGeneralPotential(atoms_config, cell_dimensions, base,
                                            bpot, num_of_gen_potential_calls);
    log_man << "Base Potential E=" << base.E.norm() << ", |F|=" << base.G.norm()
            << "\n";

    // OR call for
    // callGeneralPotentialFromEON(...);

    problem_setup.cutOffEnergy(E_target_zero_level, obs.E);
    problem_setup.cutOffEnergy(E_base_zero_level, base.E);

    gpr::Observation diff_obs;
    diff_obs.R = obs.R;
    diff_obs.E = obs.E - base.E;
    diff_obs.G = obs.G - base.G;

    all_obs.append(diff_obs);
}

template <typename Pot>
void AtomicDimer::performInitialRotations(gpr::Observation& middle_point,
                                          gpr::Coord& orient, Pot& potential)
{
    gpr::Coord temp;
    gpr::Index_t outer_iter;
    gpr::Coord orient_old;
    gpr::LBFGSInfo rot_info;  // Information on rotation
    gpr::Observation approx_obs;
    double stop_citeria_gpr_init;

    stop_citeria_gpr_init =
        std::min(0.01, stop_citeria_dimer.angle_rotation * 0.1);

    // TODO(rg): This can use the writeHDF5 function as well, its the same
    // structure, maybe pass the mode via parameter
    H5Easy::File file("gpr_optim_out.h5", H5Easy::File::Overwrite);
    for (outer_iter = 0; outer_iter < max_iter_init_rot.outer; ++outer_iter) {
        log_man << "Outer rotational iteration: " << outer_iter << "\n";

        // 5.d) Check rotational convergence using accurate forces F0 and F1
        // (not
        //    invoked in MATLAB)
        if (isRotationalConvergenceReached(orient, middle_point)) {
            log_man << "Rotated the initial dimer in " << outer_iter + 1
                    << " outer"
                       " iterations (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            break;
        }

        // 5.a) Update the GP model based on the energy and force evaluations
        gpr_model->setHyperparameters(all_obs, atoms_config);
        gpr_model->optimize(all_obs);

        // Define the initial dimer orientation for the inner iteration loop
        orient_old = orient;
        orient = orient_init;

        // Calculate approximated energy and gradient at the middle point
        // and image 1 of the dimer
        approx_obs.R = middle_point.R;
        updateLocation(orient, middle_point.R, temp);
        approx_obs.R.append(temp);
        gpr_model->calculatePotential(approx_obs);
        H5Easy::dump(
            file,
            "/initial_rotations/" + std::to_string(outer_iter) + "/positions",
            approx_obs.R.extractEigenVector());
        H5Easy::dump(
            file,
            "/initial_rotations/" + std::to_string(outer_iter) + "/gradients",
            approx_obs.G.extractEigenVector());
        H5Easy::dump(
            file,
            "/initial_rotations/" + std::to_string(outer_iter) + "/energy",
            approx_obs.E.extractEigenVector());

        rot_info.clear();
        rot_info.num_cg_iter = middle_point.R.getNumCols();
        rot_info.num_lbfgs_iter = middle_point.R.getNumCols();

        // 5.b) Rotate the dimer until rotational convergence using the GP
        // approximation of the energy gradient.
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
            // 5.c) Evaluate accurate energy E1 and force F1 at R1.
            updateLocation(orient, middle_point.R, image1.R);
            evaluateAccurateEnergyAndForce(image1, potential);
        }
    }
    checkIfMaxIterReachedAndPrintWarning(outer_iter, max_iter_init_rot.outer,
                                         "initial rotations");
}

template <typename TargetPot, typename BasePot>
std::pair<double, gpr::Coord> AtomicDimer::performGPRIterations(
    gpr::Observation& middle_point, gpr::Coord& orient)
{
    gpr::Coord orient_init_gpr;  // Initial orientation before applying GPR???
    gpr::Coord R_previous;
    gpr::Coord R_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord R_new;
    gpr::Observation approx_obs;  // Approximated observation at image1
    double stop_dimer_gp = 0.;
    gpr::Index_t outer_iter;
    gpr::Index_t num_esmax = 0;
    gpr::Index_t num_es1 = 0;  // FIXME:: this variable is reduntant
    double curvature = 0.;
    TargetPot& tpot = *static_cast<TargetPot*>(tpot_ptr);
    BasePot& bpot = *static_cast<BasePot*>(bpot_ptr);

    orient_init_gpr = orient;

    for (outer_iter = 0; outer_iter < max_iter_new_pairs.outer; ++outer_iter) {
        log_man << "Outer relaxation iteration: " << outer_iter << "\n";

        pruneObservedData();

        // 6.a) Update the GP model based on the energy and force evaluations.
        bool update_sexpat_param = false;
        if (outer_iter < 1 ||
            atoms_config.n_pt > gpr_model->getSexpAtCovarianceFunction()
                                    ->getLengthScaleRef()
                                    .getNumCols()) {
            update_sexpat_param = true;
        }
        gpr_model->setHyperparameters(all_obs, atoms_config,
                                      update_sexpat_param);
        gpr_model->optimize(all_obs);

        // Define the convergence threshold for the relaxation phase
        if (divisor_stop_criteria_gpr > 0) {
            // If this option is set on, the GP convergence threshold is
            // 1/'divisor_stop_criteria_gpr' of the smallest accurate 'maxF_R'
            // obtained so far, but not less than 1/10 of the final threshold
            stop_dimer_gp = std::max(
                middle_point.G.getMaxAbsElt() / divisor_stop_criteria_gpr,
                stop_citeria_dimer.force * 0.1);
        } else {
            // otherwise the GP convergence threshold is always 1/10 of the
            // final threshold
            stop_dimer_gp = stop_citeria_dimer.force * 0.1;
        }

        // Define the initial dimer for the relaxation phase
        middle_point.R = middle_point_init.R;
        orient = orient_init_gpr;

        // Define the start path for the relaxation phase
        defineStartPath(R_latest_conv, orient_latest_conv, orient_init_gpr,
                        R_previous, orient_previous, middle_point, orient);

        // 6.b) Rotate and translate the dimer until early stopping or
        // convergence
        //      using the GP approximation of the energy gradient.
        curvature = performRotationAndTranslationWithGPR<TargetPot, BasePot>(
            stop_dimer_gp, middle_point, orient, R_latest_conv, R_previous,
            orient_latest_conv, orient_previous, R_new, num_esmax, num_es1,
            outer_iter);

        // 6.c) Evaluate accurate energy E0 and force F0 at R0.
        aux::ProblemSetUp problem_setup;
        problem_setup.calculateGeneralPotential(atoms_config, cell_dimensions,
                                                middle_point, tpot,
                                                num_of_base_potential_calls);

        // 6.d) Check final convergence using accurate force F0.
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

template <typename TargetPot, typename BasePot>
void AtomicDimer::execute(TargetPot& tpot, BasePot& bpot)
{
    gpr::Observation middle_point;  // Observation at the middle point:
                                    // coordinates, energy and gradient

    gpr::Field<double>
        E_gp;           // Vector gathering approximated energy of the
                        // middle point of the dimer for each inner iteration
    gpr::Coord orient;  // Unit vector along the direction of the dimer
    gpr::Coord orient_old;  // Unit vector along the direction of the dimer
                            // form the previous iteration
    std::chrono::duration<double> elp_time;
    auto start = std::chrono::steady_clock::now();
    std::pair<double, gpr::Coord> eigen_data;

    if (!isAtomsConfigurationCorrect()) {
        log_man
            << "Error! The structure of atoms configuration is incorrect!\n";
        return;
    }

    this->tpot_ptr = &tpot;
    this->bpot_ptr = &bpot;

    orient_init.normalizeRow(0);
    middle_point.R = middle_point_init.R;
    orient = orient_init;

    // 1) Evaluate accurate energy E0 and force F0 at the middle point R0
    evaluateAccurateEnergyAndForceAtMidPoint<TargetPot, BasePot>(middle_point);

    // 2) Check final convergence using accurate force F0
    if (isFinalConvergenceReached(middle_point, stop_citeria_dimer.force)) {
        log_man << "Final convergence obtained in the beginning ("
                << getNumEvaluations() << " image evaluations).\n";
        eigen_data.first = 0;
        eigen_data.second = orient_init;
        assignFinalResults(middle_point, eigen_data);
        return;
    }

    if (max_iter_init_rot.outer > 0) {
        // 3) Evaluate energy E1 and force F1 at R1
        updateLocation(orient, middle_point.R, image1.R);
        evaluateAccurateEnergyAndForce<TargetPot, BasePot>(image1);

        // 5) Repeat initial rotations until rotational convergence
        performInitialRotations(middle_point, orient, tpot);
    }

    if (all_obs.R.getNumRows() < 2) {
        updateLocation(orient, middle_point.R, image1.R);
        evaluateAccurateEnergyAndForce<TargetPot, BasePot>(image1);
        log_man << "Evaluated image 1 of the dimer for the initial GP model.\n";
    }

    // 6) Repeat GPR iterations until final convergence
    eigen_data = performGPRIterations<TargetPot, BasePot>(middle_point, orient);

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

    middle_point.R.print();
    middle_point.E.print();
    middle_point.G.print();
}

template <typename TargetPot, typename BasePot>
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
    aux::ProblemSetUp problem_setup;
    TargetPot& tpot = *static_cast<TargetPot*>(tpot_ptr);
    BasePot& bpot = *static_cast<BasePot*>(bpot_ptr);

    // This now needs to be here since the one in the cpp is not in scope at the
    // time of this call
    auto write_hdf5 = [this](const gpr::Observation& middle_point,
                             const std::string& addl_group, const size_t& idx) {
        H5Easy::File file("gpr_optim_out.h5", H5Easy::File::OpenOrCreate);
        H5Easy::dump(
            file, "/" + addl_group + "/" + std::to_string(idx) + "/positions",
            middle_point.R.extractEigenVector());
        H5Easy::dump(
            file, "/" + addl_group + "/" + std::to_string(idx) + "/gradients",
            middle_point.G.extractEigenVector());
        H5Easy::dump(file,
                     "/" + addl_group + "/" + std::to_string(idx) + "/energy",
                     middle_point.E.extractEigenVector());
    };

    rot_info.clear();
    rot_info.num_cg_iter = middle_point.R.getNumCols();
    rot_info.num_lbfgs_iter = middle_point.R.getNumCols();

    trans_info.clear();
    trans_info.num_cg_iter = middle_point.R.getNumCols();
    trans_info.num_lbfgs_iter = middle_point.R.getNumCols();

    for (inner_iter = 0; inner_iter < max_iter_new_pairs.inner; ++inner_iter) {
        log_man << " Inner relaxation iteration: " << inner_iter << "\n";

        // Calculate approximated energy and gradient at the middle point
        // and image 1 of the dimer
        approx_obs.R = middle_point.R;
        updateLocation(orient, middle_point.R, temp);
        // Augment forces with baseline

        // Point 0 (Middle Point)
        gpr::Observation base_obs_0 = middle_point;
        base_obs_0.R = middle_point.R;
        problem_setup.calculateGeneralPotential(atoms_config, cell_dimensions,
                                                base_obs_0, bpot,
                                                num_of_base_potential_calls);
        base_obs_0.E -= E_base_zero_level;
        log_man << "Base Potential for GPRD MP\n E=" << base_obs_0.E.norm()
                << ", |F|=" << base_obs_0.G.norm() << "\n";

        // Point 1 (Image 1)
        gpr::Observation base_obs_1 = middle_point;
        base_obs_1.R = temp;
        problem_setup.calculateGeneralPotential(atoms_config, cell_dimensions,
                                                base_obs_1, bpot,
                                                num_of_base_potential_calls);
        base_obs_1.E -= E_base_zero_level;
        log_man << "Base Potential for GPRD R1\n E=" << base_obs_1.E.norm()
                << ", |F|=" << base_obs_1.G.norm() << "\n";

        // Handle the shape, since approx_obs also appends
        base_obs_0.G.append(base_obs_1.G);
        base_obs_0.E.append(base_obs_1.E);

        // Add the base potential back to the delta to get the total
        // approximated potential
        approx_obs.R.append(temp);
        gpr_model->calculatePotential(approx_obs);

        approx_obs.G += base_obs_0.G;
        approx_obs.E += base_obs_0.E;

        // Stop the relaxation phase if converged
        // TODO: move evaluation to something similar to
        // isFinal0ConvergenceReached
        if (approx_obs.G.getMaxAbsEltInRow(0) < stop_dimer_gp) {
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

        // Check if new active frozen atoms and update 'atoms_config' and
        // 'atoms_config'
        if (updateActiveFrozenAtoms(R_new, rot_info, trans_info)) {
            log_man << "updateActiveFrozenAtoms\n";
            gpr_model->optimize(all_obs);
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

        write_hdf5(
            middle_point,
            "outer_loop/" + std::to_string(outer_iter_idx) + "/inner_loop",
            inner_iter);
    }
    if (debug_level == DEBUG_L2) writeLatticeData(middle_point);
    write_hdf5(middle_point, "outer_loop", outer_iter_idx);

    return curvature;
}

} /* namespace atmd */

#endif /* GPR_ATOMICDIMER_INL_ */
