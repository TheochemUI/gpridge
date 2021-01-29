/*
 * GPR.cpp
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimer.h"

#include <Eigen/Cholesky>
#include <cmath>
#include <limits>
#include <chrono>

#include "../backend/DistibutionFunctions.h"
#include "Enums.h"
#include "auxiliary/AdditionalFunctionality.h"
#include "auxiliary/Distance.h"
#include "auxiliary/ProblemSetUp.h"
#include "dimer/LBFGS.h"
#include "ml/GaussianProcessRegression.h"
#include "observation_models/LikGaussian.h"

namespace atmd {

AtomicDimer::AtomicDimer()
{
    clear();

    // Assume cubic cell
    cell_dimensions[0] = {15.3455999999999992, 0., 0.};
    cell_dimensions[1] = {0., 21.7020000000000017, 0.};
    cell_dimensions[2] = {0., 0., 100.0000000000000000};
    
    gpr_model = new gpr::GaussianProcessRegression();
}

AtomicDimer::~AtomicDimer()
{
    if (gpr_model != nullptr) {
        delete gpr_model;
        gpr_model = nullptr;
    }
    
    clear();
}

void AtomicDimer::clear()
{
    atom_config.clear();
    cell_dimensions[0] = {};
    cell_dimensions[1] = {};
    cell_dimensions[2] = {};
    orient_init.clear();
    
    middle_point_init.clear();
    image1.clear();
    all_obs.clear();
    
    E_zero_level.clear();
    stop_citeria_dimer.clear();
    stop_citeria_gpr.clear();
    
    dimer_sep = 0.;

    max_iter_init_rot.setZero();
    max_iter_new_pairs.setZero();
    max_iter_relax_rot.setZero();

    ratio_at_limit = 0;
    actdist_fro = 0.;
    num_bigiter_initparam = 0;
    
    curvature_final = 0.;

    gpr_model = nullptr;
}

void AtomicDimer::evaluateAccurateEnergyAndForceAtMidPoint(Observation& middle_point)
{
    aux::ProblemSetUp problem_setup;

    if (middle_point_init.E.isEmpty()) {
        // Calculate energy and gradient at the middle point of the dimer
        problem_setup.generalPotential(atom_config, cell_dimensions, middle_point);
        
        // OR call for
        // callGeneralPotentialFromEON(...);
        
        // Set zero level of biased potential to the energy of the middle point of
        // the initial dimer
        E_zero_level = middle_point.E;
        middle_point.E.setZero();
        problem_setup.cutOffEnergy(E_zero_level, all_obs.E);

        // Assemble coordinates, energy and gradients of all Observation& points
        all_obs.append(middle_point);
    }
    else {
        E_zero_level = middle_point_init.E;
        
        problem_setup.generalPotential(atom_config, cell_dimensions, middle_point);
        
        // OR call for
        // callGeneralPotentialFromEON(...);
        
        middle_point.E = middle_point_init.E;
        middle_point.G = middle_point_init.G;
        problem_setup.cutOffEnergy(E_zero_level, middle_point.E);
        
        all_obs.R = middle_point_init.R;
        all_obs.E = middle_point_init.E;
        all_obs.G = middle_point_init.G;
        problem_setup.cutOffEnergy(E_zero_level, all_obs.E);
    }
}

void AtomicDimer::updateLocation(const gpr::Coord orient,
                                 const gpr::Coord& middle_point,
                                 gpr::Coord& new_point)
{
    new_point = middle_point + orient * dimer_sep;
}

void AtomicDimer::evaluateAccurateEnergyAndForce(Observation& obs)
{
    aux::ProblemSetUp problem_setup;

    problem_setup.generalPotential(atom_config, cell_dimensions, obs);
    
    // OR call for
    // callGeneralPotentialFromEON(...);
    
    problem_setup.cutOffEnergy(E_zero_level, obs.E);
    
    all_obs.append(obs);
}

bool AtomicDimer::isFinalConvergenceReached(const Observation& middle_point,
                                            const double stop_criteria)
{
    // TODO: check if the implementation is fine. In matlab it is done as `max(abs(G_R))`
    double max_value = middle_point.G.getMaxAbsElt();

    if (max_value < stop_criteria) return true;

    return false;
}

bool AtomicDimer::isRotationalConvergenceReached(const gpr::Coord& orient,
                                                 Observation& middle_point)
{
    gpr::Coord F_rot;
    dimer::LBFGS lbfgs_dimer;
    gpr::Coord G_loc;
    bool is_convergence_rached = false;

    G_loc = middle_point.G;
    G_loc.append(image1.G);

    lbfgs_dimer.rotateForce(G_loc, orient, dimer_sep, F_rot);

    double F_0 = sqrt(F_rot.dot(F_rot));
    double C_0 = (image1.G - middle_point.G).dot(orient) / dimer_sep;
    double dtheta = 0.5 * atan(0.5 * F_0 / fabs(C_0));
    
    if (dtheta <= stop_citeria_dimer.angle_rotation)
        is_convergence_rached = true;
    else
        is_convergence_rached = false;
    
    return is_convergence_rached;
}

bool AtomicDimer::rotateDimer(const double stop_criteria,
                              gpr::Coord& orient,
                              Rotinfo& rot_info,
                              Observation& middle_point,
                              Observation& approx_obs)
{
    dimer::LBFGS lbfgs_dimer;
    Observation observed;   // observed coordinates, energy and gradient of the
                            // middle point and the image 1
    Observation reduced_obs;
    gpr::Coord orient_old;
    double curv_dummy = 0;        // dummy variable
    double curv_estim_dummy = 0;  // dummy variable
    bool terminate_loop = false;

    // if necessary, rotate the dimer and re-calculate approximated energy and
    // gradient at image 1
    orient_old = orient;

    lbfgs_dimer.rotateDimer(middle_point.R, orient_old, approx_obs.G, POTENTIAL_GP,
                            dimer_sep, stop_criteria, curv_estim_dummy, all_obs,
                            gpr_model, rot_info,
                            orient, curv_dummy, observed);
    
    if (!observed.R.isEmpty()) {
        // TODO: refactor, this looks like updateLocation() method
        for(Index_t n = 0; n < approx_obs.R.getNj(); ++n) {
            approx_obs.R(1, n) = middle_point.R(0, n) + orient(0, n) * dimer_sep;
        }
        
        // TODO: optimize!
        // Strictly speaking, this copy is unnecessary. We can modify
        // calculatePotential() method to consider only slice from the
        // input data sets
        reduced_obs.R.append(approx_obs.R, 1);
        
        // TODO: check, is it fine to double the rows?
        reduced_obs.R.append(approx_obs.R, 1);
//        reduced_obs.G.append(approx_obs.G, 1);
//        reduced_obs.E.resize(1, 1);
//        reduced_obs.E(0, 0) = approx_obs.E(0, 1);
        
        gpr_model->calculatePotential(reduced_obs);
        
        for(Index_t j = 0; j < approx_obs.R.getNj(); ++j) {
            approx_obs.R(1, j) = reduced_obs.R(0, j);
            approx_obs.G(1, j) = reduced_obs.G(0, j);
        }
        approx_obs.E(0, 1) = reduced_obs.E(0, 0);
            
        terminate_loop = checkRotationalConvergence(orient, orient_old, stop_criteria);
    } else {
        terminate_loop = true;
    }
    
    return terminate_loop;
}

bool AtomicDimer::checkRotationalConvergence(const gpr::Coord& orient, const gpr::Coord& orient_old,
                                const double stop_criteria)
{
    if (acos(orient.dot(orient_old)) < stop_criteria) {
        return true;
    }
    return false;
}

double AtomicDimer::translateDimer(const Observation& middle_point,
                                 const gpr::Coord& orient,
                                 const Observation& approx_obs,
                                 TransInfo& trans_info,
                                 gpr::Coord& R_new)
{
//    middle_point, orient, approx_obs, trans_info, R_new
    dimer::LBFGS lbfgs_dimer;
    double curv = 0.;
    gpr::Coord G_R01_approx_negative;

    G_R01_approx_negative.resize(1, approx_obs.G.getNj());

    for (Index_t j = 0; j < approx_obs.G.getNj(); ++j) {
        curv += (approx_obs.G(1, j) - approx_obs.G(0, j)) * orient(0, j);
        G_R01_approx_negative(0, j) = -approx_obs.G(0, j);
    }
    curv /= dimer_sep;

    lbfgs_dimer.translateDimer(middle_point.R, orient, G_R01_approx_negative, curv,
                               transition_param, trans_info, R_new);
    
    return curv;
}

bool AtomicDimer::updateActiveFrozenAtoms(const gpr::Coord& R_new,
                                          Rotinfo& rot_info,
                                          TransInfo& trans_info,
                                          ConfInfo& conf_info,
                                          ConfInfo& conf_info_inactive)
{
    aux::ProblemSetUp setup;
    bool atoms_were_updated = false;
    
    if (std::isfinite(actdist_fro)) {
        atoms_were_updated = setup.activateFrozenAtoms(R_new, actdist_fro,
                                                       conf_info,
                                                       conf_info_inactive);
        if (atoms_were_updated) {
            gpr::Field<double> dummy;
            gpr::Field<double> dist;

            dummy.resize(1, 1);
            dummy[0] = 1.;

            log_man << "More frozen atoms activated. Now "
                    << conf_info.conf_fro.getNi() / 3 << " active and "
                    << conf_info_inactive.conf_fro.getNi() / 3
                    << " inactive frozen atoms.\n";
            
            gpr_model->getSexpAtCovarianceFunction()->setConfInfo(conf_info);
            gpr_model->setHyperparameters(all_obs, conf_info, true, false, false);

           
            rot_info.clearOld();
            rot_info.cgiter_rot = 0;
            
            trans_info.clear();
            trans_info.zeroV = 1;
        }
    }
    
    return atoms_were_updated;
}

bool AtomicDimer::limitTranslation(const gpr::Coord& R, const ConfInfo& conf_info,
                                   TransInfo& trans_info, gpr::Coord& R_new)
{
    aux::Distance distance;
    gpr::Field<double> R_diff;
    gpr::Field<double> dist;
    gpr::Field<double> step_length_atomwise;
    double tmp = 0.;
    double step_coeff = 0.;
    gpr::Field<double> steplength_atomwise_limit;
    bool step_length_is_larger_than_limit = false;
    
    R_diff = R_new - R;

    // atom-wise step lengths
    step_length_atomwise.resize(R.getNi(), R.getNj() / 3);
    for (Index_t i = 0; i < R_new.getNi(); ++i) {
        for (Index_t j = 0; j < R_new.getNj(); j += 3) {
            double x = R_new(i, j) - R(i, j);
            double y = R_new(i, j + 1) - R(i, j + 1);
            double z = R_new(i, j + 2) - R(i, j + 2);
            step_length_atomwise[j / 3] += sqrt(x * x + y * y + z * z);
        }
    }

    distance.mindist_interatomic(R, conf_info, dist);
    steplength_atomwise_limit.resize(dist.getSize());
    tmp = 0.5 * (1. - ratio_at_limit);
    for (Index_t n = 0; n < steplength_atomwise_limit.getSize(); ++n) {
        steplength_atomwise_limit[n] = tmp * dist[n];
    }

    for (Index_t n = 0; n < steplength_atomwise_limit.getSize(); ++n) {
        if (step_length_atomwise[n] > 0.99 * steplength_atomwise_limit[n]) {
            step_length_is_larger_than_limit = true;
            break;
        }
    }

    if (step_length_is_larger_than_limit) {
        step_coeff = std::numeric_limits<double>::max();
        for (Index_t n = 0; n < steplength_atomwise_limit.getSize(); ++n) {
            tmp = steplength_atomwise_limit[n] / step_length_atomwise[n];
            if (tmp < step_coeff) { step_coeff = tmp; }
        }
        step_coeff *= 0.99;

        R_new = R + (R_new - R) * step_coeff;

        trans_info.clear();
        trans_info.zeroV = 1;
    }

    return step_length_is_larger_than_limit;
}

bool AtomicDimer::isInterAtomicDistanceTooBig(const gpr::Coord& R_new,
                                              const gpr::Coord& R_all,
                                              const ConfInfo& conf_info,
                                              Index_t& num_es1)
{
    bool res = false;
    aux::Distance distance;
    gpr::Field<double> dist;
    double disp1D_nearest;
    
    distance.dist_max1Dlog(R_new, R_all, conf_info, dist);
    disp1D_nearest = dist.getMinElt();
    
    if (disp1D_nearest > fabs(log(ratio_at_limit))) {
        ++num_es1;
        res = true;
    }

    return res;
}

Index_t AtomicDimer::getNumEvaluations()
{
    // size(E_all,1)-N_obs_init
    return (Index_t)(all_obs.E.getNi() - E_all_init.getNi());
}

void AtomicDimer::checkIfMaxIterReachedAndPrintWarning(
    const Index_t iter_counter, const Index_t iter_limit, const std::string& message)
{
    if (iter_counter == iter_limit - 1) {
        log_man << "WARNING: Maximum number of iterations "
                << iter_counter << " was reached during the " << message << ".\n";
    }
}

void AtomicDimer::defineStartPath(const gpr::Coord& R_latest_conv,
                                  const gpr::Coord& orient_latest_conv,
                                  const gpr::Coord& orient_init_gpr,
                                  gpr::Coord& R_previous,
                                  gpr::Coord& orient_previous,
                                  Observation& middle_point,
                                  gpr::Coord& orient)
{
    if (assume_many_iterations || R_previous.isEmpty()) {
        if (!R_latest_conv.isEmpty()) {
            middle_point.R = R_latest_conv;
            orient = orient_latest_conv;
            log_man << "Started relaxation phase from the latest converged dimer.\n";
        } else {
            middle_point.R = middle_point_init.R;
            orient = orient_init_gpr;
            log_man << "Started relaxation phase from the initial location.\n";
        }
    } else {
        middle_point.R = R_previous;
        orient = orient_previous;
        log_man << "Started relaxation phase where the previous one stopped.\n";
        R_previous.clear();
        orient_previous.clear();
    }
}

void AtomicDimer::performInitialRotations(Observation& middle_point,
                                          gpr::Coord& orient)
{
    gpr::Coord temp;
    Index_t outer_iter;
    gpr::Coord orient_old;
    Rotinfo rot_info;           // Information on rotation
    Observation approx_obs;
    double stop_citeria_gpr_init;
    
    stop_citeria_gpr_init = std::min(0.01,
                                     stop_citeria_dimer.angle_rotation * 0.1);
    
    for (outer_iter = 0; outer_iter < max_iter_init_rot.outer;
         ++outer_iter) {
        
        log_man << "Outer rotational iteration: " << outer_iter << "\n";
        
        // 5.d) Check rotational convergence using accurate forces F0 and F1 (not
        //    invoked in MATLAB)
        if (isRotationalConvergenceReached(orient, middle_point)) {
            log_man << "Rotated the initial dimer in " << outer_iter + 1
                      << " outer"
                         " iterations (total number of image evaluations: "
                      << getNumEvaluations() << ").\n";
            break;
        }
        
        // 5.a) Update the GP model based on the energy and force evaluations
        gpr_model->setHyperparameters(all_obs, conf_info);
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
       
        rot_info.clear();
        rot_info.num_cgiter_rot = middle_point.R.getNj();
        rot_info.num_lbfgsiter_rot = middle_point.R.getNj();
        
        // 5.b) Rotate the dimer until rotational convergence using the GP
        // approximation of the energy gradient.
        Index_t inner_iter;
        for (inner_iter = 0; inner_iter < max_iter_init_rot.inner;
             ++inner_iter) {
            log_man << " Inner rotational iteration: " << inner_iter << "\n";
            bool terminate_loop = rotateDimer(stop_citeria_gpr_init,
                                              orient, rot_info,
                                              middle_point, approx_obs);
            if (terminate_loop) break;
        }
        checkIfMaxIterReachedAndPrintWarning(inner_iter,
                                             max_iter_init_rot.inner,
                                             "dimer rotation");
       
        if (inner_iter == 0) {
            log_man << "Rotated the initial dimer in " << outer_iter + 1
                << " outer iterations (total number of image evaluations: "
                << getNumEvaluations() << ").\n";
            log_man << "WARNING: Dimer orientation converged on the GP surface (stop criteria = " << stop_citeria_gpr_init << "), but not on the true PES (stop criteria = " << stop_citeria_dimer.angle_rotation << ").\n";
            break;
        }
        else {
            if (outer_iter > 0) {
                if (checkRotationalConvergence(orient, orient_old, stop_citeria_dimer.angle_rotation)) {
                    log_man <<"Rotated the initial dimer in " << outer_iter + 1
                    << " outer iterations (total number of image evaluations: "
                    << getNumEvaluations() << ".\n";
                    break;
                }
            }
            // 5.c) Evaluate accurate energy E1 and force F1 at R1.
            updateLocation(orient, middle_point.R, image1.R);
            evaluateAccurateEnergyAndForce(image1);
        }
    }
    checkIfMaxIterReachedAndPrintWarning(outer_iter,
                                         max_iter_init_rot.outer,
                                         "initial rotations");
}

double AtomicDimer::performRotationAndTranslationWithGPR(const double stop_dimer_gp,
                                                  Observation& middle_point,
                                                  gpr::Coord& orient,
                                                  gpr::Coord& R_latest_conv,
                                                  gpr::Coord& R_previous,
                                                  gpr::Coord& orient_latest_conv,
                                                  gpr::Coord& orient_previous,
                                                  gpr::Coord& R_new,
                                                  Index_t& num_esmax,
                                                  Index_t& num_es1)
{
    Rotinfo rot_info;               // Information on rotation
    TransInfo trans_info;           // Information on translation
    Observation approx_obs;
    gpr::Coord temp;
    Index_t inner_iter;
    double curvature = 0.;
    
    rot_info.clear();
    rot_info.num_cgiter_rot = middle_point.R.getNj();
    rot_info.num_lbfgsiter_rot = middle_point.R.getNj();
    
    trans_info.clear();
    trans_info.zeroV = 1;
    trans_info.num_cgiter_trans = middle_point.R.getNj();
    trans_info.num_lbfgsiter_trans = middle_point.R.getNj();
    
    for (inner_iter = 0; inner_iter < max_iter_new_pairs.inner;
         ++inner_iter) {
        
        log_man << " Inner relaxation iteration: " << inner_iter << "\n";

        // Calculate approximated energy and gradient at the middle point
        // and image 1 of the dimer
        approx_obs.R = middle_point.R;
        updateLocation(orient, middle_point.R, temp);
        approx_obs.R.append(temp);
        gpr_model->calculatePotential(approx_obs);

        // Stop the relaxation phase if converged
        // TODO: move evaluation to something similar to isFinal0ConvergenceReached
        if (approx_obs.G.getMaxAbsEltInSlice(0) < stop_dimer_gp) {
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
            log_man << "Stopped relaxation phase: maximum number of inner iterations "
                        << inner_iter + 1 << " reached.\n";
            ++num_esmax;
            break;
        }

        // Use LBFGS to rotate and translate the dimer
        curvature = performRotationAndTranslationPure(middle_point,
                                                      approx_obs,
                                                      orient,
                                                      R_new,
                                                      rot_info,
                                                      trans_info);
        
        // Check if new active frozen atoms and update 'conf_info' and 'conf_info_inactive'
        if (updateActiveFrozenAtoms(R_new, rot_info, trans_info, conf_info,
                                    conf_info_inactive)) {
            log_man << "updateActiveFrozenAtoms\n";
            gpr_model->optimize(all_obs);
        }
        
        // Limit the move if any atom-wise step length is larger than
        // 99 % of 0.5*(1-'ratio_at_limit') times the minimum inter-atomic distance
        if (limitTranslation(middle_point.R, conf_info, trans_info, R_new)) {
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
        // |log(r_im/r_nearobs)| < |log(ratio_at_limit)| ( = |log(2/3)| = 0.4055 )
        if (inner_iter > 0)
        {
            if (isInterAtomicDistanceTooBig(R_new, all_obs.R, conf_info, num_es1)) {
                log_man
                    << "Stopped the relaxation phase after " << inner_iter + 1
                    << " inner iterations: inter-atomic distance changes too"
                       " much compared to 'nearest' observed data point.\n";
                break;
            }
        }
        
        // Otherwise accept the step and continue the relaxation
        middle_point.R = R_new;
    }
    
    return curvature;
}

double AtomicDimer::performRotationAndTranslationPure(Observation& middle_point,
                                                      Observation& approx_obs,
                                                      gpr::Coord& orient,
                                                      gpr::Coord& R_new,
                                                      Rotinfo& rot_info,
                                                      TransInfo& trans_info)
{
    double curvature = 0.;
    
    // If necessary, rotate the dimer and re-calculate approximated
    // energy and gradient at image 1
    for (Index_t inner_iter_rot = 0;
         inner_iter_rot < max_iter_relax_rot.inner; ++inner_iter_rot) {
        log_man << "  Inner rotational iteration: " << inner_iter_rot << "\n";
        bool terminate_loop = rotateDimer(stop_citeria_gpr.angle_rotation, orient, rot_info,
                    middle_point, approx_obs);
        
        if (terminate_loop) break;
    }
    rot_info.deltaR_mem.clear();
    rot_info.deltaF_mem.clear();

    // Translate the dimer
    curvature = translateDimer(middle_point, orient, approx_obs, trans_info, R_new);
    
    return curvature;
}

std::pair<double, gpr::Coord> AtomicDimer::performGPRIterations(Observation& middle_point,
                                                                gpr::Coord& orient)
{
    gpr::Coord orient_init_gpr;     // Initial orientation before applying GPR???
    gpr::Coord R_previous;
    gpr::Coord R_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord orient_latest_conv;
    gpr::Coord R_new;
    gpr::Coord temp;                // Just a helper
    Observation approx_obs;         // Approximated observation at image1
    double stop_dimer_gp = 0.;
    Index_t outer_iter;
    Index_t num_esmax = 0;
    Index_t num_es1 = 0;            // FIXME:: this variable is reduntant
    double curvature = 0.;
    
    orient_init_gpr = orient;
    
    for (outer_iter = 0; outer_iter < max_iter_new_pairs.outer;
         ++outer_iter) {
        
        log_man << "Outer relaxation iteration: " << outer_iter << "\n";
        
        // 6.a) Update the GP model based on the energy and force evaluations.
        bool update_sexpat_param = false;
        if (outer_iter < 1 ||
            conf_info.n_pt > gpr_model->getSexpAtCovarianceFunction()->getLengthScaleRef().getNj()) {
            update_sexpat_param = true;
        }
        gpr_model->setHyperparameters(all_obs, conf_info, update_sexpat_param);
        gpr_model->optimize(all_obs);
        
        // Ddefine the convergence threshold for the relaxation phase
        if (divisor_stop_criteria_gpr > 0) {
            // If this option is set on, the GP convergence threshold is
            // 1/'divisor_stop_criteria_gpr' of the smallest accurate 'maxF_R'
            // obtained so far, but not less than 1/10 of the final threshold
            stop_dimer_gp = std::max(
                                middle_point.G.getMaxAbsElt() / divisor_stop_criteria_gpr,
                                stop_citeria_dimer.force * 0.1
                                );
        } else {
            // otherwise the GP convergence threshold is always 1/10 of the final threshold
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
        performRotationAndTranslationWithGPR(stop_dimer_gp,
                                             middle_point,
                                             orient,
                                             R_latest_conv,
                                             R_previous,
                                             orient_latest_conv,
                                             orient_previous,
                                             R_new,
                                             num_esmax,
                                             num_es1);
        
        // 6.c) Evaluate accurate energy E0 and force F0 at R0.
        evaluateAccurateEnergyAndForce(middle_point);
        
        // 6.d) Check final convergence using accurate force F0.
        if (isFinalConvergenceReached(middle_point, stop_citeria_dimer.force)) {
            log_man
                << "Final convergence obtained after " << outer_iter + 1
                << " relaxation phases (total number of image evaluations: "
                << getNumEvaluations() << ").\n";
            break;
        }
    }
    
    if (outer_iter == max_iter_new_pairs.outer) {
        log_man << "Maximum number of outer iterations ("
                    << max_iter_new_pairs.outer << ") reached.\n";
    }
    
    return {curvature, orient};
}

void AtomicDimer::execute()
{
    
    
    Observation middle_point;   // Observation at the middle point: coordinates,
                                // energy and gradient
    
    gpr::Field<double> E_gp;    // Vector gathering approximated energy of the
                                // middle point of the dimer for each inner iteration
    gpr::Coord orient;          // Unit vector along the direction of the dimer
    gpr::Coord orient_old;      // Unit vector along the direction of the dimer
                                // form the previous iteration

    

    std::chrono::duration<double> elp_time;
    auto start = std::chrono::steady_clock::now();
    
    orient_init.normalizeRow(0);
    middle_point.R = middle_point_init.R;
    orient = orient_init;
    
    // 1) Evaluate accurate energy E0 and force F0 at the middle point R0
    evaluateAccurateEnergyAndForceAtMidPoint(middle_point);

    // 2) Check final convergence using accurate force F0
    if (isFinalConvergenceReached(middle_point, stop_citeria_dimer.force)) {
        log_man << "Final convergence obtained in the beginning ("
                << getNumEvaluations() << " image evaluations).\n";
        return;
    }

    if (max_iter_init_rot.outer > 0) {
        // 3) Evaluate energy E1 and force F1 at R1
        updateLocation(orient, middle_point.R, image1.R);
        evaluateAccurateEnergyAndForce(image1);
        
        // 5) Repeat initial rotations until rotational convergence
        performInitialRotations(middle_point, orient);
    }
    
    if (all_obs.R.getNi() < 2) {
        updateLocation(orient, middle_point.R, image1.R);
        evaluateAccurateEnergyAndForce(image1);
        log_man << "Evaluated image 1 of the dimer for the initial GP model.\n";
    }
    
    // 6) Repeat GPR iterations until final convergence
    auto eigen_data = performGPRIterations(middle_point, orient);
    
    middle_point_final.R = middle_point.R;
    middle_point_final.E = middle_point.E;
    middle_point_final.G = middle_point.G;
    curvature_final = eigen_data.first;
    orient_final = eigen_data.second;
    
    elp_time = std::chrono::steady_clock::now() - start;
    log_man << "Elapsed time: " << elp_time.count() << "s\n";
    
    middle_point_final.R.print();
    middle_point_final.E.print();
    middle_point_final.G.print();
}

} /* namespace gpr */
