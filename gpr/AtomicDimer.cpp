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

    cell_dimensions = {15.3455999999999992, 21.7020000000000017,
                       100.0000000000000000};
    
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
    cell_dimensions = {};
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

    gpr_model = nullptr;
}

void AtomicDimer::evaluateAccurateEnergyAndForceAtMidPoind(Observation& middle_point)
{
    aux::ProblemSetUp problem_setup;

    if (middle_point_init.E.isEmpty()) {
        // Calculate energy and gradient at the middle point of the dimer
        problem_setup.generalPotential(atom_config, cell_dimensions, middle_point);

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
    problem_setup.cutOffEnergy(E_zero_level, obs.E);
    
    all_obs.append(obs);
}

bool AtomicDimer::isFinalConvergenceReached(Observation& middle_point,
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
        for(Index_t n = 0; n < approx_obs.R.getNj(); ++n) {
            approx_obs.R(1, n) = middle_point.R(0, n) + orient(0, n) * dimer_sep;
        }

        // TODO: optimize!
        // Strictly speaking, this copy is unnecessary. We can modify
        // calculatePotential() method to consider only slice from the
        // input data sets
        reduced_obs.R.append(approx_obs.R, 1);
        reduced_obs.G.append(approx_obs.G, 1);
        reduced_obs.E.resize(1, 1);
        reduced_obs.E(0, 0) = approx_obs.E(0, 1);
        
        gpr_model->calculatePotential(all_obs, reduced_obs);
        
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

void AtomicDimer::translateDimer(const gpr::Coord& G_R01_approx,
                                 const gpr::Field<double>& param_trans,
                                 TransInfo& trans_info,
                                 gpr::Coord& R_new,
                                 Observation& observed,
                                 Observation& middle_point)
{
    dimer::LBFGS lbfgs_dimer;
    double curv = 0.;
    gpr::Coord G_R01_approx_negative;

    G_R01_approx_negative.resize(1, G_R01_approx.getNj());

    for (Index_t j = 0; j < G_R01_approx.getNj(); ++j) {
        curv = (G_R01_approx(1, j) - G_R01_approx(0, j)) * orient_init(0, j);
        G_R01_approx_negative(0, j) = -G_R01_approx(0, j);
    }
    curv /= dimer_sep;

    lbfgs_dimer.translateDimer(middle_point.R, orient_init, G_R01_approx_negative, curv,
                               param_trans, trans_info, R_new, observed.R, observed.E,
                               observed.G);

    //    Curv = (-G01(1,:)+G01(2,:))*orient'/dimer_sep;
    //    [R_new,~,~,~,transinfo] =
    //    method_trans(R,orient,-G01(1,:),Curv,param_trans,transinfo);
}

void AtomicDimer::updateActiveFrozenAtoms(const Index_t bigiter,
                                          const gpr::Coord& R_all_loc,
                                          const gpr::Coord& R_new,
                                          const Index_t actdist_fro,
                                          Rotinfo& rot_info,
                                          TransInfo& trans_info,
                                          ConfInfo& conf_info,
                                          ConfInfo& conf_info_inactive)
{
    //    if actdist_fro < inf
    //        % check if new active frozen atoms and update 'conf_info' and
    //        % 'conf_info_inactive' [conf_info,conf_info_inactive,new_act] =
    //        update_active_fro(conf_info,conf_info_inactive,[R_new;R_obs],actdist_fro);
    //        % if new active frozen atoms, update the GP model and reoptimize
    //        hyperparameters if new_act > 0
    //            fprintf('More frozen atoms activated. Now %g active and %g
    //            inactive frozen atoms.\n', size(conf_info.conf_fro,1),
    //            size(conf_info_inactive.conf_ifro,1)); gp.cf{2}.conf_info =
    //            conf_info; range_x =
    //            max(max(dist_at(R_all,R_all,conf_info,1)));
    //            gp.cf{2}.p.lengthScale.s2 = max(1,(range_x/3)^2);
    //            if bigiter+1 <= num_bigiter_initparam || conf_info.n_pt >
    //            size(gp.cf{2}.lengthScale,2)
    //                gp.cf{2}.lengthScale =
    //                repmat(norminv(0.75,0,range_x/3),1,conf_info.n_pt);
    //            end
    //            R_all2 =
    //            [repmat(R_all,D+1,1),reshape(repmat(0:D,size(R_all,1),1),[],1)];
    //            gp =
    //            gp_optim(gp,R_all2,[E_all;G_all(:)],'opt',opt,'optimf',optimf);
    //            [~, C] = gp_trcov(gp, R_all2);
    //            L = chol(C,'lower');
    //            a = L'\(L\[E_all;G_all(:)]);
    //            pot_gp = @(R) potential_gp(R,gp,R_all2,a);
    //            rotinfo.F_rot_old = 0;
    //            rotinfo.F_modrot_old = 0;
    //            rotinfo.orient_rot_oldplane = 0;
    //            rotinfo.cgiter_rot = 0;
    //            transinfo.potential = pot_gp;
    //            transinfo.F_trans_old = 0;
    //            transinfo.F_modtrans_old = 0;
    //            transinfo.V_old = 0;
    //            transinfo.zeroV = 1;
    //            transinfo.cgiter_trans = 0;
    //            transinfo.deltaR_mem = [];
    //            transinfo.deltaF_mem = [];
    //        end
    //    end

    // FIXME: R_all_loc should be replaced with R_all!!!
    Eigen::MatrixXd R_all2;
    Eigen::MatrixXd C;
    Eigen::MatrixXd L;
    Eigen::MatrixXd L_transp;
    Eigen::VectorXd a;
    Eigen::VectorXd tmp;
    Eigen::LLT<Eigen::MatrixXd> llt;
    aux::AuxiliaryFunctionality aux_func;

    if (std::isfinite(actdist_fro)) {
        aux::Distance distance;
        aux::ProblemSetUp setup;
        bool atomes_were_updated;

        atomes_were_updated = setup.activateFrozenAtoms(R_new, actdist_fro,
                                                        conf_info,
                                                        conf_info_inactive);

        if (atomes_were_updated) {
            gpr::Field<double> dummy;
            gpr::Field<double> dist;
            double range_x = 0.;

            dummy.resize(1, 1);
            dummy[0] = 1.;

            std::cout << "More frozen atoms activated. Now "
                      << conf_info.conf_fro.getNi() << " active and "
                      << conf_info_inactive.conf_fro.getNi()
                      << " inactive frozen atoms.\n";

            gpr_model->getSexpAtCovarianceFunction()->setConfInfo(conf_info);
            distance.dist_at(R_all_loc, R_all_loc, conf_info, dummy, dist);
            for (Index_t n = 0; n < dist.getSize(); ++n) {
                if (dist[n] > range_x) range_x = dist[n];
            }
            gpr_model->getSexpAtCovarianceFunction()->setLengthScale(
                std::max(1., range_x * range_x / 9.));

            if (bigiter + 1 <= num_bigiter_initparam ||
                conf_info.n_pt > gpr_model->getSexpAtCovarianceFunction()
                                     ->getLengthScaleRef()
                                     .getNj()) {
                // gp.cf{2}.lengthScale =
                // repmat(norminv(0.75,0,range_x/3),1,conf_info.n_pt);
                math::DistributionFunctions distrib_func;
                double norm_inv =
                    distrib_func.normalCDFInverse(0.75, 0., range_x / 3.);

                gpr_model->getSexpAtCovarianceFunction()
                    ->getLengthScaleRef()
                    .resize(conf_info.n_pt);
                gpr_model->getSexpAtCovarianceFunction()
                    ->getLengthScaleRef()
                    .set(norm_inv);
            }

            // R_all2 =
            // [repmat(R_all,D+1,1),reshape(repmat(0:D,size(R_all,1),1),[],1)];
            //            aux_func.assembleMatrixOfRepetitivegpr::Coordinates(R_all,
            //            R_all2);

            // gp =
            // gp_optim(gp,R_all2,[E_all;G_all(:)],'opt',opt,'optimf',optimf);
            //            gpr_model->optimize();

            //            gpr_model->calculateCovarianceMatrix(R_all2, E_all,
            //            G_all);

            // pot_gp = @(R) potential_gp(R,gp,R_all2,a);
            //            calculatePotential(R, R_all2, a, E_R01_approx,
            //            G_R01_approx);

            rot_info.clear();
            trans_info.clear();
            trans_info.zeroV = 1.;
        }
    }
}

void AtomicDimer::limitTranslation(const gpr::Coord& R, const ConfInfo& conf_info,
                                   const Index_t iter, TransInfo& trans_info,
                                   gpr::Coord& R_new)
{
    //    % limit the move if any atom-wise step length is larger than 99 % of
    //    % 0.5*(1-'ratio_at_limit') times the minimum inter-atomic distance
    //    steplength = sqrt(sum((R_new-R).^2,2));
    //    steplength_atomwise =
    //    sqrt((R_new(1,1:3:end)-R(1,1:3:end)).^2+(R_new(1,2:3:end)-R(1,2:3:end)).^2+(R_new(1,3:3:end)-R(1,3:3:end)).^2);
    //    % atom-wise step lengths steplength_atomwise_limit =
    //    0.5*(1-ratio_at_limit)*mindist_interatomic(R,conf_info); if
    //    any(steplength_atomwise > 0.99*steplength_atomwise_limit)
    //        step_coeff =
    //        0.99*min(steplength_atomwise_limit./steplength_atomwise);
    //        fprintf('Warning: the step length of inner iteration %g
    //        limited.\n', iter) R_new = R + step_coeff*(R_new-R);
    //        transinfo.F_trans_old = 0;
    //        transinfo.F_modtrans_old = 0;
    //        transinfo.V_old = 0;
    //        transinfo.zeroV = 1;
    //        transinfo.cgiter_trans = 0;
    //        transinfo.deltaR_mem = [];
    //        transinfo.deltaF_mem = [];
    //    end

    aux::Distance distance;
    gpr::Field<double> R_diff;
    gpr::Field<double> dist;
    double steplength = 0.;
    gpr::Field<double> steplength_atomwise;
    double tmp = 0.;
    double step_coeff = 0.;
    gpr::Field<double> steplength_atomwise_limit = 0;

    R_diff = R_new - R;

    steplength = R_diff.dot(R_diff);

    // atom-wise step lengths
    steplength_atomwise.resize(R.getNi(), R.getNj() / 3);
    for (Index_t i = 0; i < R_new.getNi(); ++i) {
        for (Index_t j = 0; j < R_new.getNj(); j += 3) {
            double x = R_new(i, j) - R(i, j);
            double y = R_new(i, j + 1) - R(i, j + 1);
            double z = R_new(i, j + 2) - R(i, j + 2);
            steplength_atomwise[j / 3] += sqrt(x * x + y * y + z * z);
        }
    }

    distance.mindist_interatomic(R, conf_info, dist);
    steplength_atomwise_limit.resize(dist.getSize());
    tmp = 0.5 * (1. - ratio_at_limit);
    for (Index_t n = 0; n < steplength_atomwise_limit.getSize(); ++n) {
        steplength_atomwise_limit[n] = tmp * dist[n];
    }

    bool steplength_is_larger_than_limit = false;
    for (Index_t n = 0; n < steplength_atomwise_limit.getSize(); ++n) {
        if (steplength_atomwise[n] > 0.99 * steplength_atomwise_limit[n]) {
            steplength_is_larger_than_limit = true;
            break;
        }
    }

    if (steplength_is_larger_than_limit) {
        step_coeff = std::numeric_limits<double>::max();
        for (Index_t n = 0; n < steplength_atomwise_limit.getSize(); ++n) {
            tmp = steplength_atomwise_limit[n] / steplength_atomwise[n];
            if (tmp < step_coeff) { step_coeff = tmp; }
        }

        std::cout << "Warning: the step length of inner iteration " << iter
                  << " limited.\n";

        R_new = R + (R_new - R) * step_coeff;

        trans_info.clear();
        trans_info.zeroV = 1;
    }
}

bool AtomicDimer::isInterAtomicDistanceTooBig(const gpr::Coord& x1, const gpr::Coord& x2,
                                              const ConfInfo& conf_info,
                                              Index_t& num_es1)
{
    //    disp1D_nearest = min(dist_max1Dlog(R_new,R_all,conf_info));
    //    if disp1D_nearest > abs(log(ratio_at_limit))
    //        fprintf('Stopped the relaxation phase after %g inner iterations:
    //        inter-atomic distance changes too much compared to "nearest"
    //        observed data point.\n', iter)
    //        num_es1 = num_es1 + 1;
    //        break;
    //    end

    bool res = false;
    aux::Distance distance;
    gpr::Field<double> dist;

    distance.dist_max1Dlog(x1, x2, conf_info, dist);

    // TODO: check if 'dist' can actually have more than 1 element.
    for (Index_t n = 0; n < dist.getSize(); ++n) {
        if (dist[n] > fabs(log(ratio_at_limit))) {
            num_es1 = num_es1 + 1;
            res = true;
        }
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
        std::cout << "WARNING: Maximum number of iterations "
                  << iter_counter << " was reached during the " << message << ".\n";
    }
}

//void isRelaxationalConvergenceReached(const Observation& middle_point) {
////    E_R_gp = [E_R_gp,E01(1,1)];
////    maxF_R = max(abs(G01(1,:)));
////    maxF_R_gp = [maxF_R_gp,maxF_R];
//
//    // TODO: check if the implementation is fine. In matlab it is done as `max(abs(G_R))`
//    double max_value = middle_point.G.getMaxAbsElt();
//
//    if (max_value < stop_citeria_dimer.force) return true;
//
//    return false;
//}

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
            std::cout << "Started relaxation phase from the latest converged dimer.\n";
        } else {
            middle_point.R = middle_point_init.R;
            orient = orient_init_gpr;
            std::cout << "Started relaxation phase from the initial location.\n";
        }
    } else {
        middle_point.R = R_previous;
        orient = orient_previous;
        std::cout << "Started relaxation phase where the previous one stopped.\n";
        R_previous.clear();
        orient_previous.clear();
    }
}

void AtomicDimer::execute()
{
    //    GaussianProcessRegression gpr;
//    gpr::Coord R_new;
//    ConfInfo conf_info;
    Index_t obs_initrot = 0;
    Index_t obs_total = 0;
    Index_t num_esmax = 0;
    Index_t num_es1 = 0;
    Index_t num_es2 = 0;
    Index_t obs_at = 0;
    Index_t dimensions = middle_point_init.R.getNj();
    Observation middle_point;   // Observation at the middle point: coordinates,
                                // energy and gradient
    Observation approx_obs;     // Approximated observation at image 1 of the dimer
    gpr::Field<double> E_gp;    // Vector gathering approximated energy of the
                                // middle point of the dimer for each inner iteration
    gpr::Coord orient;          // Unit vector along the direction of the dimer
    gpr::Coord orient_old;      // Unit vector along the direction of the dimer
                                // form the previous iteration
    gpr::Coord orient_init_gpr; // Initial orientation before applying GPR???
    gpr::Coord temp;            // Just a helper
    Rotinfo rot_info;           // Information on rotation
    TransInfo trans_info;       // Information on translation
    double maxF_R_acc = 0.;     // Accurate maximum component of the force acting
                                // on the middle point of the dimer for each outer
                                // iteration
    double stop_citeria_gpr_init = std::min(0.01, stop_citeria_dimer.angle_rotation * 0.1);
    double stop_dimer_gp = 0.;
    
    orient_init.normalizeRow(0);
    middle_point.R = middle_point_init.R;
    orient = orient_init;
    
    // 1) Evaluate accurate energy E0 and force F0 at the middle point R0
    evaluateAccurateEnergyAndForceAtMidPoind(middle_point);

    // 2) Check final convergence using accurate force F0
    if (isFinalConvergenceReached(middle_point, stop_citeria_dimer.force)) {
        std::cout << "Final convergence obtained in the beginning ("
                  << getNumEvaluations() << " image evaluations).\n";
        return;
    }

    if (max_iter_init_rot.outer > 0) {
        // 3) Evaluate energy E1 and force F1 at R1
        updateLocation(orient, middle_point.R, image1.R);
        evaluateAccurateEnergyAndForce(image1);

        // 5) Repeat initial rotations until rotational convergence
        Index_t outer_iter;
        for (outer_iter = 0; outer_iter < max_iter_init_rot.outer;
             ++outer_iter) {
            // 5.d) Check rotational convergence using accurate forces F0 and F1 (not
            //    invoked in MATLAB)
            if (isRotationalConvergenceReached(orient, middle_point)) {
                std::cout << "Rotated the initial dimer in " << outer_iter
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
            gpr_model->calculatePotential(all_obs, approx_obs);
           
            rot_info.clear();
            rot_info.num_cgiter_rot = middle_point.R.getNj();
            rot_info.num_lbfgsiter_rot = middle_point.R.getNj();
            
            // 5.b) Rotate the dimer until rotational convergence using the GP
            // approximation of the energy gradient.
            Index_t inner_iter;
            for (inner_iter = 0; inner_iter < max_iter_init_rot.inner;
                 ++inner_iter) {
                bool terminate_loop = rotateDimer(stop_citeria_gpr_init,
                                                  orient, rot_info,
                                                  middle_point, approx_obs);
                if (terminate_loop) break;
            }
            checkIfMaxIterReachedAndPrintWarning(inner_iter,
                                                 max_iter_init_rot.inner,
                                                 "dimer rotation");
            
            
            if (inner_iter == 0) {
                std::cout << "Rotated the initial dimer in " << outer_iter << " outer iterations (total number of image evaluations: " << getNumEvaluations() << ").\n";
                std::cout << "WARNING: Dimer orientation converged on the GP surface (stop criteria = " << stop_citeria_gpr_init << "), but not on the true PES (stop criteria = " << stop_citeria_dimer.angle_rotation << ").\n";
                break;
            }
            else {
                if (outer_iter > 0) {
                    if (checkRotationalConvergence(orient, orient_old, stop_citeria_dimer.angle_rotation)) {
                        std::cout <<"Rotated the initial dimer in " << outer_iter
                        << " outer iterations (total number of image evaluations: "
                        << getNumEvaluations() << ".\n";
                        break;
                    }
                }
                // 5.c) Evaluate accurate energy E1 and force F1 at R1.
                updateLocation(orient, middle_point.R, image1.R);
                evaluateAccurateEnergyAndForce(image1);
            }

            std::cout << "Initial rotation step: " << outer_iter << "\n";
        }
        checkIfMaxIterReachedAndPrintWarning(outer_iter,
                                             max_iter_init_rot.outer,
                                             "initial rotations");
    }

    
//    std::cout.precision(5);
//
//    image1.R.print();
//    image1.E.print();
//    image1.G.print();
    exit(0);
    
    orient_init_gpr = orient;
    
    if (all_obs.R.getNi() < 2) {
        updateLocation(orient, middle_point.R, image1.R);
        evaluateAccurateEnergyAndForce(image1);
        std::cout << "Evaluated image 1 of the dimer for the initial GP model.\n";
    }

    // Fields used only in the relaxation phase
    gpr::Coord R_previous;
    gpr::Coord R_latest_conv;
    gpr::Coord orient_previous;
    gpr::Coord orient_latest_conv;
    gpr::Field<double> E_R_gp;
    std::vector<double> maxF_R_gp;
    
    // 6) Repeat GPR iterations until final convergence
    Index_t outer_iter;
    for (outer_iter = 0; outer_iter < max_iter_new_pairs.outer;
         ++outer_iter) {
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

        rot_info.clear();
        rot_info.num_cgiter_rot = middle_point.R.getNj();
        rot_info.num_lbfgsiter_rot = middle_point.R.getNj();
        
        trans_info.clear();
        trans_info.zeroV = 1;
        trans_info.num_cgiter_trans = middle_point.R.getNj();
        trans_info.num_lbfgsiter_trans = middle_point.R.getNj();
        
        // 6.b) Rotate and translate the dimer until early stopping or
        // convergence
        //      using the GP approximation of the energy gradient.
        Index_t inner_iter;
        for (inner_iter = 0; inner_iter < max_iter_new_pairs.inner;
             ++inner_iter) {
            // Calculate approximated energy and gradient at the middle point
            // and image 1 of the dimer
            approx_obs.R = middle_point.R;
            updateLocation(orient, middle_point.R, temp);
            approx_obs.R.append(temp);
            gpr_model->calculatePotential(all_obs, approx_obs);

            
            // Stop the relaxation phase if converged
            if (isFinalConvergenceReached(approx_obs, stop_citeria_gpr.force)) {
                R_latest_conv = middle_point.R;
                orient_latest_conv = orient;
                std::cout << "Stopped relaxation phase: converged after " << inner_iter
                            << " inner iterations.\n";
                break;
            }

            E_R_gp.append(approx_obs.E);
            maxF_R_gp.push_back(middle_point.G.getMaxAbsElt());
            
            // Stop the relaxation phase if maximum number of inner iterations
            // reached
            if (inner_iter == max_iter_new_pairs.inner - 1) {
                if (!assume_many_iterations) {
                    R_previous = middle_point.R;
                    orient_previous = orient;
                }
                std::cout << "Stopped relaxation phase: maximum number of inner iterations "
                            << inner_iter << " reached.\n";
                num_esmax = num_esmax + 1;
                break;
            }

            // if necessary, rotate the dimer and re-calculate approximated
            // energy and gradient at image 1
            for (Index_t inner_iter_rot = 0;
                 inner_iter_rot < max_iter_relax_rot.inner; ++inner_iter_rot) {
                bool terminate_loop = rotateDimer(stop_citeria_gpr.angle_rotation, orient, rot_info,
                            middle_point, approx_obs);
                
                if (terminate_loop) break;
            }
            rot_info.deltaR_mem.clear();
            rot_info.deltaF_mem.clear();

//            translateDimer(approx_obs.G, param_trans, trans_info, R_new, Observation &observed, middle_point);
//
//            // updateActiveFrozenAtoms();
//
//            // limitTranslation();
//
//            // if (isInterAtomicDistanceTooBig())
//            {
//                std::cout
//                    << "Stopped the relaxation phase after " << inner_iter
//                    << " inner iterations: inter-atomic distance changes too"
//                       " much compared to 'nearest' observed data point.\n";
//            }
        }
//
//        // 6.c) Evaluate accurate energy E0 and force F0 at R0.
//        evaluateAccurateEnergyAndForce(middle_point);
//
//        // 6.d) Check final convergence using accurate force F0.
//        if (isFinalConvergenceReached()) {
//            std::cout
//                << "Final convergence obtained after " << outer_iter
//                << " relaxation phases (total number of image evaluations: "
//                << getNumEvaluations() << ").\n";
//            break;
//        }
    }
}

} /* namespace gpr */
