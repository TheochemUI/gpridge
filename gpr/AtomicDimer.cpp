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
#include "auxiliary/Distance.h"
#include "auxiliary/GPDimer.h"
#include "auxiliary/Setup.h"
#include "dimer/LBFGS.h"
#include "ml/GaussianProcessRegression.h"
#include "observation_models/LikGaussian.h"

namespace gpr {

AtomicDimer::AtomicDimer()
{
    clear();

    cell_dimensions = {15.3455999999999992, 21.7020000000000017,
                       100.0000000000000000};
}

AtomicDimer::~AtomicDimer() { }

void AtomicDimer::clear()
{
    atoms_coords.clear();
    freezed_atoms.clear();
    cell_dimensions = {};
    orient.clear();
    R.clear();
    E_R.clear();
    G_R.clear();
    R1.clear();
    E_R1.clear();
    G_R1.clear();
    R_all.clear();
    E_all.clear();
    G_all.clear();
    E_zero_level.clear();

    T_dimer = 0.;
    T_anglerot_init = 0.;
    T_anglerot_gp = 0.;
    dimer_sep = 0.;

    max_iter_init_rot.setZero();
    max_iter_new_pairs.setZero();
    max_iter_relax_rot.setZero();

    gpr_model = nullptr;
}

void AtomicDimer::evaluateAccurateEnergyAndForceAtMidPoind()
{
    Setup setup;

    // Calculate energy and gradient at the middle point of the dimer
    setup.ECuH2(R, atoms_coords, freezed_atoms, cell_dimensions, E_R, G_R);

    // Set zero level of biased potential to the energy of the middle point of
    // the initial dimer
    E_zero_level = E_R;
    E_R.setZero();

    // Assemble coordinates, energy and gradients of all observation points
    R_all.push_back(R);
    E_all.push_back(E_R);
    G_all.push_back(G_R);

    //    pot_biased = @(R) subtract_Elevel(pot_general,R,Elevel); % define
    //    biased potential with zero level at 'Elevel'
}

void AtomicDimer::updateLocationOfImage1()
{
    R1 = R + orient * dimer_sep;
}

void AtomicDimer::evaluateAccurateEnergyAndForce(Coord& location,
                                                 Field<double>& energy,
                                                 Coord& gradient)
{
    GP_Dimer gp_dimer;

    gp_dimer.subtract_Elevel(location, E_zero_level, atoms_coords,
                             freezed_atoms, cell_dimensions, energy, gradient);

    R_all.push_back(location);
    E_all.push_back(energy);
    G_all.push_back(gradient);
}

bool AtomicDimer::isFinalConvergenceReached()
{
    double max_value = 0.;

    for (Index_t n = 0; n < G_R.getSize(); ++n) {
        double abs_valuse = fabs(G_R[n]);
        if (abs_valuse > max_value) max_value = abs_valuse;
    }

    if (max_value < T_dimer) return true;

    return false;
}

bool AtomicDimer::isRotationalConvergenceReached()
{
    //    % stop initial rotations if converged
    //    F_rot = force_rot([G_R;G1],orient,dimer_sep);
    //    F_0 = sqrt(sum(F_rot.^2,2));
    //    C_0 = (-G_R+G1)*orient'/dimer_sep;
    //    dtheta = 0.5*atan(0.5*F_0/abs(C_0));
    //    if dtheta < T_anglerot_init
    //        fprintf('Rotated the initial dimer in %g outer iterations (total
    //        number of image evaluations: %g).\n', bigiter_initrot,
    //        size(E_all,1)-N_obs_init); break;
    //    end

    Coord F_rot;
    LBFGS lbfgs_dimer;
    Coord G_loc;

    G_loc.resize(2, G_R.getNj());
    G_loc.assignToSlice(0, G_R.getInternalVector());
    G_loc.assignToSlice(0, G_R1.getInternalVector());

    lbfgs_dimer.rotateForce(G_loc, orient, dimer_sep, F_rot);

    double F_0 = sqrt(F_rot.dot(F_rot));
    double C_0 = (G_R1 - G_R).dot(orient) / dimer_sep;
    double dtheta = 0.5 * atan(0.5 * F_0 / fabs(C_0));

    if (dtheta < T_anglerot_init) return true;

    return false;
}

void AtomicDimer::rotateDimer(const double T_anglerot, bool terminate_loop)
{
    LBFGS lbfgs_dimer;

    Coord R01_approx;            // approximated coordinates of the middle
                                 // point and the image 1
    Field<double> E_R01_approx;  // approximated energy at the middle point
                                 // and the image 1 of the final dimer
    Coord G_R01_approx;          // approximated gradient at the middle point
                                 // and the image 1 of the final dimer

    Coord R_obs;            // observed coordinates of the middle
                            // point and the image 1
    Field<double> E_R_obs;  // observed energy at the middle point
                            // and the image 1 of the final dimer
    Coord G_R_obs;          // observed gradient at the middle point
                            // and the image 1 of the final dimer

    double curv_dummy = 0;        // dummy variable
    double curv_estim_dummy = 0;  // dummy variable
    Rotinfo rot_info;

    Coord orient_old;
    Eigen::VectorXd a;
    Coord R_all2;

    terminate_loop = false;

    // TODO: fill in rot_info

    R01_approx.resize(1, R.getNj());
    E_R01_approx.resize(1, E_R.getNj());
    G_R01_approx.resize(1, G_R.getNj());

    // if necessary, rotate the dimer and re-calculate approximated energy and
    // gradient at image 1
    orient_old = orient;

    lbfgs_dimer.rotateDimer(R, orient_old, G_R01_approx, POTENTIAL_GP,
                            dimer_sep, T_anglerot, curv_estim_dummy, rot_info,
                            orient, curv_dummy, R_obs, E_R_obs, G_R_obs);

    if (!R_obs.isEmpty()) {
        R01_approx = R + orient * dimer_sep;
        calculatePotential(R01_approx, R_all2, a, E_R01_approx, G_R01_approx);
        if (acos(orient.dot(orient_old)) < T_anglerot) terminate_loop = true;
    } else
        terminate_loop = true;
}

void AtomicDimer::calculatePotential(const Coord& R, const Coord& R_all2,
                                     Eigen::VectorXd& a,
                                     Field<double>& E_R01_approx,
                                     Coord& G_R01_approx)
{
    Index_t N_im = R.getNi();
    Coord R_mod;
    Eigen::MatrixXd KK;
    Eigen::VectorXd EG_R;
    Index_t counter = 0;

    R_mod.resize(R.getNi() * (R.getNj() + 1), R.getNj() + 1);

    for (Index_t i = 0; i < R_mod.getNi(); ++i) {
        for (Index_t j = 0; j < R_mod.getNj() - 1; ++j) {
            R_mod(i, j) = R(i % N_im, j);
        }
    }

    counter = 0;
    for (Index_t i = 0; i < R_mod.getNi(); ++i) {
        R_mod(i, R_mod.getNj() - 1) = counter;
        if (i % N_im) ++counter;
    }

    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]);
    gpr_model->cov(R_all2, R_mod, KK);

    // EG_R = KK'*a;
    EG_R = KK.transpose() * a;

    // E_R = EG_R(1:N_im,1);
    E_R01_approx.resize(1, N_im);
    for (Index_t n = 0; n < N_im; ++n)
        E_R01_approx[n] = EG_R(n);

    // G_R = reshape(EG_R((N_im+1):end,1),N_im,D);
    counter = N_im;
    G_R01_approx.resize(N_im, R.getNj());
    for (Index_t j = 0; j < G_R01_approx.getNj(); ++j) {
        for (Index_t i = 0; i < G_R01_approx.getNi(); ++i) {
            G_R01_approx(i, j) = EG_R(counter++);
        }
    }
}

void AtomicDimer::translateDimer(const Coord& G_R01_approx,
                                 const Field<double>& param_trans, Coord& R_new,
                                 Coord& R_obs, Field<double>& E_obs,
                                 Field<double>& G_obs)
{
    LBFGS lbfgs_dimer;
    double curv = 0.;
    Coord G_R01_approx_negative;

    G_R01_approx_negative.resize(1, G_R01_approx.getNj());

    for (Index_t j = 0; j < G_R01_approx.getNj(); ++j) {
        curv = (G_R01_approx(1, j) - G_R01_approx(0, j)) * orient(0, j);
        G_R01_approx_negative(0, j) = -G_R01_approx(0, j);
    }
    curv /= dimer_sep;

    lbfgs_dimer.translateDimer(R, orient, G_R01_approx_negative, curv,
                               param_trans, trans_info, R_new, R_obs, E_obs,
                               G_obs);

    //    Curv = (-G01(1,:)+G01(2,:))*orient'/dimer_sep;
    //    [R_new,~,~,~,transinfo] =
    //    method_trans(R,orient,-G01(1,:),Curv,param_trans,transinfo);
}

void AtomicDimer::updateActiveFrozenAtoms(const Index_t bigiter,
                                          const Coord& R_all_loc,
                                          const Coord& R_new,
                                          const Index_t actdist_fro,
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

    if (std::isfinite(actdist_fro)) {
        Distance distance;
        GP_Dimer gp_dimer;
        uint8_t new_act;

        gp_dimer.update_active_fro(R_new, actdist_fro, conf_info,
                                   conf_info_inactive, new_act);

        if (new_act > 0) {
            Field<double> dummy;
            Field<double> dist;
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

            //            // R_all2 =
            //            [repmat(R_all,D+1,1),reshape(repmat(0:D,size(R_all,1),1),[],1)];
            //
            //            // gp =
            //            gp_optim(gp,R_all2,[E_all;G_all(:)],'opt',opt,'optimf',optimf);
            //            gpr_model->optimize();
            //
            //            // [~, C] = gp_trcov(gp, R_all2);
            //            gpr_model->trcov(R_all2, C);
            //
            //            // L = chol(C,'lower');
            ////            L = C.llt().matrixL();
            //            llt.compute(C);
            //            L = llt.matrixL();
            //            L_transp = L.transpose();
            //
            //            // FIXME: find better way to evaluate "a" (e.g. use
            //            in-place transpose)
            //            // a = L'\(L\[E_all;G_all(:)]);
            //            tmp.resize(E_all.getSize() + G_all.getSize());
            //            Index_t counter = 0;
            //            for(Index_t n = 0; n < E_all.getSize(); ++n) {
            //                tmp[counter++] = E_all[n];
            //            }
            //            for(Index_t n = 0; n < G_all.getSize(); ++n) {
            //                tmp[counter++] = G_all[n];
            //            }
            //            // forward substitution
            //            // L\[E_all;G_all(:)]
            //            Eigen::VectorXd b = tmp;
            //            for (Index_t i = 0; i < L.rows(); i++) {
            //                double s = tmp(i);
            //                for (Index_t j = 0; j < i; j++) {
            //                    s = s - L(i, j) * b[j];
            //                }
            //                b(i) = s / L(i, i);
            //            }
            //            // L'\(L\[E_all;G_all(:)]);
            //            a = b;
            //            for (Index_t i = 0; i < L.rows(); i++) {
            //                double s = a(i);
            //                for (Index_t j = 0; j < i; j++) {
            //                    s = s - L(i, j) * b[j];
            //                }
            //                b(i) = s / L(i, i);
            //            }
            //
            //            // pot_gp = @(R) potential_gp(R,gp,R_all2,a);
            //            calculatePotential(R, R_all2, a, E_R01_approx,
            //            G_R01_approx);

            rot_info.clear();
            trans_info.clean();
            trans_info.zeroV = 1.;
        }
    }
}

void AtomicDimer::limitTranslation(const Coord& R, const ConfInfo& conf_info,
                                   const Index_t iter, Coord& R_new)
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

    Distance distance;
    Field<double> R_diff;
    Field<double> dist;
    double steplength = 0.;
    Field<double> steplength_atomwise;
    double tmp = 0.;
    double step_coeff = 0.;
    Field<double> steplength_atomwise_limit = 0;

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

        trans_info.clean();
        trans_info.zeroV = 1;
    }
}

bool AtomicDimer::isInterAtomicDistanceTooBig(const Coord& x1, const Coord& x2,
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
    gpr::Distance distance;
    Field<double> dist;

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
    return (Index_t)(E_all.size() - E_all_init.size());
}

void AtomicDimer::checkIfMaxIterReachedAndPrintWarning(
    const Index_t iter_counter, const Index_t iter_limit)
{
    if (iter_counter == iter_limit - 1) {
        std::cout << "WARNING: Maximum number of inner iterations "
                  << iter_counter << " reached during initial rotations.\n";
    }
}

void AtomicDimer::atomic_GP_dimer()
{
    //    GaussianProcessRegression gpr;
    Coord R_new;
    ConfInfo conf_info;

    // 1) Evaluate accurate energy E0 and force F0 at the middle point R0
    evaluateAccurateEnergyAndForceAtMidPoind();

    // 2) Check final convergence using accurate force F0
    if (isFinalConvergenceReached()) {
        std::cout << "Final convergence obtained in the beginning ("
                  << getNumEvaluations() << " image evaluations).\n";
        return;
    }

    gpr_model->initialize();

    // 3) Evaluate accurate energy E1 and force F1 at R1 (not
    //    invoked in MATLAB)
    updateLocationOfImage1();
    evaluateAccurateEnergyAndForce(R1, E_R1, G_R1);

    // 4) Check rotational convergence using accurate forces F0 and F1 (not
    //    invoked in MATLAB)
    //    checkRotationalConvergence();

    // 5) Repeat initial rotations until rotational convergence
    for (Index_t outer_iter = 0; outer_iter < max_iter_init_rot.outer;
         ++outer_iter) {
        // 5.a) Update the GP model based on the energy and force evaluations
        gpr_model->update();

        // 5.b) Rotate the dimer until rotational convergence using the GP
        // approximation
        //      of the energy gradient.
        Index_t inner_iter;
        for (inner_iter = 0; inner_iter < max_iter_init_rot.inner;
             ++inner_iter) {
            bool terminate_loop = false;
            rotateDimer(T_anglerot_init, terminate_loop);
            if (terminate_loop) break;
        }
        checkIfMaxIterReachedAndPrintWarning(inner_iter,
                                             max_iter_init_rot.inner);

        // 5.c) Evaluate accurate energy E1 and force F1 at R1.
        updateLocationOfImage1();
        evaluateAccurateEnergyAndForce(R1, E_R1, G_R1);

        // 5.d) Check rotational convergence using accurate forces F0 and F1.
        if (isRotationalConvergenceReached()) {
            std::cout << "Rotated the initial dimer in " << outer_iter
                      << " outer"
                         " iterations (total number of image evaluations: "
                      << getNumEvaluations() << ").\n";
        }
    }

    // 6) Repeat GPR iterations until final convergence
    for (Index_t outer_iter = 0; outer_iter < max_iter_new_pairs.outer;
         ++outer_iter) {
        // 6.a) Update the GP model based on the energy and force evaluations.
        gpr_model->update();

        // 6.b) Rotate and translate the dimer until early stopping or
        // convergence
        //      using the GP approximation of the energy gradient.
        for (Index_t inner_iter = 0; inner_iter < max_iter_new_pairs.inner;
             ++inner_iter) {
            // Calculate approximated energy and gradient at the middle point
            // and image 1 of the dimer

            // Stop the relaxation phase if converged

            // Stop the relaxation phase if maximum number of inner iterations
            // reached

            // if necessary, rotate the dimer and re-calculate approximated
            // energy and gradient at image 1
            for (Index_t inner_iter_rot = 0;
                 inner_iter_rot < max_iter_relax_rot.inner; ++inner_iter_rot) {
                bool terminate_loop = false;
                rotateDimer(T_anglerot_gp, terminate_loop);
            }

            // translateDimer();

            // updateActiveFrozenAtoms();

            // limitTranslation();

            // if (isInterAtomicDistanceTooBig())
            {
                std::cout
                    << "Stopped the relaxation phase after " << inner_iter
                    << " inner iterations: inter-atomic distance changes too"
                       " much compared to 'nearest' observed data point.\n";
            }
        }

        // 6.c) Evaluate accurate energy E0 and force F0 at R0.
        evaluateAccurateEnergyAndForce(R, E_R, G_R);

        // 6.d) Check final convergence using accurate force F0.
        if (isFinalConvergenceReached()) {
            std::cout
                << "Final convergence obtained after " << outer_iter
                << " relaxation phases (total number of image evaluations: "
                << getNumEvaluations() << ").\n";
            break;
        }
    }
}

} /* namespace gpr */
