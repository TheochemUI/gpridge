/*
 * GPR.cpp
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimer.h"
#include "auxiliary/Setup.h"
#include "ml/GaussianProcessRegression.h"

namespace gpr {

AtomicDimer::AtomicDimer() {
    // TODO Auto-generated constructor stub

}

AtomicDimer::~AtomicDimer() {
    // TODO Auto-generated destructor stub
}

void AtomicDimer::evaluateAccurateEnergyAndForceAtR0() {

    Setup setup;

    // Calculate energy and gradient at the middle point of the dimer
//    setup.ECuH2();

    // Set zero level of biased potential to the energy of the middle point of
    // the initial dimer
//    Elevel = E_R;
//    E_R = E_R - Elevel;

    // Assemble coordinates, energy and gradients of all observation points


//    [E_R,G_R] = pot_general(R); % energy and gradient at the middle point of the dimer
//    Elevel = E_R; % set zero level of biased potential to the energy of the middle point of the initial dimer
//    E_R = E_R - Elevel;
//    R_all = [R_all_init;R]; % coordinates of all observation points
//    E_all = [E_all_init-Elevel,E_R]; % energy for all observation points
//    G_all = [G_all_init;G_R]; % gradient for all observation points
//    pot_biased = @(R) subtract_Elevel(pot_general,R,Elevel); % define biased potential with zero level at 'Elevel'
}

void AtomicDimer::evaluateAccurateEnergyAndForceAtR1() {

//    R1 = R + dimer_sep*orient;
//    [E1,G1] = pot_biased(R1);
//    R_all = [R_all;R1];
//    E_all = [E_all;E1];
//    G_all = [G_all;G1];
}

bool AtomicDimer::isFinalConvergenceReached() {

//    maxF_R_acc = max(abs(G_R)); % vector gathering accurate maximum component of the force acting on the middle point of the dimer for each outer iteration
//    % stop the algorithm if final convergence is obtained
//    if maxF_R_acc(:,end) < T_dimer %%%%%%%%%%%%%% FALSE
//        fprintf('Final convergence obtained in the beginning (%g image evaluations).\n', size(E_all,1)-N_obs_init);
//        return;
//    end

    return false;
}

bool AtomicDimer::isRotationalConvergenceReached() {

//    % stop initial rotations if converged
//    F_rot = force_rot([G_R;G1],orient,dimer_sep);
//    F_0 = sqrt(sum(F_rot.^2,2));
//    C_0 = (-G_R+G1)*orient'/dimer_sep;
//    dtheta = 0.5*atan(0.5*F_0/abs(C_0));
//    if dtheta < T_anglerot_init
//        fprintf('Rotated the initial dimer in %g outer iterations (total number of image evaluations: %g).\n', bigiter_initrot, size(E_all,1)-N_obs_init);
//        break;
//    end

    return false;
}

void AtomicDimer::rotateDimer() {

    // Note, the for loop has different start index in 5.b and 6.b
//    for(Index_t inner_iter = 0; inner_iter < max_iter_init_rot.inner; ++inner_iter) {
//
//    }

//    % if necessary, rotate the dimer and re-calculate approximated energy and gradient at image 1
//    for iter = 0:num_iter
//        orient_old_gp = orient;
//        [orient,~,R_obs,~,~,rotinfo] = method_rot(R,orient,G01,pot_gp,dimer_sep,T_anglerot_gp,0,rotinfo);
//        if isempty(R_obs)
//            break;
//        else
//            R01(2,:) = R+dimer_sep*orient;
//            [E01(2,1),G01(2,:)] = pot_gp(R01(2,:));
//            if acos(orient*orient_old_gp') < T_anglerot_gp
//                break;
//            end
//        end
//    end
}

void AtomicDimer::translateDimer() {

//    Curv = (-G01(1,:)+G01(2,:))*orient'/dimer_sep;
//    [R_new,~,~,~,transinfo] = method_trans(R,orient,-G01(1,:),Curv,param_trans,transinfo);
}

void AtomicDimer::updateActiveFrozenAtoms() {

//    if actdist_fro < inf
//        % check if new active frozen atoms and update 'conf_info' and 'conf_info_inactive'
//        [conf_info,conf_info_inactive,new_act] = update_active_fro(conf_info,conf_info_inactive,[R_new;R_obs],actdist_fro);
//        % if new active frozen atoms, update the GP model and reoptimize hyperparameters
//        if new_act > 0
//            fprintf('More frozen atoms activated. Now %g active and %g inactive frozen atoms.\n', size(conf_info.conf_fro,1), size(conf_info_inactive.conf_ifro,1));
//            gp.cf{2}.conf_info = conf_info;
//            range_x = max(max(dist_at(R_all,R_all,conf_info,1)));
//            gp.cf{2}.p.lengthScale.s2 = max(1,(range_x/3)^2);
//            if bigiter+1 <= num_bigiter_initparam || conf_info.n_pt > size(gp.cf{2}.lengthScale,2)
//                gp.cf{2}.lengthScale = repmat(norminv(0.75,0,range_x/3),1,conf_info.n_pt);
//            end
//            R_all2 = [repmat(R_all,D+1,1),reshape(repmat(0:D,size(R_all,1),1),[],1)];
//            gp = gp_optim(gp,R_all2,[E_all;G_all(:)],'opt',opt,'optimf',optimf);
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
}

void AtomicDimer::limitTranslation() {

//    % limit the move if any atom-wise step length is larger than 99 % of 0.5*(1-'ratio_at_limit') times the minimum inter-atomic distance
//    steplength = sqrt(sum((R_new-R).^2,2));
//    steplength_atomwise = sqrt((R_new(1,1:3:end)-R(1,1:3:end)).^2+(R_new(1,2:3:end)-R(1,2:3:end)).^2+(R_new(1,3:3:end)-R(1,3:3:end)).^2); % atom-wise step lengths
//    steplength_atomwise_limit = 0.5*(1-ratio_at_limit)*mindist_interatomic(R,conf_info);
//    if any(steplength_atomwise > 0.99*steplength_atomwise_limit)
//        step_coeff = 0.99*min(steplength_atomwise_limit./steplength_atomwise);
//        fprintf('Warning: the step length of inner iteration %g limited.\n', iter)
//        R_new = R + step_coeff*(R_new-R);
//        transinfo.F_trans_old = 0;
//        transinfo.F_modtrans_old = 0;
//        transinfo.V_old = 0;
//        transinfo.zeroV = 1;
//        transinfo.cgiter_trans = 0;
//        transinfo.deltaR_mem = [];
//        transinfo.deltaF_mem = [];
//    end
}

bool AtomicDimer::isInterAtomicDistanceTooBig() {

//    disp1D_nearest = min(dist_max1Dlog(R_new,R_all,conf_info));
//    if disp1D_nearest > abs(log(ratio_at_limit))
//        fprintf('Stopped the relaxation phase after %g inner iterations: inter-atomic distance changes too much compared to "nearest" observed data point.\n', iter)
//        num_es1 = num_es1 + 1;
//        break;
//    end

    return false;
}

Index_t AtomicDimer::getNumEvaluations() {

    return 0; //size(E_all, 1) - N_obs_init;
}

void AtomicDimer::atomic_GP_dimer() {

    IterationsLimits max_iter_init_rot;
    IterationsLimits max_iter_new_pairs;
    GaussianProcessRegression gpr;

    // 1) Evaluate accurate energy E0 and force F0 at the middle point R0
    evaluateAccurateEnergyAndForceAtR0();

    // 2) Check final convergence using accurate force F0
    if (isFinalConvergenceReached()) {
        std::cout << "Final convergence obtained in the beginning ("
                << getNumEvaluations() << " image evaluations).\n";
        return;
    }

    gpr.initialize();

    // 3) Evaluate accurate energy E1 and force F1 at R1 (not
    //    invoked in MATLAB)
    evaluateAccurateEnergyAndForceAtR1();

    // 4) Check rotational convergence using accurate forces F0 and F1 (not
    //    invoked in MATLAB)
//    checkRotationalConvergence();

    // 5) Repeat initial rotations until rotational convergence
    for(Index_t outer_iter = 0; outer_iter < max_iter_init_rot.outer; ++outer_iter) {
        // 5.a) Update the GP model based on the energy and force evaluations
        gpr.update();

        // 5.b) Rotate the dimer until rotational convergence using the GP approximation
        //      of the energy gradient.
        rotateDimer();

        // 5.c) Evaluate accurate energy E1 and force F1 at R1.
        evaluateAccurateEnergyAndForceAtR1();

        // 5.d) Check rotational convergence using accurate forces F0 and F1.
        if (isRotationalConvergenceReached()) {
            std::cout << "Rotated the initial dimer in " << outer_iter << " outer"
                    " iterations (total number of image evaluations: " <<
                    getNumEvaluations() << ").\n";
        }
    }

    // 6) Repeat GPR iterations until final convergence
    for(Index_t outer_iter = 0; outer_iter < max_iter_new_pairs.outer; ++outer_iter) {
        // 6.a) Update the GP model based on the energy and force evaluations.
        gpr.update();

        // 6.b) Rotate and translate the dimer until early stopping or convergence
        //      using the GP approximation of the energy gradient.
        for(Index_t inner_iter = 0; inner_iter < max_iter_new_pairs.inner; ++inner_iter) {

            // Calculate approximated energy and gradient at the middle point and
            // image 1 of the dimer

            // Stop the relaxation phase if converged

            // Stop the relaxation phase if maximum number of inner iterations
            // reached

            rotateDimer();

            translateDimer();

            updateActiveFrozenAtoms();

            if (isInterAtomicDistanceTooBig()) {
                std::cout
                        << "Stopped the relaxation phase after " << inner_iter
                        << " inner iterations: inter-atomic distance changes too"
                           " much compared to 'nearest' observed data point.\n";
            }
        }

        // 6.c) Evaluate accurate energy E0 and force F0 at R0.
        evaluateAccurateEnergyAndForceAtR0();

        // 6.d) Check final convergence using accurate force F0.
        if (isFinalConvergenceReached()) {
            std::cout << "Final convergence obtained after " << outer_iter
                    << " relaxation phases (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            break;
        }
    }
}

} /* namespace gpr */
