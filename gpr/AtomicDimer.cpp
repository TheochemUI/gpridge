/*
 * GPR.cpp
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimer.h"
#include "auxiliary/Setup.h"
#include "auxiliary/GPDimer.h"
#include "dimer/LBFGS.h"
#include "Enums.h"
#include "ml/GaussianProcessRegression.h"
#include "observation_models/LikGaussian.h"
#include <Eigen/Cholesky>
#include <cfloat>

namespace gpr {

AtomicDimer::AtomicDimer() {

    // TODO: initialize
//    atoms_coords;
//    freezed_atoms;

    cell_dimensions = {15.3455999999999992, 21.7020000000000017, 100.0000000000000000};
}

AtomicDimer::~AtomicDimer() {
}

void AtomicDimer::evaluateAccurateEnergyAndForceAtMidPoind() {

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

//    pot_biased = @(R) subtract_Elevel(pot_general,R,Elevel); % define biased potential with zero level at 'Elevel'
}

void AtomicDimer::updateLocationOfImage1() {

    R1 = R + orient * dimer_sep;
}

void AtomicDimer::evaluateAccurateEnergyAndForce(Coord& location,
        Field<double>& energy, Coord& gradient) {

    GP_Dimer gp_dimer;

    gp_dimer.subtract_Elevel(location, E_zero_level, atoms_coords, freezed_atoms,
            cell_dimensions, energy, gradient);

    R_all.push_back(location);
    E_all.push_back(energy);
    G_all.push_back(gradient);
}

bool AtomicDimer::isFinalConvergenceReached() {

    double max_value = 0.;

    for(Index_t n = 0; n < G_R.getSize(); ++n) {
        double abs_valuse = fabs(G_R[n]);
        if (abs_valuse > max_value)
            max_value = abs_valuse;
    }

    if (max_value < T_dimer)
        return true;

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

    if (dtheta < T_anglerot_init)
        return true;

    return false;
}

void AtomicDimer::rotateDimer(const double T_anglerot, bool terminate_loop) {

    LBFGS lbfgs_dimer;

    Coord R01_approx;                   // approximated coordinates of the middle
                                        // point and the image 1
    Field<double> E_R01_approx;         // approximated energy at the middle point
                                        // and the image 1 of the final dimer
    Coord G_R01_approx;                 // approximated gradient at the middle point
                                        // and the image 1 of the final dimer

    Coord R_obs;                        // observed coordinates of the middle
                                        // point and the image 1
    Field<double> E_R_obs;              // observed energy at the middle point
                                        // and the image 1 of the final dimer
    Coord G_R_obs;                      // observed gradient at the middle point
                                        // and the image 1 of the final dimer

    double curv_dummy = 0;              // dummy variable
    double curv_estim_dummy = 0;        // dummy variable
    Rotinfo rot_info;

    Coord orient_old;
    Eigen::VectorXd a;
    Coord R_all2;

    terminate_loop = false;

    // TODO: fill in rot_info

    R01_approx.resize(1, R.getNj());
    E_R01_approx.resize(1, E_R.getNj());
    G_R01_approx.resize(1, G_R.getNj());

    // if necessary, rotate the dimer and re-calculate approximated energy and gradient at image 1
    orient_old = orient;

    lbfgs_dimer.rotateDimer(R, orient_old, G_R01_approx, POTENTIAL_GP,
            dimer_sep, T_anglerot, curv_estim_dummy, rot_info, orient,
            curv_dummy, R_obs, E_R_obs, G_R_obs);

    if (!R_obs.isEmpty()) {
        R01_approx = R + orient * dimer_sep;
        potential_gp(R01_approx, R_all2, a, E_R01_approx, G_R01_approx);
        if (acos(orient.dot(orient_old)) < T_anglerot)
            terminate_loop = true;
    }
    else
        terminate_loop = true;
}

void AtomicDimer::potential_gp(const Coord& R, const Coord& R_all2,
        Eigen::VectorXd& a, Field<double>& E_R01_approx, Coord& G_R01_approx) {

    // FIXME: implement (requires gp_cov)
//    [N_im,D] = size(R);
//    KK = gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]);
//    EG_R = KK'*a;
//    E_R = EG_R(1:N_im,1);
//    G_R = reshape(EG_R((N_im+1):end,1),N_im,D);
}

void AtomicDimer::translateDimer() {

//    LBFGS lbfgs_dimer;
//    double curv = 0.;
//    Coord G_R01_approx_negative;
//
//    G_R01_approx_negative.resize(1, G_R01_approx.getNj());
//
//    for(Index_t j = 0; j < G_R01_approx.getNj(); ++j) {
//        curv = (G_R01_approx(1, j) - G_R01_approx(0, j)) * orient(0, j);
//        G_R01_approx_negative(0, j) = -G_R01_approx(0, j);
//    }
//    curv /= dimer_sep;
//
//    lbfgs_dimer.translateDimer(R, orient, G_R01_approx_negative, curv, param_trans, transinfo,
//            R_new, R_obs, E_obs, G_obs);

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

void AtomicDimer::checkIfMaxIterReachedAndPrintWarning(const Index_t iter_counter,
            const Index_t iter_limit) {

    if (iter_counter == iter_limit - 1) {
        std::cout << "WARNING: Maximum number of inner iterations "
                << iter_counter
                << " reached during initial rotations.\n";
    }
}

void AtomicDimer::atomic_GP_dimer() {

//    GaussianProcessRegression gpr;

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
    for(Index_t outer_iter = 0; outer_iter < max_iter_init_rot.outer; ++outer_iter) {
        // 5.a) Update the GP model based on the energy and force evaluations
        gpr_model->update();

        // 5.b) Rotate the dimer until rotational convergence using the GP approximation
        //      of the energy gradient.
        Index_t inner_iter;
        for(inner_iter = 0; inner_iter < max_iter_init_rot.inner; ++inner_iter) {
            bool terminate_loop = false;
            rotateDimer(T_anglerot_init, terminate_loop);
            if (terminate_loop) break;
        }
        checkIfMaxIterReachedAndPrintWarning(inner_iter, max_iter_init_rot.inner);

        // 5.c) Evaluate accurate energy E1 and force F1 at R1.
        updateLocationOfImage1();
        evaluateAccurateEnergyAndForce(R1, E_R1, G_R1);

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
        gpr_model->update();

        // 6.b) Rotate and translate the dimer until early stopping or convergence
        //      using the GP approximation of the energy gradient.
        for(Index_t inner_iter = 0; inner_iter < max_iter_new_pairs.inner; ++inner_iter) {

            // Calculate approximated energy and gradient at the middle point and
            // image 1 of the dimer

            // Stop the relaxation phase if converged

            // Stop the relaxation phase if maximum number of inner iterations
            // reached

            // if necessary, rotate the dimer and re-calculate approximated
            // energy and gradient at image 1
            for(Index_t inner_iter_rot = 0;
                    inner_iter_rot < max_iter_relax_rot.inner;
                    ++inner_iter_rot) {

                bool terminate_loop = false;
                rotateDimer(T_anglerot_gp, terminate_loop);
            }

            translateDimer();

            updateActiveFrozenAtoms();

            limitTranslation();

            if (isInterAtomicDistanceTooBig()) {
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
            std::cout << "Final convergence obtained after " << outer_iter
                    << " relaxation phases (total number of image evaluations: "
                    << getNumEvaluations() << ").\n";
            break;
        }
    }
}

void AtomicDimer::evaluateEnergyAndGradient(const Coord& w,
        const Eigen::MatrixXd& x, const Eigen::VectorXd& y,
        SexpAt& sexpat_cov_func, gpcf_constant& const_cov_fun,
        double& energy, Coord& gradient) {

    energy = evaluateEnergy(w, x, y, sexpat_cov_func, const_cov_fun);
//
//    if (fabs(energy) <= DBL_EPSILON) {
//        io::ErrorManager err;
//        err << "Energy field is empty!" << "\n";
//        gradient.setZero();
//    }
//    else {
//        evaluateGradOfEnergy(w, x, y, sexpat_cov_func, const_cov_fun, gradient);
//    }
    evaluateGradient(w, x, y, sexpat_cov_func, const_cov_fun, gradient);
}

double AtomicDimer::evaluateEnergy(const Coord& w, const Eigen::MatrixXd& x,
        const Eigen::VectorXd& y, SexpAt& sexpat_cov_func,
        gpcf_constant& const_cov_fun) {

    LikGaussian lik_gaussian;
    Index_t n = x.rows();
    Eigen::MatrixXd C;
    Eigen::MatrixXd L;
    Eigen::VectorXd b;
    Eigen::LLT<Eigen::MatrixXd> llt;
    double zc = 0., edata = 0., eprior = 0.;
    double eprior_tmp = 0.;
    double energy = 0.;

    gpr_model->trcov(x, sexpat_cov_func, const_cov_fun, C);
    llt.compute(C);
    L = llt.matrixL();

    // Test if the matrix is positive definite
    if (llt.info() == Eigen::NumericalIssue) {
        std::cout << "Warning! Matrix L is not positive definite" << "\n";
        energy = 0.;
    }
    else {
//        b = llt.solve(y);
        // forward substitution
        b = y;
        for(Index_t i = 0; i < L.rows(); i++) {
            double s = y(i);
            for(Index_t j = 0; j < i; j++) {
                s = s - L(i, j) * b[j];
            }
            b(i) = s / L(i, i);
        }

        zc = 0.;
        for(Index_t n = 0; n < L.rows(); ++n) {
            zc += log(L(n, n));
        }
        edata = 0.5 * n * log(2 * M_PI) + zc + 0.5 * b.dot(b);

        // Evaluate the prior contribution to the error from covariance functions
        const_cov_fun.lp(eprior_tmp);
        eprior -= eprior_tmp;

        sexpat_cov_func.lp(eprior_tmp);
        eprior -= eprior_tmp;

        // Evaluate the prior contribution to the error from Gaussian likelihood
        lik_gaussian.lp(eprior_tmp);
        eprior -= eprior_tmp;

        energy = edata + eprior;
    }

    return energy;
}

void AtomicDimer::evaluateGradient(const Coord& w, const Eigen::MatrixXd& x,
        const Eigen::VectorXd& y, SexpAt& sexpat_cov_func,
        gpcf_constant& const_cov_fun, Coord& gradient) {

    Eigen::MatrixXd C;
    Eigen::MatrixXd invC;
    Eigen::VectorXd b;
    Eigen::VectorXd ind_Ddim;
    std::vector<double> uDdim;
    Eigen::MatrixXd x_loc = x;  // FIXME: this copy is unnecessary
    Field<double> gdata;
    Field<double> gprior;

    ind_Ddim.resize(x.rows());
    ind_Ddim.setZero();

    gpr_model->trcov(x, sexpat_cov_func, const_cov_fun, C);

    invC = C.inverse();
    b = C.lu().solve(y);

    std::cout.precision(14);
    std::cout.setf(std::ios::scientific);

    // Gradient with respect to covariance function parameters
    gpr_model->extractIndicesFromMatrix(x_loc, ind_Ddim, uDdim);

    calculateGradientWithCovFunc(x_loc, ind_Ddim, uDdim, b, invC,
            const_cov_fun, gdata, gprior);

    calculateGradientWithCovFunc(x_loc, ind_Ddim, uDdim, b, invC,
            sexpat_cov_func, gdata, gprior);

    // Gradient with respect to Gaussian likelihood function parameters
    // Evaluate the gradient from Gaussian likelihood
    Field<double> gprior_lik;
    gpr_model->getLikGaussian()->lpg(gprior_lik);

    if (!gprior_lik.isEmpty()) {
        gprior_lik *= -1.;
        gprior.append(gprior_lik);
    }

    if (!gprior.isEmpty()) {
        gradient.resize(1, gprior.getSize());
        for(Index_t n = 0; n < gradient.getSize(); ++n)
            gradient[n] = gdata[n] + gprior[n];
    }
}
} /* namespace gpr */
