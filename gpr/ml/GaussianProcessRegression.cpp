/*
 * GaussianProcessRegression.cpp
 *
 *  Created on: 3 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "GaussianProcessRegression.h"
#include "../Enums.h"
#include "../../structures/Structures.h"
#include <iostream>

namespace gpr {

GaussianProcessRegression::GaussianProcessRegression() {

    sigma2 = 0.;
    jitter_sigma2 = 0.;
    tol_fun = 0.;
    tol_X = 0.;
    optimization_alg = CG_opt;
}

GaussianProcessRegression::~GaussianProcessRegression() {
}

void GaussianProcessRegression::initialize() {

    double constSigma2 = 0.;
    double magnSigma2 = 0.;
    ConfInfo conf_info;
    ConfInfo conf_info_inactive;

    sigma2 = 1e-8;
    jitter_sigma2 = 0.;
    tol_fun = 1e-4;
    tol_X = 1e-4;
    optimization_alg = CG_opt;

    std::cout << conf_info.conf_fro.getNi() << " active and "
            << conf_info_inactive.conf_fro.getNi() << " inactive frozen atoms "
                    " in the beginning.\n";

//    cfc = gpcf_constant('constSigma2_prior',prior_fixed);
//    [conf_info,conf_info_inactive,~] = update_active_fro(conf_info,conf_info_inactive,R_all,actdist_fro);
//    fprintf('%g active and %g inactive frozen atoms in the beginning.\n', size(conf_info.conf_fro,1), size(conf_info_inactive.conf_ifro,1));
//    cfat = gpcf_sexpat('magnSigma2_prior', prior_sqrtt('nu',20), 'lengthScale_prior', prior_gaussian(), 'conf_info', conf_info);
//    lik = lik_gaussian('sigma2', 1e-8, 'sigma2_prior', prior_fixed);
//    gp = gp_set('cf',{cfc,cfat}, 'lik', lik, 'deriv', D+1, 'jitterSigma2', 0);
//    opt = optimset('TolFun', 1e-4, 'TolX', 1e-4, 'display', 'off');
//    optimf = @fminscg;
}

void GaussianProcessRegression::update() {

    // That's how it should look like, based on MATLAB script

//    mean_y = mean(E_all);
//    range_y = max(E_all)-min(E_all);
//    range_x = max(max(dist_at(R_all,R_all,conf_info,1)));
//    gp.cf{1}.constSigma2 = max(1,mean_y^2);
//    gp.cf{2}.p.magnSigma2.s2 = max(1,(range_y/3)^2);
//    gp.cf{2}.p.lengthScale.s2 = max(1,(range_x/3)^2);
//
//    gp.cf{2}.magnSigma2 = norminv(0.75,0,range_y/3)^2;
//    gp.cf{2}.lengthScale = repmat(norminv(0.75,0,range_x/3),1,conf_info.n_pt);
//
//    R_all2 = [repmat(R_all,D+1,1),reshape(repmat(0:D,size(R_all,1),1),[],1)];
//
//    gp = gp_optim(gp,R_all2,[E_all;G_all(:)],'opt',opt,'optimf',optimf);
//
//    param_gp = [param_gp;exp(gp_pak(gp))]
//    [~, C] = gp_trcov(gp, R_all2);
//    L = chol(C,'lower');
//    a = L'\(L\[E_all;G_all(:)]);
//    pot_gp = @(R) potential_gp(R,gp,R_all2,a);
}
} /* namespace gpr */
