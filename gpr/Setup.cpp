/*
 * Setup.cpp
 *
 *  Created on: 18 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Setup.h"
#include <iostream>

namespace gpr {

Setup::Setup() {
    // TODO Auto-generated constructor stub

}

Setup::~Setup() {
    // TODO Auto-generated destructor stub
}

void Setup::CuH2(const double box[3], const double x, double &Gi, double &Ei) {

}

void Setup::ECuH2(const Field<double>& R, const Field<double>& conf,
        const double box[3], Field<double>& E, Field<double>& G) {

//    // Wrapper routine to make CuH2 call compatible with GP-MEP.
//
//    // define cell dimension (if the system is changed, these numbers will change)
////    box = [21.7139999999999986, 15.3541170000000005, 111.5155869999999965];
////    box = [15.3455999999999992 21.7020000000000017 100.0000000000000000];
//
//    // the typical convert style, as in the Morse-potential
//    Index_t N_T = conf.getSize();//size(conf,1);
//    Index_t num_im = R.getSize();//size(R,1);
//    Index_t dim = R.getSize(1);
////    E = zeros(num_im,1);
////    G = zeros(num_im,dim);
//
//    E.resize(num_im);
//    G.resize(num_im, dim);
//
//    E.setZero();
//    G.setZero();
//
//    for(Index_t n = 0; n < num_im; ++n) {
//        double Ei, Gi;
////        conf = update_conf(R(i,:),conf);
////        x = reshape(conf(:,1:3),N_T,3);
////        [Gi,Ei] = CuH2(box,x);
////        CuH2(box, x, Gi, Ei);
//        E(n) = Ei;
//
////        Gi = -Gi(conf(:,4)==0,:);
//
////        Gi = reshape(Gi',1,size(Gi,1)*3);
//
//
////        G(i,:) = Gi;
//        for(Index_t m = 0; m < G.getSize(1); ++m) {
//            G(n, m) = Gi;
//        }
//    }

}

void Setup::force_rot(const Field<double>& G01, const Field<double>& orient,
        const double dimer_sep, Field<double>& F_rot) {

    Field<double> F1(1, G01.getSize(1));
    Field<double> F2(1, G01.getSize(1));
    Field<double> F1_rot(1, G01.getSize(1));
    Field<double> F2_rot(1, G01.getSize(1));
    double tmp = 0.;

    F_rot.resize(1, G01.getSize(1));

    F1 = G01.extract(1);
    F1 *= -1.;

    F2 = G01.extract(0);
    F2 *= -2.;
    F2 += G01.extract(1);

    tmp = 0.;
    for(Index_t n = 0, end = F1.getSize(0); n < end; ++n) {
        tmp += F1(0, n) * orient(0, n);
    }
    F1_rot = F1 - orient * tmp;

    F2_rot = F2 - orient * F2.multiply1D(orient, 0);

    F_rot = (F1_rot - F2_rot) / dimer_sep;
}

void Setup::rot_iter_lbfgs(const Field<double>& R, const Field<double>& orient,
        const Field<double>& G01, const double potential,
        const double dimer_sep, const double T_anglerot,
        const bool estim_Curv, Rotinfo &rotinfo, Field<double>& orient_new,
        double &Curv, Field<double>& R_obs, Field<double>& E_obs,
        Field<double>& G_obs) {

//    Field<double> F_rot;
//    Field<double> q;
//    Field<double> a_mem;
//    Field<double> s, y;
//    double scaling = 1.;
//
//    // D = size(R,2);
//    Index_t D = R.getSize(1);
//
//    // F_rot_old = rotinfo.F_rot_old;
//    // TODO: check if this copy is necessary
//    Field<double> F_rot_old = rotinfo.F_rot_old;
//
//    // deltaR_mem = rotinfo.deltaR_mem;
//    // TODO: check if this copy is necessary
//    Field<double> deltaR_mem = rotinfo.deltaR_mem;
//
//    // deltaF_mem = rotinfo.deltaF_mem;
//    // TODO: check if this copy is necessary
//    Field<double> deltaF_mem = rotinfo.deltaF_mem;
//
//    // num_lbfgsiter_rot = rotinfo.num_lbfgsiter_rot;
//    // TODO: check if this copy is necessary
//    Index_t num_lbfgsiter_rot = rotinfo.num_lbfgsiter_rot;
//
//    // m = size(deltaR_mem,1);
//    Index_t m = deltaR_mem.getSize(0);
//
//    // F_rot = force_rot(G01,orient,dimer_sep);
//    force_rot(G01, orient, dimer_sep, F_rot);
//
//    if (m > 0) {
//        // deltaF_mem = [deltaF_mem;F_rot-F_rot_old];
//        // Reduction assignment
//        deltaF_mem.resize(1, deltaF_mem.getDimensions());
//        deltaF_mem = F_rot-F_rot_old;
//    }
//
//    // q = -F_rot';
//    q = F_rot;
//    q *= 1.;
//
//    // a_mem = zeros(m,1);
//    a_mem.resize(m);
//    s.resize(deltaR_mem.getSize(0));
//    y.resize(deltaF_mem.getSize(0));
//
//    for(Index_t k = 0; k < m; ++k) {
//        // s = deltaR_mem(m-k,:)';
//        // TODO: check if 's' should be dynamically resized
//        s = deltaR_mem.extract(m-k);
//
//        // y = -deltaF_mem(m-k,:)';
//        // TODO: check if 'y' should be dynamically resized
//        y = deltaF_mem.extract(m-k);
//        y *= -1.;
//
//        // rho = 1/(y'*s);
//        double tmp = y.multiply1D(s, 0);
//        double rho = 1./tmp;
//
//        // a = rho*s'*q;
//        tmp = s.multiply1D(q, 0);
//        double a = rho * tmp;
//
//        // a_mem(m-k,1) = a;
//        a_mem(0, m-k) = a;
//
//         q = q - y * a;
//    }
//
//    if (m > 0) {
//        // s = deltaR_mem(m,:)';
//        s = deltaR_mem.extract(m);
//
//        // y = -deltaF_mem(m,:)';
//        y = deltaF_mem.extract(m);
//        y *= -1.;
//
//        // scaling = (s'*y)/(y'*y);
//        double tmp1 = s.multiply1D(y, 0);
//        double tmp2 = y.multiply1D(y, 0);
//        scaling = tmp1 / tmp2;
//    }
//    else {
//         scaling = 0.01;
//    }
//
//    //r = scaling*eye(D)*q;
//    // for k = 1:m
//        // s = deltaR_mem(k,:)';
//        // y = -deltaF_mem(k,:)';
//        // rho = 1/(y'*s);
//        // b = rho*y'*r;
//        // r = r + s*(a_mem(k,1)-b);
//    // end
//    // orient_rot = r'-(orient*r)*orient;
//    // orient_rot = orient_rot/sqrt(sum(orient_rot.^2));
//    // F_rot_oriented = (F_rot*orient_rot')*orient_rot;
//    // [orient_new,~,Curv,~,R_obs,E_obs,G_obs] = rotate_dimer(R,orient,G01,F_rot_oriented,potential,dimer_sep,T_anglerot,estim_Curv,0);
//    // if isempty(R_obs)
//        // F_rot = 0;
//        // deltaR_mem = [];
//        // deltaF_mem = [];
//    //else
//        // deltaR_mem = [deltaR_mem;orient_new-orient];
//        // if m >= num_lbfgsiter_rot
//            // deltaR_mem(1,:) = [];
//            // deltaF_mem(1,:) = [];
//        // end
//    // end
//    // rotinfo.F_rot_old = F_rot;
//    // rotinfo.deltaR_mem = deltaR_mem;
//    // rotinfo.deltaF_mem = deltaF_mem;
}

} /* namespace gpr */
