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

    // G01       (2 x D)
    // orient    (1 x D)
    // dimer_sep (scalar)
    // F_rot     (1 x D)

    // F1, F2    (1 x D)
    // F1_rot    (1 x D)
    // F2_rot    (1 x D)

    Field<double> F1, F2;
    Field<double> F1_rot, F2_rot;
    double tmp = 0.;

    F1.resize(1, G01.getSize(1));
    F2.resize(1, G01.getSize(1));
    F1_rot.resize(1, G01.getSize(1));
    F2_rot.resize(1, G01.getSize(1));
    F_rot.resize(1, G01.getSize(1));

    // F1 = -G01(2,:);
    F1 = G01.exctract(1);
    F1 *= -1.;

    // F2 = -2*G01(1,:)+G01(2,:);
    F2 = G01.exctract(0);
    F2 *= -2.;
    F2 += G01.exctract(1);

    // F1_rot = F1-(F1*orient')*orient;
    tmp = 0.;
    for(Index_t n = 0, end = F1.getSize(0); n < end; ++n) {
        tmp += F1(0, n) * orient(0, n);
    }
    F1_rot = F1 - orient * tmp;

    // F2_rot = F2-(F2*orient')*orient;
    tmp = 0.;
    for(Index_t n = 0, end = F2.getSize(0); n < end; ++n) {
            tmp += F2(0, n) * orient(0, n);
        }
    F2_rot = F2 - orient * tmp;

    // F_rot = (F1_rot - F2_rot)/dimer_sep;
    F_rot = (F1_rot - F2_rot) / dimer_sep;
 }

} /* namespace gpr */
