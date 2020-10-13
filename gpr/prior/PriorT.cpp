/*
 * PriorT.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorT.h"
#include <cmath>

namespace gpr {

//void PriorT::pak(const PriorParameters& p, Field<double>& w,
//        Field<double>& s, Field<double>& h) {
//
//    w.clear();
//    s.clear();  // FIXME: should be equivalent to ={} (cell array) in Matlab
//    h.clear();
//
//    if (!p.getMu().isEmpty()) {
//        w = p.getMu();
////        s=[s; 't.mu'];
//        h = 1;
//    }
//    if (!p.getS2().isEmpty()) {
////        w = [w log(p.s2)];
////        s=[s; 'log(t.s2)'];
////        h = [h 1];
//    }
//    if (!p.getNu().isEmpty()) {
////        w = [w log(p.nu)];
////        s=[s; 'log(t.nu)'];
////        h = [h 1];
//    }
//}
//
//void PriorT::unpak(PriorParameters& p, Field<double>& w) {
//
//    if (!p.getMu().isEmpty()) {
//
//    }
//    if (!p.getS2().isEmpty()) {
//
//    }
//    if (!p.getNu().isEmpty()) {
//
//    }
//}

double PriorT::lp(Field<double>& x, PriorT& p) {

    double lp = 0.;
    double s2_rec = 1. / getS2();
    double nu_rec = 1. / getNu();


    // TODO: optimize it
    for(Index_t n = 0; n < x.getSize(); ++n) {
        lp += lgamma(0.5 * (getNu() + 1)) - lgamma(0.5 * getNu())
                 - 0.5 * log(getNu() * M_PI * getS2())
                 - 0.5 * (getNu() + 1)
                 * log(
                     1. + (x[n] - getMu()) * (x[n] - getMu()) / nu_rec / s2_rec
                 );
    }

//    if (!p.getMu().isEmpty()) {
//
//    }
//    if (!p.getS2().isEmpty()) {
//
//    }
//    if (!p.getNu().isEmpty()) {
//
//    }

    return lp;
}

void PriorT::lpg(Field<double>& x, PriorT& p, Field<double>& lpg) {

//    lpg=-(p.nu+1).* (x-p.mu) ./ (p.nu.*p.s2 + (x-p.mu).^2);

    lpg.resize(x.getNi(), x.getNj());

    for(Index_t n = 0; n < lpg.getSize(); ++n) {
        lpg[n] = - (getNu() + 1) * (x[n] - getMu())
                / (getNu() * getS2() + (x[n] = getMu()) * (x[n] = getMu()));
    }

//    if (!p.getMu().isEmpty()) {
//
//    }
//    if (!p.getS2().isEmpty()) {
//
//    }
//    if (!p.getNu().isEmpty()) {
//
//    }
}

void PriorT::recappend(Field<double>& rec, Field<double>& ri,
        PriorT& p) {

//    if (!p.getMu().isEmpty()) {
//
//    }
//    if (!p.getS2().isEmpty()) {
//
//    }
//    if (!p.getNu().isEmpty()) {
//
//    }
}

} /* namespace gpr */
