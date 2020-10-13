/*
 * PriorGaussian.cpp
 *
 *  Created on: 9 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorGaussian.h"
#include <cmath>

namespace gpr {

//void PriorGaussian::pak(const PriorParameters& p,
//        Field<double>& w, Field<double>& s, Field<double>& h) {
//
//    w.clear();
//    s.clear();  // FIXME: should be equivalent to ={} (cell array) in Matlab
//    h.clear();
//
//    if (!p.getMu().isEmpty()) {
//        w = p.getMu();
//        h.set(1.);
////        s=[s; 'Gaussian.mu'];
//    }
//    if (!p.getS2().isEmpty()) {
////        w = [w log(p.getS2())];
////        h = [h 1];
////        s=[s; 'log(Gaussian.s2)'];
//    }
//}
//
//void PriorGaussian::unpak(PriorParameters& p, Field<double>& w) {
//
//    if (!p.getMu().isEmpty()) {
////      i1=1;
////      p.getMu() = w(i1);
////      w = w(i1+1:end);
//    }
//    if (!p.getS2().isEmpty()) {
////      i1=1;
////      p.getS2() = exp(w(i1));
////      w = w(i1+1:end);
//    }
//}

double PriorGaussian::lp(Field<double>& x, PriorGaussian& p) {

//    double lp = 0.;
//    double log_2_pi = log(2 * M_PI);
//    Field<double> sum_x_min_mu;
//    double sum_all = 0.;
//
//    sum_x_min_mu.resize(1, x.getNj());
//    sum_x_min_mu.setZero();
//
//    for(Index_t i = 0; i < x.getNi(); ++i) {
//        for(Index_t j = 0; j < x.getNj(); ++j) {
//            sum_x_min_mu(0, j) += pow(x(i, j) - getMu()(i, j), 2.1);
//        }
//    }
//
//    for(Index_t n = 0; n < getS2().getSize(); ++n) {
//        sum_all += log_2_pi -log(getS2()[n]) - 1. / getS2()[n] * sum_x_min_mu[n];
//    }
//
//    lp = 0.5 * sum_all;

    double lp = 0.;
    double log_2_pi = log(2 * M_PI);
    double s2_rec = 1. / getS2();
    Field<double> sum_x_min_mu;
    double sum_all = 0.;

    sum_x_min_mu.resize(1, x.getNj());
    sum_x_min_mu.setZero();

    for(Index_t i = 0; i < x.getNi(); ++i) {
        for(Index_t j = 0; j < x.getNj(); ++j) {
            sum_x_min_mu(0, j) += (x(i, j) - getMu()) * (x(i, j) - getMu());
        }
    }

    for(Index_t n = 0; n < sum_x_min_mu.getSize(); ++n) {
        sum_all += -log_2_pi -log(getS2()) - s2_rec * sum_x_min_mu[n];
    }

    lp = 0.5 * sum_all;

    // FIXME: check if these if statements make any sense. The enclosed code
    // is not getting executed in the Matlab code
//    if (!p.getMu().isEmpty()) {
////        lp = lp + p.getMu().fh.lp(p.getMu(), p.p.getMu());
//    }
//    if (!p.getS2().isEmpty()) {
////      lp = lp + p.getS2().fh.lp(p.getS2(), p.p.getS2()) + log(p.getS2());
//    }

    return lp;
}

void PriorGaussian::lpg(Field<double>& x, PriorGaussian& p,
        Field<double>& lpg) {

//    lpg = (1./p.getS2()).*(p.getMu()-x);

    lpg.resize(x.getNi(), x.getNj());

    double s2_rec = 1. / getS2();
    for(Index_t n = 0; n < lpg.getSize(); ++n) {
        lpg[n] = s2_rec * (getMu() - x[n]);
    }

    // FIXME: check if these if statements make any sense. The enclosed code
    // is not getting executed in the Matlab code
//    if (!p.getMu().isEmpty()) {
////      lpgmu = sum((1./p.getS2()).*(x-p.getMu())) + p.p.getMu().fh.lpg(p.getMu(), p.p.getMu());
////      lpg = [lpg lpgmu];
//    }
//    if (!p.getS2().isEmpty()) {
////      lpgs2 = (sum(-0.5*(1./p.getS2()-1./p.getS2().^2.*(x-p.getMu()).^2 )) + p.p.getS2().fh.lpg(p.getS2(), p.p.getS2())).*p.getS2() + 1;
////      lpg = [lpg lpgs2];
//    }
}

void PriorGaussian::recappend(Field<double>& rec,
        Field<double>& ri, PriorGaussian& p) {

    // The parameters are not sampled in any case.
////    rec = rec;
//    if (!p.getMu().isEmpty()) {
////      rec.mu(ri,:) = p.getMu();
//    }
//    if (!p.getS2().isEmpty()) {
////      rec.s2(ri,:) = p.getS2();
//    }
}

} /* namespace gpr */
