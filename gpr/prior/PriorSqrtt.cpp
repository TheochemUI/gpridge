/*
 * PriorSqrtt.cpp
 *
 *  Created on: 9 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorSqrtt.h"
#include <cmath>

namespace gpr {

//void PriorSqrtt::pak(const PriorParameters& p,
//        Field<double>& w, Field<double>& s, Field<double>& h) {
//
////    w.clear();
////    s.clear();  // FIXME: should be equivalent to ={} (cell array) in Matlab
////    h.clear();
////
////    if (!p.mu.isEmpty()) {
////        w = p.mu;
////        h.set(1.);
//////        s=[s; 'Gaussian.mu'];
////    }
////    if (!p.s2.isEmpty()) {
//////        w = [w log(p.s2)];
//////        h = [h 1];
//////        s=[s; 'log(Gaussian.s2)'];
////    }
//}
//
//void PriorSqrtt::unpak(PriorParameters& p, Field<double>& w) {
//
////    if (!p.mu.isEmpty()) {
//////      i1=1;
//////      p.mu = w(i1);
//////      w = w(i1+1:end);
////    }
////    if (!p.s2.isEmpty()) {
//////      i1=1;
//////      p.s2 = exp(w(i1));
//////      w = w(i1+1:end);
////    }
//}

double PriorSqrtt::lp(Field<double>& x, PriorSqrtt& p) {

    double lp  = 0.;

//    lJ = -log(2*sqrt(x));  % log(1/(2*x^(1/2))) log(|J|) of transformation
//    xt = sqrt(x);          % transformation
//
//    lp = sum(
//             gammaln((p.nu+1)./2)
//            - gammaln(p.nu./2)
//            - 0.5*log(p.nu.*pi.*p.s2)
//            - (p.nu+1)./2.
//            * log(
//                    1+(xt-p.mu).^2./p.nu./p.s2
//                )
//            + lJ
//            );

    double nu_rec = 1. / getNu();
    double s2_rec = 1. / getS2();

    // TODO: optimize it
    for(Index_t n = 0; n < x.getSize(); ++n) {
        double sqrt_x = sqrt(x[n]);
        lp += lgamma(0.5 * (getNu() + 1))
            - lgamma(0.5 * getNu())
            - 0.5 * log(getNu() * M_PI * getS2())
            - 0.5 * (getNu() + 1)
            * log(
                1. + (sqrt_x - getMu()) * (sqrt_x - getMu()) * nu_rec * s2_rec
            )
            - log(2. * sqrt_x);
    }

//
//    if (!p.mu.isEmpty()) {
////      lp = lp + p.p.mu.fh.lp(p.mu, p.p.mu);
//    }
//    if (!p.s2.isEmpty()) {
////      lp = lp + p.p.s2.fh.lp(p.s2, p.p.s2) + log(p.s2);
//    }
//
    return lp;
}

void PriorSqrtt::lpg(Field<double>& x, PriorSqrtt& p,
        Field<double>& lpg) {

//    lJg = -1./(2*x);        % gradient of log(|J|) of transformation
//    xt  = sqrt(x);          % transformation
//    xtg = 1./(2*sqrt(x));   % derivative of transformation
//
//    lpg = xtg. * (
//                  -(p.nu+1).*(xt-p.mu)./(p.nu.*p.s2 + (xt-p.mu).^2)
//                 ) + lJg;

    lpg.resize(x.getNi(), x.getNj());

    // TODO: optimize it
    for(Index_t n = 0; n < x.getSize(); ++n) {
        double sqrt_x = sqrt(x[n]);
        double sqrt_x_2_rec = 0.5 / sqrt_x;
        lpg[n] = sqrt_x_2_rec * (
                    - (getNu() + 1) * (sqrt_x - getMu())
                    / (
                            getNu() * getS2()
                            + (sqrt_x - getMu()) * (sqrt_x - getMu())
                      )
                ) - 0.5 / x[n];
    }

//
//    if (!p.mu.isEmpty()) {
////      lpgmu = sum((1./p.s2).*(x-p.mu)) + p.p.mu.fh.lpg(p.mu, p.p.mu);
////      lpg = [lpg lpgmu];
//    }
//    if (!p.s2.isEmpty()) {
////      lpgs2 = (sum(-0.5*(1./p.s2-1./p.s2.^2.*(x-p.mu).^2 )) + p.p.s2.fh.lpg(p.s2, p.p.s2)).*p.s2 + 1;
////      lpg = [lpg lpgs2];
//    }
}

void PriorSqrtt::recappend(Field<double>& rec,
        Field<double>& ri, PriorSqrtt& p) {

//    // The parameters are not sampled in any case.
////    rec = rec;
//    if (!p.mu.isEmpty()) {
////      rec.mu(ri,:) = p.mu;
//    }
//    if (!p.s2.isEmpty()) {
////      rec.s2(ri,:) = p.s2;
//    }
}

} /* namespace gpr */
