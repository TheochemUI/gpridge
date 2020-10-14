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

double PriorT::lp(Field<double>& x) {

    double lp = 0.;
    double s2_rec = 1. / s2;
    double nu_rec = 1. / nu;

    // TODO: optimize it
    for(Index_t n = 0; n < x.getSize(); ++n) {
        lp += lgamma(0.5 * (nu + 1)) - lgamma(0.5 * nu)
                 - 0.5 * log(nu * M_PI * s2)
                 - 0.5 * (nu + 1)
                 * log(
                     1. + (x[n] - mu) * (x[n] - mu) * nu_rec * s2_rec
                 );
    }

    return lp;
}

void PriorT::lpg(Field<double>& x, Field<double>& lpg) {

    lpg.resize(x.getNi(), x.getNj());

    for(Index_t n = 0; n < lpg.getSize(); ++n) {
        lpg[n] = - (nu + 1) * (x[n] - mu)
                / (nu * s2 + (x[n] = mu) * (x[n] = mu));
    }
}

} /* namespace gpr */
