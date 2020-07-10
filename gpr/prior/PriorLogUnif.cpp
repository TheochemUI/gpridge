/*
 * PriorLogUnif.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorLogUnif.h"
#include <cmath>

namespace gpr {

void PriorLogUnif::prior_unif_pak(const PriorParameters& p, Field<double>& w,
        Field<double>& s, Field<double>& h) {

    w.clear();
    s.clear();  // FIXME: should be equivalent to ={} (cell array) in Matlab
    h.clear();
}

void PriorLogUnif::prior_unif_unpak(PriorParameters& p, Field<double>& w) {

    // TODO: check if there is a reason to make a copy.
//    w = w;
//    p = p;
}

double PriorLogUnif::prior_unif_lp(Field<double>& x, PriorParameters& p) {

    double res = 0.;

    // log(1/x) log(|J|) of transformation
    for(Index_t n = 0; n < x.getSize(); ++n) {
        res -= log(x[n]);
    }

    return res;
}

void PriorLogUnif::prior_unif_lpg(Field<double>& x, PriorParameters& p,
        Field<double>& lpg) {

    lpg.resize(x.getNi(), x.getNj());

    // gradient of log(|J|) of transformation
    for(Index_t n = 0; n < x.getSize(); ++n) {
        lpg[n] = 1. / x[n];
    }
}

void PriorLogUnif::prior_unif_recappend(Field<double>& rec, Field<double>& ri,
        PriorParameters& p) {

    // TODO: check if there is a reason to make a copy.
//    rec = rec;
}

} /* namespace gpr */
