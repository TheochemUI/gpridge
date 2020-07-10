/*
 * PriorUnif.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorUnif.h"

namespace gpr {

void PriorUnif::prior_unif_pak(const PriorParameters& p, Field<double>& w,
        Field<double>& s, Field<double>& h) {

    w.clear();
    s.clear();  // FIXME: should be equivalent to ={} (cell array) in Matlab
    h.clear();
}

void PriorUnif::prior_unif_unpak(PriorParameters& p, Field<double>& w) {

    // TODO: check if there is a reason to make a copy.
//    w = w;
//    p = p;
}

double PriorUnif::prior_unif_lp(Field<double>& x, PriorParameters& p) {

    return 0.;
}

void PriorUnif::prior_unif_lpg(Field<double>& x, PriorParameters& p,
        Field<double>& lpg) {

    lpg.resize(x.getNi(), x.getNj());
    lpg.setZero();
}

void PriorUnif::prior_unif_recappend(Field<double>& rec, Field<double>& ri,
        PriorParameters& p) {

    // TODO: check if there is a reason to make a copy.
//    rec = rec;
}

} /* namespace gpr */
