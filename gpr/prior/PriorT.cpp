/*
 * PriorT.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorT.h"

namespace gpr {

void PriorT::prior_unif_pak(const PriorParameters& p, Field<double>& w,
        Field<double>& s, Field<double>& h) {

    w.clear();
    s.clear();  // FIXME: should be equivalent to ={} (cell array) in Matlab
    h.clear();

    if (!p.mu.isEmpty()) {
        w = p.mu;
//        s=[s; 't.mu'];
        h = 1;
    }
    if (!p.s2.isEmpty()) {
//        w = [w log(p.s2)];
//        s=[s; 'log(t.s2)'];
//        h = [h 1];
    }
    if (!p.nu.isEmpty()) {
//        w = [w log(p.nu)];
//        s=[s; 'log(t.nu)'];
//        h = [h 1];
    }
}

void PriorT::prior_unif_unpak(PriorParameters& p, Field<double>& w) {

    if (!p.mu.isEmpty()) {

    }
    if (!p.s2.isEmpty()) {

    }
    if (!p.nu.isEmpty()) {

    }
}

double PriorT::prior_unif_lp(Field<double>& x, PriorParameters& p) {

    double res = 0.;

    if (!p.mu.isEmpty()) {

    }
    if (!p.s2.isEmpty()) {

    }
    if (!p.nu.isEmpty()) {

    }

    return res;
}

void PriorT::prior_unif_lpg(Field<double>& x, PriorParameters& p,
        Field<double>& lpg) {

    if (!p.mu.isEmpty()) {

    }
    if (!p.s2.isEmpty()) {

    }
    if (!p.nu.isEmpty()) {

    }
}

void PriorT::prior_unif_recappend(Field<double>& rec, Field<double>& ri,
        PriorParameters& p) {

    if (!p.mu.isEmpty()) {

    }
    if (!p.s2.isEmpty()) {

    }
    if (!p.nu.isEmpty()) {

    }
}

} /* namespace gpr */
