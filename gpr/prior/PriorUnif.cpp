/*
 * PriorUnif.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorUnif.h"

namespace gpr {

PriorUnif::PriorUnif() {
    // TODO Auto-generated constructor stub

}

PriorUnif::~PriorUnif() {
    // TODO Auto-generated destructor stub
}

void PriorUnif::prior_unif_pak(const Field<double>& p, Field<double>& w,
        Field<double>& s, Field<double>& h) {

    w.clear();
    s.clear();  // FIXME: should be equivalent to ={} (cell array) in Matlab
    h.clear();
}

void PriorUnif::prior_unif_unpak(Field<double>& p, Field<double>& w) {

    // TODO: check if there is a reason to make a copy.
//    w = w;
//    p = p;
}

Index_t PriorUnif::prior_unif_lp(Field<double>& x, Field<double>& p) {

    return 0;
}

void PriorUnif::prior_unif_lpg(Field<double>& x, Field<double>& p,
        Field<double>& lpg) {

    lpg.resize(x.getNi(), x.getNj());
    lpg.setZero();
}

void PriorUnif::prior_unif_recappend(Field<double>& rec, Field<double>& ri,
        Field<double>& p) {

    // TODO: check if there is a reason to make a copy.
//    rec = rec;
}

} /* namespace gpr */
