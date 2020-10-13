/*
 * PriorUnif.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorUnif.h"

namespace gpr {

//void PriorUnif::pak(const PriorParameters& p, Field<double>& w,
//        Field<double>& s, Field<double>& h) {
//
//    w.clear();
//    s.clear();  // FIXME: should be equivalent to ={} (cell array) in Matlab
//    h.clear();
//}
//
//void PriorUnif::unpak(PriorParameters& p, Field<double>& w) {
//
//    // TODO: check if there is a valid reason for making a copy.
////    w = w;
////    p = p;
//}

double PriorUnif::lp(Field<double>& x, PriorUnif& p) {

    return 0.;
}

void PriorUnif::lpg(Field<double>& x, PriorUnif& p,
        Field<double>& lpg) {

    lpg.resize(x.getNi(), x.getNj());
    lpg.setZero();
}

void PriorUnif::recappend(Field<double>& rec, Field<double>& ri,
        PriorUnif& p) {

    // TODO: check if there is a reason to make a copy.
//    rec = rec;
}

} /* namespace gpr */
