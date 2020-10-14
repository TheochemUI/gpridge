/*
 * PriorUnif.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorUnif.h"

namespace gpr {

double PriorUnif::lp(Field<double>& x) {

    return 0.;
}

void PriorUnif::lpg(Field<double>& x, Field<double>& lpg) {

    lpg.resize(x.getNi(), x.getNj());
    lpg.setZero();
}

} /* namespace gpr */
