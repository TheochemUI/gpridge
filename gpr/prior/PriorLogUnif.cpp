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

double PriorLogUnif::evaluateLogPrior(const Field<double>& x)
{
    double res = 0.;

    // log(1/x) log(|J|) of transformation
    for (Index_t n = 0; n < x.getSize(); ++n) {
        res -= log(x[n]);
    }

    return res;
}

void PriorLogUnif::evaluateLogPriorGradient(const Field<double>& x, Field<double>& lpg)
{
    lpg.resize(x.getNumRows(), x.getNumCols());

    // gradient of log(|J|) of transformation
    for (Index_t n = 0; n < x.getSize(); ++n) {
        lpg[n] = -1. / x[n];
    }
}

} /* namespace gpr */
