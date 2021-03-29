/*
 * PriorUnif.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorUnif.h"

namespace gpr {

double PriorUnif::evaluateLogPrior(const Field<double>& x)
{
    return 0.;
}

void PriorUnif::evaluateLogPriorGradient(const Field<double>& x, Field<double>& lpg)
{
    lpg.resize(x.getNumRows(), x.getNumCols());
    lpg.setZero();
}

} /* namespace gpr */
