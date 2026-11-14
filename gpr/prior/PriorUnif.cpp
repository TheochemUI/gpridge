// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * PriorUnif.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorUnif.h"

namespace gpr {

double PriorUnif::calculateLogPrior(const FieldMatrixd& /*x*/)
{
    return 0.;
}

FieldMatrixd PriorUnif::calculateLogPriorGradient(const FieldMatrixd& x)
{
    FieldMatrixd lpg;

    lpg.resize(x.rows(), x.cols());
    lpg.setZero();

    return lpg;
}

} /* namespace gpr */
