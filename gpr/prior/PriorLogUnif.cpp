// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * PriorLogUnif.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorLogUnif.h"

#include <cmath>

#include "../numerics/PortableMath.h"

namespace gpr {

double PriorLogUnif::calculateLogPrior(const FieldMatrixd& x)
{
    double res = 0.;

    for (Eigen::Index n = 0; n < x.size(); ++n) {
        res -= numerics::log(*(x.data() + n));
    }

    return res;
}

FieldMatrixd PriorLogUnif::calculateLogPriorGradient(const FieldMatrixd& x)
{
    FieldMatrixd lpg;

    lpg.resize(x.rows(), x.cols());

    for (Eigen::Index n = 0; n < x.size(); ++n) {
        *(lpg.data() + n) = -1. / *(x.data() + n);
    }

    return lpg;
}

} /* namespace gpr */
