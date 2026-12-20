// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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
#include <limits>

#include "../numerics/PortableMath.h"

namespace gpr {

double PriorLogUnif::calculateLogPrior(const FieldMatrixd& x)
{
    double res = 0.;

    for (Eigen::Index n = 0; n < x.size(); ++n) {
        const double xn = *(x.data() + n);
        if (!(xn > 0.0) || !std::isfinite(xn))
            return -std::numeric_limits<double>::infinity();
        res -= numerics::log(xn);
    }

    return res;
}

FieldMatrixd PriorLogUnif::calculateLogPriorGradient(const FieldMatrixd& x)
{
    FieldMatrixd lpg;

    lpg.resize(x.rows(), x.cols());

    for (Eigen::Index n = 0; n < x.size(); ++n) {
        const double xn = *(x.data() + n);
        if (!(xn > 0.0) || !std::isfinite(xn)) {
            *(lpg.data() + n) = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        *(lpg.data() + n) = -1. / xn;
    }

    return lpg;
}

} /* namespace gpr */
