// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * PriorGaussian.cpp
 *
 *  Created on: 9 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorGaussian.h"

#include <cmath>

#include "../numerics/PortableMath.h"
#include "PriorScale.h"

namespace gpr {

double PriorGaussian::calculateLogPrior(const FieldMatrixd& x)
{
    requirePositiveFinitePriorParameter("Gaussian prior", "s2", s2);
    requireFinitePriorParameter("Gaussian prior", "mu", mu);
    const double log_two_pi_s2 = numerics::log(2 * M_PI) + numerics::log(s2);
    const double s2_rec = 1. / s2;
    double lp = 0.;
    for (Eigen::Index n = 0; n < x.size(); ++n) {
        const double dx = *(x.data() + n) - mu;
        lp += -0.5 * log_two_pi_s2 - 0.5 * s2_rec * dx * dx;
    }
    return lp;
}

FieldMatrixd PriorGaussian::calculateLogPriorGradient(const FieldMatrixd& x)
{
    requirePositiveFinitePriorParameter("Gaussian prior", "s2", s2);
    requireFinitePriorParameter("Gaussian prior", "mu", mu);
    FieldMatrixd lpg;

    lpg.resize(x.rows(), x.cols());

    double s2_rec = 1. / s2;
    for (Eigen::Index n = 0; n < lpg.size(); ++n) {
        *(lpg.data() + n) = s2_rec * (mu - *(x.data() + n));
    }

    return lpg;
}

} /* namespace gpr */
