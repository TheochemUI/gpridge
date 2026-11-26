// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * PriorT.cpp
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorT.h"

#include <cmath>

#include "../numerics/PortableMath.h"
#include "PriorScale.h"

namespace gpr {

double PriorT::calculateLogPrior(const FieldMatrixd& x)
{
    requirePositiveFinitePriorParameter("Student-t prior", "nu", nu);
    requirePositiveFinitePriorParameter("Student-t prior", "s2", s2);
    requireFinitePriorParameter("Student-t prior", "mu", mu);
    double lp = 0.;
    double nu_rec = 1. / nu;
    double s2_rec = 1. / s2;
    double lg_half_nu_p1 = numerics::lgamma(0.5 * (nu + 1));
    double lg_half_nu = numerics::lgamma(0.5 * nu);
    double log_nu_pi_s2 = 0.5 * numerics::log(nu * M_PI * s2);
    double half_nu_p1 = 0.5 * (nu + 1);

    for (Eigen::Index n = 0; n < x.size(); ++n) {
        double xn = *(x.data() + n);
        lp += lg_half_nu_p1 - lg_half_nu - log_nu_pi_s2 -
              half_nu_p1 *
                  numerics::log(1. + (xn - mu) * (xn - mu) * nu_rec * s2_rec);
    }

    return lp;
}

FieldMatrixd PriorT::calculateLogPriorGradient(const FieldMatrixd& x)
{
    requirePositiveFinitePriorParameter("Student-t prior", "nu", nu);
    requirePositiveFinitePriorParameter("Student-t prior", "s2", s2);
    requireFinitePriorParameter("Student-t prior", "mu", mu);
    FieldMatrixd lpg;

    lpg.resize(x.rows(), x.cols());

    for (Eigen::Index n = 0; n < lpg.size(); ++n) {
        double tmp = *(x.data() + n) - mu;
        *(lpg.data() + n) = -(nu + 1) * tmp / (nu * s2 + tmp * tmp);
    }

    return lpg;
}

} /* namespace gpr */
