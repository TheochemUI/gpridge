// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "PriorLogNormal.h"

#include <cmath>
#include <limits>

#include "../numerics/PortableMath.h"
#include "PriorScale.h"

namespace gpr {

double PriorLogNormal::calculateLogPrior(const FieldMatrixd& x)
{
    // A non-positive scale is an illegal parameter. A non-positive
    // amplitude is outside the support and stays non-finite.
    requirePositiveFinitePriorParameter("log-normal prior", "s2", s2);
    requireFinitePriorParameter("log-normal prior", "mu", mu);

    double lp = 0.;
    double log_2_pi_s2 = numerics::log(2 * M_PI * s2);
    double s2_rec = 1. / s2;

    for (Eigen::Index n = 0; n < x.size(); ++n) {
        double xn = *(x.data() + n);
        if (!(xn > 0.0) || !std::isfinite(xn))
            return -std::numeric_limits<double>::infinity();
        double log_xn = numerics::log(xn);
        lp += -0.5 * log_2_pi_s2 - log_xn -
              0.5 * s2_rec * (log_xn - mu) * (log_xn - mu);
    }

    return lp;
}

FieldMatrixd PriorLogNormal::calculateLogPriorGradient(const FieldMatrixd& x)
{
    FieldMatrixd lpg;

    lpg.resize(x.rows(), x.cols());

    requirePositiveFinitePriorParameter("log-normal prior", "s2", s2);
    requireFinitePriorParameter("log-normal prior", "mu", mu);
    double s2_rec = 1. / s2;
    for (Eigen::Index n = 0; n < lpg.size(); ++n) {
        double xn = *(x.data() + n);
        if (!(xn > 0.0) || !std::isfinite(xn)) {
            *(lpg.data() + n) = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        double xn_rec = 1. / xn;
        *(lpg.data() + n) = -(1. + (numerics::log(xn) - mu) * s2_rec) * xn_rec;
    }

    return lpg;
}

} /* namespace gpr */
