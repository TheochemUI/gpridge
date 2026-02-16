// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "PriorLogNormal.h"

#include <cmath>

namespace gpr {

double PriorLogNormal::calculateLogPrior(const FieldMatrixd& x)
{
    double lp = 0.;
    double log_2_pi_s2 = log(2 * M_PI * s2);
    double s2_rec = 1. / s2;

    for (Eigen::Index n = 0; n < x.size(); ++n) {
        double xn = *(x.data() + n);
        double log_xn = log(xn);
        lp += -0.5 * log_2_pi_s2 - log_xn -
              0.5 * s2_rec * (log_xn - mu) * (log_xn - mu);
    }

    return lp;
}

FieldMatrixd PriorLogNormal::calculateLogPriorGradient(const FieldMatrixd& x)
{
    FieldMatrixd lpg;

    lpg.resize(x.rows(), x.cols());

    double s2_rec = 1. / s2;
    for (Eigen::Index n = 0; n < lpg.size(); ++n) {
        double xn = *(x.data() + n);
        double xn_rec = 1. / xn;
        *(lpg.data() + n) = -(1. + (log(xn) - mu) * s2_rec) * xn_rec;
    }

    return lpg;
}

} /* namespace gpr */
