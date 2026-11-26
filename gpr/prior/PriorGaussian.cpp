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
    double lp = 0.;
    double log_2_pi = numerics::log(2 * M_PI);
    double s2_rec = 1. / s2;
    FieldMatrixd sum_x_min_mu;
    double sum_all = 0.;

    sum_x_min_mu.resize(1, x.cols());
    sum_x_min_mu.setZero();

    for (Eigen::Index i = 0; i < x.rows(); ++i) {
        for (Eigen::Index j = 0; j < x.cols(); ++j) {
            sum_x_min_mu(0, j) += (x(i, j) - mu) * (x(i, j) - mu);
        }
    }

    for (Eigen::Index n = 0; n < sum_x_min_mu.size(); ++n) {
        sum_all +=
            -log_2_pi - numerics::log(s2) - s2_rec * *(sum_x_min_mu.data() + n);
    }

    lp = 0.5 * sum_all;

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
