// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * PriorSqrtt.cpp
 *
 *  Created on: 9 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "PriorSqrtt.h"

#include <cmath>
#include <limits>

#include "../numerics/PortableMath.h"
#include "PriorScale.h"

namespace gpr {

double PriorSqrtt::calculateLogPrior(const FieldMatrixd& x)
{
    requirePositiveFinitePriorParameter("sqrt-t prior", "nu", nu);
    requirePositiveFinitePriorParameter("sqrt-t prior", "s2", s2);
    requireFinitePriorParameter("sqrt-t prior", "mu", mu);
    double lp = 0.;
    double nu_rec = 1. / nu;
    double s2_rec = 1. / s2;
    double lg_half_nu_p1 = numerics::lgamma(0.5 * (nu + 1));
    double lg_half_nu = numerics::lgamma(0.5 * nu);
    double log_nu_pi_s2 = 0.5 * numerics::log(nu * M_PI * s2);
    double half_nu_p1 = 0.5 * (nu + 1);

    for (Eigen::Index n = 0; n < x.size(); ++n) {
        const double xn = *(x.data() + n);
        if (!(xn > 0.0) || !std::isfinite(xn))
            return -std::numeric_limits<double>::infinity();
        double sqrt_x = sqrt(xn);
        lp += lg_half_nu_p1 - lg_half_nu - log_nu_pi_s2 -
              half_nu_p1 * numerics::log(1. + (sqrt_x - mu) * (sqrt_x - mu) *
                                                  nu_rec * s2_rec) -
              numerics::log(2. * sqrt_x);
    }

    return lp;
}

FieldMatrixd PriorSqrtt::calculateLogPriorGradient(const FieldMatrixd& x)
{
    requirePositiveFinitePriorParameter("sqrt-t prior", "nu", nu);
    requirePositiveFinitePriorParameter("sqrt-t prior", "s2", s2);
    requireFinitePriorParameter("sqrt-t prior", "mu", mu);
    FieldMatrixd lpg;

    lpg.resize(x.rows(), x.cols());

    for (Eigen::Index n = 0; n < x.size(); ++n) {
        const double xn = *(x.data() + n);
        if (!(xn > 0.0) || !std::isfinite(xn)) {
            *(lpg.data() + n) = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        double sqrt_x = sqrt(xn);
        double sqrt_x_2_rec = 0.5 / sqrt_x;
        *(lpg.data() + n) =
            sqrt_x_2_rec * (-(nu + 1) * (sqrt_x - mu) /
                            (nu * s2 + (sqrt_x - mu) * (sqrt_x - mu))) -
            0.5 / xn;
    }

    return lpg;
}

double PriorSqrtt::logCoordinateDerivative(double x) const
{
    requirePositiveFinitePriorParameter("sqrt-t prior", "nu", nu);
    requirePositiveFinitePriorParameter("sqrt-t prior", "s2", s2);
    requireFinitePriorParameter("sqrt-t prior", "mu", mu);
    if (!(x > 0.0) || !std::isfinite(x))
        return std::numeric_limits<double>::quiet_NaN();
    // d/dx log p = (1/(2*sqrt(x))) * student - 1/(2x),
    // student = -(nu+1)*(sqrt(x)-mu) / (nu*s2 + (sqrt(x)-mu)^2).
    // Chain rule through x = exp(w), plus the +w Jacobian:
    //   d/dw [log p(exp(w)) + w] = 0.5*sqrt(x)*student + 0.5.
    const double root = std::sqrt(x);
    const double offset = root - mu;
    const double denominator = nu * s2 + offset * offset;
    const double student = -(nu + 1.0) * offset / denominator;
    return 0.5 * root * student + 0.5;
}

} /* namespace gpr */
