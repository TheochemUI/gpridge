// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "FactorizedLikelihood.h"

#include <numbers>
#include <rgsafemath_log.hpp>
#include <rgsafemath_scalar.hpp>
#include <stdexcept>

#include "../linalg/ExactSum.h"
#include "../linalg/SafeMath.h"
#include "../numerics/PortableMath.h"

namespace gpr {

void FactorizedLikelihood::setEigendecomposition(
    const Eigen::VectorXd& eigenvalues, const EigenMatrix& eigenvectors,
    const Eigen::VectorXd& targets)
{
    if (eigenvectors.rows() != targets.size() ||
        eigenvectors.cols() != eigenvalues.size()) {
        throw std::invalid_argument(
            "incompatible likelihood projection shapes");
    }

    D_ = eigenvalues;
    n_ = eigenvalues.size();
    UTY_.resize(n_);
    for (Eigen::Index i = 0; i < n_; ++i) {
        UTY_(i) = safemath::reproDot(eigenvectors.col(i).data(), targets.data(),
                                     static_cast<std::size_t>(targets.size()));
    }
}

// Both likelihoods need the quadratic form and log determinant. A prefactor
// needs only the quadratic form. Sum each set of rounded terms exactly.
double FactorizedLikelihood::computeS(double noise_variance,
                                      double* log_det) const
{
    linalg::ExactAccumulator<1> quadratic, logs;
    for (Eigen::Index i = 0; i < n_; ++i) {
        const double variance = D_(i) + noise_variance;
        quadratic.add(rgsafemath::square_over(UTY_(i), variance));
        if (log_det) logs.add(numerics::log(variance));
    }
    if (log_det) *log_det = logs.value();
    return quadratic.value();
}

double FactorizedLikelihood::evaluateGP(double noise_variance) const
{
    double log_det;
    const double prefactor2 = computeS(noise_variance, &log_det) / n_;
    const double prefactor_log = 0.5 * numerics::log(prefactor2);
    static const double constant = 1.0 + numerics::log(2.0 * std::numbers::pi);
    return 0.5 * n_ * constant + n_ * prefactor_log + 0.5 * log_det;
}

double FactorizedLikelihood::evaluateTP(double noise_variance, double a,
                                        double b) const
{
    double log_det;
    const double s = computeS(noise_variance, &log_det);
    return 0.5 * log_det +
           0.5 * (2.0 * a + n_) * rgsafemath::log1p_table(s / (2.0 * b));
}

double FactorizedLikelihood::analyticalPrefactor(double noise_variance) const
{
    return computeS(noise_variance) / n_;
}

double FactorizedLikelihood::tpPrefactor(double noise_variance, double a,
                                         double b) const
{
    const double s = computeS(noise_variance);
    const double adjusted = (n_ > 2) ? static_cast<double>(n_ - 2) : 0.0;
    return (2.0 * b + s) / (2.0 * a + adjusted);
}

}  // namespace gpr
