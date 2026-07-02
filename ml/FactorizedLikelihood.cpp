// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "FactorizedLikelihood.h"

#include <cmath>

namespace gpr {

void FactorizedLikelihood::setEigendecomposition(
    const Eigen::VectorXd& eigenvalues, const EigenMatrix& eigenvectors,
    const Eigen::VectorXd& targets)
{
    D_ = eigenvalues;
    n_ = eigenvalues.size();

    // Project targets: UTY = U^T y
    UTY_ = eigenvectors.transpose() * targets;
    UTY2_ = UTY_.array().square();
}

double FactorizedLikelihood::computeS(double noise_variance) const
{
    // S = sum((U^T y)^2 / (D + noise))
    double S = 0.0;
    for (Eigen::Index i = 0; i < n_; ++i) {
        S += UTY2_(i) / (D_(i) + noise_variance);
    }
    return S;
}

double FactorizedLikelihood::evaluateGP(double noise_variance) const
{
    // GP NLML with analytical prefactor:
    //   L = 0.5 * n * (1 + log(2*pi))
    //       + n * prefactor_log
    //       + 0.5 * sum(log(D_n))
    //
    // where prefactor_log = 0.5 * log(mean(UTY^2 / D_n))

    double log_det = 0.0;
    double S = 0.0;
    for (Eigen::Index i = 0; i < n_; ++i) {
        double D_n = D_(i) + noise_variance;
        log_det += std::log(D_n);
        S += UTY2_(i) / D_n;
    }

    double prefactor2 = S / n_;  // mean(UTY^2 / D_n)
    double prefactor_log = 0.5 * std::log(prefactor2);

    return 0.5 * n_ * (1.0 + std::log(2.0 * M_PI)) +
           n_ * prefactor_log + 0.5 * log_det;
}

double FactorizedLikelihood::evaluateTP(double noise_variance, double a,
                                        double b) const
{
    // TP NLML:
    //   L = 0.5 * sum(log(D_n)) + 0.5 * (2a + n) * log(1 + S/(2b))

    double log_det = 0.0;
    double S = 0.0;
    for (Eigen::Index i = 0; i < n_; ++i) {
        double D_n = D_(i) + noise_variance;
        log_det += std::log(D_n);
        S += UTY2_(i) / D_n;
    }

    return 0.5 * log_det +
           0.5 * (2.0 * a + n_) * std::log(1.0 + S / (2.0 * b));
}

double FactorizedLikelihood::analyticalPrefactor(double noise_variance) const
{
    double S = computeS(noise_variance);
    return S / n_;  // mean(UTY^2 / D_n)
}

double FactorizedLikelihood::tpPrefactor(double noise_variance, double a,
                                         double b) const
{
    double S = computeS(noise_variance);
    double n_adjusted = (n_ > 2) ? static_cast<double>(n_ - 2) : 0.0;
    return (2.0 * b + S) / (2.0 * a + n_adjusted);
}

}  // namespace gpr
