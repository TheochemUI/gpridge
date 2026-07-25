// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file FactorizedLikelihood.h
 * @brief Eigendecomposition-based log marginal likelihood evaluation.
 *
 * Computes GP and TP log marginal likelihoods from eigenvalues and
 * projected targets, enabling analytical noise optimization.  The key
 * idea: eigendecompose the kernel matrix K once, then sweep noise
 * analytically via D_n = D + sigma_n^2.
 *
 * This decouples noise from kernel hyperparameters and enables the
 * NoiseGridSearch optimizer.
 *
 * @see NoiseGridSearch, StudentTProcessRegression
 */

#ifndef GPR_ML_FACTORIZEDLIKELIHOOD_H_
#define GPR_ML_FACTORIZEDLIKELIHOOD_H_

#include <Eigen/Dense>

#include "../../backend/Macros.h"

namespace gpr {

class FactorizedLikelihood {
public:
    /**
     * @brief Cache the eigendecomposition of K_XX for repeated noise sweeps.
     *
     * @param eigenvalues D from eigh(K_XX), shape (n,)
     * @param eigenvectors U from eigh(K_XX), shape (n, n)
     * @param targets y vector, shape (n,)
     */
    void setEigendecomposition(const Eigen::VectorXd& eigenvalues,
                               const EigenMatrix& eigenvectors,
                               const Eigen::VectorXd& targets);

    /**
     * @brief GP negative log marginal likelihood at given noise level.
     *
     * Uses the analytical prefactor: prefactor = mean(UTY^2 / D_n).
     *
     * @param noise_variance sigma_n^2 in linear space
     * @return NLML value (lower is better)
     */
    double evaluateGP(double noise_variance) const;

    /**
     * @brief TP negative log marginal likelihood at given noise level.
     *
     * Uses the inverse-gamma hyperprior on the signal variance.
     *
     * @param noise_variance sigma_n^2 in linear space
     * @param a inverse-gamma shape parameter
     * @param b inverse-gamma scale parameter
     * @return NLML value (lower is better)
     */
    double evaluateTP(double noise_variance, double a, double b) const;

    /**
     * @brief Analytically optimal GP prefactor (signal variance).
     *
     * @param noise_variance sigma_n^2
     * @return prefactor = mean(UTY^2 / D_n)
     */
    double analyticalPrefactor(double noise_variance) const;

    /**
     * @brief TP prefactor from inverse-gamma hyperprior.
     *
     * @param noise_variance sigma_n^2
     * @param a shape parameter
     * @param b scale parameter
     * @return prefactor = (2b + S) / (2a + n - 2)
     */
    double tpPrefactor(double noise_variance, double a, double b) const;

    Eigen::Index dataSize() const
    {
        return n_;
    }

private:
    Eigen::VectorXd D_;     // eigenvalues of K_XX
    Eigen::VectorXd UTY_;   // (U^T y)  -- projected targets
    Eigen::VectorXd UTY2_;  // (U^T y)^2 -- squared projections
    Eigen::Index n_ = 0;

    // Compute D_n = D + noise and S = sum(UTY^2 / D_n)
    double computeS(double noise_variance) const;
};

}  // namespace gpr

#endif  // GPR_ML_FACTORIZEDLIKELIHOOD_H_
