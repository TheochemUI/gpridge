// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file StudentTProcessRegression.h
 * @brief Student-t process regression, extending GP with heavy-tailed priors.
 *
 * The TP places an inverse-gamma hyperprior on the signal variance,
 * yielding heavier tails than GP and robustness to outlier observations.
 * Shares all infrastructure with GaussianProcessRegression (covariance
 * functions, distance computation, Cholesky, optimizer, dimer integration).
 *
 * Supports two optimization modes:
 * - SCG (gradient-based): overrides evaluateEnergy/evaluateGradient with
 *   the TP log marginal likelihood formulas.
 * - Factorized (eigendecomp + noise grid search): uses FactorizedLikelihood
 *   and NoiseGridSearch to decouple noise from kernel hyperparameters.
 *
 * @see GaussianProcessRegression, FactorizedLikelihood, NoiseGridSearch
 */

#ifndef GPR_ML_STUDENTTPROCESSREGRESSION_H_
#define GPR_ML_STUDENTTPROCESSREGRESSION_H_

#include "GaussianProcessRegression.h"

namespace gpr {

class StudentTProcessRegression : public GaussianProcessRegression {
public:
    StudentTProcessRegression();
    ~StudentTProcessRegression() override = default;

    /**
     * @brief Set the inverse-gamma hyperprior parameters.
     *
     * Small values (1e-20) approximate a non-informative (flat) prior,
     * reducing the TP to GP behavior.
     *
     * @param a Shape parameter (alpha)
     * @param b Scale parameter (beta)
     */
    void setHyperpriorParameters(double a, double b);

    double getHyperpriorA() const { return hp_a_; }
    double getHyperpriorB() const { return hp_b_; }

    /**
     * @brief TP prefactor (signal variance estimate from hyperprior).
     *
     * Valid after training. Used to scale prediction variance.
     */
    double getTPPrefactor() const { return tp_prefactor_; }

    void calculateVariance(Observation& image1) override;

protected:
    double evaluateEnergy(const EigenMatrix& x, const Eigen::VectorXd& x_ind,
                          const Eigen::VectorXd& y) override;

    void evaluateGradient(const EigenMatrix& x, const Eigen::VectorXd& x_ind,
                          const Eigen::VectorXd& y,
                          Eigen::VectorXd& gradient) override;

    /**
     * @brief Per-CCD-grid-point refresh of tp_prefactor_ for Laplace
     *        variance. Called by GaussianProcessRegression::calculateVarianceLaplace
     *        after each grid-point Cholesky + mean prediction.
     *
     * Recomputes S_k = b^T b = y^T K_y(theta_k)^{-1} y and updates
     *   tp_prefactor_ = (2 hp_b + S_k) / (2 hp_a + n - 2)
     * so the next (virtual) calculateVariance call scales GP variance by
     * the TP prefactor consistent with theta_k, not the stale MAP
     * prefactor cached by evaluateEnergy. Without this, TP Laplace
     * variance is just MAP variance times a single scalar -- defeats the
     * purpose of integrating over the hyperparameter posterior.
     */
    void refreshVariancePrefactor(const Eigen::VectorXd& y_train) override;

private:
    double hp_a_ = 1e-20;
    double hp_b_ = 1e-20;
    double tp_prefactor_ = 1.0;
};

}  // namespace gpr

#endif  // GPR_ML_STUDENTTPROCESSREGRESSION_H_
