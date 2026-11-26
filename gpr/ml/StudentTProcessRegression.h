// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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

    /// The Student-t data term scales the quadratic by tp_scale, which
    /// depends on the parameters; evaluateNlmlHessianVector is the Gaussian
    /// product and is not this objective's Hessian.
    [[nodiscard]] bool exactNlmlHessianVectorAvailable() const noexcept override
    {
        return false;
    }

    [[nodiscard]] bool supportsRigidNullDeflation() const noexcept override
    {
        return false;
    }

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

    double getHyperpriorA() const
    {
        return hp_a_;
    }
    double getHyperpriorB() const
    {
        return hp_b_;
    }

    /**
     * @brief TP prefactor (signal variance estimate from hyperprior).
     *
     * Valid after training. Used to scale prediction variance.
     */
    double getTPPrefactor() const
    {
        return tp_prefactor_;
    }

    void calculateVariance(Observation& image1) override;

protected:
    /**
     * @brief Evaluate the Student-t negative log marginal posterior.
     * @param x Training input vectors
     * @param x_ind Per-row observation type or derivative-channel indices
     * @param y Observed target values aligned with the rows of x
     * @return Student-t negative log marginal posterior
     */
    double evaluateEnergy(const EigenMatrix& x, const Eigen::VectorXd& x_ind,
                          const Eigen::VectorXd& y) override;

    /**
     * @brief Evaluate the gradient of the Student-t negative log posterior.
     * @param x Training input vectors
     * @param x_ind Per-row observation type or derivative-channel indices
     * @param y Observed target values aligned with the rows of x
     * @param gradient Output gradient with respect to the GP parameters
     */
    void evaluateGradient(const EigenMatrix& x, const Eigen::VectorXd& x_ind,
                          const Eigen::VectorXd& y,
                          Eigen::VectorXd& gradient) override;

    void refreshVariancePrefactor(const Eigen::VectorXd& y_train) override;
    double localVariancePrefactor(
        const Eigen::VectorXd& y_train,
        const Eigen::VectorXd& b_local) const override;
    double localVariancePrefactorFromQuadratic(
        const Eigen::VectorXd& y_train, double y_dot_alpha) const override;

private:
    double hp_a_ = 1e-20;
    double hp_b_ = 1e-20;
    double tp_prefactor_ = 1.0;
};

}  // namespace gpr

#endif  // GPR_ML_STUDENTTPROCESSREGRESSION_H_
