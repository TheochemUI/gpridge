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
 * - SCG (gradient-based): overrides evaluateEnergy and scales the data term of
 *   the shared gradient with the TP log marginal likelihood weight.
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
     * reducing the TP to GP behavior. After a posterior is on record, the
     * variance prefactor is refreshed from the stored quadratic form.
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

    /// @brief Student-t variance prefactor of the conditioned posterior.
    [[nodiscard]] double predictiveVarianceScale() const noexcept override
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
     * @brief Weight of the data term in the Student-t gradient.
     *
     * The gradient is the Gaussian one with the quadratic term scaled by
     * (a + n/2) / (b + S/2); the base class applies it on the shared
     * assembly, so the geometry and permutation handling are the Gaussian's.
     */
    double hyperparameterDataTermScale() const override;
    void recordHyperparameterDataTerm(double rows, double quadratic) override;
    [[nodiscard]] bool recordsDensePosteriorQuadratic() const noexcept override
    {
        return true;
    }

    bool hyperparameterEnergyIsGaussian() const override
    {
        return false;
    }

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
    double data_rows_ = 0.0;
    double data_quadratic_ = 0.0;
};

}  // namespace gpr

#endif  // GPR_ML_STUDENTTPROCESSREGRESSION_H_
