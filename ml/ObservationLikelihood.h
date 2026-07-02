// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file ObservationLikelihood.h
 * @brief Non-Gaussian observation-likelihood scaffolding for INLA inner Laplace.
 *
 * Implements Rasmussen-Williams Algorithm 3.1 (posterior mode finding) and
 * eq. 3.32 (Laplace-approximate marginal likelihood). Plugs into
 * LaplaceINLA's Likelihood::NON_GAUSSIAN branch; no concrete
 * ObservationLikelihood implementation ships in this branch (TLik,
 * BernoulliProbitLik etc. are explicit follow-ups, tracked as beads).
 *
 * Math validated symbolically in
 * python/tests/test_sympy_laplace.py::test_bernoulli_probit_laplace_marginal_2pt
 * (opt-in via @pytest.mark.laplace_inner).
 */

#ifndef GPR_ML_OBSERVATIONLIKELIHOOD_H_
#define GPR_ML_OBSERVATIONLIKELIHOOD_H_

#include <Eigen/Dense>

#include "../../backend/Macros.h"

namespace gpr {

/**
 * @brief Contract for non-Gaussian observation models used by the INLA
 *        inner Laplace step (Rasmussen-Williams Algorithm 3.1).
 *
 * The likelihood MUST be log-concave so the Newton iteration in
 * findFMode converges; negHessDiag must return >= 0 element-wise.
 */
class ObservationLikelihood {
public:
    virtual ~ObservationLikelihood() = default;

    /// log p(y | f) summed over observations.
    virtual double logProb(const Eigen::VectorXd& y,
                           const Eigen::VectorXd& f) const = 0;

    /// d/df log p(y|f); same size as f.
    virtual Eigen::VectorXd gradLogProb(const Eigen::VectorXd& y,
                                        const Eigen::VectorXd& f) const = 0;

    /// -diag(d^2/df^2 log p(y|f)). >= 0 element-wise for log-concave
    /// likelihoods. Used as W in the R&W Laplace recursion.
    virtual Eigen::VectorXd negHessDiag(const Eigen::VectorXd& y,
                                        const Eigen::VectorXd& f) const = 0;
};

/**
 * @brief Posterior mode f_mode = argmax_f [log p(y|f) + log N(f | 0, K)]
 *        via the Rasmussen-Williams safe Newton recursion (Algo 3.1).
 *
 * Uses the B = I + W^{1/2} K W^{1/2} parameterisation that avoids
 * inverting K directly. Converges in O(log(1/tol)) iterations on
 * log-concave likelihoods when K is well-conditioned.
 *
 * @param K    Prior covariance; pass the K_theta at the current
 *             hyperparameters (WITHOUT noise added; noise lives in W).
 * @param y    Observations.
 * @param ol   Observation-likelihood contract (log-concave).
 * @param max_iter Max Newton steps; throws if exceeded without
 *                 |Delta f| < tol * max(1, |f|).
 * @param tol  Relative convergence tolerance.
 * @returns    Converged f_mode, same size as y.
 */
Eigen::VectorXd findFMode(const EigenMatrix& K,
                          const Eigen::VectorXd& y,
                          const ObservationLikelihood& ol,
                          int max_iter = 30, double tol = 1e-8);

/**
 * @brief Laplace approximation to log p(y | theta) given prior K and
 *        the converged posterior mode f_mode (R&W eq. 3.32):
 *
 *   log p(y|theta) ~= log p(y|f_mode) + log N(f_mode | 0, K)
 *                      - (1/2) log|I + W K|
 *
 * with W = diag(negHessDiag(y, f_mode)).
 */
double laplaceMarginalLogLik(const EigenMatrix& K,
                              const Eigen::VectorXd& y,
                              const Eigen::VectorXd& f_mode,
                              const ObservationLikelihood& ol);

}  // namespace gpr

#endif  // GPR_ML_OBSERVATIONLIKELIHOOD_H_
