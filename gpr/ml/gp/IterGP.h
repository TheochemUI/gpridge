// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// IterGP: posterior and computational uncertainty in Gaussian processes.
// Wenger, Pleiss, Hennig, Cunningham, Weinberger, NeurIPS 2022,
// DOI 10.48550/arxiv.2205.15449.
//
// A GP whose linear solve has not converged is not a GP with a slightly wrong
// posterior -- it is a GP whose posterior is unknown in the directions the
// solver never explored. IterGP makes that explicit. After i actions
// S = [s_1 ... s_i] the solver has learned K^{-1} only on span(S), and the
// representer weights and posterior covariance are
//
//     C_i = S (S^T K_hat S)^{-1} S^T,        v_i = C_i y
//     Sigma_i(x,x') = k(x,x') - k(x)^T C_i k(x')
//
// with K_hat = K + sigma^2 I. Because C_i <= K_hat^{-1} in the Loewner order,
// Sigma_i is an UPPER bound on the exact posterior covariance: the belief is
// never tighter than the computation justifies. That is the property this
// codebase wants, where an ill-conditioned kernel plus a truncated CG solve
// otherwise yields confident extrapolation.
//
// The split is additive and exact:
//
//     Sigma_i = Sigma_exact + (k(x)^T (K_hat^{-1} - C_i) k(x'))
//               \________/    \____________________________/
//               mathematical            computational
//
// so a caller can report which part of its uncertainty comes from having
// finite data and which from having stopped solving early.

#ifndef GPR_ML_GP_ITERGP_H_
#define GPR_ML_GP_ITERGP_H_

#include <Eigen/Cholesky>
#include <Eigen/Core>

namespace gpr {
namespace itergp {

/// Which directions the solver is allowed to explore. Conjugate-gradient
/// actions are the residuals of the run itself; unit actions recover a plain
/// Cholesky-like sweep and are useful as a reference in tests.
enum class Policy {
    ConjugateGradient,  ///< s_i = residual of the current iterate
    Unit,               ///< s_i = e_i, the i-th coordinate direction
};

/// One IterGP run against a fixed regularized kernel.
///
/// Everything is expressed through the action matrix S, so the cost of a query
/// is set by the number of iterations rather than by the matrix size, and the
/// uncertainty split falls out of the same factor.
class IterGP {
public:
    /// Take `iterations` actions against K_hat with right-hand side y.
    /// K_hat must be symmetric positive definite (add the noise before
    /// calling). Iterations are capped at the matrix size.
    void run(const Eigen::MatrixXd& K_hat, const Eigen::VectorXd& y,
             int iterations, Policy policy = Policy::ConjugateGradient);

    [[nodiscard]] int iterations() const noexcept
    {
        return static_cast<int>(S_.cols());
    }

    /// The actions taken, n x i.
    [[nodiscard]] const Eigen::MatrixXd& actions() const noexcept
    {
        return S_;
    }

    /// v_i = C_i y, the representer weights the run justifies.
    [[nodiscard]] const Eigen::VectorXd& representerWeights() const noexcept
    {
        return v_;
    }

    /// C_i = S (S^T K_hat S)^{-1} S^T, the solver's approximation to
    /// K_hat^{-1}. Dense, for validation; the query paths below never form it.
    [[nodiscard]] Eigen::MatrixXd inverseApproximation() const;

    /// Posterior mean at a test point with cross-covariance k(x) = K_xn.
    [[nodiscard]] double posteriorMean(const Eigen::VectorXd& kx) const;

    /// Combined (mathematical + computational) posterior variance,
    /// k(x,x) - k(x)^T C_i k(x).
    [[nodiscard]] double combinedVariance(double kxx,
                                          const Eigen::VectorXd& kx) const;

    /// The computational part alone, k(x)^T (K_hat^{-1} - C_i) k(x). Requires
    /// the exact inverse action and so is for diagnostics and tests, not for
    /// the hot path; it is non-negative and decreases as iterations are added.
    [[nodiscard]] double computationalVariance(
        const Eigen::LDLT<Eigen::MatrixXd>& exact,
        const Eigen::VectorXd& kx) const;

    /// Relative residual ||K_hat v_i - y|| / ||y||, the usual convergence view.
    [[nodiscard]] double relativeResidual(const Eigen::MatrixXd& K_hat,
                                          const Eigen::VectorXd& y) const;

private:
    Eigen::MatrixXd S_;     ///< actions, n x i
    Eigen::MatrixXd KS_;    ///< K_hat S
    Eigen::MatrixXd Sinv_;  ///< (S^T K_hat S)^{-1}, i x i
    Eigen::VectorXd v_;     ///< representer weights
};

}  // namespace itergp
}  // namespace gpr

#endif  // GPR_ML_GP_ITERGP_H_
