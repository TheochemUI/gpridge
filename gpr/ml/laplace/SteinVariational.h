// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Stein Variational Gradient Descent (SVGD) for GP hyperparameter
// posterior approximation.
//
// Reference: Liu & Wang 2016 ``Stein Variational Gradient Descent:
// A General Purpose Bayesian Inference Algorithm'' (NeurIPS 2016).
//
// Replaces the deterministic CCD grid in LaplaceINLA with K particles
// {theta_k} that iteratively evolve toward the marginal-likelihood
// posterior via the SVGD update rule:
//
//   theta_k^{t+1} = theta_k^t + eps * phi*(theta_k^t)
//
// where
//
//   phi*(theta) = (1/K) sum_j [k(theta_j, theta) * grad_log_p(theta_j)
//                              + grad_{theta_j} k(theta_j, theta)]
//
// First term: attraction toward high-posterior-density regions.
// Second term: repulsion to maintain particle diversity (the
// "Stein discrepancy" that gives SVGD its name).
//
// For the GP hyperparameter posterior:
//   log p(theta | D) = -NLML(theta) + log p(theta)        (+ const)
//   grad_log_p(theta_j) = -grad_NLML(theta_j) + grad_log_prior(theta_j)
//
// We use the RBF kernel k(theta, theta') = exp(-||theta - theta'||^2 / (2*h^2))
// with h chosen via median heuristic (Liu & Wang 2016, Eq. 8):
//   h = median(||theta_i - theta_j||) / sqrt(log K)
//
// After T iterations the particles approximate samples from p(theta|D).
// Downstream LaplaceINLA-style mixing uses uniform weights (1/K each)
// since the particle distribution itself encodes the posterior density.
//
// Why SVGD over CCD:
//   - CCD has fixed K=2d+1 deterministic points; passenger directions
//     get integrated symmetrically and contribute noise.
//   - SVGD adapts particle locations to the actual posterior shape;
//     particles concentrate in informative directions.
//   - For small-data regimes where the posterior is sharply peaked
//     in only some directions (CuH2 with passenger Cu-Cu lengthscale),
//     SVGD particles cluster near theta* in passenger dirs and spread
//     in informative dirs -- correctly reflecting the true posterior.
//
// Particle count K and iteration count T tradeoff:
//   - K=10-30 is typical (vs CCD's K=2d+1=11 for d=5)
//   - T=20-50 SVGD iterations suffice for smooth posteriors
//   - Each iteration costs K NLML gradient evaluations
//   - Total fit cost: K*T NLML evals (~ K*T factor over MAP)
//
// Non-copyable, value-semantic.

#ifndef GPR_ML_LAPLACE_STEIN_VARIATIONAL_H_
#define GPR_ML_LAPLACE_STEIN_VARIATIONAL_H_

#include <Eigen/Core>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

#include "gpr/linalg/MpiContext.h"

namespace gpr {
namespace laplace {

/// Configuration knobs for SVGD::fit, mirroring the
/// AtomicDimer::VarianceGateConfig pattern: a small named-field struct
/// with all defaults visible in one place. Avoids hardcoded magic
/// literals at the call site (T=30, eps=0.05) and lets bench / test
/// code dial them without recompiling.
struct SteinVariationalConfig {
    /// T -- max SVGD iterations per fit. With conv_tol = 1e-3, Liu-Wang
    /// 2016 Section 5 reports convergence in 5-15 iterations on
    /// posterior targets initialised at the CCD grid (which is the
    /// case for fitSVGDFromScratch -- particles start at the
    /// LaplaceINLA Hessian eigenvectors, already inside the posterior
    /// mode's basin). T = 10 is the early-converge cap; the
    /// conv_tol-driven break short-circuits even sooner on
    /// well-conditioned fixtures. Override to T = 30 for unconverged
    /// or multimodal targets where the full T iterations are needed.
    int n_iterations = 10;
    double step_size = 0.05;  ///< eps -- gradient step (Liu-Wang 0.1
                              ///<        with AdaGrad; we use 0.05 fixed)
    double conv_tol = 1e-3;   ///< early-stop on max particle move
    double init_f0 = 0.0;     ///< CCD init radius; 0 = sqrt(p + 2)
};

class SteinVariational {
public:
    /// Type of the negative-log-marginal-likelihood gradient oracle.
    /// Caller provides a callable that returns grad_log_p(theta) =
    /// -grad_NLML(theta) + grad_log_prior(theta) at a given theta.
    using GradOracle =
        std::function<Eigen::VectorXd(const Eigen::VectorXd& theta)>;

    SteinVariational() = default;

    /// Initialise K particles from a CCD-style grid centred at
    /// theta_star with stretch L (theta_k = theta_star + L * z_k).
    /// theta_star: p-dim MAP point.
    /// L: p x q z-to-theta stretch matrix (typically U * Lambda^{-1/2}
    ///    from the LaplaceINLA decomposition; provides a sensible
    ///    initial spread that the SVGD updates will refine).
    /// Updates remain in the affine span of L when q < p.
    /// f0: CCD radius (default Rue 2009: sqrt(q + 2)).
    void initFromCCD(const Eigen::VectorXd& theta_star,
                     const Eigen::MatrixXd& L, double f0 = 0.0);

    /// Run T SVGD iterations using the given gradient oracle.
    /// step_size eps: 0.01-0.1 typical (Liu & Wang 2016 use 0.1
    /// with AdaGrad scaling; we use a fixed step for simplicity
    /// since our gradient magnitudes are already O(1) post-RBF).
    /// Returns the iteration count actually performed (<=T if
    /// converged early). A nonfinite or wrong-sized gradient stops all ranks
    /// before that update and leaves fitted() false.
    [[nodiscard]] int fit(GradOracle grad_oracle, int T = 30, double eps = 0.05,
                          double conv_tol = 1e-3);
    [[nodiscard]] int fit(GradOracle grad_oracle, int T, double eps,
                          double conv_tol,
                          const linalg::MpiContext& process_group);

    /// Config-struct overload of fit. Forwards to the primitive
    /// fit(oracle, T, eps, tol) above; new code should prefer this
    /// form so the hardcoded literals don't proliferate at call
    /// sites and so future knobs can be added without breaking the
    /// caller API.
    [[nodiscard]] int fit(GradOracle grad_oracle,
                          const SteinVariationalConfig& cfg)
    {
        return fit(std::move(grad_oracle), cfg.n_iterations, cfg.step_size,
                   cfg.conv_tol);
    }

    [[nodiscard]] int fit(GradOracle grad_oracle,
                          const SteinVariationalConfig& cfg,
                          const linalg::MpiContext& process_group)
    {
        return fit(std::move(grad_oracle), cfg.n_iterations, cfg.step_size,
                   cfg.conv_tol, process_group);
    }

    /// Particle access (post-fit).
    [[nodiscard]] const std::vector<Eigen::VectorXd>& particles() const noexcept
    {
        return particles_;
    }
    [[nodiscard]] std::size_t numParticles() const noexcept
    {
        return particles_.size();
    }

    /// Uniform mixture weights (1/K each); included for API parity
    /// with LaplaceINLA's gridWeights() which returns Rue-weighted
    /// CCD points.
    [[nodiscard]] Eigen::VectorXd uniformWeights() const;

    [[nodiscard]] bool fitted() const noexcept
    {
        return fitted_;
    }

    void invalidate() noexcept
    {
        fitted_ = false;
        particles_.clear();
        parameter_basis_.resize(0, 0);
    }

private:
    /// RBF kernel matrix k(theta_i, theta_j) = exp(-||...||^2 / 2h^2).
    /// h is the median heuristic bandwidth (Liu & Wang 2016 Eq. 8).
    /// Returns the kernel matrix and writes h to *h_out.
    [[nodiscard]] Eigen::MatrixXd rbfKernel(double* h_out) const;

    bool fitted_{false};
    std::vector<Eigen::VectorXd> particles_;
    Eigen::MatrixXd parameter_basis_;
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_STEIN_VARIATIONAL_H_
