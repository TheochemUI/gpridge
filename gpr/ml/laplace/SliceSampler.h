// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Slice sampler for the GP NLML hyperparameter posterior.
//
// Implements Neal 2003 doubling slice sampling (Annals of Statistics 31:705),
// with random-direction Gibbs proposals over the p-dim hyperparameter
// space. Targets the negative log marginal likelihood,
//   log p(theta | y) = -NLML(theta) = -1/2 (n log(2 pi) + log |K(theta)|
//                                            + y^T K(theta)^-1 y) - log priors,
// providing M posterior samples for the Laplace-slice marginalisation arm
// (Murray & Adams 2010 NIPS, "Slice sampling covariance hyperparameters of
// latent Gaussian models", arxiv 1006.0868).
//
// Per-sample cost: ~3-10 slice steps at p=4, each step ~1-5 NLML evaluations
// (1 Cholesky each). Total burst per fit: M * ~5 Cholesky factorisations,
// paid once. Predicts then average over the cached (theta_k, alpha_k)
// tuples with no new Cholesky -- O(M * n) per potential, O(M * n^2) per
// variance -- replacing the CCD-INLA per-predict cost of K * O(n^3).
//
// MPI: sampling runs on rank 0 (sequential by Neal's correctness proof),
// then the cached state is broadcast. Predicts are local on every rank.

#ifndef GPR_ML_LAPLACE_SLICE_SAMPLER_H_
#define GPR_ML_LAPLACE_SLICE_SAMPLER_H_

#include <Eigen/Core>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

namespace gpr {
namespace laplace {

/// Options for the doubling slice sampler. Defaults are tuned for p=4
/// hyperparameters with a unimodal log-concave NLML target (the Gaussian
/// likelihood + non-degenerate kernel + bounded-prior regime in
/// `gpr_optim`).
struct SliceSamplerOptions {
    /// Total number of posterior samples to retain after burn-in.
    /// At p = 4 the marginal posterior is sharply peaked once SCG
    /// converges, so M = 16 captures the spread well; the
    /// per-fit-burst cost is M * ~5 Cholesky each, which on PET-MAD
    /// (n_obs * (D + 1) ~ 500) is the dominant per-outer-iter cost.
    /// Keep small unless the bench shows the cached slice spread is
    /// undersampled.
    int n_samples = 16;
    /// Number of leading samples to discard for chain warm-up.
    int n_burnin = 4;
    /// Initial step-out width in theta-space (units: nat-log of
    /// hyperparameter). Doubled at each step-out iteration. The default
    /// 0.5 corresponds to roughly +/- 1.5x in raw kernel parameters,
    /// which is wide enough to escape the local Laplace well without
    /// overshooting into pathological regions.
    double initial_width = 0.5;
    /// Cap on doubling iterations (Neal 2003 calls this `p`). After
    /// `max_doublings` doublings the interval is treated as "wide
    /// enough" even if the slice is not fully bracketed.
    int max_doublings = 10;
    /// Cap on shrink-and-propose attempts per slice step. After
    /// `max_shrinks` rejections the step is aborted and the chain
    /// stays at theta_curr (functionally equivalent to a stuck step).
    int max_shrinks = 32;
    /// RNG seed for reproducibility. The same seed across MPI ranks
    /// gives an identical chain (sampling runs only on rank 0).
    uint64_t seed = 42;
};

/// Diagnostics + cached state from a slice-sampling run. Persists for
/// the duration of one outer dimer iteration's predict bursts; the
/// caller is expected to invalidate when the underlying training
/// data, kernel state, or hyperparameter MAP shifts beyond a
/// threshold.
struct SliceSamplerState {
    /// `n_samples` posterior samples in theta-space (nat-log
    /// hyperparameter coordinates).
    std::vector<Eigen::VectorXd> theta_samples;
    /// Cached `alpha_k = K(theta_k)^-1 y` for each retained sample.
    /// Empty if the caller chose not to cache (alpha_fn was null in
    /// the sample() call).
    std::vector<Eigen::VectorXd> alpha_cache;
    /// Total slice steps taken (including burn-in).
    int n_steps = 0;
    /// Total target-function evaluations (NLML calls = Cholesky
    /// factorisations). Diagnostics for the per-fit burst cost.
    int n_target_evals = 0;
    /// Number of accepted proposals (for acceptance-rate diagnostics).
    int n_accepted = 0;
    /// Number of stuck steps (max_shrinks reached without accepting).
    int n_stuck = 0;
    /// True iff the cache contains usable `n_samples` samples and is
    /// safe to read. Cleared by the caller on data-update.
    bool valid = false;
};

/// Doubling slice sampler over a p-dim continuous parameter, with
/// random-direction Gibbs proposals.
class SliceSampler {
public:
    /// Caller-supplied target: returns `log p(theta | y)` (or any
    /// quantity proportional to it on the natural log scale -- the
    /// slice algorithm is invariant under additive constants).
    /// Returning a non-finite value (NaN, -inf) is interpreted as
    /// "outside support" and treated as below any slice level.
    using LogTarget = std::function<double(const Eigen::VectorXd&)>;

    /// Caller-supplied alpha cache builder: given theta, returns
    /// `alpha = K(theta)^-1 y`. Called once per accepted sample. If
    /// null, alpha_cache is left empty.
    using AlphaCacheFn = std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

    explicit SliceSampler(SliceSamplerOptions opts = {});

    /// Draw `opts.n_samples + opts.n_burnin` samples starting from
    /// theta_init. Returns true and fills `out.theta_samples` /
    /// `out.alpha_cache` on success; returns false and leaves
    /// `out.valid == false` if the initial point has non-finite
    /// log-target (no valid starting state).
    bool sample(const Eigen::VectorXd& theta_init,
                const LogTarget& log_target,
                const AlphaCacheFn& alpha_fn,
                SliceSamplerState& out);

private:
    /// Single doubling-slice step in a random direction. Implements
    /// Neal 2003 Algorithm 4: doubling step-out + shrinkage propose.
    /// Returns true on accept, false on stuck (max_shrinks exceeded);
    /// either way `theta_next` and `log_p_next` are populated.
    /// `n_evals` accumulates the number of log_target calls made.
    bool sliceStep(const Eigen::VectorXd& theta_curr,
                   double log_p_curr,
                   const LogTarget& log_target,
                   Eigen::VectorXd& theta_next,
                   double& log_p_next,
                   int& n_evals);

    /// Sample a unit vector uniformly on the (p-1)-sphere. Used as
    /// the slice direction at each step.
    Eigen::VectorXd randomUnitDirection(int p);

    SliceSamplerOptions opts_;
    std::mt19937_64 rng_;
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_SLICE_SAMPLER_H_
