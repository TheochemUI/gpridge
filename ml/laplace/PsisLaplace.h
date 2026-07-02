// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Pareto-Smoothed Importance-Sampled Laplace marginalisation over the GP
// hyperparameter posterior. Implements the workflow of Vehtari, Gelman,
// Gabry, Yao, Paananen 2024 (PSIS, arXiv:1507.02646 v9, JMLR 25)
// composed with the standard Laplace approximation (Carlin & Louis 2008
// Section 6) as the importance proposal:
//
//   q(theta) = N(theta_MAP, H^{-1}),  H = - d^2 log p(theta | y) / dtheta^2 |_{theta_MAP}
//
// Drop-in replacement for the doubling slice sampler in SliceSampler.h
// that targets the same posterior. Trades the slice's M acccepted
// samples (built from M * burst Cholesky factorisations, burst ~ 5) for K
// importance-weighted samples (K Cholesky factorisations) plus the
// Pareto k-hat reliability diagnostic.
//
// Cost decomposition at PET-MAD np = 16, n_obs ~ 72, p = 4:
//   slice: 16 samples * ~5 NLML/sample = ~80 Cholesky per fit
//   PSIS:  16 samples * 1 NLML/sample = 16 Cholesky per fit
// 5x reduction in cache-build cost when k_hat <= 0.7. When k_hat > 0.7
// the proposal misses the posterior; the caller is expected to fall back
// to the slice path or the MAP point estimate.
//
// SymPy proof of the weighted law-of-total-variance identity used by the
// downstream variance estimator: python/tests/test_sympy_psis_laplace.py
// (pinned identities P1-P6).
//
// MPI: sample generation runs identically on every rank (same seed, same
// theta_MAP, same H produces the same samples). The caller distributes
// per-sample NLML evaluation across ranks via the same round-robin
// pattern as the slice sampler.

#ifndef GPR_ML_LAPLACE_PSIS_LAPLACE_H_
#define GPR_ML_LAPLACE_PSIS_LAPLACE_H_

#include <Eigen/Core>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

namespace gpr {
namespace laplace {

/// Options for the PSIS-Laplace sampler. Defaults match the slice
/// sampler's M = 16 so the per-fit cache is the same shape, but the
/// per-sample cost is roughly 5x smaller because PSIS does no doubling
/// step-out / shrink-propose loop.
struct PsisLaplaceOptions {
    /// Number K of importance samples drawn from the Laplace proposal.
    /// Default 16 matches SliceSamplerOptions::n_samples for a fair
    /// per-fit-cache comparison. Vehtari 2024 recommends K >= 32 for
    /// stable PSIS smoothing but at K = 16 the self-normalised IS
    /// estimator still has bounded variance (the smoothing matters
    /// mainly above K = 100). Reducing K to 8 was empirically a
    /// no-op on PET-MAD np=16 wall: the per-call variance loop is
    /// not the dominant cost; the per-fit assembleExactHessian (10
    /// directional curvatures via Williams-Rasmussen 5.9
    /// polarisation) is.
    int n_samples = 16;
    /// Vehtari 2024 reliability threshold on the fitted Pareto shape
    /// k_hat: > 0.7 marks the proposal as missing the posterior tail
    /// and the caller should fall back. The default matches the JMLR
    /// paper's "unreliable" cutoff exactly.
    double k_hat_threshold = 0.7;
    /// Cap on the Cholesky jitter floor we will add to the Hessian
    /// before factorising. The Hessian at the SCG MAP can be barely
    /// positive-definite when the dimer's BFGS landed on a flat
    /// passenger direction; bump up to this much before declaring
    /// the proposal singular.
    double hessian_jitter_max = 1.0e-3;
    /// RNG seed for sample generation. Used only when
    /// `deterministic_axial_grid == false`.
    uint64_t seed = 42;
    /// Use a deterministic axial grid (CCD-style) instead of random
    /// IS draws. With this true, the K samples are placed at
    /// (theta_MAP, theta_MAP +/- sigma_j e_j for j = 1..p) on the
    /// principal axes of H^{-1}, where e_j is the j-th eigenvector.
    /// K = 1 + 2 p deterministic nodes -- np-reproducible because no
    /// per-rank seed offset, no Monte Carlo variance. Trades sampling
    /// freedom for reproducibility. Recommended for production
    /// LAPLACE_SLICE; the random IS draws (`false`) are kept for
    /// research / unit-test coverage of the PSIS smoothing path.
    bool deterministic_axial_grid = false;
};

/// State and diagnostics from one PSIS-Laplace fit. Mirrors
/// SliceSamplerState's shape so the same downstream predict path
/// (runSliceLaplacePredict) can consume both with a uniform interface.
struct PsisLaplaceState {
    /// Proposal mean (theta_MAP) and lower-triangular Cholesky of
    /// H^{-1} (the proposal covariance). Stored so the predict can
    /// recompute log q(theta_k) on demand.
    Eigen::VectorXd theta_map;
    Eigen::MatrixXd proposal_cov_chol;  // L such that L L^T = H^{-1}
    /// K importance samples (in the same nat-log hyperparameter
    /// coordinates the SCG / slice paths use).
    std::vector<Eigen::VectorXd> theta_samples;
    /// Cached `alpha_k = K(theta_k)^-1 y` for each sample. Populated by
    /// the alpha_fn callback the caller supplies.
    std::vector<Eigen::VectorXd> alpha_samples;
    /// PSIS-smoothed self-normalised importance weights, sum == 1.
    /// `weights[k]` is what the predict path multiplies the per-sample
    /// (mean, variance) contribution by. Uniform = 1/K when the
    /// proposal exactly matches the target.
    std::vector<double> weights;
    /// Raw log-weights `log p(theta_k | y) - log q(theta_k)` before
    /// stabilisation / normalisation. Kept for diagnostics.
    std::vector<double> log_weights_raw;
    /// Fitted Pareto shape parameter on the upper-tail of the weight
    /// distribution (Hill-style estimator). > 0.7 -> proposal misses
    /// the posterior tail and `reliable` is false.
    double k_hat = 0.0;
    /// True iff k_hat <= options.k_hat_threshold AND every sample's
    /// log_target evaluation succeeded.
    bool reliable = false;
    /// Total number of NLML evaluations made (== K when every
    /// log_target call succeeds; less if some failed).
    int n_target_evals = 0;
    /// True iff the cache contains usable `n_samples` samples.
    bool valid = false;
};

/// PSIS-Laplace sampler: draws K samples from N(theta_MAP, H^{-1}),
/// evaluates raw log-weights `log p_target(theta_k) - log q(theta_k)`,
/// and PSIS-smooths the upper tail.
class PsisLaplace {
public:
    /// Caller-supplied target: returns `log p(theta | y)` (matches the
    /// SliceSampler::LogTarget signature exactly so the same closures
    /// fit both paths).
    using LogTarget = std::function<double(const Eigen::VectorXd&)>;

    /// Caller-supplied alpha cache builder. Same contract as
    /// SliceSampler::AlphaCacheFn.
    using AlphaCacheFn = std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

    explicit PsisLaplace(PsisLaplaceOptions opts = {});

    /// Draw K samples from N(theta_map, hessian^{-1}), populate
    /// out.theta_samples / alpha_samples / weights / k_hat / reliable.
    /// Returns true on success (every log_target evaluation finite,
    /// proposal Cholesky succeeded). Returns false if the proposal
    /// covariance cannot be Cholesky-factored even after jittering the
    /// Hessian by `options.hessian_jitter_max`.
    bool fit(const Eigen::VectorXd& theta_map,
             const Eigen::MatrixXd& hessian,
             const LogTarget& log_target,
             const AlphaCacheFn& alpha_fn,
             PsisLaplaceState& out);

private:
    PsisLaplaceOptions opts_;
    std::mt19937_64 rng_;
};

// ---------------------------------------------------------------------------
// Free helpers (exposed for unit tests).
// ---------------------------------------------------------------------------

/// Self-normalised importance weights. Numerically stable: subtracts
/// max(log_w) before exp to avoid overflow. Returns weights summing to 1.
/// If log_w is empty, returns empty.
std::vector<double> selfNormalisedWeights(const std::vector<double>& log_w);

/// Hill-style estimator of the Pareto shape k_hat on the upper-tail of
/// the weight distribution. `weights_descending` must be sorted high to
/// low (caller responsibility). M_pareto is the number of upper-tail
/// samples to use; Vehtari 2024 recommends M_pareto = min(K/5,
/// 3*sqrt(K)) but for K = 16 that is 3, which is too few for the
/// production code path and the diagnostic; we use min(K-1, max(K/5,
/// 8)) to keep the diagnostic honest. Returns 0 if M_pareto < 2 or all
/// weights are equal.
double estimateParetoKHat(const std::vector<double>& weights_descending,
                          int M_pareto);

/// Log-density of N(0, Sigma) at z, given the Cholesky factor L of
/// Sigma (Sigma = L L^T) and the offset (theta - theta_map). Returns
/// -0.5 (theta - theta_map)^T Sigma^{-1} (theta - theta_map)
///   - 0.5 log det Sigma - (p/2) log(2 pi).
/// Computed via two triangular solves on L for the quadratic term and
/// 2 * sum log diag(L) for the log-det.
double logGaussianDensity(const Eigen::VectorXd& delta,
                          const Eigen::MatrixXd& cov_chol);

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_PSIS_LAPLACE_H_
