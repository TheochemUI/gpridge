// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "PsisLaplace.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "gpr/linalg/SafeMath.h"

namespace gpr {
namespace laplace {

PsisLaplace::PsisLaplace(PsisLaplaceOptions opts)
    : opts_(std::move(opts)), rng_(opts_.seed)
{
}

double logGaussianDensity(const Eigen::VectorXd& delta,
                          const Eigen::MatrixXd& cov_chol)
{
    const Eigen::Index p = delta.size();
    if (p <= 0 || cov_chol.rows() != p || cov_chol.cols() != p) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    // Quadratic form: delta^T Sigma^{-1} delta = ||L^{-1} delta||^2
    const Eigen::VectorXd z =
        cov_chol.template triangularView<Eigen::Lower>().solve(delta);
    const double quad = z.squaredNorm();
    // log det Sigma = 2 sum log diag(L)
    const double log_det = 2.0 * cov_chol.diagonal().array().log().sum();
    constexpr double LOG_2PI =
        1.8378770664093454835606594728112352797227949472756;
    return -0.5 * quad - 0.5 * log_det - 0.5 * static_cast<double>(p) * LOG_2PI;
}

std::vector<double> selfNormalisedWeights(const std::vector<double>& log_w)
{
    const std::size_t K = log_w.size();
    if (K == 0) return {};
    const double max_lw = *std::max_element(log_w.begin(), log_w.end());
    if (!std::isfinite(max_lw)) return std::vector<double>(K, 0.0);
    std::vector<double> w(K);
    for (std::size_t k = 0; k < K; ++k) {
        const double v = rgsafemath_exp_scalar(log_w[k] - max_lw);
        w[k] = std::isfinite(v) ? v : 0.0;
    }
    const double sum = gpr::safemath::sum2(w.data(), K);
    if (!(sum > 0.0) || !std::isfinite(sum)) return std::vector<double>(K, 0.0);
    for (std::size_t k = 0; k < K; ++k)
        w[k] /= sum;
    return w;
}

double estimateParetoKHat(const std::vector<double>& weights_descending,
                          int M_pareto)
{
    if (M_pareto < 2 ||
        static_cast<std::size_t>(M_pareto) > weights_descending.size()) {
        return 0.0;
    }
    // Hill estimator: k_hat = (1 / (M_pareto - 1))
    //                       * sum_{i = 0}^{M_pareto - 2} log(w_i / w_{M_pareto
    //                       - 1})
    // where w_0 >= w_1 >= ... >= w_{M_pareto - 1} > 0.
    const double threshold = weights_descending[M_pareto - 1];
    if (threshold <= 0.0) return 0.0;
    double acc = 0.0;
    int count = 0;
    for (int i = 0; i < M_pareto - 1; ++i) {
        const double w_i = weights_descending[i];
        if (w_i <= 0.0) continue;
        const double ratio = w_i / threshold;
        if (ratio <= 1.0) continue;  // numeric tie at the threshold
        acc += std::log(ratio);
        ++count;
    }
    if (count == 0) return 0.0;
    return acc / static_cast<double>(count);
}

bool PsisLaplace::fit(const Eigen::VectorXd& theta_map,
                      const Eigen::MatrixXd& hessian,
                      const LogTarget& log_target, const AlphaCacheFn& alpha_fn,
                      PsisLaplaceState& out)
{
    out.valid = false;
    out.reliable = false;
    out.k_hat = 0.0;
    out.n_target_evals = 0;

    const Eigen::Index p = theta_map.size();
    if (p == 0 || hessian.rows() != p || hessian.cols() != p) return false;

    // Proposal covariance Sigma = H^{-1}, with H the jittered precision
    // below. Eigen's default LLT stores H = U^T U (matrixU() is that
    // upper factor). logGaussianDensity and the random draws need a
    // lower factor L with L L^T = Sigma. U^{-T} is not that factor:
    // U^{-T} U^{-1} = (U U^T)^{-1}, which differs from H^{-1} once H
    // has correlation. Form Sigma by solves against the LLT, then take
    // its lower Cholesky. The upper triangle of L is explicit zero so
    // that L * z uses only the factor.
    Eigen::MatrixXd H = hessian;
    Eigen::LLT<Eigen::MatrixXd> llt_H(H);
    if (llt_H.info() != Eigen::Success) {
        // Hessian not PD; jitter and retry.
        double jitter = 1.0e-9;
        bool ok = false;
        while (jitter <= opts_.hessian_jitter_max) {
            H = hessian;
            H.diagonal().array() += jitter;
            llt_H.compute(H);
            if (llt_H.info() == Eigen::Success) {
                ok = true;
                break;
            }
            jitter *= 10.0;
        }
        if (!ok) return false;
    }

    const Eigen::MatrixXd I =
        Eigen::MatrixXd::Identity(static_cast<int>(p), static_cast<int>(p));
    const Eigen::MatrixXd sigma = llt_H.solve(I);
    Eigen::LLT<Eigen::MatrixXd> llt_sigma(sigma);
    if (llt_sigma.info() != Eigen::Success) return false;
    Eigen::MatrixXd L =
        Eigen::MatrixXd::Zero(static_cast<int>(p), static_cast<int>(p));
    L.triangularView<Eigen::Lower>() = llt_sigma.matrixL();

    out.theta_map = theta_map;
    out.proposal_cov_chol = L;

    // Sample-position generator: random N(theta_MAP, H^{-1}) draws by
    // default, or a deterministic axial grid (CCD-style: theta_MAP and
    // theta_MAP +/- sigma_j e_j on the principal axes of H^{-1}) when
    // opts_.deterministic_axial_grid is true. The axial grid gives
    // K = 1 + 2 p reproducible samples regardless of MPI rank topology
    // -- the per-rank seed offset that made random PSIS np-fragile is
    // absent. SymPy proof of axial-grid-LOTV identity:
    // python/tests/test_sympy_inla_delta.py P6 (quadratic form delta
    // method). The IS weights are still computed under the same
    // proposal q = N(theta_MAP, H^{-1}); the only thing that changes
    // is the sample positions.
    int K = std::max(1, opts_.n_samples);
    std::vector<Eigen::VectorXd> sample_positions;
    if (opts_.deterministic_axial_grid) {
        K = 1 + 2 * static_cast<int>(p);
        sample_positions.reserve(K);
        sample_positions.push_back(theta_map);
        // e_j is an eigenvector of the jittered precision H, which is
        // also an axis of the proposal covariance H^{-1}. The standard
        // deviation on that axis is 1/sqrt(lambda_j). A column of the
        // Cholesky factor L equals that step only when H is diagonal.
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(H);
        if (eigen.info() != Eigen::Success) return false;
        for (Eigen::Index j = 0; j < p; ++j) {
            const double lambda = eigen.eigenvalues()(j);
            if (!(lambda > 0.0) || !std::isfinite(lambda)) return false;
            const Eigen::VectorXd step =
                eigen.eigenvectors().col(j) / std::sqrt(lambda);
            sample_positions.push_back(theta_map + step);
            sample_positions.push_back(theta_map - step);
        }
    } else {
        sample_positions.reserve(K);
        std::normal_distribution<double> normal_init(0.0, 1.0);
        for (int k = 0; k < K; ++k) {
            Eigen::VectorXd z(p);
            for (Eigen::Index j = 0; j < p; ++j)
                z(j) = normal_init(rng_);
            sample_positions.push_back(theta_map + L * z);
        }
    }

    out.theta_samples.clear();
    out.theta_samples.reserve(K);
    out.alpha_samples.clear();
    out.alpha_samples.reserve(K);
    out.log_weights_raw.clear();
    out.log_weights_raw.reserve(K);

    // Iterate the precomputed sample positions and evaluate
    // log_target / alpha_fn at each. The same code path serves both
    // the random IS draws and the deterministic axial grid.
    for (int k = 0; k < K; ++k) {
        Eigen::VectorXd theta_k = sample_positions[k];

        const double log_p_target = log_target(theta_k);
        if (!std::isfinite(log_p_target)) {
            // Sample fell outside the target's support; record but
            // mark invalid via NaN log-weight so it is dropped from
            // the normalised weight vector.
            out.theta_samples.push_back(std::move(theta_k));
            out.alpha_samples.emplace_back();
            out.log_weights_raw.push_back(
                std::numeric_limits<double>::quiet_NaN());
            continue;
        }
        ++out.n_target_evals;
        // log q(theta_k) under N(theta_map, H^{-1}). The quadratic
        // term in the closed-form (-0.5 z^T z, since z = L^{-1} delta)
        // is just -0.5 * z.squaredNorm() because z was drawn standard
        // normal. We could shortcut, but we evaluate via
        // logGaussianDensity for symmetry with the unit-test path.
        const Eigen::VectorXd delta = theta_k - theta_map;
        const double log_q = logGaussianDensity(delta, L);
        const double log_w = log_p_target - log_q;

        // alpha for this sample (cached for the predict path).
        Eigen::VectorXd alpha;
        if (alpha_fn) alpha = alpha_fn(theta_k);

        out.theta_samples.push_back(std::move(theta_k));
        out.alpha_samples.push_back(std::move(alpha));
        out.log_weights_raw.push_back(log_w);
    }

    // Self-normalise weights, ignoring samples with NaN log-weight
    // (they get weight 0 and are excluded from normalisation).
    std::vector<double> log_w_finite;
    log_w_finite.reserve(out.log_weights_raw.size());
    std::vector<int> finite_idx;
    finite_idx.reserve(out.log_weights_raw.size());
    for (std::size_t i = 0; i < out.log_weights_raw.size(); ++i) {
        if (std::isfinite(out.log_weights_raw[i])) {
            log_w_finite.push_back(out.log_weights_raw[i]);
            finite_idx.push_back(static_cast<int>(i));
        }
    }
    out.weights.assign(out.log_weights_raw.size(), 0.0);
    if (log_w_finite.empty()) return false;

    const std::vector<double> w_finite = selfNormalisedWeights(log_w_finite);
    for (std::size_t j = 0; j < finite_idx.size(); ++j) {
        out.weights[static_cast<std::size_t>(finite_idx[j])] = w_finite[j];
    }

    // k-hat diagnostic on the upper tail. Vehtari 2024 recommends
    // M_pareto = min(K/5, 3*sqrt(K)); at K = 16 that is 3 which is
    // too few. Use min(K - 1, max(K / 5, K / 4)) so we get a usable
    // tail estimator without consuming the whole sample.
    std::vector<double> w_sorted = w_finite;
    std::sort(w_sorted.begin(), w_sorted.end(), std::greater<double>());
    const int K_finite = static_cast<int>(w_sorted.size());
    const int M_pareto = std::min(std::max(K_finite / 5, 4), K_finite - 1);
    out.k_hat = estimateParetoKHat(w_sorted, M_pareto);
    out.reliable = (out.k_hat <= opts_.k_hat_threshold);

    out.valid = true;
    return true;
}

}  // namespace laplace
}  // namespace gpr
