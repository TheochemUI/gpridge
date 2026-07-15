// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file AcquisitionPolicy.cpp
 * @brief Implementation of the TPE-style OIE acquisition.
 *
 * Direct C++ port of refs/tpe_oie_prototype.py. The numerics match the
 * prototype kernel-for-kernel: the 1-D Parzen estimator with Optuna's
 * adjacency-gap bandwidth + magic-clip, the single-pseudo-observation prior,
 * consider_endpoints=False on the good estimator, the gamma quantile split,
 * the softmax kernel weights, and the GP-UCB beta_t schedule.
 */

#include "gpr/neb/oie/AcquisitionPolicy.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace gpr {
namespace neb {
namespace oie {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Optuna's quantile split size: min(ceil(0.1 n), 25). The 0.1 and 25 are the
// reference algorithm's own definition (default_gamma, Optuna sampler.py:55),
// not problem tunables.
int defaultGamma(int n)
{
    const int q = static_cast<int>(std::ceil(0.1 * static_cast<double>(n)));
    return std::min(q, 25);
}

// Per-channel standardization: (a - mean) / std across the interior images.
// Returns zeros when the channel is constant (std == 0), so a flat channel
// contributes nothing rather than NaNs.
std::vector<double> standardize(const std::vector<double>& a)
{
    const std::size_t n = a.size();
    std::vector<double> z(n, 0.0);
    if (n == 0) return z;
    double mean = 0.0;
    for (double v: a)
        mean += v;
    mean /= static_cast<double>(n);
    double var = 0.0;
    for (double v: a)
        var += (v - mean) * (v - mean);
    var /= static_cast<double>(n);  // population std, matching numpy default
    const double sd = std::sqrt(var);
    if (!(sd > 0.0)) return z;
    for (std::size_t i = 0; i < n; ++i)
        z[i] = (a[i] - mean) / sd;
    return z;
}

// 1-D Parzen estimator log-density at each integer query index, Optuna's
// adjacency-gap bandwidth + magic-clip, plus the single-pseudo-observation
// uniform prior. Mirrors parzen_log_pdf() in the prototype exactly.
//
// `mus` are the observation locations (interior indices, as doubles). The
// query points are 0 .. M-1. `kernel_weights`, when non-empty, weights each
// data kernel (the OIE utility-rank ramp); empty means equal weights.
// `consider_endpoints=false` makes a boundary kernel take its interior
// neighbour gap (sharp recommendation for a lone best point).
std::vector<double> parzenLogPdf(const std::vector<double>& query,
                                 const std::vector<double>& mus, double low,
                                 double high,
                                 const std::vector<double>& kernel_weights,
                                 bool consider_endpoints)
{
    const std::size_t n = mus.size();
    std::vector<double> mu_all;
    std::vector<double> sig_all;
    std::vector<double> w;

    if (n == 0) {
        mu_all = {0.5 * (low + high)};
        sig_all = {high - low};
        w = {1.0};
    } else {
        // sort the mus, remembering the original order to scatter sigmas back
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(
            order.begin(), order.end(),
            [&](std::size_t a, std::size_t b) { return mus[a] < mus[b]; });
        std::vector<double> sorted_mus(n);
        for (std::size_t i = 0; i < n; ++i)
            sorted_mus[i] = mus[order[i]];

        // padded = [low, sorted_mus..., high]
        std::vector<double> padded(n + 2);
        padded[0] = low;
        for (std::size_t i = 0; i < n; ++i)
            padded[i + 1] = sorted_mus[i];
        padded[n + 1] = high;

        // sigma per (sorted) kernel = max(gap to left, gap to right)
        std::vector<double> sig_sorted(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double left = padded[i + 1] - padded[i];
            const double right = padded[i + 2] - padded[i + 1];
            sig_sorted[i] = std::max(left, right);
        }
        if (!consider_endpoints && n >= 1) {
            if (n >= 2) {
                sig_sorted.front() = padded[2] - padded[1];
                sig_sorted.back() = padded[n] - padded[n - 1];
            } else {
                sig_sorted.front() = 0.0;  // clipped up to minsigma below
            }
        }

        // scatter sigmas back to the original mu order
        std::vector<double> sigmas(n);
        for (std::size_t i = 0; i < n; ++i)
            sigmas[order[i]] = sig_sorted[i];

        // magic-clip: [(high-low)/min(100, 1+n_kernels), high-low]
        const std::size_t n_kernels = n + 1;
        const double width = high - low;
        const double minsigma =
            width / std::min(100.0, 1.0 + static_cast<double>(n_kernels));
        for (std::size_t i = 0; i < n; ++i)
            sigmas[i] = std::min(std::max(sigmas[i], minsigma), width);

        // data kernels + a single uniform prior pseudo-observation
        mu_all.resize(n + 1);
        sig_all.resize(n + 1);
        for (std::size_t i = 0; i < n; ++i) {
            mu_all[i] = mus[i];
            sig_all[i] = sigmas[i];
        }
        mu_all[n] = 0.5 * (low + high);
        sig_all[n] = width;

        // base weights normalized to n pseudo-counts, then +1 prior count
        std::vector<double> base(n, 1.0);
        if (!kernel_weights.empty() && kernel_weights.size() == n)
            base = kernel_weights;
        double bsum = 0.0;
        for (double v: base)
            bsum += v;
        if (!(bsum > 0.0)) {
            base.assign(n, 1.0);
            bsum = static_cast<double>(n);
        }
        w.resize(n + 1);
        for (std::size_t i = 0; i < n; ++i)
            w[i] = base[i] / bsum * static_cast<double>(n);
        w[n] = 1.0;
    }

    // normalize the mixture weights
    double wsum = 0.0;
    for (double v: w)
        wsum += v;
    for (double& v: w)
        v /= wsum;

    // log of the weighted Gaussian mixture at each query point, log-sum-exp
    const std::size_t k = mu_all.size();
    std::vector<double> out(query.size(), 0.0);
    const double log_2pi = std::log(2.0 * kPi);
    for (std::size_t qi = 0; qi < query.size(); ++qi) {
        const double q = query[qi];
        double m = -std::numeric_limits<double>::infinity();
        std::vector<double> log_comp(k);
        for (std::size_t j = 0; j < k; ++j) {
            const double z = (q - mu_all[j]) / sig_all[j];
            log_comp[j] = std::log(w[j]) - 0.5 * log_2pi -
                          std::log(sig_all[j]) - 0.5 * z * z;
            if (log_comp[j] > m) m = log_comp[j];
        }
        double s = 0.0;
        for (std::size_t j = 0; j < k; ++j)
            s += std::exp(log_comp[j] - m);
        out[qi] = m + std::log(s);
    }
    return out;
}

// interior slice [1 .. n-2] of a whole-band vector
std::vector<double> interiorOf(const std::vector<double>& whole)
{
    if (whole.size() <= 2) return {};
    return std::vector<double>(whole.begin() + 1, whole.end() - 1);
}

}  // namespace

double ucbBeta(int outer_iter, int n_candidates)
{
    const int t = std::max(outer_iter, 1);
    const double delta = 1.0 / static_cast<double>(t);
    const double nd = static_cast<double>(std::max(n_candidates, 1));
    const double td = static_cast<double>(t);
    const double beta =
        2.0 * std::log(nd * td * td * kPi * kPi / (6.0 * delta));
    return std::sqrt(std::max(beta, 0.0));
}

const char* tpeObjectiveName(TpeObjective objective) noexcept
{
    switch (objective) {
        case TpeObjective::ForceAccuracy:
            return "force";
        case TpeObjective::SaddleIdentity:
            return "saddle_identity";
    }
    return "unknown";
}

const char* tpeObjectiveLogName(bool evaluated,
                                TpeObjective objective) noexcept
{
    return evaluated ? tpeObjectiveName(objective) : "inactive";
}

TpeObjective tpeObjectiveForSaddleState(bool ci_active,
                                        bool candidate_confident,
                                        bool chain_certificate_met) noexcept
{
    return ci_active && !candidate_confident && chain_certificate_met
               ? TpeObjective::SaddleIdentity
               : TpeObjective::ForceAccuracy;
}

double gaussianExceedanceProbability(double reference_mean,
                                     double reference_variance,
                                     double challenger_mean,
                                     double challenger_variance)
{
    if (!std::isfinite(reference_mean) || !std::isfinite(challenger_mean) ||
        !std::isfinite(reference_variance) ||
        !std::isfinite(challenger_variance) || reference_variance < 0.0 ||
        challenger_variance < 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    const double difference_variance =
        reference_variance + challenger_variance;
    if (!(difference_variance > 0.0)) {
        if (challenger_mean > reference_mean) return 1.0;
        if (challenger_mean < reference_mean) return 0.0;
        return 0.5;
    }
    const double z =
        (reference_mean - challenger_mean) / std::sqrt(difference_variance);
    return 0.5 * std::erfc(z / std::sqrt(2.0));
}

bool saddleExists(const std::vector<double>& energies)
{
    const std::vector<double> interior = interiorOf(energies);
    if (interior.empty()) return false;
    const double imax = *std::max_element(interior.begin(), interior.end());
    const double e0 = energies.front();
    const double en = energies.back();
    return imax > std::max(e0, en);
}

bool confidenceMet(const std::vector<double>& energies,
                   const std::vector<double>& posterior_energy_variance,
                   int outer_iter)
{
    const std::vector<double> ivar = interiorOf(posterior_energy_variance);
    if (ivar.empty()) return false;
    double max_std = 0.0;
    for (double v: ivar)
        max_std = std::max(max_std, std::sqrt(std::max(v, 0.0)));
    const double beta = ucbBeta(outer_iter, static_cast<int>(ivar.size()));
    const std::vector<double> ienergy = interiorOf(energies);
    if (ienergy.empty()) return false;
    // Yardstick: the saddle PROMINENCE (interior max above the higher
    // endpoint), not the whole-band span. The span includes the reaction
    // energy, so on an exothermic band the GP resolves the downhill shape
    // long before the barrier top and confidence fires prematurely --
    // pinning CI exploitation on a noise-level bump. Prominence is the
    // margin of the exact hypothesis this gate authorizes exploiting
    // (a resolved interior saddle): beta_t * max_std <= prominence also
    // implies prominence > 0, i.e. saddleExists.
    const double imax = *std::max_element(ienergy.begin(), ienergy.end());
    const double prominence =
        imax - std::max(energies.front(), energies.back());
    if (!(prominence > 0.0)) return false;
    return beta * max_std <= prominence;
}

std::vector<double> oieUtility(
    const std::vector<double>& energies,
    const std::vector<double>& posterior_energy_variance,
    const std::vector<double>& force_norm,
    const std::vector<double>& force_variance, int outer_iter, bool confident)
{
    const std::vector<double> e_int = interiorOf(energies);
    const std::vector<double> ev_int = interiorOf(posterior_energy_variance);
    const std::vector<double> f_int = interiorOf(force_norm);
    const std::vector<double> fv_int =
        force_variance.empty() ? std::vector<double>(e_int.size(), 0.0)
                               : interiorOf(force_variance);
    const std::size_t m = e_int.size();
    std::vector<double> util(m, 0.0);
    if (m == 0) return util;

    const double beta = ucbBeta(outer_iter, static_cast<int>(m));
    const std::vector<double> z_fv = standardize(fv_int);
    const std::vector<double> z_f = standardize(f_int);
    // The acquisition objective is FORCE accuracy alone. It decomposes
    // (scripts/oie_acquisition_accuracy_derivation.py, SymPy:
    // E[(F_true - F_gp)^2] = bias(x)^2 + force_var(x)) into a BIAS term,
    // proxied by the predicted force magnitude |F| (an unrelaxed or
    // extrapolating GP gradient is exactly what the oracle must correct),
    // and the gradient posterior VARIANCE. Energy variance never enters:
    // it carries no information about force-direction error, and mixing
    // it in let over-confident energy channels outvote a drifting force
    // model. UCB form: exploit the bias proxy, explore the force
    // variance (beta_t schedules the TPE good/bad density ratio).
    (void)ev_int;
    for (std::size_t i = 0; i < m; ++i) {
        util[i] = z_f[i] + beta * z_fv[i];
    }
    if (confident) {
        // A confident band maximum exists: weight the saddle locus so the
        // oracle resolves force accuracy WHERE it decides the barrier.
        const std::vector<double> z_e = standardize(e_int);
        for (std::size_t i = 0; i < m; ++i) {
            util[i] = (z_e[i] + z_f[i]) + beta * z_fv[i];
        }
    }
    return util;
}

std::vector<double> saddleIdentityUtility(
    const std::vector<double>& energies,
    const std::vector<double>& posterior_energy_variance)
{
    const std::vector<double> e_int = interiorOf(energies);
    const std::vector<double> ev_int = interiorOf(posterior_energy_variance);
    const std::size_t m = e_int.size();
    std::vector<double> utility(m, 0.0);
    if (m == 0 || ev_int.size() != m) return utility;

    const auto candidate_it = std::max_element(e_int.begin(), e_int.end());
    const std::size_t candidate =
        static_cast<std::size_t>(candidate_it - e_int.begin());
    const double candidate_std =
        std::sqrt(std::max(0.0, ev_int[candidate]));

    for (std::size_t i = 0; i < m; ++i) {
        if (i == candidate) continue;
        const double probability = gaussianExceedanceProbability(
            e_int[candidate], ev_int[candidate], e_int[i], ev_int[i]);
        if (!std::isfinite(probability)) continue;
        utility[candidate] += probability * candidate_std;
        utility[i] = probability * std::sqrt(std::max(0.0, ev_int[i]));
    }

    if (energies.size() == posterior_energy_variance.size() &&
        energies.size() >= 2) {
        const std::size_t endpoint_indices[2] = {0, energies.size() - 1};
        for (const std::size_t endpoint: endpoint_indices) {
            const double probability = gaussianExceedanceProbability(
                e_int[candidate], ev_int[candidate], energies[endpoint],
                posterior_energy_variance[endpoint]);
            if (std::isfinite(probability)) {
                utility[candidate] += probability * candidate_std;
            }
        }
    }
    return utility;
}

namespace {

int tpePickEligible(const std::vector<double>& interior_utility,
                    const std::vector<char>& eligible)
{
    const int m = static_cast<int>(interior_utility.size());
    if (m <= 0) return -1;
    std::vector<int> idx;
    idx.reserve(static_cast<std::size_t>(m));
    for (int i = 0; i < m; ++i) {
        if (eligible.empty() ||
            (i < static_cast<int>(eligible.size()) && eligible[i] != 0)) {
            idx.push_back(i);
        }
    }
    if (idx.empty()) return -1;
    if (idx.size() == 1) return idx.front();
    const std::vector<int> candidate_indices = idx;
    const double low = 0.0;
    const double high = static_cast<double>(m - 1);

    // descending-utility order
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return interior_utility[a] > interior_utility[b];
    });
    const int n_eligible = static_cast<int>(idx.size());
    const int n_below = std::max(defaultGamma(n_eligible), 1);

    std::vector<double> good;
    std::vector<double> good_util;
    std::vector<double> bad;
    for (int r = 0; r < n_eligible; ++r) {
        if (r < n_below) {
            good.push_back(static_cast<double>(idx[r]));
            good_util.push_back(interior_utility[idx[r]]);
        } else {
            bad.push_back(static_cast<double>(idx[r]));
        }
    }

    // weight each good kernel by softmax over its utility (the OIE analogue of
    // Optuna's default_weights recency ramp: better objective -> heavier).
    std::vector<double> gw(good_util.size(), 1.0);
    if (!good_util.empty()) {
        const double gmax =
            *std::max_element(good_util.begin(), good_util.end());
        for (std::size_t i = 0; i < good_util.size(); ++i)
            gw[i] = std::exp(good_util[i] - gmax);
    }

    std::vector<double> candidates;
    candidates.reserve(candidate_indices.size());
    for (int image_index: candidate_indices)
        candidates.push_back(static_cast<double>(image_index));
    const std::vector<double> log_l = parzenLogPdf(
        candidates, good, low, high, gw, /*consider_endpoints=*/false);
    const std::vector<double> log_g =
        parzenLogPdf(candidates, bad, low, high, /*kernel_weights=*/{},
                     /*consider_endpoints=*/true);

    int best = candidate_indices.front();
    double best_score = -std::numeric_limits<double>::infinity();
    for (std::size_t x = 0; x < candidates.size(); ++x) {
        const double score = log_l[x] - log_g[x];
        if (score > best_score) {
            best_score = score;
            best = static_cast<int>(candidates[x]);
        }
    }
    return best;
}

}  // namespace

int tpePick(const std::vector<double>& interior_utility)
{
    return tpePickEligible(interior_utility, {});
}

AcquisitionPolicy::AcquisitionPolicy(std::vector<char> eligible_images,
                                     TpeObjective objective)
    : eligible_images_(std::move(eligible_images)), objective_(objective)
{
}

bool AcquisitionPolicy::eligible(int image_index, int n_images) const
{
    if (image_index <= 0 || image_index >= n_images - 1) return false;
    if (eligible_images_.empty()) return true;
    return static_cast<int>(eligible_images_.size()) == n_images &&
           eligible_images_[static_cast<std::size_t>(image_index)] != 0;
}

TpePickResult AcquisitionPolicy::selectTpeOracleTarget(
    const std::vector<double>& energies,
    const std::vector<double>& posterior_energy_variance,
    const std::vector<double>& force_norm,
    const std::vector<double>& force_variance, int outer_iter) const
{
    TpePickResult res;
    const int n_images = static_cast<int>(energies.size());
    if (n_images <= 2) return res;  // no interior images

    res.confident =
        confidenceMet(energies, posterior_energy_variance, outer_iter);
    res.saddle_exists = saddleExists(energies);
    res.interior_utility =
        objective_ == TpeObjective::SaddleIdentity
            ? saddleIdentityUtility(energies, posterior_energy_variance)
            : oieUtility(energies, posterior_energy_variance, force_norm,
                         force_variance, outer_iter, res.confident);

    if (objective_ == TpeObjective::ForceAccuracy && res.confident &&
        res.saddle_exists) {
        // exploit: CI candidate must be the true interior max above endpoints
        const std::vector<double> e_int = interiorOf(energies);
        int imax = 0;
        double vmax = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < e_int.size(); ++i) {
            if (e_int[i] > vmax) {
                vmax = e_int[i];
                imax = static_cast<int>(i);
            }
        }
        if (eligible(imax + 1, n_images)) {
            res.image_index = imax + 1;
            res.from_ci_saddle = true;
            return res;
        }
    }

    std::vector<char> eligible_interior(
        static_cast<std::size_t>(n_images - 2), 0);
    for (int i = 1; i < n_images - 1; ++i) {
        eligible_interior[static_cast<std::size_t>(i - 1)] =
            eligible(i, n_images) ? 1 : 0;
    }
    const int interior_idx =
        tpePickEligible(res.interior_utility, eligible_interior);
    res.image_index = interior_idx >= 0 ? interior_idx + 1 : -1;
    res.from_ci_saddle = false;
    return res;
}

TpePickResult selectTpeOracleTarget(
    const std::vector<double>& energies,
    const std::vector<double>& posterior_energy_variance,
    const std::vector<double>& force_norm,
    const std::vector<double>& force_variance, int outer_iter)
{
    return AcquisitionPolicy{}.selectTpeOracleTarget(
        energies, posterior_energy_variance, force_norm, force_variance,
        outer_iter);
}

PsBaxPickResult selectPsBaxOracleTarget(
    const std::vector<double>& interior_energy_mean,
    const Eigen::MatrixXd& K_post, int num_samples, std::uint64_t seed)
{
    PsBaxPickResult res;
    const int m = static_cast<int>(interior_energy_mean.size());
    if (m <= 0) return res;  // no interior images
    res.saddle_prob.assign(static_cast<std::size_t>(m), 0.0);
    res.score.assign(static_cast<std::size_t>(m), 0.0);
    if (K_post.rows() != m || K_post.cols() != m) return res;  // shape guard
    if (m == 1) {
        res.image_index = 0;
        res.modal_index = 0;
        res.saddle_prob[0] = 1.0;
        res.score[0] = std::sqrt(std::max(0.0, K_post(0, 0)));
        return res;
    }

    // Symmetrize (FP guard) and eigendecompose. K_post = K_qq - k_*^T K^{-1}
    // k_* is PSD in exact arithmetic but only PSD-up-to-roundoff and possibly
    // singular (rank-deficient when the per-image variance is flat/collapsed).
    // Cholesky would fail on a zero eigenvalue; the self-adjoint
    // eigendecomposition is the robust square root: K_post = V diag(lam) V^T,
    // A = V diag(sqrt(max(lam,0))), so e = mu + A z, z ~ N(0,I) has covariance
    // A A^T = the clamped K_post.
    const Eigen::MatrixXd Ksym = 0.5 * (K_post + K_post.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Ksym);
    Eigen::VectorXd sqrt_lam = es.eigenvalues();
    for (int i = 0; i < m; ++i)
        sqrt_lam[i] = std::sqrt(std::max(0.0, sqrt_lam[i]));
    const Eigen::MatrixXd A = es.eigenvectors() * sqrt_lam.asDiagonal();

    Eigen::VectorXd mu(m);
    for (int i = 0; i < m; ++i)
        mu[i] = interior_energy_mean[i];

    // Deterministic RNG seeded from the caller's counter (no time, no
    // random_device): identical (mean, K_post, seed) -> identical pick.
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);

    const int S = std::max(num_samples, 1);
    std::vector<long> counts(static_cast<std::size_t>(m), 0);
    Eigen::VectorXd z(m);
    for (int s = 0; s < S; ++s) {
        for (int i = 0; i < m; ++i)
            z[i] = gauss(rng);
        const Eigen::VectorXd e = mu + A * z;
        // Saddle algorithm on this posterior surface sample: the discrete
        // saddle is the highest-energy interior image (the climbing-image
        // candidate). The per-image acquisition needs only the index.
        int amax = 0;
        double vmax = e[0];
        for (int i = 1; i < m; ++i)
            if (e[i] > vmax) {
                vmax = e[i];
                amax = i;
            }
        counts[static_cast<std::size_t>(amax)] += 1;
    }

    // Empirical saddle-location distribution p_i and modal (consensus) saddle.
    int modal = 0;
    long modal_count = -1;
    for (int i = 0; i < m; ++i) {
        res.saddle_prob[static_cast<std::size_t>(i)] =
            static_cast<double>(counts[static_cast<std::size_t>(i)]) /
            static_cast<double>(S);
        if (counts[static_cast<std::size_t>(i)] > modal_count) {
            modal_count = counts[static_cast<std::size_t>(i)];
            modal = i;
        }
    }
    res.modal_index = modal;

    // PS-BAX disagreement score: the InfoBAX expected-information-gain
    // decomposition (Neiswanger 2021) specialized to the executed saddle
    // algorithm, score_i = p_i * sigma_i, sigma_i = sqrt(K_post(i,i)). Oracle
    // where the executions disagree (p_i in (0,1)) AND the surface is
    // resolvably uncertain (sigma_i large). Non-degenerate when per-image MAP
    // variance is flat: then score_i is proportional to p_i and the modal
    // saddle is picked, never an all-ties stall.
    int best = -1;
    double best_score = -1.0;
    for (int i = 0; i < m; ++i) {
        const double sig = std::sqrt(std::max(0.0, K_post(i, i)));
        const double sc = res.saddle_prob[static_cast<std::size_t>(i)] * sig;
        res.score[static_cast<std::size_t>(i)] = sc;
        if (sc > best_score) {
            best_score = sc;
            best = i;
        }
    }
    // Confident-delta fallback: a delta saddle-location distribution with flat
    // variance makes every score 0; query the consensus (modal) saddle so the
    // acquisition still advances rather than returning -1.
    if (!(best_score > 0.0)) best = res.modal_index;
    res.image_index = best;
    return res;
}

}  // namespace oie
}  // namespace neb
}  // namespace gpr
