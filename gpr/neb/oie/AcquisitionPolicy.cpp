// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file AcquisitionPolicy.cpp
 * @brief Implementation of the TPE-style OIE acquisition.
 *
 * Implements the 1-D Parzen estimator with Optuna's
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

#include "gpr/linalg/SafeMath.h"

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
// Returns zeros when the channel is constant (std == 0) or any input, moment,
// or z-score is non-finite, so a flat or overflowing channel contributes
// nothing rather than NaNs.
std::vector<double> standardize(const std::vector<double>& a)
{
    const std::size_t n = a.size();
    std::vector<double> z(n, 0.0);
    if (n == 0) return z;
    for (double v: a) {
        if (!std::isfinite(v)) return z;
    }
    double mean = 0.0;
    for (double v: a)
        mean += v;
    mean /= static_cast<double>(n);
    if (!std::isfinite(mean)) return z;
    double var = 0.0;
    for (double v: a)
        var += (v - mean) * (v - mean);
    var /= static_cast<double>(n);  // population std, matching numpy default
    if (!std::isfinite(var)) return z;
    const double sd = std::sqrt(var);
    if (!std::isfinite(sd) || !(sd > 0.0)) return z;
    for (std::size_t i = 0; i < n; ++i) {
        const double zi = (a[i] - mean) / sd;
        if (!std::isfinite(zi)) return std::vector<double>(n, 0.0);
        z[i] = zi;
    }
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

const char* tpeObjectiveLogName(bool evaluated, TpeObjective objective) noexcept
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
    const double difference_variance = reference_variance + challenger_variance;
    if (!(difference_variance > 0.0)) {
        if (challenger_mean > reference_mean) return 1.0;
        if (challenger_mean < reference_mean) return 0.0;
        return 0.5;
    }
    const double z =
        (reference_mean - challenger_mean) / std::sqrt(difference_variance);
    return 0.5 * gpr::safemath::erfcCertified(z / std::sqrt(2.0));
}

bool saddleExists(const std::vector<double>& energies)
{
    const std::vector<double> interior = interiorOf(energies);
    if (interior.empty()) return false;
    for (double e: energies) {
        if (!std::isfinite(e)) return false;
    }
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
    const std::vector<double> ienergy = interiorOf(energies);
    if (ivar.empty() || ienergy.empty() || ivar.size() != ienergy.size())
        return false;
    for (double e: energies) {
        if (!std::isfinite(e)) return false;
    }
    double max_std = 0.0;
    for (double v: ivar) {
        // std::max(v, 0) preserves NaN, and std::max(max_std, NaN) then
        // keeps max_std. A non-finite interior variance is not a
        // certificate. A finite negative entry is cancellation and
        // contributes no standard deviation; rejecting it kept a band
        // that had already resolved its prominence from stopping.
        if (!std::isfinite(v)) return false;
        max_std = std::max(max_std, std::sqrt(std::max(v, 0.0)));
    }
    const double beta = ucbBeta(outer_iter, static_cast<int>(ivar.size()));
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
    // interiorOf turns a short vector into an empty one. Indexing that
    // against the energy interior reads off the end. Empty force_variance
    // was already expanded to m zeros above; any other length mismatch
    // has no per-image score.
    if (f_int.size() != m || fv_int.size() != m) return {};

    std::vector<char> unresolved(m, 0);
    std::vector<double> f_for_z = f_int;
    std::vector<double> fv_for_z = fv_int;
    for (std::size_t i = 0; i < m; ++i) {
        if (std::isfinite(f_int[i]) && std::isfinite(fv_int[i])) continue;
        unresolved[i] = 1;
        // A non-finite sample makes every population moment NaN. Hold it
        // out of the z-score and give that image an infinite utility.
        f_for_z[i] = 0.0;
        fv_for_z[i] = 0.0;
    }

    const double beta = ucbBeta(outer_iter, static_cast<int>(m));
    const std::vector<double> z_fv = standardize(fv_for_z);
    const std::vector<double> z_f = standardize(f_for_z);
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
        if (unresolved[i]) {
            util[i] = std::numeric_limits<double>::infinity();
            continue;
        }
        util[i] = z_f[i] + beta * z_fv[i];
    }
    if (confident) {
        // A confident band maximum exists: weight the saddle locus so the
        // oracle resolves force accuracy WHERE it decides the barrier.
        std::vector<double> e_for_z = e_int;
        for (std::size_t i = 0; i < m; ++i) {
            if (std::isfinite(e_int[i])) continue;
            unresolved[i] = 1;
            e_for_z[i] = 0.0;
        }
        const std::vector<double> z_e = standardize(e_for_z);
        for (std::size_t i = 0; i < m; ++i) {
            if (unresolved[i]) {
                util[i] = std::numeric_limits<double>::infinity();
                continue;
            }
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
    const bool candidate_bad = !std::isfinite(e_int[candidate]) ||
                               !std::isfinite(ev_int[candidate]) ||
                               ev_int[candidate] < 0.0;
    // A non-finite or negative variance became std 0 through std::max(0, v),
    // or the comparison was skipped when gaussianExceedance returned +Inf,
    // so the unresolved image scored 0 and lost the ranking.
    if (candidate_bad)
        utility[candidate] = std::numeric_limits<double>::infinity();
    const double candidate_std =
        candidate_bad ? 0.0 : std::sqrt(std::max(0.0, ev_int[candidate]));

    for (std::size_t i = 0; i < m; ++i) {
        if (i == candidate) continue;
        if (!std::isfinite(e_int[i]) || !std::isfinite(ev_int[i]) ||
            ev_int[i] < 0.0) {
            utility[i] = std::numeric_limits<double>::infinity();
            continue;
        }
        if (candidate_bad) continue;
        const double probability = gaussianExceedanceProbability(
            e_int[candidate], ev_int[candidate], e_int[i], ev_int[i]);
        if (!std::isfinite(probability)) {
            utility[i] = std::numeric_limits<double>::infinity();
            continue;
        }
        utility[candidate] += probability * candidate_std;
        utility[i] = probability * std::sqrt(std::max(0.0, ev_int[i]));
    }

    if (!candidate_bad && energies.size() == posterior_energy_variance.size() &&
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

    // descending-utility order. operator> is not a strict weak ordering
    // when a utility is NaN (both comparisons are false), so std::sort is
    // undefined on that input. NaN and +Inf rank first: an undefined score
    // is unresolved and has to be measured. Exact ties keep the lower index.
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        const double ua = interior_utility[static_cast<std::size_t>(a)];
        const double ub = interior_utility[static_cast<std::size_t>(b)];
        const bool a_top =
            std::isnan(ua) || ua == std::numeric_limits<double>::infinity();
        const bool b_top =
            std::isnan(ub) || ub == std::numeric_limits<double>::infinity();
        if (a_top || b_top) {
            if (a_top != b_top) return a_top;
            return a < b;
        }
        // Finite ties stay equivalent. Ordering them by index changes which
        // image TPE measures when two utilities match, and the GP-OIE call
        // pin is that choice.
        return ua > ub;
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
        bool unresolved = false;
        for (double u: good_util) {
            // NaN and +Inf. -Inf stays on the exp path: exp(-Inf - gmax)
            // is 0, the same value the previous max_element formula produced.
            if (std::isnan(u) || u == std::numeric_limits<double>::infinity())
                unresolved = true;
        }
        if (unresolved) {
            for (std::size_t i = 0; i < good_util.size(); ++i) {
                const double u = good_util[i];
                gw[i] = (std::isnan(u) ||
                         u == std::numeric_limits<double>::infinity())
                            ? 1.0
                            : 0.0;
            }
        } else {
            const double gmax =
                *std::max_element(good_util.begin(), good_util.end());
            for (std::size_t i = 0; i < good_util.size(); ++i)
                gw[i] = std::exp(good_util[i] - gmax);
        }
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

    std::vector<char> eligible_interior(static_cast<std::size_t>(n_images - 2),
                                        0);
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

Eigen::VectorXd drawPosteriorObservationSample(
    const Eigen::VectorXd& posterior_mean,
    const Eigen::MatrixXd& posterior_covariance, std::uint64_t seed)
{
    const Eigen::Index channels = posterior_mean.size();
    if (channels <= 0 || posterior_covariance.rows() != channels ||
        posterior_covariance.cols() != channels ||
        !posterior_mean.allFinite() || !posterior_covariance.allFinite()) {
        return {};
    }

    const Eigen::MatrixXd symmetric_covariance =
        0.5 * (posterior_covariance + posterior_covariance.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(symmetric_covariance);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite() ||
        !solver.eigenvectors().allFinite()) {
        return {};
    }

    const double spectral_scale =
        std::max(1.0, solver.eigenvalues().cwiseAbs().maxCoeff());
    const double psd_roundoff =
        std::sqrt(std::numeric_limits<double>::epsilon()) * spectral_scale;
    if (solver.eigenvalues().minCoeff() < -psd_roundoff) return {};

    const Eigen::VectorXd sqrt_eigenvalues =
        solver.eigenvalues().cwiseMax(0.0).cwiseSqrt();
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    Eigen::VectorXd standard_normal(channels);
    for (Eigen::Index channel = 0; channel < channels; ++channel) {
        standard_normal(channel) = gauss(rng);
    }
    return posterior_mean +
           solver.eigenvectors() *
               (sqrt_eigenvalues.array() * standard_normal.array()).matrix();
}

}  // namespace oie
}  // namespace neb
}  // namespace gpr
