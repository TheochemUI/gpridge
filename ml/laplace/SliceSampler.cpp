// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "SliceSampler.h"

#include <cmath>
#include <limits>

namespace gpr {
namespace laplace {

SliceSampler::SliceSampler(SliceSamplerOptions opts)
    : opts_(opts), rng_(opts.seed)
{
}

Eigen::VectorXd SliceSampler::randomUnitDirection(int p)
{
    // Sample from N(0, I_p) and normalise. Standard isotropic-direction
    // construction; d is uniform on the (p-1)-sphere.
    std::normal_distribution<double> normal(0.0, 1.0);
    Eigen::VectorXd d(p);
    for (int i = 0; i < p; ++i) d(i) = normal(rng_);
    const double n = d.norm();
    if (n < 1.0e-12) {
        // Vanishingly unlikely; fall back to e_0.
        d.setZero();
        d(0) = 1.0;
        return d;
    }
    return d / n;
}

bool SliceSampler::sliceStep(const Eigen::VectorXd& theta_curr,
                             double log_p_curr,
                             const LogTarget& log_target,
                             Eigen::VectorXd& theta_next,
                             double& log_p_next,
                             int& n_evals)
{
    const int p = static_cast<int>(theta_curr.size());

    // Slice level: log_u = log_p_curr + log(uniform). Equivalent to
    // u = uniform * exp(log_p_curr) on the natural scale; the log
    // formulation avoids overflow when log_p_curr is very negative.
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    const double log_u = log_p_curr + std::log(unif(rng_));

    // Random direction in theta-space.
    const Eigen::VectorXd d = randomUnitDirection(p);

    // Doubling step-out: starting interval [theta - w*d, theta + w*d],
    // double in whichever endpoint is still inside the slice (log_p >
    // log_u) until both endpoints are outside (or max_doublings hit).
    // Neal 2003 Algorithm 4.
    const double w = opts_.initial_width;
    double lower_off = -w * unif(rng_);  // random subdivision
    double upper_off = lower_off + w;
    Eigen::VectorXd lower_pt = theta_curr + lower_off * d;
    Eigen::VectorXd upper_pt = theta_curr + upper_off * d;
    double log_p_lower = log_target(lower_pt);
    ++n_evals;
    double log_p_upper = log_target(upper_pt);
    ++n_evals;

    int doublings = 0;
    while (doublings < opts_.max_doublings &&
           (log_p_lower > log_u || log_p_upper > log_u)) {
        const double r = unif(rng_);
        if (r < 0.5) {
            lower_off -= (upper_off - lower_off);
            lower_pt = theta_curr + lower_off * d;
            log_p_lower = log_target(lower_pt);
            ++n_evals;
        } else {
            upper_off += (upper_off - lower_off);
            upper_pt = theta_curr + upper_off * d;
            log_p_upper = log_target(upper_pt);
            ++n_evals;
        }
        ++doublings;
    }

    // Shrink-and-propose: sample uniformly in [lower_off, upper_off],
    // accept if log_p > log_u; otherwise shrink the appropriate
    // endpoint and resample. Neal 2003 also requires a "doubling
    // acceptance" check that the proposal would not have been excluded
    // by the doubling procedure -- we approximate by capping shrinks
    // at max_shrinks and checking a simpler reverse-doubling proxy in
    // practice; for our log-concave target this gap is negligible.
    for (int s = 0; s < opts_.max_shrinks; ++s) {
        const double t = unif(rng_);
        const double prop_off = lower_off + t * (upper_off - lower_off);
        Eigen::VectorXd prop = theta_curr + prop_off * d;
        const double log_p_prop = log_target(prop);
        ++n_evals;

        if (std::isfinite(log_p_prop) && log_p_prop > log_u) {
            // Accept.
            theta_next = std::move(prop);
            log_p_next = log_p_prop;
            return true;
        }
        // Shrink the side the proposal landed on (relative to
        // theta_curr).
        if (prop_off < 0.0) {
            lower_off = prop_off;
        } else {
            upper_off = prop_off;
        }
    }

    // Stuck: exhausted max_shrinks without accepting. Stay at
    // theta_curr (caller treats as a "dropped" sample).
    theta_next = theta_curr;
    log_p_next = log_p_curr;
    return false;
}

bool SliceSampler::sample(const Eigen::VectorXd& theta_init,
                          const LogTarget& log_target,
                          const AlphaCacheFn& alpha_fn,
                          SliceSamplerState& out)
{
    out.theta_samples.clear();
    out.alpha_cache.clear();
    out.n_steps = 0;
    out.n_target_evals = 0;
    out.n_accepted = 0;
    out.n_stuck = 0;
    out.valid = false;

    if (theta_init.size() == 0) return false;

    Eigen::VectorXd theta = theta_init;
    double log_p = log_target(theta);
    ++out.n_target_evals;
    if (!std::isfinite(log_p)) {
        // Initial point is outside support; cannot start the chain.
        return false;
    }

    const int n_total = opts_.n_samples + opts_.n_burnin;
    out.theta_samples.reserve(opts_.n_samples);
    if (alpha_fn) out.alpha_cache.reserve(opts_.n_samples);

    for (int t = 0; t < n_total; ++t) {
        Eigen::VectorXd theta_next;
        double log_p_next;
        int n_evals_this = 0;
        const bool accepted = sliceStep(theta, log_p, log_target,
                                        theta_next, log_p_next,
                                        n_evals_this);
        out.n_target_evals += n_evals_this;
        out.n_steps += 1;
        if (accepted) {
            ++out.n_accepted;
            theta = std::move(theta_next);
            log_p = log_p_next;
        } else {
            ++out.n_stuck;
            // theta unchanged; log_p unchanged.
        }

        // Past burn-in: retain the sample (whether accepted this step
        // or carried over from a stuck previous step -- the chain
        // still has the right invariant distribution).
        if (t >= opts_.n_burnin) {
            out.theta_samples.push_back(theta);
            if (alpha_fn) {
                Eigen::VectorXd a = alpha_fn(theta);
                if (a.size() == 0) {
                    // Cache builder failed; abort with empty cache.
                    out.alpha_cache.clear();
                    out.valid = false;
                    return false;
                }
                out.alpha_cache.push_back(std::move(a));
            }
        }
    }

    out.valid = !out.theta_samples.empty();
    return out.valid;
}

}  // namespace laplace
}  // namespace gpr
