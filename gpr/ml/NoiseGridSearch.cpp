// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "NoiseGridSearch.h"

#include <cmath>
#include <limits>
#include <vector>

namespace gpr {

NoiseGridSearch::NoiseGridSearch(int n_grid, int n_refine,
                                 double log_noise_min, double log_noise_max)
    : n_grid_(n_grid), n_refine_(n_refine), log_noise_min_(log_noise_min),
      log_noise_max_(log_noise_max)
{
}

namespace {

struct GridResult {
    double best_log_noise = 0.0;
    double best_value = std::numeric_limits<double>::infinity();
    int best_idx = 0;
};

template <typename Fn>
GridResult searchGrid(const std::vector<double>& log_noise_vals,
                      const Fn& eval_fn)
{
    GridResult result;
    result.best_value = std::numeric_limits<double>::infinity();
    result.best_idx = 0;

    for (int i = 0; i < static_cast<int>(log_noise_vals.size()); ++i) {
        double noise_var = std::pow(10.0, log_noise_vals[i]);
        double val = eval_fn(noise_var);
        if (std::isfinite(val) && val < result.best_value) {
            result.best_value = val;
            result.best_log_noise = log_noise_vals[i];
            result.best_idx = i;
        }
    }
    return result;
}

}  // namespace

NoiseSearchResult NoiseGridSearch::searchGP(
    const FactorizedLikelihood& likelihood) const
{
    int total_evals = 0;
    double lo = log_noise_min_;
    double hi = log_noise_max_;

    GridResult best;
    best.best_value = std::numeric_limits<double>::infinity();

    for (int refine = 0; refine <= n_refine_; ++refine) {
        std::vector<double> grid(n_grid_);
        for (int i = 0; i < n_grid_; ++i) {
            grid[i] = lo + (hi - lo) * i / (n_grid_ - 1);
        }

        auto result = searchGrid(grid, [&](double nv) {
            return likelihood.evaluateGP(nv);
        });
        total_evals += n_grid_;

        if (result.best_value < best.best_value) {
            best = result;
        }

        // Zoom into region around best point
        double margin = (hi - lo) / n_grid_;
        lo = best.best_log_noise - margin;
        hi = best.best_log_noise + margin;
    }

    double best_noise = std::pow(10.0, best.best_log_noise);
    return {best_noise, best.best_value,
            likelihood.analyticalPrefactor(best_noise), total_evals};
}

NoiseSearchResult NoiseGridSearch::searchTP(
    const FactorizedLikelihood& likelihood, double a, double b) const
{
    int total_evals = 0;
    double lo = log_noise_min_;
    double hi = log_noise_max_;

    GridResult best;
    best.best_value = std::numeric_limits<double>::infinity();

    for (int refine = 0; refine <= n_refine_; ++refine) {
        std::vector<double> grid(n_grid_);
        for (int i = 0; i < n_grid_; ++i) {
            grid[i] = lo + (hi - lo) * i / (n_grid_ - 1);
        }

        auto result = searchGrid(grid, [&](double nv) {
            return likelihood.evaluateTP(nv, a, b);
        });
        total_evals += n_grid_;

        if (result.best_value < best.best_value) {
            best = result;
        }

        double margin = (hi - lo) / n_grid_;
        lo = best.best_log_noise - margin;
        hi = best.best_log_noise + margin;
    }

    double best_noise = std::pow(10.0, best.best_log_noise);
    return {best_noise, best.best_value,
            likelihood.tpPrefactor(best_noise, a, b), total_evals};
}

}  // namespace gpr
