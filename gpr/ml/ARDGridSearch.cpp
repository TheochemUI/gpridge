// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ARDGridSearch.h"

#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>

#include "FactorizedLikelihood.h"
#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace gpr {

ARDGridSearch::ARDGridSearch(int n_ls_per_dim, int n_noise, int n_refine,
                             double log_ls_min, double log_ls_max,
                             double log_noise_min, double log_noise_max)
    : n_ls_per_dim_(n_ls_per_dim),
      n_noise_(n_noise),
      n_refine_(n_refine),
      log_ls_min_(log_ls_min),
      log_ls_max_(log_ls_max),
      log_noise_min_(log_noise_min),
      log_noise_max_(log_noise_max)
{
    if (n_ls_per_dim < 2 || n_noise < 2 || n_refine < 0 ||
        !std::isfinite(log_ls_min) || !std::isfinite(log_ls_max) ||
        !std::isfinite(log_noise_min) || !std::isfinite(log_noise_max) ||
        log_ls_min > log_ls_max || log_noise_min > log_noise_max) {
        throw std::invalid_argument("invalid ARD search grid");
    }
}

ARDSearchResult ARDGridSearch::searchGP(const Eigen::VectorXd& y,
                                        KernelMatrixBuilder kernel_builder,
                                        int n_pairtypes) const
{
    if (y.size() == 0 || !y.allFinite() || n_pairtypes <= 0) {
        throw std::invalid_argument(
            "ARD search needs finite targets and positive dimensions");
    }
    std::exception_ptr failure;
    ARDSearchResult best;
    best.best_likelihood = std::numeric_limits<double>::infinity();
    best.total_evaluations = 0;

    // Build lengthscale grid for each dimension
    std::vector<double> ls_grid(n_ls_per_dim_);
    for (int i = 0; i < n_ls_per_dim_; ++i) {
        ls_grid[i] = std::pow(10.0, log_ls_min_ + (log_ls_max_ - log_ls_min_) *
                                                      i / (n_ls_per_dim_ - 1));
    }

    // Noise grid
    std::vector<double> noise_grid(n_noise_);
    for (int i = 0; i < n_noise_; ++i) {
        noise_grid[i] =
            std::pow(10.0, log_noise_min_ + (log_noise_max_ - log_noise_min_) *
                                                i / (n_noise_ - 1));
    }

    // For D=1, simple grid over (ls, noise)
    // For D>1, nested loops (practical up to D=5)
    if (n_pairtypes == 1) {
        const int n_total = n_ls_per_dim_ * n_noise_;
        int best_idx = n_total;
#ifdef USE_OPENMP
#pragma omp parallel
#endif
        {
            ARDSearchResult local_best;
            local_best.best_likelihood =
                std::numeric_limits<double>::infinity();
            int local_best_idx = n_total;
            int local_evals = 0;

#ifdef USE_OPENMP
#pragma omp for nowait schedule(static)
#endif
            for (int idx = 0; idx < n_total; ++idx) {
                int i_ls = idx / n_noise_;
                int i_noise = idx % n_noise_;
                double ls = ls_grid[i_ls];
                double noise = noise_grid[i_noise];

                try {
                    EigenMatrix K = kernel_builder({ls}, noise);
                    if (K.rows() != y.size() || K.cols() != y.size() ||
                        !K.allFinite()) {
                        throw std::invalid_argument(
                            "kernel matrix must match the finite targets");
                    }
                    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K);

                    FactorizedLikelihood fl;
                    fl.setEigendecomposition(solver.eigenvalues(),
                                             solver.eigenvectors(), y);
                    double ll = fl.evaluateGP(noise);
                    local_evals++;

                    if (std::isfinite(ll) &&
                        (ll < local_best.best_likelihood ||
                         (ll == local_best.best_likelihood &&
                          idx < local_best_idx))) {
                        local_best.best_likelihood = ll;
                        local_best_idx = idx;
                        local_best.best_lengthscales = {ls};
                        local_best.best_noise = noise;
                        local_best.best_prefactor =
                            fl.analyticalPrefactor(noise);
                    }
                } catch (...) {
#ifdef USE_OPENMP
#pragma omp critical(gpr_ard_search_error)
#endif
                    {
                        if (!failure) failure = std::current_exception();
                    }
                }
            }

#ifdef USE_OPENMP
#pragma omp critical
#endif
            {
                if (local_best_idx < n_total &&
                    (local_best.best_likelihood < best.best_likelihood ||
                     (local_best.best_likelihood == best.best_likelihood &&
                      local_best_idx < best_idx))) {
                    best.best_likelihood = local_best.best_likelihood;
                    best_idx = local_best_idx;
                    best.best_lengthscales = local_best.best_lengthscales;
                    best.best_noise = local_best.best_noise;
                    best.best_prefactor = local_best.best_prefactor;
                }
                best.total_evaluations += local_evals;
            }
        }
    } else if (n_pairtypes == 2) {
        const int n_total = n_ls_per_dim_ * n_ls_per_dim_ * n_noise_;
        int best_idx = n_total;
#ifdef USE_OPENMP
#pragma omp parallel
#endif
        {
            ARDSearchResult local_best;
            local_best.best_likelihood =
                std::numeric_limits<double>::infinity();
            int local_best_idx = n_total;
            int local_evals = 0;

#ifdef USE_OPENMP
#pragma omp for nowait schedule(static)
#endif
            for (int idx = 0; idx < n_total; ++idx) {
                int i_ls1 = idx / (n_ls_per_dim_ * n_noise_);
                int rem = idx % (n_ls_per_dim_ * n_noise_);
                int i_ls2 = rem / n_noise_;
                int i_noise = rem % n_noise_;
                double ls1 = ls_grid[i_ls1];
                double ls2 = ls_grid[i_ls2];
                double noise = noise_grid[i_noise];

                try {
                    EigenMatrix K = kernel_builder({ls1, ls2}, noise);
                    if (K.rows() != y.size() || K.cols() != y.size() ||
                        !K.allFinite()) {
                        throw std::invalid_argument(
                            "kernel matrix must match the finite targets");
                    }
                    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K);

                    FactorizedLikelihood fl;
                    fl.setEigendecomposition(solver.eigenvalues(),
                                             solver.eigenvectors(), y);
                    double ll = fl.evaluateGP(noise);
                    local_evals++;

                    if (std::isfinite(ll) &&
                        (ll < local_best.best_likelihood ||
                         (ll == local_best.best_likelihood &&
                          idx < local_best_idx))) {
                        local_best.best_likelihood = ll;
                        local_best_idx = idx;
                        local_best.best_lengthscales = {ls1, ls2};
                        local_best.best_noise = noise;
                        local_best.best_prefactor =
                            fl.analyticalPrefactor(noise);
                    }
                } catch (...) {
#ifdef USE_OPENMP
#pragma omp critical(gpr_ard_search_error)
#endif
                    {
                        if (!failure) failure = std::current_exception();
                    }
                }
            }

#ifdef USE_OPENMP
#pragma omp critical
#endif
            {
                if (local_best_idx < n_total &&
                    (local_best.best_likelihood < best.best_likelihood ||
                     (local_best.best_likelihood == best.best_likelihood &&
                      local_best_idx < best_idx))) {
                    best.best_likelihood = local_best.best_likelihood;
                    best_idx = local_best_idx;
                    best.best_lengthscales = local_best.best_lengthscales;
                    best.best_noise = local_best.best_noise;
                    best.best_prefactor = local_best.best_prefactor;
                }
                best.total_evaluations += local_evals;
            }
        }
    } else {
        // General case: recursive enumeration for D > 2
        // For now, use isotropic (all same) as fallback
        const int n_total = n_ls_per_dim_ * n_noise_;
        int best_idx = n_total;
#ifdef USE_OPENMP
#pragma omp parallel
#endif
        {
            ARDSearchResult local_best;
            local_best.best_likelihood =
                std::numeric_limits<double>::infinity();
            int local_best_idx = n_total;
            int local_evals = 0;

#ifdef USE_OPENMP
#pragma omp for nowait schedule(static)
#endif
            for (int idx = 0; idx < n_total; ++idx) {
                int i_ls = idx / n_noise_;
                int i_noise = idx % n_noise_;
                double ls = ls_grid[i_ls];
                double noise = noise_grid[i_noise];
                std::vector<double> ls_vec(n_pairtypes, ls);

                try {
                    EigenMatrix K = kernel_builder(ls_vec, noise);
                    if (K.rows() != y.size() || K.cols() != y.size() ||
                        !K.allFinite()) {
                        throw std::invalid_argument(
                            "kernel matrix must match the finite targets");
                    }
                    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K);

                    FactorizedLikelihood fl;
                    fl.setEigendecomposition(solver.eigenvalues(),
                                             solver.eigenvectors(), y);
                    double ll = fl.evaluateGP(noise);
                    local_evals++;

                    if (std::isfinite(ll) &&
                        (ll < local_best.best_likelihood ||
                         (ll == local_best.best_likelihood &&
                          idx < local_best_idx))) {
                        local_best.best_likelihood = ll;
                        local_best_idx = idx;
                        local_best.best_lengthscales = ls_vec;
                        local_best.best_noise = noise;
                        local_best.best_prefactor =
                            fl.analyticalPrefactor(noise);
                    }
                } catch (...) {
#ifdef USE_OPENMP
#pragma omp critical(gpr_ard_search_error)
#endif
                    {
                        if (!failure) failure = std::current_exception();
                    }
                }
            }

#ifdef USE_OPENMP
#pragma omp critical
#endif
            {
                if (local_best_idx < n_total &&
                    (local_best.best_likelihood < best.best_likelihood ||
                     (local_best.best_likelihood == best.best_likelihood &&
                      local_best_idx < best_idx))) {
                    best.best_likelihood = local_best.best_likelihood;
                    best_idx = local_best_idx;
                    best.best_lengthscales = local_best.best_lengthscales;
                    best.best_noise = local_best.best_noise;
                    best.best_prefactor = local_best.best_prefactor;
                }
                best.total_evaluations += local_evals;
            }
        }
    }

    if (failure) std::rethrow_exception(failure);
    return best;
}

}  // namespace gpr
