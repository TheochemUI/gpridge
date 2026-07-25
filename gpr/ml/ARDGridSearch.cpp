// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ARDGridSearch.h"

#include <cmath>
#include <limits>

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
}

ARDSearchResult ARDGridSearch::searchGP(const Eigen::VectorXd& y,
                                        KernelMatrixBuilder kernel_builder,
                                        int n_pairtypes) const
{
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
#ifdef USE_OPENMP
#pragma omp parallel
#endif
        {
            ARDSearchResult local_best;
            local_best.best_likelihood =
                std::numeric_limits<double>::infinity();
            int local_evals = 0;

#ifdef USE_OPENMP
#pragma omp for nowait schedule(dynamic)
#endif
            for (int idx = 0; idx < n_total; ++idx) {
                int i_ls = idx / n_noise_;
                int i_noise = idx % n_noise_;
                double ls = ls_grid[i_ls];
                double noise = noise_grid[i_noise];

                EigenMatrix K = kernel_builder({ls}, noise);
                Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K);

                FactorizedLikelihood fl;
                fl.setEigendecomposition(solver.eigenvalues(),
                                         solver.eigenvectors(), y);
                double ll = fl.evaluateGP(noise);
                local_evals++;

                if (std::isfinite(ll) && ll < local_best.best_likelihood) {
                    local_best.best_likelihood = ll;
                    local_best.best_lengthscales = {ls};
                    local_best.best_noise = noise;
                    local_best.best_prefactor = fl.analyticalPrefactor(noise);
                }
            }

#ifdef USE_OPENMP
#pragma omp critical
#endif
            {
                if (local_best.best_likelihood < best.best_likelihood) {
                    best.best_likelihood = local_best.best_likelihood;
                    best.best_lengthscales = local_best.best_lengthscales;
                    best.best_noise = local_best.best_noise;
                    best.best_prefactor = local_best.best_prefactor;
                }
                best.total_evaluations += local_evals;
            }
        }
    } else if (n_pairtypes == 2) {
        const int n_total = n_ls_per_dim_ * n_ls_per_dim_ * n_noise_;
#ifdef USE_OPENMP
#pragma omp parallel
#endif
        {
            ARDSearchResult local_best;
            local_best.best_likelihood =
                std::numeric_limits<double>::infinity();
            int local_evals = 0;

#ifdef USE_OPENMP
#pragma omp for nowait schedule(dynamic)
#endif
            for (int idx = 0; idx < n_total; ++idx) {
                int i_ls1 = idx / (n_ls_per_dim_ * n_noise_);
                int rem = idx % (n_ls_per_dim_ * n_noise_);
                int i_ls2 = rem / n_noise_;
                int i_noise = rem % n_noise_;
                double ls1 = ls_grid[i_ls1];
                double ls2 = ls_grid[i_ls2];
                double noise = noise_grid[i_noise];

                EigenMatrix K = kernel_builder({ls1, ls2}, noise);
                Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K);

                FactorizedLikelihood fl;
                fl.setEigendecomposition(solver.eigenvalues(),
                                         solver.eigenvectors(), y);
                double ll = fl.evaluateGP(noise);
                local_evals++;

                if (std::isfinite(ll) && ll < local_best.best_likelihood) {
                    local_best.best_likelihood = ll;
                    local_best.best_lengthscales = {ls1, ls2};
                    local_best.best_noise = noise;
                    local_best.best_prefactor = fl.analyticalPrefactor(noise);
                }
            }

#ifdef USE_OPENMP
#pragma omp critical
#endif
            {
                if (local_best.best_likelihood < best.best_likelihood) {
                    best.best_likelihood = local_best.best_likelihood;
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
#ifdef USE_OPENMP
#pragma omp parallel
#endif
        {
            ARDSearchResult local_best;
            local_best.best_likelihood =
                std::numeric_limits<double>::infinity();
            int local_evals = 0;

#ifdef USE_OPENMP
#pragma omp for nowait schedule(dynamic)
#endif
            for (int idx = 0; idx < n_total; ++idx) {
                int i_ls = idx / n_noise_;
                int i_noise = idx % n_noise_;
                double ls = ls_grid[i_ls];
                double noise = noise_grid[i_noise];
                std::vector<double> ls_vec(n_pairtypes, ls);

                EigenMatrix K = kernel_builder(ls_vec, noise);
                Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K);

                FactorizedLikelihood fl;
                fl.setEigendecomposition(solver.eigenvalues(),
                                         solver.eigenvectors(), y);
                double ll = fl.evaluateGP(noise);
                local_evals++;

                if (std::isfinite(ll) && ll < local_best.best_likelihood) {
                    local_best.best_likelihood = ll;
                    local_best.best_lengthscales = ls_vec;
                    local_best.best_noise = noise;
                    local_best.best_prefactor = fl.analyticalPrefactor(noise);
                }
            }

#ifdef USE_OPENMP
#pragma omp critical
#endif
            {
                if (local_best.best_likelihood < best.best_likelihood) {
                    best.best_likelihood = local_best.best_likelihood;
                    best.best_lengthscales = local_best.best_lengthscales;
                    best.best_noise = local_best.best_noise;
                    best.best_prefactor = local_best.best_prefactor;
                }
                best.total_evaluations += local_evals;
            }
        }
    }

    return best;
}

}  // namespace gpr
