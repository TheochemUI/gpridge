// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ARDGridSearch.h"
#include "FactorizedLikelihood.h"

#include <cmath>
#include <limits>

namespace gpr {

ARDGridSearch::ARDGridSearch(int n_ls_per_dim, int n_noise, int n_refine,
                               double log_ls_min, double log_ls_max,
                               double log_noise_min, double log_noise_max)
    : n_ls_per_dim_(n_ls_per_dim), n_noise_(n_noise), n_refine_(n_refine),
      log_ls_min_(log_ls_min), log_ls_max_(log_ls_max),
      log_noise_min_(log_noise_min), log_noise_max_(log_noise_max)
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
        ls_grid[i] = std::pow(10.0,
            log_ls_min_ + (log_ls_max_ - log_ls_min_) * i / (n_ls_per_dim_ - 1));
    }

    // Noise grid
    std::vector<double> noise_grid(n_noise_);
    for (int i = 0; i < n_noise_; ++i) {
        noise_grid[i] = std::pow(10.0,
            log_noise_min_ + (log_noise_max_ - log_noise_min_) * i / (n_noise_ - 1));
    }

    // For D=1, simple grid over (ls, noise)
    // For D>1, nested loops (practical up to D=5)
    if (n_pairtypes == 1) {
        for (double ls : ls_grid) {
            for (double noise : noise_grid) {
                EigenMatrix K = kernel_builder({ls}, noise);
                Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K);

                FactorizedLikelihood fl;
                fl.setEigendecomposition(solver.eigenvalues(),
                                        solver.eigenvectors(), y);
                double ll = fl.evaluateGP(noise);
                best.total_evaluations++;

                if (std::isfinite(ll) && ll < best.best_likelihood) {
                    best.best_likelihood = ll;
                    best.best_lengthscales = {ls};
                    best.best_noise = noise;
                    best.best_prefactor = fl.analyticalPrefactor(noise);
                }
            }
        }
    } else if (n_pairtypes == 2) {
        for (double ls1 : ls_grid) {
            for (double ls2 : ls_grid) {
                for (double noise : noise_grid) {
                    EigenMatrix K = kernel_builder({ls1, ls2}, noise);
                    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K);

                    FactorizedLikelihood fl;
                    fl.setEigendecomposition(solver.eigenvalues(),
                                            solver.eigenvectors(), y);
                    double ll = fl.evaluateGP(noise);
                    best.total_evaluations++;

                    if (std::isfinite(ll) && ll < best.best_likelihood) {
                        best.best_likelihood = ll;
                        best.best_lengthscales = {ls1, ls2};
                        best.best_noise = noise;
                        best.best_prefactor = fl.analyticalPrefactor(noise);
                    }
                }
            }
        }
    } else {
        // General case: recursive enumeration for D > 2
        // For now, use isotropic (all same) as fallback
        for (double ls : ls_grid) {
            std::vector<double> ls_vec(n_pairtypes, ls);
            for (double noise : noise_grid) {
                EigenMatrix K = kernel_builder(ls_vec, noise);
                Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K);

                FactorizedLikelihood fl;
                fl.setEigendecomposition(solver.eigenvalues(),
                                        solver.eigenvectors(), y);
                double ll = fl.evaluateGP(noise);
                best.total_evaluations++;

                if (std::isfinite(ll) && ll < best.best_likelihood) {
                    best.best_likelihood = ll;
                    best.best_lengthscales = ls_vec;
                    best.best_noise = noise;
                    best.best_prefactor = fl.analyticalPrefactor(noise);
                }
            }
        }
    }

    return best;
}

}  // namespace gpr
