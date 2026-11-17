// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ARDGridSearch.h
 * @brief Multi-dimensional lengthscale grid search for ARD.
 *
 * Evaluates the factorized likelihood over independent lengthscale grids
 * for one or two pairtypes. For more than two pairtypes it searches one
 * common lengthscale, returned once for each pairtype. The grid therefore
 * has n_ls * n_noise evaluations except for two pairtypes, which use
 * n_ls^2 * n_noise. The n_refine constructor parameter is reserved and
 * does not add refinement passes.
 *
 * @see FactorizedLikelihood, NoiseGridSearch
 */

#ifndef GPR_ML_ARDGRIDSEARCH_H_
#define GPR_ML_ARDGRIDSEARCH_H_

#include <Eigen/Dense>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

#include "../../backend/Macros.h"

namespace gpr {

/**
 * @brief Result of ARD grid search.
 */
struct ARDSearchResult {
    std::vector<double> best_lengthscales;
    // Default-initialised so a search that finds no finite likelihood returns
    // defined values. searchGP only writes best_noise / best_prefactor inside
    // the `ll < best_likelihood` branch, so if every grid point yields a
    // non-finite likelihood -- a kernel singular across the whole grid -- the
    // members were returned to the caller uninitialised, and
    // best_likelihood == infinity is the only signal that happened.
    double best_noise = std::numeric_limits<double>::quiet_NaN();
    double best_likelihood = std::numeric_limits<double>::infinity();
    double best_prefactor = std::numeric_limits<double>::quiet_NaN();
    int total_evaluations = 0;

    /// Whether the search actually found a usable point.
    [[nodiscard]] bool valid() const noexcept
    {
        return std::isfinite(best_likelihood);
    }
};

/**
 * @brief Kernel matrix builder: given lengthscales and noise, return K_XX.
 */
using KernelMatrixBuilder = std::function<EigenMatrix(
    const std::vector<double>& lengthscales, double noise)>;

/**
 * @brief Grid search over ARD lengthscales + noise.
 */
class ARDGridSearch {
public:
    ARDGridSearch(int n_ls_per_dim = 10, int n_noise = 20, int n_refine = 1,
                  double log_ls_min = -3.0, double log_ls_max = 1.0,
                  double log_noise_min = -10.0, double log_noise_max = 2.0);

    /**
     * @brief Search for optimal (lengthscales, noise) using GP likelihood.
     *
     * @param y Training targets
     * @param kernel_builder Function that builds K_XX from lengthscales and
     * noise
     * @param n_pairtypes Number of ARD dimensions
     * @return ARDSearchResult
     */
    ARDSearchResult searchGP(const Eigen::VectorXd& y,
                             KernelMatrixBuilder kernel_builder,
                             int n_pairtypes) const;

private:
    int n_ls_per_dim_;
    int n_noise_;
    int n_refine_;
    double log_ls_min_, log_ls_max_;
    double log_noise_min_, log_noise_max_;
};

}  // namespace gpr

#endif  // GPR_ML_ARDGRIDSEARCH_H_
