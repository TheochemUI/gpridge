// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file ARDGridSearch.h
 * @brief Multi-dimensional lengthscale grid search for ARD.
 *
 * Extends the factorized likelihood approach to multiple lengthscales
 * by evaluating on a grid over each lengthscale dimension. For D
 * pairtypes, the grid has n_ls^D * n_noise evaluations.
 *
 * Practical for D <= 5 (typical for saddle point searches with
 * a few atom types).
 *
 * @see FactorizedLikelihood, NoiseGridSearch
 */

#ifndef GPR_ML_ARDGRIDSEARCH_H_
#define GPR_ML_ARDGRIDSEARCH_H_

#include <Eigen/Dense>
#include <functional>
#include <vector>

#include "../../backend/Macros.h"

namespace gpr {

/**
 * @brief Result of ARD grid search.
 */
struct ARDSearchResult {
    std::vector<double> best_lengthscales;
    double best_noise;
    double best_likelihood;
    double best_prefactor;
    int total_evaluations;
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
