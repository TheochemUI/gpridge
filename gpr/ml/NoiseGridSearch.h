// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file NoiseGridSearch.h
 * @brief Exponential grid search for noise hyperparameter optimization.
 *
 * Evaluates the factorized likelihood on a logarithmically-spaced grid
 * of noise values, picks the minimum, then refines with progressively
 * finer grids around the best value.
 *
 * @see FactorizedLikelihood
 */

#ifndef GPR_ML_NOISEGRIDSEARCH_H_
#define GPR_ML_NOISEGRIDSEARCH_H_

#include "FactorizedLikelihood.h"

namespace gpr {

/**
 * @brief Result of a noise grid search.
 */
struct NoiseSearchResult {
    double best_noise;       // optimal noise variance (linear space)
    double best_likelihood;  // NLML at optimal noise
    double best_prefactor;   // prefactor at optimal noise
    int total_evaluations;   // number of likelihood evaluations
};

/**
 * @brief Exponential grid search over noise hyperparameter.
 */
class NoiseGridSearch {
public:
    /**
     * @brief Configure the grid search.
     *
     * @param n_grid Number of grid points per refinement level
     * @param n_refine Number of refinement iterations
     * @param log_noise_min Minimum log10(noise) to search
     * @param log_noise_max Maximum log10(noise) to search
     */
    NoiseGridSearch(int n_grid = 80, int n_refine = 2,
                    double log_noise_min = -10.0, double log_noise_max = 2.0);

    /**
     * @brief Search for optimal noise using GP factorized likelihood.
     */
    NoiseSearchResult searchGP(const FactorizedLikelihood& likelihood) const;

    /**
     * @brief Search for optimal noise using TP factorized likelihood.
     *
     * @param likelihood Factorized Student-t likelihood to evaluate
     * @param a inverse-gamma shape parameter
     * @param b inverse-gamma scale parameter
     */
    NoiseSearchResult searchTP(const FactorizedLikelihood& likelihood, double a,
                               double b) const;

private:
    int n_grid_;
    int n_refine_;
    double log_noise_min_;
    double log_noise_max_;
};

}  // namespace gpr

#endif  // GPR_ML_NOISEGRIDSEARCH_H_
