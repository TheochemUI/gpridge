// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file BayesianModelAveraging.h
 * @brief Full Bayesian posterior marginal GP/TP (FBPMGP).
 *
 * Averages predictions over a grid of hyperparameter settings weighted
 * by their posterior probability. Provides uncertainty that accounts for
 * hyperparameter uncertainty, not just data noise.
 *
 * From catlearn hpfitter/fbpmgp.py.
 *
 * @see FactorizedLikelihood, NoiseGridSearch
 */

#ifndef GPR_ML_BAYESIANMODELAVERAGING_H_
#define GPR_ML_BAYESIANMODELAVERAGING_H_

#include <Eigen/Dense>
#include <functional>
#include <tuple>
#include <utility>
#include <vector>

#include "../../backend/Macros.h"

namespace gpr {

/**
 * @brief Prediction result from Bayesian model averaging.
 */
struct BMAPrediction {
    Eigen::VectorXd mean;  // BMA-averaged mean prediction
    Eigen::VectorXd
        variance;  // BMA-averaged variance (includes hp uncertainty)
    int n_models;  // number of models in the average
};

/**
 * @brief Bayesian model averaging over hyperparameter grid.
 *
 * For each (lengthscale, noise) pair on a grid:
 * 1. Evaluate the factorized likelihood
 * 2. Compute posterior weight from likelihood
 * 3. Average predictions weighted by posterior
 *
 * The resulting variance includes both data uncertainty and
 * hyperparameter uncertainty.
 */
class BayesianModelAveraging {
public:
    /**
     * @brief Build function: given (lengthscale, noise) -> covariance matrix K.
     *
     * @param lengthscale Positive kernel lengthscale (linear units)
     * @param noise Positive noise variance (linear units)
     * @return Tuple of (K_XX matrix, K_test_X cross-covariance, k_test_test
     * diagonal)
     */
    using KernelBuilder =
        std::function<std::tuple<EigenMatrix, EigenMatrix, Eigen::VectorXd>(
            double lengthscale, double noise)>;

    /**
     * @brief Configure the hyperparameter grid.
     *
     * @param log_ls_min Minimum log10(lengthscale)
     * @param log_ls_max Maximum log10(lengthscale)
     * @param n_ls Number of lengthscale grid points
     * @param log_noise_min Minimum log10(noise)
     * @param log_noise_max Maximum log10(noise)
     * @param n_noise Number of noise grid points
     */
    void setGrid(double log_ls_min, double log_ls_max, int n_ls,
                 double log_noise_min, double log_noise_max, int n_noise);

    /**
     * @brief Evaluate likelihoods on the grid and compute posterior weights.
     *
     * @param y Training targets
     * @param kernel_builder Function to build kernel matrices
     * @param use_tp If true, use TP likelihood; if false, use GP
     * @param tp_a TP hyperprior shape (ignored if use_tp=false)
     * @param tp_b TP hyperprior scale (ignored if use_tp=false)
     */
    void fit(const Eigen::VectorXd& y, KernelBuilder kernel_builder,
             bool use_tp = false, double tp_a = 1e-20, double tp_b = 1e-20);

    /// @brief Fit one noise-independent training kernel per length scale.
    ///
    /// The builder runs in grid order on the calling thread. It includes
    /// any fixed excess per observation and excludes the swept variance.
    void fitNoiseSweep(const Eigen::VectorXd& y,
                       std::function<EigenMatrix(double)> training,
                       bool use_tp = false, double tp_a = 1e-20,
                       double tp_b = 1e-20);

    /// @brief Return the length scale and variance in linear units.
    [[nodiscard]] std::pair<double, double> gridPoint(std::size_t i) const
    {
        return grid_params_.at(i);
    }

    /**
     * @brief BMA-averaged prediction at test points.
     *
     * @param y Training targets (same as fit)
     * @param kernel_builder Same builder as fit (for cross-covariance)
     * @return BMAPrediction with mean, variance, and model count
     */
    BMAPrediction predict(const Eigen::VectorXd& y,
                          KernelBuilder kernel_builder) const;

    int totalModels() const
    {
        return static_cast<int>(weights_.size());
    }

    /** @brief Access posterior weights (for testing parallel correctness). */
    const std::vector<double>& getWeights() const
    {
        return weights_;
    }

private:
    void fitGrid(const Eigen::VectorXd& y,
                 const std::function<EigenMatrix(double, double)>& training,
                 int stride, bool use_tp, double tp_a, double tp_b);

    int noise_count_ = 0;

    // Posterior weights (normalized)
    std::vector<double> weights_;

    // Grid point parameters (flattened: [ls0_n0, ls0_n1, ..., ls1_n0, ...])
    std::vector<std::pair<double, double>> grid_params_;
};

}  // namespace gpr

#endif  // GPR_ML_BAYESIANMODELAVERAGING_H_
