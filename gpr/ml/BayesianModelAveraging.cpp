// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "BayesianModelAveraging.h"
#include "FactorizedLikelihood.h"

#include <algorithm>
#include <cmath>
#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace gpr {

void BayesianModelAveraging::setGrid(double log_ls_min, double log_ls_max,
                                      int n_ls, double log_noise_min,
                                      double log_noise_max, int n_noise)
{
    log_ls_grid_.resize(n_ls);
    for (int i = 0; i < n_ls; ++i) {
        log_ls_grid_[i] = log_ls_min + (log_ls_max - log_ls_min) * i / (n_ls - 1);
    }

    log_noise_grid_.resize(n_noise);
    for (int i = 0; i < n_noise; ++i) {
        log_noise_grid_[i] =
            log_noise_min + (log_noise_max - log_noise_min) * i / (n_noise - 1);
    }

    grid_params_.clear();
    for (double log_ls : log_ls_grid_) {
        for (double log_noise : log_noise_grid_) {
            grid_params_.emplace_back(log_ls, log_noise);
        }
    }
}

void BayesianModelAveraging::fit(const Eigen::VectorXd& y,
                                  KernelBuilder kernel_builder, bool use_tp,
                                  double tp_a, double tp_b)
{
    std::vector<double> log_likelihoods(grid_params_.size());
    const auto n_params = static_cast<int>(grid_params_.size());

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int idx = 0; idx < n_params; ++idx) {
        double log_ls = grid_params_[idx].first;
        double log_noise = grid_params_[idx].second;
        double ls = std::pow(10.0, log_ls);
        double noise_var = std::pow(10.0, log_noise);

        auto [K_XX, K_cross, k_diag] = kernel_builder(ls, noise_var);

        // Eigendecompose
        Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K_XX);
        Eigen::VectorXd D = solver.eigenvalues();
        EigenMatrix U = solver.eigenvectors();

        FactorizedLikelihood fl;
        fl.setEigendecomposition(D, U, y);

        if (use_tp) {
            log_likelihoods[idx] = fl.evaluateTP(noise_var, tp_a, tp_b);
        } else {
            log_likelihoods[idx] = fl.evaluateGP(noise_var);
        }
    }

    // Convert to posterior weights via log-sum-exp
    double max_ll = *std::min_element(log_likelihoods.begin(),
                                      log_likelihoods.end());
    weights_.resize(grid_params_.size());
    double sum_w = 0.0;
    for (size_t i = 0; i < weights_.size(); ++i) {
        // NLML: lower is better, so weight = exp(-NLML)
        weights_[i] = std::exp(-(log_likelihoods[i] - max_ll));
        sum_w += weights_[i];
    }
    for (auto& w : weights_) {
        w /= sum_w;
    }
}

BMAPrediction BayesianModelAveraging::predict(const Eigen::VectorXd& y,
                                               KernelBuilder kernel_builder) const
{
    BMAPrediction result;
    bool first = true;

    Eigen::VectorXd weighted_mean;
    Eigen::VectorXd weighted_sq;  // E[mu^2 + var]

    for (size_t idx = 0; idx < grid_params_.size(); ++idx) {
        if (weights_[idx] < 1e-15) continue;  // skip negligible weights

        double log_ls = grid_params_[idx].first;
        double log_noise = grid_params_[idx].second;
        double ls = std::pow(10.0, log_ls);
        double noise_var = std::pow(10.0, log_noise);

        auto [K_XX, K_cross, k_diag] = kernel_builder(ls, noise_var);

        // Add noise to K_XX
        K_XX.diagonal().array() += noise_var;

        // Cholesky solve for prediction
        Eigen::LLT<EigenMatrix> llt(K_XX);
        Eigen::VectorXd alpha = llt.solve(y);

        // Mean: K_cross * alpha
        Eigen::VectorXd mu = K_cross * alpha;

        // Variance: k_diag - diag(K_cross * K_XX^{-1} * K_cross^T)
        EigenMatrix V = llt.solve(K_cross.transpose());
        Eigen::VectorXd var = k_diag - (K_cross.array() * V.transpose().array())
                                            .rowwise()
                                            .sum()
                                            .matrix();
        var = var.cwiseMax(0.0);  // numerical floor

        if (first) {
            weighted_mean = weights_[idx] * mu;
            weighted_sq = weights_[idx] * (var + mu.array().square().matrix());
            first = false;
        } else {
            weighted_mean += weights_[idx] * mu;
            weighted_sq += weights_[idx] * (var + mu.array().square().matrix());
        }
    }

    result.mean = weighted_mean;
    // BMA variance: E[var + mu^2] - E[mu]^2
    result.variance = weighted_sq - weighted_mean.array().square().matrix();
    result.variance = result.variance.cwiseMax(0.0);
    result.n_models = static_cast<int>(grid_params_.size());

    return result;
}

}  // namespace gpr
