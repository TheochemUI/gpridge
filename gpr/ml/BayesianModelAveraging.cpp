// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "BayesianModelAveraging.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>

#include "FactorizedLikelihood.h"
#include "gpr/linalg/SafeMath.h"
#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace gpr {

void BayesianModelAveraging::setGrid(double log_ls_min, double log_ls_max,
                                     int n_ls, double log_noise_min,
                                     double log_noise_max, int n_noise)
{
    if (n_ls < 2 || n_noise < 2 || !std::isfinite(log_ls_min) ||
        !std::isfinite(log_ls_max) || !std::isfinite(log_noise_min) ||
        !std::isfinite(log_noise_max) || log_ls_min > log_ls_max ||
        log_noise_min > log_noise_max) {
        throw std::invalid_argument("invalid model averaging grid");
    }
    log_ls_grid_.resize(n_ls);
    for (int i = 0; i < n_ls; ++i) {
        log_ls_grid_[i] =
            log_ls_min + (log_ls_max - log_ls_min) * i / (n_ls - 1);
    }

    log_noise_grid_.resize(n_noise);
    for (int i = 0; i < n_noise; ++i) {
        log_noise_grid_[i] =
            log_noise_min + (log_noise_max - log_noise_min) * i / (n_noise - 1);
    }

    weights_.clear();
    grid_params_.clear();
    for (double log_ls: log_ls_grid_) {
        for (double log_noise: log_noise_grid_) {
            grid_params_.emplace_back(log_ls, log_noise);
        }
    }
}

void BayesianModelAveraging::fit(const Eigen::VectorXd& y,
                                 KernelBuilder kernel_builder, bool use_tp,
                                 double tp_a, double tp_b)
{
    if (grid_params_.empty() || y.size() == 0 || !y.allFinite()) {
        throw std::invalid_argument(
            "model averaging needs a grid and finite targets");
    }
    weights_.clear();
    std::exception_ptr failure;
    std::vector<double> log_likelihoods(grid_params_.size());
    const auto n_params = static_cast<int>(grid_params_.size());

#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int idx = 0; idx < n_params; ++idx) {
        try {
            double log_ls = grid_params_[idx].first;
            double log_noise = grid_params_[idx].second;
            double ls = std::pow(10.0, log_ls);
            double noise_var = std::pow(10.0, log_noise);

            // A builder may set shared kernel state before it assembles
            // the matrices (runBMAGrid writes the length scale, sigma2 and
            // the distance scratch), so one grid point builds at a time.
            EigenMatrix K_XX;
            std::exception_ptr build_failure;
#ifdef USE_OPENMP
#pragma omp critical(gpr_model_averaging_builder)
#endif
            {
                try {
                    K_XX = std::get<0>(kernel_builder(ls, noise_var));
                } catch (...) {
                    build_failure = std::current_exception();
                }
            }
            if (build_failure) std::rethrow_exception(build_failure);

            if (K_XX.rows() != y.size() || K_XX.cols() != y.size() ||
                !K_XX.allFinite()) {
                throw std::invalid_argument(
                    "kernel matrix must match the finite targets");
            }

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
        } catch (...) {
#ifdef USE_OPENMP
#pragma omp critical(gpr_model_averaging_error)
#endif
            {
                if (!failure) failure = std::current_exception();
            }
        }
    }

    if (failure) std::rethrow_exception(failure);

    // Convert to posterior weights via shifted compensated sum
    double min_nlml = std::numeric_limits<double>::infinity();
    for (const double ll: log_likelihoods) {
        if (std::isfinite(ll) && ll < min_nlml) min_nlml = ll;
    }
    if (!std::isfinite(min_nlml)) {
        throw std::runtime_error(
            "model averaging produced no finite log marginal likelihood");
    }
    weights_.resize(grid_params_.size());
    for (size_t i = 0; i < weights_.size(); ++i) {
        // NLML: lower is better, so weight = exp(-NLML)
        weights_[i] = std::isfinite(log_likelihoods[i])
                          ? std::exp(-(log_likelihoods[i] - min_nlml))
                          : 0.0;
    }
    const double sum_w = gpr::safemath::sum2(weights_.data(), weights_.size());
    if (!std::isfinite(sum_w) || !(sum_w > 0.0)) {
        throw std::runtime_error(
            "model averaging posterior weights failed to normalize");
    }
    for (auto& w: weights_) {
        w /= sum_w;
    }
}

BMAPrediction BayesianModelAveraging::predict(
    const Eigen::VectorXd& y, KernelBuilder kernel_builder) const
{
    if (weights_.empty() || weights_.size() != grid_params_.size() ||
        y.size() == 0 || !y.allFinite()) {
        throw std::invalid_argument(
            "model averaging needs a successful fit and finite targets");
    }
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

        if (K_XX.rows() != y.size() || K_XX.cols() != y.size() ||
            K_cross.cols() != y.size() || k_diag.size() != K_cross.rows() ||
            !K_XX.allFinite() || !K_cross.allFinite() || !k_diag.allFinite()) {
            throw std::invalid_argument(
                "invalid model averaging prediction covariance");
        }

        // Add noise to K_XX
        K_XX.diagonal().array() += noise_var;

        // Cholesky solve for prediction
        Eigen::LLT<EigenMatrix> llt(K_XX);
        Eigen::VectorXd alpha = llt.solve(y);

        // Mean: K_cross * alpha
        Eigen::VectorXd mu = K_cross * alpha;

        // Variance: k_diag - diag(K_cross * K_XX^{-1} * K_cross^T)
        EigenMatrix V = llt.solve(K_cross.transpose());
        Eigen::VectorXd var =
            k_diag -
            (K_cross.array() * V.transpose().array()).rowwise().sum().matrix();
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
