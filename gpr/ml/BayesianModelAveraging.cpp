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
    if (n_ls > std::numeric_limits<int>::max() / n_noise)
        throw std::length_error("model averaging grid exceeds the model count");

    std::vector<double> noise(n_noise);
    for (int j = 0; j < n_noise; ++j) {
        const double log_noise =
            log_noise_min + (log_noise_max - log_noise_min) * j / (n_noise - 1);
        noise[j] = std::pow(10.0, log_noise);
    }
    std::vector<std::pair<double, double>> grid;
    grid.reserve(n_ls * n_noise);
    for (int i = 0; i < n_ls; ++i) {
        const double log_ls =
            log_ls_min + (log_ls_max - log_ls_min) * i / (n_ls - 1);
        const double ls = std::pow(10.0, log_ls);
        for (const double variance: noise)
            grid.emplace_back(ls, variance);
    }
    weights_.clear();
    grid_params_ = std::move(grid);
    noise_count_ = n_noise;
}

void BayesianModelAveraging::fit(const Eigen::VectorXd& y,
                                 KernelBuilder kernel_builder, bool use_tp,
                                 double tp_a, double tp_b)
{
    // A general builder may change the training kernel with the noise.
    fitGrid(
        y,
        [&](double ls, double noise) -> EigenMatrix {
            return std::get<0>(kernel_builder(ls, noise));
        },
        1, use_tp, tp_a, tp_b);
}

void BayesianModelAveraging::fitNoiseSweep(
    const Eigen::VectorXd& y, std::function<EigenMatrix(double)> training,
    bool use_tp, double tp_a, double tp_b)
{
    fitGrid(
        y, [&](double ls, double) { return training(ls); }, noise_count_,
        use_tp, tp_a, tp_b);
}

void BayesianModelAveraging::fitGrid(
    const Eigen::VectorXd& y,
    const std::function<EigenMatrix(double, double)>& training, int stride,
    bool use_tp, double tp_a, double tp_b)
{
    weights_.clear();
    if (grid_params_.empty() || y.size() == 0 || !y.allFinite()) {
        throw std::invalid_argument(
            "model averaging needs a grid and finite targets");
    }
    std::vector<double> log_likelihoods(grid_params_.size());
    const int count = static_cast<int>(grid_params_.size()) / stride;
    int width = 1;
#ifdef USE_OPENMP
    width = std::min(count, omp_get_max_threads());
#endif
    // Builders may enter MPI collectives and mutate shared kernel state.
    // Assemble on the calling thread in grid order. Only independent
    // eigensolves and likelihoods run in parallel, one matrix per worker.
    std::vector<EigenMatrix> matrices(width);
    std::vector<std::exception_ptr> errors(width);
    for (int base = 0; base < count;) {
        const int batch = std::min(width, count - base);
        for (int slot = 0; slot < batch; ++slot) {
            const auto [ls, noise] = grid_params_[(base + slot) * stride];
            auto& matrix = matrices[slot];
            matrix = training(ls, noise);
            if (matrix.rows() != y.size() || matrix.cols() != y.size() ||
                !matrix.allFinite()) {
                throw std::invalid_argument(
                    "kernel matrix must match the finite targets");
            }
        }
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(batch) if (batch > 1)
#endif
        for (int slot = 0; slot < batch; ++slot) {
            try {
                Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(
                    matrices[slot]);
                if (solver.info() != Eigen::Success)
                    throw std::runtime_error(
                        "model averaging eigensolve failed");
                FactorizedLikelihood fl;
                fl.setEigendecomposition(solver.eigenvalues(),
                                         solver.eigenvectors(), y);
                const int start = (base + slot) * stride;
                for (int i = start; i < start + stride; ++i) {
                    const double noise = grid_params_[i].second;
                    log_likelihoods[i] = use_tp
                                             ? fl.evaluateTP(noise, tp_a, tp_b)
                                             : fl.evaluateGP(noise);
                }
            } catch (...) {
                errors[slot] = std::current_exception();
            }
        }
        for (int i = 0; i < batch; ++i)
            if (errors[i]) std::rethrow_exception(errors[i]);
        base += batch;
    }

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
        weights_[i] =
            std::isfinite(log_likelihoods[i])
                ? rgsafemath_exp_scalar(-(log_likelihoods[i] - min_nlml))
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

        const auto [ls, noise_var] = grid_params_[idx];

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
        if (llt.info() != Eigen::Success)
            throw std::runtime_error("model averaging Cholesky solve failed");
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
