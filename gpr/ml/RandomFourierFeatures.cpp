// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "RandomFourierFeatures.h"

#include <cmath>
#include <random>

namespace gpr {

RandomFourierFeatures::RandomFourierFeatures(int n_features, double lengthscale,
                                             int input_dim, int seed)
    : n_features_(n_features),
      lengthscale_(lengthscale),
      input_dim_(input_dim),
      seed_(seed),
      W_(n_features, input_dim),
      b_(n_features),
      scale_factor_(std::sqrt(2.0 / n_features))
{
    generateWeights();
}

void RandomFourierFeatures::setLengthscale(double l)
{
    lengthscale_ = l;
    generateWeights();
}

void RandomFourierFeatures::generateWeights()
{
    std::mt19937 rng(static_cast<unsigned>(seed_));

    // w_i ~ N(0, 1/l^2), i.e. standard normal scaled by 1/l
    std::normal_distribution<double> normal(0.0, 1.0 / lengthscale_);
    for (int i = 0; i < n_features_; ++i) {
        for (int j = 0; j < input_dim_; ++j) {
            W_(i, j) = normal(rng);
        }
    }

    // b_i ~ Uniform(0, 2*pi)
    std::uniform_real_distribution<double> uniform(0.0, 2.0 * M_PI);
    for (int i = 0; i < n_features_; ++i) {
        b_(i) = uniform(rng);
    }
}

Eigen::VectorXd RandomFourierFeatures::transform(const Eigen::VectorXd& x) const
{
    // phi(x)_i = sqrt(2/D) * cos(w_i^T x + b_i)
    Eigen::VectorXd u = W_ * x + b_;
    return scale_factor_ * u.array().cos().matrix();
}

EigenMatrix RandomFourierFeatures::transformBatch(const EigenMatrix& X) const
{
    const int n = static_cast<int>(X.rows());
    // U = X * W^T + ones * b^T, shape (n x n_features)
    EigenMatrix U = X * W_.transpose();
    U.rowwise() += b_.transpose();
    // Phi = sqrt(2/D) * cos(U)
    return scale_factor_ * U.array().cos().matrix();
}

EigenMatrix RandomFourierFeatures::approximateKernel(const EigenMatrix& X) const
{
    EigenMatrix Phi = transformBatch(X);
    return Phi * Phi.transpose();
}

}  // namespace gpr
