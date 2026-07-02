// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file RandomFourierFeatures.h
 * @brief Random Fourier Features approximation for the squared exponential
 * kernel.
 *
 * Approximates the SE kernel via random feature expansion:
 *   K(x,y) ~ phi(x)^T phi(y)
 * where phi(x) = sqrt(2/D) * [cos(w_1^T x + b_1), ..., cos(w_D^T x + b_D)]
 * with w_i ~ N(0, 1/l^2) and b_i ~ Uniform(0, 2*pi).
 *
 * Ported from ChemGP (Rust) rff.rs.
 */

#ifndef GPR_ML_RANDOMFOURIERFEATURES_H_
#define GPR_ML_RANDOMFOURIERFEATURES_H_

#include <Eigen/Dense>

#include "../../backend/Macros.h"

namespace gpr {

/**
 * @brief Random Fourier Features for SE kernel approximation.
 *
 * The random weights W (n_features x input_dim) and biases b (n_features)
 * are generated once from a seeded PRNG. The feature map is:
 *   phi(x)_i = sqrt(2/D) * cos(w_i^T x + b_i)
 *
 * The approximate kernel is Phi * Phi^T where Phi has rows phi(x_j)^T.
 */
class RandomFourierFeatures {
public:
    /**
     * @brief Construct and initialize RFF weights from a seeded RNG.
     *
     * @param n_features Number of random features D
     * @param lengthscale Kernel lengthscale l (w_i ~ N(0, 1/l^2))
     * @param input_dim Dimensionality of input vectors
     * @param seed RNG seed for reproducibility
     */
    RandomFourierFeatures(int n_features, double lengthscale, int input_dim,
                          int seed = 42);

    /**
     * @brief Change the lengthscale and regenerate random weights.
     *
     * The same seed is reused so the random structure is preserved
     * (only the scale changes).
     */
    void setLengthscale(double l);

    /**
     * @brief Compute the feature vector phi(x) for a single input.
     *
     * @param x Input vector of dimension input_dim
     * @return Feature vector of dimension n_features
     */
    Eigen::VectorXd transform(const Eigen::VectorXd& x) const;

    /**
     * @brief Compute feature vectors for all rows of X.
     *
     * @param X Input matrix (n_samples x input_dim)
     * @return Feature matrix Phi (n_samples x n_features)
     */
    EigenMatrix transformBatch(const EigenMatrix& X) const;

    /**
     * @brief Approximate the kernel matrix K ~ Phi * Phi^T.
     *
     * @param X Input matrix (n_samples x input_dim)
     * @return Approximate kernel matrix (n_samples x n_samples)
     */
    EigenMatrix approximateKernel(const EigenMatrix& X) const;

    int nFeatures() const
    {
        return n_features_;
    }
    int inputDim() const
    {
        return input_dim_;
    }
    double lengthscale() const
    {
        return lengthscale_;
    }

private:
    void generateWeights();

    int n_features_;
    double lengthscale_;
    int input_dim_;
    int seed_;

    EigenMatrix W_;        // (n_features x input_dim)
    Eigen::VectorXd b_;    // (n_features)
    double scale_factor_;  // sqrt(2 / n_features)
};

}  // namespace gpr

#endif  // GPR_ML_RANDOMFOURIERFEATURES_H_
