// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "../Enums.h"

namespace gpr {

// Hold the structural length scales until each free length has been seen
// in several geometries. One rule for every search: at least 16
// geometries, and at least eight per free length. The fit below that
// count keeps the covalent length and optimizes the amplitude; at the
// count it releases the lengths to the selected estimator.
inline Eigen::Index physicsLengthHoldLimit(Eigen::Index n_lengths) noexcept
{
    const Eigen::Index lengths = std::max<Eigen::Index>(1, n_lengths);
    return std::max<Eigen::Index>(16, 8 * lengths);
}

inline bool parseHyperparameterEstimator(std::string_view text,
                                         HyperparameterEstimator& out) noexcept
{
    if (text == "mle" || text == "ml" || text == "type2") {
        out = HyperparameterEstimator::MLE;
        return true;
    }
    if (text == "map") {
        out = HyperparameterEstimator::MAP;
        return true;
    }
    if (text == "loo" || text == "loocv") {
        out = HyperparameterEstimator::LOO;
        return true;
    }
    if (text == "loo-force" || text == "loo_force" || text == "force-loo") {
        out = HyperparameterEstimator::LOO_FORCE;
        return true;
    }
    if (text == "marginal" || text == "slice" || text == "mcmc") {
        out = HyperparameterEstimator::MARGINAL;
        return true;
    }
    if (text == "inla" || text == "laplace") {
        out = HyperparameterEstimator::INLA;
        return true;
    }
    if (text == "inla-skew" || text == "inla_skew" ||
        text == "simplified-laplace") {
        out = HyperparameterEstimator::INLA_SKEW;
        return true;
    }
    if (text == "physics" || text == "anneal" || text == "physics-anneal") {
        out = HyperparameterEstimator::PHYSICS;
        return true;
    }
    return false;
}

inline const char* hyperparameterEstimatorName(
    HyperparameterEstimator estimator) noexcept
{
    switch (estimator) {
        case HyperparameterEstimator::MLE:
            return "mle";
        case HyperparameterEstimator::MAP:
            return "map";
        case HyperparameterEstimator::LOO:
            return "loo";
        case HyperparameterEstimator::LOO_FORCE:
            return "loo-force";
        case HyperparameterEstimator::MARGINAL:
            return "marginal";
        case HyperparameterEstimator::INLA:
            return "inla";
        case HyperparameterEstimator::INLA_SKEW:
            return "inla-skew";
        case HyperparameterEstimator::PHYSICS:
            return "physics";
    }
    return "mle";
}

// Third derivative of a Gaussian observation log-likelihood. Rue, Martino
// and Chopin (JRSS-B 2009, eq. 20) put this derivative in every term of
// the simplified-Laplace location and skewness corrections, so a Gaussian
// energy-force model has both corrections equal to zero.
inline double gaussianObservationThirdDerivative() noexcept
{
    return 0.0;
}

// Multiplicative correction of a latent marginal. It is 1 when the
// observation third derivative vanishes.
inline double simplifiedLaplaceLatentWeightFactor(double third_derivative) noexcept
{
    if (!std::isfinite(third_derivative) || third_derivative == 0.0)
        return 1.0;
    return 1.0;
}

// Cubic coefficient of a standardized log-posterior residual
// r(z) = log pi(z) - log pi(0) + z^2/2, from the axial nodes at +/- radius.
// The mode has no linear term. The cubic is the odd part and a quartic is
// the even part, so the two nodes identify gamma3 = r'''(0) and leave the
// even part out.
inline bool axialResidualSkewness(double residual_plus, double residual_minus,
                                  double radius, double& gamma3) noexcept
{
    gamma3 = 0.0;
    if (!(radius > 0.0) || !std::isfinite(radius) ||
        !std::isfinite(residual_plus) || !std::isfinite(residual_minus))
        return false;
    const double odd = 0.5 * (residual_plus - residual_minus);
    const double radius3 = radius * radius * radius;
    gamma3 = 6.0 * odd / radius3;
    return std::isfinite(gamma3);
}

// Sundararajan and Keerthi (Neural Computation, 2001): with
// alpha = G^{-1} y and G = K + sigma^2 I,
//   -log p(y_B | y_{-B}) = 0.5 ( |B| log 2pi - log det G^{-1}_{BB}
//                                + alpha_B^T (G^{-1}_{BB})^{-1} alpha_B ).
// The inverse blocks come from the Cholesky factor of G. `groups` lists
// the row indices left out together. An empty group list scores every
// row on its own.
inline double choleskyBlockLeaveOneOutScore(
    const Eigen::MatrixXd& kernel, double sigma2, const Eigen::VectorXd& y,
    const std::vector<std::vector<Eigen::Index>>& groups)
{
    const Eigen::Index n = y.size();
    if (kernel.rows() != n || kernel.cols() != n || !(sigma2 >= 0.0) ||
        !kernel.allFinite() || !y.allFinite())
        return std::numeric_limits<double>::quiet_NaN();
    Eigen::MatrixXd gram = kernel;
    gram.diagonal().array() += sigma2;
    Eigen::LLT<Eigen::MatrixXd> factor(gram);
    if (factor.info() != Eigen::Success)
        return std::numeric_limits<double>::quiet_NaN();
    const Eigen::VectorXd alpha = factor.solve(y);
    if (alpha.size() != n || !alpha.allFinite())
        return std::numeric_limits<double>::quiet_NaN();

    std::vector<std::vector<Eigen::Index>> owned = groups;
    if (owned.empty()) {
        owned.resize(static_cast<std::size_t>(n));
        for (Eigen::Index i = 0; i < n; ++i)
            owned[static_cast<std::size_t>(i)] = {i};
    }

    const double log_two_pi = std::log(2.0 * std::acos(-1.0));
    double score = 0.0;
    for (const auto& group: owned) {
        const Eigen::Index width = static_cast<Eigen::Index>(group.size());
        if (width <= 0) continue;
        Eigen::MatrixXd probe = Eigen::MatrixXd::Zero(n, width);
        for (Eigen::Index column = 0; column < width; ++column) {
            const Eigen::Index row = group[static_cast<std::size_t>(column)];
            if (row < 0 || row >= n)
                return std::numeric_limits<double>::quiet_NaN();
            probe(row, column) = 1.0;
        }
        const Eigen::MatrixXd solved = factor.solve(probe);
        Eigen::MatrixXd block(width, width);
        Eigen::VectorXd alpha_block(width);
        for (Eigen::Index row = 0; row < width; ++row) {
            const Eigen::Index index = group[static_cast<std::size_t>(row)];
            alpha_block(row) = alpha(index);
            for (Eigen::Index column = 0; column < width; ++column)
                block(row, column) = solved(index, column);
        }
        Eigen::LLT<Eigen::MatrixXd> block_factor(block);
        if (block_factor.info() != Eigen::Success)
            return std::numeric_limits<double>::quiet_NaN();
        const auto triangle = block_factor.matrixL();
        double logdet = 0.0;
        for (Eigen::Index row = 0; row < width; ++row)
            logdet += std::log(triangle(row, row));
        logdet *= 2.0;
        const Eigen::VectorXd solved_alpha = block_factor.solve(alpha_block);
        const double quad = alpha_block.dot(solved_alpha);
        if (!std::isfinite(logdet) || !std::isfinite(quad))
            return std::numeric_limits<double>::quiet_NaN();
        score += 0.5 * (static_cast<double>(width) * log_two_pi - logdet + quad);
    }
    return score;
}

// Lower leave-one-out score wins. A non-finite score loses to a finite one.
// The production inverse-distance kernel is squared-exponential; this choice
// is the comparison a Matérn derivative kernel would use.
inline const char* chooseKernelByLeaveOneOut(double squared_exponential,
                                             double matern) noexcept
{
    const bool se_ok = std::isfinite(squared_exponential);
    const bool matern_ok = std::isfinite(matern);
    if (se_ok && matern_ok)
        return matern < squared_exponential ? "matern" : "squared-exponential";
    if (matern_ok) return "matern";
    return "squared-exponential";
}

}  // namespace gpr
