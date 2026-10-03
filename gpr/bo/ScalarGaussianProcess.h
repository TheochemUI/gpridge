// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file ScalarGaussianProcess.h
 * @brief Scalar GP on a parameter vector, for a caller-supplied kernel.
 *
 * This is not the joint energy-force model. Observations are pairs
 * (parameter vector, scalar loss). The kernel owns the distance and the
 * radial shape. The covariance is factorized with gpr::linalg.
 */

#ifndef GPR_BO_SCALAR_GAUSSIAN_PROCESS_H_
#define GPR_BO_SCALAR_GAUSSIAN_PROCESS_H_

#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "gpr/linalg/Backend.h"

namespace gpr {
namespace bo {

/// Kernel::covariance(left, right) is the prior covariance of two rows.
template <typename Kernel>
class ScalarGaussianProcess {
public:
    explicit ScalarGaussianProcess(Kernel kernel) : kernel_(std::move(kernel))
    {
    }

    void setNoiseVariance(double noise_variance)
    {
        if (!(noise_variance >= 0.0) || !std::isfinite(noise_variance)) {
            throw std::invalid_argument("noise variance must be non-negative");
        }
        noise_variance_ = noise_variance;
        fitted_ = false;
    }

    /// Rows of x are observation vectors. y has one scalar per row.
    void setObservations(const Eigen::MatrixXd& x, const Eigen::VectorXd& y)
    {
        if (x.rows() != y.size()) {
            throw std::invalid_argument("observation rows and y differ");
        }
        if (x.rows() == 0 || x.cols() == 0) {
            throw std::invalid_argument("observations are empty");
        }
        x_ = x;
        y_ = y;
        fitted_ = false;
    }

    [[nodiscard]] bool fitted() const noexcept
    {
        return fitted_;
    }

    [[nodiscard]] Eigen::Index observationCount() const
    {
        return x_.rows();
    }

    /// Factor K = k(X, X) + noise I. Increases the noise if needed.
    bool fit()
    {
        fitted_ = false;
        const Eigen::Index n = x_.rows();
        if (n == 0) return false;
        double noise = noise_variance_;
        EigenMatrix kernel(n, n);
        for (int attempt = 0; attempt < 8; ++attempt) {
            fillKernel(kernel, noise);
            if (gpr::linalg::cholesky(kernel, factor_)) {
                alpha_ = gpr::linalg::back_solve(
                    factor_, gpr::linalg::forward_solve(factor_, y_));
                fitted_ = true;
                return true;
            }
            noise = noise > 0.0 ? noise * 10.0 : 1e-12;
        }
        return false;
    }

    void predict(const Eigen::VectorXd& query, double& mean,
                 double& standard_deviation) const
    {
        Eigen::MatrixXd queries(1, query.size());
        queries.row(0) = query.transpose();
        Eigen::VectorXd means;
        Eigen::VectorXd deviations;
        predict(queries, means, deviations);
        mean = means[0];
        standard_deviation = deviations[0];
    }

    /// Each row of queries is one parameter vector.
    void predict(const Eigen::Ref<const Eigen::MatrixXd>& queries,
                 Eigen::VectorXd& mean,
                 Eigen::VectorXd& standard_deviation) const
    {
        if (!fitted_) {
            throw std::logic_error("scalar GP is not fitted");
        }
        if (queries.cols() != x_.cols()) {
            throw std::invalid_argument("query dimension differs");
        }
        const Eigen::Index n = x_.rows();
        const Eigen::Index m = queries.rows();
        EigenMatrix cross(n, m);
        for (Eigen::Index j = 0; j < m; ++j) {
            for (Eigen::Index i = 0; i < n; ++i) {
                cross(i, j) = covariance(x_.row(i), queries.row(j));
            }
        }
        mean = cross.transpose() * alpha_;
        const Eigen::VectorXd explained =
            gpr::linalg::forward_solve_mat_colwise_squared_norm(factor_, cross);
        standard_deviation.resize(m);
        for (Eigen::Index j = 0; j < m; ++j) {
            const double prior = covariance(queries.row(j), queries.row(j));
            const double variance = prior - explained[j];
            standard_deviation[j] = std::sqrt(std::max(0.0, variance));
        }
    }

private:
    template <typename Left, typename Right>
    double covariance(const Left& left, const Right& right) const
    {
        return kernel_.covariance(left, right);
    }

    void fillKernel(EigenMatrix& kernel, double noise) const
    {
        const Eigen::Index n = x_.rows();
        for (Eigen::Index j = 0; j < n; ++j) {
            for (Eigen::Index i = j; i < n; ++i) {
                const double value = covariance(x_.row(i), x_.row(j));
                kernel(i, j) = value;
                kernel(j, i) = value;
            }
            kernel(j, j) += noise;
        }
    }

    Kernel kernel_;
    double noise_variance_ = 1e-8;
    Eigen::MatrixXd x_;
    Eigen::VectorXd y_;
    EigenMatrix factor_;
    Eigen::VectorXd alpha_;
    bool fitted_ = false;
};

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_SCALAR_GAUSSIAN_PROCESS_H_
