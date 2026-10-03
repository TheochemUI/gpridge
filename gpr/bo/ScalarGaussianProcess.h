// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file ScalarGaussianProcess.h
 * @brief Scalar ARD squared-exponential GP on a Euclidean parameter vector.
 *
 * This is not the joint energy-force model. Observations are pairs
 * (parameter vector, scalar loss). The covariance is factorized with
 * gpr::linalg.
 */

#ifndef GPR_BO_SCALAR_GAUSSIAN_PROCESS_H_
#define GPR_BO_SCALAR_GAUSSIAN_PROCESS_H_

#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>

#include "gpr/linalg/Backend.h"

namespace gpr {
namespace bo {

class ScalarGaussianProcess {
public:
    void setLengthScales(const Eigen::VectorXd& length_scales)
    {
        if (length_scales.size() == 0) {
            throw std::invalid_argument("length scales are empty");
        }
        for (Eigen::Index i = 0; i < length_scales.size(); ++i) {
            if (!(length_scales[i] > 0.0) || !std::isfinite(length_scales[i])) {
                throw std::invalid_argument("length scale must be positive");
            }
        }
        length_scales_ = length_scales;
        fitted_ = false;
    }

    void setSignalVariance(double signal_variance)
    {
        if (!(signal_variance > 0.0) || !std::isfinite(signal_variance)) {
            throw std::invalid_argument("signal variance must be positive");
        }
        signal_variance_ = signal_variance;
        fitted_ = false;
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
        if (length_scales_.size() == 1 && x.cols() != 1) {
            length_scales_ =
                Eigen::VectorXd::Constant(x.cols(), length_scales_[0]);
        }
        if (length_scales_.size() != x.cols()) {
            throw std::invalid_argument("length scales do not match x");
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
            const double variance = signal_variance_ - explained[j];
            standard_deviation[j] = std::sqrt(std::max(0.0, variance));
        }
    }

private:
    template <typename Left, typename Right>
    double covariance(const Left& left, const Right& right) const
    {
        double radius = 0.0;
        for (Eigen::Index dim = 0; dim < x_.cols(); ++dim) {
            const double scaled =
                (left.coeff(dim) - right.coeff(dim)) / length_scales_[dim];
            radius += scaled * scaled;
        }
        return signal_variance_ * std::exp(-0.5 * radius);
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

    Eigen::VectorXd length_scales_ = Eigen::VectorXd::Constant(1, 1.0);
    double signal_variance_ = 1.0;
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
