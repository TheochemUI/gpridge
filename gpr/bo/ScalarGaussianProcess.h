// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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
#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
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
        observation_noise_variances_.resize(0);
        fitted_ = false;
    }

    void setObservationNoiseVariances(const Eigen::VectorXd& noise_variances)
    {
        for (Eigen::Index i = 0; i < noise_variances.size(); ++i) {
            if (!(noise_variances[i] >= 0.0) ||
                !std::isfinite(noise_variances[i])) {
                throw std::invalid_argument(
                    "observation noise variance must be non-negative");
            }
        }
        observation_noise_variances_ = noise_variances;
        noise_variance_ = 0.0;
        fitted_ = false;
    }

    /// Off by default, so the prior mean is zero. When on, fit() profiles a
    /// constant mean by generalized least squares and predict() adds its
    /// uncertainty to the variance.
    void setUsePriorMean(bool enabled)
    {
        use_prior_mean_ = enabled;
        fitted_ = false;
    }

    void setConditionNumberLimit(double limit)
    {
        if (limit != 0.0 && (!(limit > 1.0) || !std::isfinite(limit))) {
            throw std::invalid_argument(
                "condition number limit must exceed one");
        }
        condition_number_limit_ = limit;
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

    /// @brief Shared noise variance. Zero while per-row variances are set.
    [[nodiscard]] double noiseVariance() const noexcept
    {
        return noise_variance_;
    }

    /// @brief Per-row noise variances. Empty while one variance is shared.
    [[nodiscard]] const Eigen::VectorXd& observationNoiseVariances()
        const noexcept
    {
        return observation_noise_variances_;
    }

    [[nodiscard]] Eigen::Index observationCount() const
    {
        return x_.rows();
    }

    /// Factor K = k(X, X) + diag(noise) plus the minimum conditioning nugget.
    bool fit()
    {
        fitted_ = false;
        const Eigen::Index n = x_.rows();
        if (n == 0) return false;
        if (observation_noise_variances_.size() != 0 &&
            observation_noise_variances_.size() != n) {
            throw std::invalid_argument(
                "observation noise count differs from observations");
        }
        EigenMatrix kernel(n, n);
        fillKernel(kernel);

        Eigen::SelfAdjointEigenSolver<EigenMatrix> eigenvalues(
            kernel, Eigen::EigenvaluesOnly);
        if (eigenvalues.info() != Eigen::Success) return false;
        const double smallest = eigenvalues.eigenvalues()[0];
        const double largest = eigenvalues.eigenvalues()[n - 1];
        const double epsilon = std::numeric_limits<double>::epsilon();
        const double limit =
            condition_number_limit_ > 0.0
                ? condition_number_limit_
                : std::pow(static_cast<double>(n) * epsilon, -2.0 / 3.0);
        effective_nugget_ =
            std::max(0.0, (largest - limit * smallest) / (limit - 1.0));
        kernel.diagonal().array() += effective_nugget_;
        condition_number_ = (largest + effective_nugget_) /
                            std::max(smallest + effective_nugget_,
                                     std::numeric_limits<double>::min());
        if (!gpr::linalg::cholesky(kernel, factor_)) return false;

        if (use_prior_mean_) {
            const Eigen::VectorXd ones = Eigen::VectorXd::Ones(n);
            precision_ones_ = gpr::linalg::back_solve(
                factor_, gpr::linalg::forward_solve(factor_, ones));
            mean_precision_ = ones.dot(precision_ones_);
            if (!(mean_precision_ > 0.0) || !std::isfinite(mean_precision_)) {
                return false;
            }
            prior_mean_ = precision_ones_.dot(y_) / mean_precision_;
        } else {
            precision_ones_.resize(0);
            mean_precision_ = 0.0;
            prior_mean_ = 0.0;
        }
        alpha_ = gpr::linalg::back_solve(
            factor_,
            gpr::linalg::forward_solve(
                factor_, y_ - Eigen::VectorXd::Constant(n, prior_mean_)));
        fitted_ = true;
        return true;
    }

    /**
     * @brief Store the rows with one noise variance each, then factor.
     *
     * Row i of x is observed with variance noise_variances[i], which is
     * added to entry (i, i) of the covariance. The rows may differ, as
     * they do for Monte Carlo averages of different lengths.
     */
    bool fit(const Eigen::MatrixXd& x, const Eigen::VectorXd& y,
             const Eigen::VectorXd& noise_variances)
    {
        if (noise_variances.size() != y.size()) {
            throw std::invalid_argument(
                "observation noise count differs from observations");
        }
        setObservations(x, y);
        setObservationNoiseVariances(noise_variances);
        return fit();
    }

    /// @brief Store the rows with one shared noise variance, then factor.
    bool fit(const Eigen::MatrixXd& x, const Eigen::VectorXd& y,
             double noise_variance)
    {
        setObservations(x, y);
        setNoiseVariance(noise_variance);
        return fit();
    }

    [[nodiscard]] double priorMean() const noexcept
    {
        return prior_mean_;
    }

    [[nodiscard]] double conditionNumber() const noexcept
    {
        return condition_number_;
    }

    [[nodiscard]] double effectiveNugget() const noexcept
    {
        return effective_nugget_;
    }

    /// @brief Latent mean and standard deviation at one parameter vector.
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

    /**
     * @brief Predict a new noisy observation at each query row.
     *
     * The mean is the latent mean. The variance is the latent variance
     * plus query_noise_variances, one entry per row or a single entry for
     * every row. Pass noiseVariance() to predict a replicate of a run
     * observed with the shared variance.
     */
    void predictObservation(const Eigen::Ref<const Eigen::MatrixXd>& queries,
                            const Eigen::VectorXd& query_noise_variances,
                            Eigen::VectorXd& mean,
                            Eigen::VectorXd& standard_deviation) const
    {
        const Eigen::Index m = queries.rows();
        if (query_noise_variances.size() != 1 &&
            query_noise_variances.size() != m) {
            throw std::invalid_argument("query noise count differs");
        }
        for (Eigen::Index j = 0; j < query_noise_variances.size(); ++j) {
            if (!(query_noise_variances[j] >= 0.0) ||
                !std::isfinite(query_noise_variances[j])) {
                throw std::invalid_argument(
                    "query noise variance must be non-negative");
            }
        }
        predict(queries, mean, standard_deviation);
        for (Eigen::Index j = 0; j < m; ++j) {
            const double noise = query_noise_variances.size() == 1
                                     ? query_noise_variances[0]
                                     : query_noise_variances[j];
            standard_deviation[j] = std::sqrt(
                standard_deviation[j] * standard_deviation[j] + noise);
        }
    }

    /**
     * @brief Predict the latent function at each query row.
     *
     * standard_deviation is that of the noise-free function: no
     * observation noise is added, so it tends to zero at a row observed
     * without noise. predictObservation() adds the noise of a new run.
     */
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
        mean = Eigen::VectorXd::Constant(m, prior_mean_) +
               cross.transpose() * alpha_;
        const Eigen::VectorXd explained =
            gpr::linalg::forward_solve_mat_colwise_squared_norm(factor_, cross);
        standard_deviation.resize(m);
        for (Eigen::Index j = 0; j < m; ++j) {
            const double prior = covariance(queries.row(j), queries.row(j));
            double variance = prior - explained[j];
            if (use_prior_mean_) {
                const double mean_residual =
                    1.0 - precision_ones_.dot(cross.col(j));
                variance += mean_residual * mean_residual / mean_precision_;
            }
            standard_deviation[j] = std::sqrt(std::max(0.0, variance));
        }
    }

private:
    template <typename Left, typename Right>
    double covariance(const Left& left, const Right& right) const
    {
        return kernel_.covariance(left, right);
    }

    void fillKernel(EigenMatrix& kernel) const
    {
        const Eigen::Index n = x_.rows();
        for (Eigen::Index j = 0; j < n; ++j) {
            for (Eigen::Index i = j; i < n; ++i) {
                const double value = covariance(x_.row(i), x_.row(j));
                kernel(i, j) = value;
                kernel(j, i) = value;
            }
            kernel(j, j) += observation_noise_variances_.size() == n
                                ? observation_noise_variances_[j]
                                : noise_variance_;
        }
    }

    Kernel kernel_;
    double noise_variance_ = 1e-8;
    Eigen::VectorXd observation_noise_variances_;
    Eigen::MatrixXd x_;
    Eigen::VectorXd y_;
    EigenMatrix factor_;
    Eigen::VectorXd alpha_;
    Eigen::VectorXd precision_ones_;
    double mean_precision_ = 0.0;
    double prior_mean_ = 0.0;
    double condition_number_limit_ = 0.0;
    double condition_number_ = 0.0;
    double effective_nugget_ = 0.0;
    bool use_prior_mean_ = false;
    bool fitted_ = false;
};

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_SCALAR_GAUSSIAN_PROCESS_H_
