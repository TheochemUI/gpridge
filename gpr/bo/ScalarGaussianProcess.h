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
 *
 * The prior mean is zero unless a basis is set. With basis functions
 * phi(x) the mean is m(x) = phi(x)^T beta, and beta is fitted by
 * generalized least squares together with the GP: Rasmussen and Williams
 * (2006), section 2.7, in the limit of a vague prior on beta.
 */

#ifndef GPR_BO_SCALAR_GAUSSIAN_PROCESS_H_
#define GPR_BO_SCALAR_GAUSSIAN_PROCESS_H_

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

#include "gpr/linalg/Backend.h"
#ifdef GPR_LINALG_SCALAPACK
#include "gpr/linalg/DistributedState.h"
#endif

namespace gpr {
namespace bo {

/// @brief Basis functions phi(x) of the parametric mean. The returned vector
/// has the same length at every x.
using MeanBasis =
    std::function<Eigen::VectorXd(const Eigen::Ref<const Eigen::VectorXd>&)>;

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
    /// uncertainty to the variance. It is setMeanBasis() with phi(x) = 1.
    void setUsePriorMean(bool enabled)
    {
        if (enabled) {
            setMeanBasis(
                [](const Eigen::Ref<const Eigen::VectorXd>&)
                    -> Eigen::VectorXd { return Eigen::VectorXd::Ones(1); });
        } else {
            setMeanBasis(MeanBasis{});
        }
    }

    /**
     * @brief Set the basis of the mean m(x) = phi(x)^T beta.
     *
     * fit() estimates beta by generalized least squares,
     * beta = (H^T K^-1 H)^-1 H^T K^-1 y with row i of H equal to
     * phi(x_i)^T, and conditions the GP on y - H beta. predict() adds
     * the term R^T (H^T K^-1 H)^-1 R, R = phi(x*) - H^T K^-1 k*, that
     * carries the uncertainty of beta into the variance. An empty
     * function restores the zero mean.
     */
    void setMeanBasis(MeanBasis basis)
    {
        mean_basis_ = std::move(basis);
        fitted_ = false;
    }

    /// @brief True when a mean basis is set.
    [[nodiscard]] bool hasMeanBasis() const noexcept
    {
        return static_cast<bool>(mean_basis_);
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
        if (!x_.allFinite() || !y_.allFinite()) {
            throw std::invalid_argument("observations are not finite");
        }
        if (observation_noise_variances_.size() != 0 &&
            observation_noise_variances_.size() != n) {
            throw std::invalid_argument(
                "observation noise count differs from observations");
        }
        EigenMatrix kernel(n, n);
        fillKernel(kernel);
        if (!kernel.allFinite()) return false;

        Eigen::SelfAdjointEigenSolver<EigenMatrix> eigenvalues(
            kernel, Eigen::EigenvaluesOnly);
        if (eigenvalues.info() != Eigen::Success) return false;
        const double smallest = eigenvalues.eigenvalues()[0];
        const double largest = eigenvalues.eigenvalues()[n - 1];
        if (!std::isfinite(smallest) || !std::isfinite(largest)) return false;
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
#ifdef GPR_LINALG_SCALAPACK
        if (factor_.size() == 0) {
            auto& st = gpr::linalg::DistributedState::instance();
            const int n_mat = static_cast<int>(kernel.rows());
            factor_ =
                st.gather(st.cached_L(), st.cached_L_desc(), n_mat, n_mat);
            factor_.triangularView<Eigen::StrictlyUpper>().setZero();
        }
#endif

        Eigen::VectorXd residual = y_;
        if (mean_basis_) {
            basis_ = basisRows(x_);
            const Eigen::Index count = basis_.cols();
            precision_basis_.resize(n, count);
            for (Eigen::Index j = 0; j < count; ++j) {
                const Eigen::VectorXd column = basis_.col(j);
                precision_basis_.col(j) = gpr::linalg::back_solve(
                    factor_, gpr::linalg::forward_solve(factor_, column));
            }
            Eigen::MatrixXd information(count, count);
            Eigen::VectorXd moment(count);
            for (Eigen::Index j = 0; j < count; ++j) {
                for (Eigen::Index k = 0; k <= j; ++k) {
                    const double value =
                        basis_.col(j).dot(precision_basis_.col(k));
                    information(j, k) = value;
                    information(k, j) = value;
                }
                moment[j] = precision_basis_.col(j).dot(y_);
            }
            const Eigen::LLT<Eigen::MatrixXd> information_factor(information);
            if (information_factor.info() != Eigen::Success) return false;
            mean_covariance_ = information_factor.solve(
                Eigen::MatrixXd::Identity(count, count));
            if (!mean_covariance_.allFinite()) return false;
            if (count == 1) {
                mean_coefficients_ = moment / information(0, 0);
            } else {
                mean_coefficients_ = information_factor.solve(moment);
            }
            if (!mean_coefficients_.allFinite()) return false;
            const Eigen::MatrixXd information_lower =
                information_factor.matrixL();
            information_log_determinant_ =
                2.0 * information_lower.diagonal().array().log().sum();
            residual -= basis_ * mean_coefficients_;
        } else {
            basis_.resize(n, 0);
            precision_basis_.resize(n, 0);
            mean_covariance_.resize(0, 0);
            mean_coefficients_.resize(0);
            information_log_determinant_ = 0.0;
        }
        alpha_ = gpr::linalg::back_solve(
            factor_, gpr::linalg::forward_solve(factor_, residual));
        const double two_pi = 2.0 * std::acos(-1.0);
        log_marginal_likelihood_ =
            -0.5 * residual.dot(alpha_) -
            gpr::linalg::log_det_cholesky(factor_) -
            0.5 * information_log_determinant_ -
            0.5 * static_cast<double>(n - basis_.cols()) * std::log(two_pi);
        if (!alpha_.allFinite() || !std::isfinite(log_marginal_likelihood_)) {
            return false;
        }
        fitted_ = true;
        return true;
    }

    /**
     * @brief Log marginal likelihood of the observations at the last fit.
     *
     * -1/2 r^T K^-1 r - 1/2 log|K| - n/2 log(2 pi) with r = y for the
     * zero mean: Rasmussen and Williams (2006), equation (2.30). With a
     * basis of p functions, r = y - H beta and the value is
     * -1/2 r^T K^-1 r - 1/2 log|K| - 1/2 log|H^T K^-1 H|
     * - (n - p)/2 log(2 pi), equation (2.45). K includes the noise and
     * effectiveNugget().
     */
    [[nodiscard]] double logMarginalLikelihood() const
    {
        if (!fitted_) {
            throw std::logic_error("scalar GP is not fitted");
        }
        return log_marginal_likelihood_;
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

    /// @brief Fitted constant of a one-function basis; zero otherwise.
    [[nodiscard]] double priorMean() const noexcept
    {
        return mean_coefficients_.size() == 1 ? mean_coefficients_[0] : 0.0;
    }

    /// @brief Generalized least squares estimate of beta. Empty without a
    /// basis.
    [[nodiscard]] const Eigen::VectorXd& meanCoefficients() const noexcept
    {
        return mean_coefficients_;
    }

    /// @brief Covariance (H^T K^-1 H)^-1 of the estimate of beta.
    [[nodiscard]] const Eigen::MatrixXd& meanCoefficientCovariance()
        const noexcept
    {
        return mean_covariance_;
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
     * @brief Latent variance gain at query from separately reducing each row's
     * observation noise by the corresponding entry of reductions.
     *
     * Entry i is the decrease in posterior variance for a change to row i
     * alone. The kernel, mean basis and conditioning nugget stay fixed.
     * The vector of gains uses the fitted covariance factor and requires
     * one triangular solve with multiple right-hand sides.
     */
    [[nodiscard]] Eigen::VectorXd varianceReductionFromNoise(
        const Eigen::VectorXd& query, const Eigen::VectorXd& reductions) const
    {
        if (!fitted_) {
            throw std::logic_error("scalar GP is not fitted");
        }
        const Eigen::Index n = x_.rows();
        if (query.size() != x_.cols() || reductions.size() != n) {
            throw std::invalid_argument("noise reduction dimensions differ");
        }
        for (Eigen::Index i = 0; i < n; ++i) {
            const double noise = observation_noise_variances_.size() == 0
                                     ? noise_variance_
                                     : observation_noise_variances_[i];
            if (!(reductions[i] >= 0.0 && reductions[i] <= noise)) {
                throw std::invalid_argument(
                    "noise reduction must be between zero and the observation "
                    "noise");
            }
        }

        Eigen::VectorXd cross(n);
        const Eigen::RowVectorXd query_row = query.transpose();
        for (Eigen::Index i = 0; i < n; ++i) {
            cross[i] = covariance(x_.row(i), query_row);
        }
        Eigen::VectorXd weights = gpr::linalg::back_solve(
            factor_, gpr::linalg::forward_solve(factor_, cross));
        Eigen::VectorXd precision =
            gpr::linalg::forward_solve_mat_colwise_squared_norm(
                factor_, EigenMatrix::Identity(n, n));
        if (mean_basis_) {
            const Eigen::VectorXd query_basis = mean_basis_(query);
            if (query_basis.size() != mean_coefficients_.size()) {
                throw std::invalid_argument("mean basis length differs");
            }
            const EigenMatrix projected = precision_basis_ * mean_covariance_;
            weights += projected *
                       (query_basis - precision_basis_.transpose() * cross);
            precision -= (projected.array() * precision_basis_.array())
                             .rowwise()
                             .sum()
                             .matrix();
        }

        // The affine correction projects out the fitted mean directions
        // from the precision. The diagonal update then uses Sherman-Morrison.
        Eigen::VectorXd gains(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            const double denominator =
                1.0 - reductions[i] * std::max(0.0, precision[i]);
            if (!(denominator > 0.0)) {
                throw std::domain_error(
                    "noise reduction yields a singular covariance");
            }
            gains[i] = reductions[i] * weights[i] * weights[i] / denominator;
        }
        return gains;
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
        mean = cross.transpose() * alpha_;
        EigenMatrix query_basis;
        if (mean_basis_) {
            query_basis = basisRows(queries);
            if (query_basis.cols() != mean_coefficients_.size()) {
                throw std::invalid_argument("mean basis length differs");
            }
            mean += query_basis * mean_coefficients_;
        }
        const Eigen::VectorXd explained =
            gpr::linalg::forward_solve_mat_colwise_squared_norm(factor_, cross);
        standard_deviation.resize(m);
        for (Eigen::Index j = 0; j < m; ++j) {
            const double prior = covariance(queries.row(j), queries.row(j));
            double variance = prior - explained[j];
            if (mean_basis_) {
                const Eigen::VectorXd mean_residual =
                    query_basis.row(j).transpose() -
                    precision_basis_.transpose() * cross.col(j);
                variance += mean_residual.dot(mean_covariance_ * mean_residual);
            }
            if (!std::isfinite(prior) || !std::isfinite(variance)) {
                throw std::domain_error("posterior variance is not finite");
            }
            const double variance_floor = std::max(0.0, variance);
            standard_deviation[j] = std::sqrt(variance_floor);
        }
    }

private:
    template <typename Left, typename Right>
    double covariance(const Left& left, const Right& right) const
    {
        return kernel_.covariance(left, right);
    }

    /// Row i holds phi(points.row(i))^T.
    template <typename Points>
    EigenMatrix basisRows(const Points& points) const
    {
        EigenMatrix rows;
        for (Eigen::Index i = 0; i < points.rows(); ++i) {
            const Eigen::VectorXd point = points.row(i).transpose();
            const Eigen::VectorXd values = mean_basis_(point);
            if (i == 0) {
                if (values.size() == 0) {
                    throw std::invalid_argument("mean basis is empty");
                }
                rows.resize(points.rows(), values.size());
            } else if (values.size() != rows.cols()) {
                throw std::invalid_argument("mean basis length differs");
            }
            if (!values.allFinite()) {
                throw std::invalid_argument("mean basis is not finite");
            }
            rows.row(i) = values.transpose();
        }
        return rows;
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
    MeanBasis mean_basis_;
    /// H, with row i equal to phi(x_i)^T.
    EigenMatrix basis_;
    /// K^-1 H.
    EigenMatrix precision_basis_;
    /// (H^T K^-1 H)^-1.
    Eigen::MatrixXd mean_covariance_;
    Eigen::VectorXd mean_coefficients_;
    /// log|H^T K^-1 H|, zero without a basis.
    double information_log_determinant_ = 0.0;
    double log_marginal_likelihood_ = 0.0;
    double condition_number_limit_ = 0.0;
    double condition_number_ = 0.0;
    double effective_nugget_ = 0.0;
    bool fitted_ = false;
};

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_SCALAR_GAUSSIAN_PROCESS_H_
