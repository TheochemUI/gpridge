// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_ML_CONDITIONAL_POSTERIOR_H_
#define GPR_ML_CONDITIONAL_POSTERIOR_H_

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/QR>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../linalg/CholeskyPanels.h"
#include "../linalg/ExactSchur.h"
#include "../linalg/ScalapackPDPotrfInverse.h"

namespace gpr::linalg {
class DistributedState;
}

namespace gpr {

/// Conditions a frozen GP posterior on disjoint new observation channels.
///
/// The background covariance and residual y - m_background are fixed during
/// an active-kernel fit. Only the new-channel covariance is factorized.
/// Means, covariances and noise must use the same physical output units.
class ConditionalPosterior {
public:
    ConditionalPosterior(
        Eigen::MatrixXd background_covariance, Eigen::VectorXd residual,
        Eigen::VectorXd noise_variance,
        std::shared_ptr<linalg::DistributedState> execution = {})
        : background_covariance_(std::move(background_covariance)),
          residual_(std::move(residual)),
          noise_variance_(std::move(noise_variance))
    {
        const Eigen::Index n = residual_.size();
        if (background_covariance_.rows() != n ||
            background_covariance_.cols() != n || noise_variance_.size() != n ||
            !background_covariance_.allFinite() || !residual_.allFinite() ||
            !noise_variance_.allFinite() ||
            (noise_variance_.array() < 0.0).any() ||
            !background_covariance_.isApprox(background_covariance_.transpose(),
                                             1e-12)) {
            throw std::invalid_argument("invalid conditional GP background");
        }
#ifdef GPR_LINALG_SCALAPACK
        if (execution) distributed_factor_.emplace(std::move(execution));
#else
        if (execution)
            throw std::invalid_argument(
                "distributed conditioning is unavailable");
#endif
    }

    /// Fit an additive active kernel; a zero matrix gives exact sequential
    /// conditioning under the background kernel alone. False marks an invalid
    /// posterior and requires a feasible covariance before prediction.
    [[nodiscard]] bool condition(const Eigen::MatrixXd& active_covariance)
    {
        return conditionImpl(active_covariance, true);
    }

    [[nodiscard]] Eigen::Index channels() const noexcept
    {
        return residual_.size();
    }

    /// Collective likelihood evaluation and derivatives without replicating
    /// the factor. Call prepareLocalPrediction before local covariance or LOO.
    [[nodiscard]] bool conditionForLikelihood(
        const Eigen::MatrixXd& active_covariance)
    {
        return conditionImpl(active_covariance, false);
    }

    /// Collective transfer of the fitted factor for rank-local predictions.
    void prepareLocalPrediction()
    {
        requireValid();
#ifdef GPR_LINALG_SCALAPACK
        if (!hasLocalPredictionFactor() && distributed_factor_)
            lower_ = distributed_factor_->lowerFactorPanels();
#endif
        requireLocalFactor();
    }

    [[nodiscard]] bool hasLocalPredictionFactor() const noexcept
    {
        return valid_ && lower_.rows() == channels();
    }

    [[nodiscard]] Eigen::Index localPredictionFactorStoredElementsForTesting()
        const noexcept
    {
        return lower_.storedElements();
    }

    [[nodiscard]] const Eigen::VectorXd& residual() const noexcept
    {
        return residual_;
    }

    /// Latent background covariance before adding the correction and noise.
    [[nodiscard]] const Eigen::MatrixXd& backgroundCovariance() const noexcept
    {
        return background_covariance_;
    }

    [[nodiscard]] bool valid() const noexcept
    {
        return valid_;
    }

    /// Fitted coefficients in physical observation-channel order.
    [[nodiscard]] const Eigen::VectorXd& weights() const
    {
        requireValid();
        return alpha_;
    }

    [[nodiscard]] double negativeLogLikelihood() const
    {
        requireValid();
        return negative_log_likelihood_;
    }

    /// d(-log p(y_new | D_background))/d theta for one active parameter.
    /// The caller forms only the derivatives selected for optimization.
    [[nodiscard]] double negativeLogLikelihoodDerivative(
        const Eigen::MatrixXd& covariance_derivative) const
    {
        requireValid();
        if (covariance_derivative.rows() != channels() ||
            covariance_derivative.cols() != channels() ||
            !covariance_derivative.allFinite())
            throw std::invalid_argument(
                "invalid conditional covariance derivative");
        if (channels() == 0) return 0.0;
#ifdef GPR_LINALG_SCALAPACK
        if (distributed_factor_ && !hasLocalPredictionFactor())
            return 0.5 * (distributed_factor_->trace_inv_times(
                              covariance_derivative) -
                          alpha_.dot(covariance_derivative * alpha_));
#endif
        return 0.5 * (solve(covariance_derivative).trace() -
                      alpha_.dot(covariance_derivative * alpha_));
    }

    /// One lexical precision contraction serves every selected parameter.
    /// With a process group, conditioning and this contraction are collective;
    /// prediction and geometry LOO consume the replicated lower factor locally.
    [[nodiscard]] Eigen::MatrixXd negativeLogLikelihoodWeight() const
    {
        requireValid();
        if (channels() == 0) return Eigen::MatrixXd(0, 0);
#ifdef GPR_LINALG_SCALAPACK
        if (distributed_factor_)
            return distributed_factor_->precision() -
                   alpha_ * alpha_.transpose();
#endif
        return solve(Eigen::MatrixXd::Identity(channels(), channels())) -
               alpha_ * alpha_.transpose();
    }

    /// Parameter contractions share one precision weight at the fitted point.
    [[nodiscard]] Eigen::VectorXd negativeLogLikelihoodDerivatives(
        const std::vector<Eigen::MatrixXd>& derivatives) const
    {
        requireValid();
        for (const auto& derivative: derivatives) {
            if (derivative.rows() != channels() ||
                derivative.cols() != channels() || !derivative.allFinite())
                throw std::invalid_argument(
                    "invalid conditional covariance derivative");
        }
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(derivatives.size());
        if (channels() == 0 || derivatives.empty()) return gradient;
        const Eigen::MatrixXd weight = negativeLogLikelihoodWeight();
        for (std::size_t i = 0; i < derivatives.size(); ++i) {
            const auto& derivative = derivatives[i];
            gradient(i) =
                0.5 * (weight.array() * derivative.transpose().array()).sum();
        }
        return gradient;
    }

    /// Sum of whole-geometry LOO negative log predictive densities at fixed
    /// hyperparameters. Channel-major ordering groups indices r + c*n_rows.
    [[nodiscard]] double negativeLogLeaveOneGeometryOut(
        Eigen::Index geometry_rows) const
    {
        requireValid();
        if (channels() == 0 && geometry_rows == 0) return 0.0;
        if (channels() == 0 || geometry_rows <= 0 ||
            channels() % geometry_rows != 0)
            throw std::invalid_argument("LOO requires complete geometry rows");
        requireLocalFactor();
        if (geometry_rows == 1) return negative_log_likelihood_;
        const Eigen::Index dimensions = channels() / geometry_rows;
        Eigen::VectorXd whitened = residual_;
        lower_.forwardSolveInPlace(whitened);
        Eigen::MatrixXd columns(channels(), dimensions);
        double score = 0.0;
        for (Eigen::Index row = 0; row < geometry_rows; ++row) {
            columns.setZero();
            for (Eigen::Index a = 0; a < dimensions; ++a)
                columns(row + a * geometry_rows, a) = 1.0;
            lower_.forwardSolveInPlace(columns);
            if (!columns.allFinite())
                throw std::runtime_error("LOO square root is not finite");
            // L^-1 E_g = Q_g R_g gives precision R_g^T R_g. The
            // predictive quadratic is ||Q_g^T L^-1 residual||^2, so neither
            // the precision Gram matrix nor its refactorization is needed.
            const Eigen::HouseholderQR<Eigen::MatrixXd> qr(columns);
            const Eigen::VectorXd projected =
                qr.householderQ().adjoint() * whitened;
            const Eigen::VectorXd diagonal =
                qr.matrixQR()
                    .topLeftCorner(dimensions, dimensions)
                    .diagonal()
                    .cwiseAbs();
            if (!diagonal.allFinite() || (diagonal.array() <= 0.0).any())
                throw std::runtime_error("LOO square root is singular");
            score += 0.5 * projected.head(dimensions).squaredNorm() -
                     diagonal.array().log().sum() +
                     0.5 * dimensions * std::log(2.0 * std::acos(-1.0));
        }
        return score;
    }

    /// Cross covariance is C_background(X,B) + K_active(X,B).
    [[nodiscard]] Eigen::VectorXd predictMean(
        const Eigen::VectorXd& background_mean,
        const Eigen::MatrixXd& cross_covariance) const
    {
        requireCross(cross_covariance, background_mean.size());
        if (!background_mean.allFinite())
            throw std::invalid_argument("invalid conditional background mean");
        return background_mean + cross_covariance * alpha_;
    }

    /// Query prior is C_background(X,X) + K_active(X,X). Observation noise
    /// is added by the caller only when a predictive, rather than latent,
    /// covariance is requested.
    [[nodiscard]] Eigen::MatrixXd predictCovariance(
        const Eigen::MatrixXd& query_prior,
        const Eigen::MatrixXd& cross_covariance) const
    {
        requireCross(cross_covariance, query_prior.rows());
        if (query_prior.cols() != query_prior.rows() ||
            !query_prior.allFinite())
            throw std::invalid_argument("invalid conditional query covariance");
        if (channels() == 0) return query_prior;
        requireLocalFactor();
        if (query_prior.rows() == channels() &&
            (query_prior.array() == latent_covariance_.array()).all() &&
            (cross_covariance.array() == latent_covariance_.array()).all()) {
            // On the conditioning channels, K - K(K+N)^-1 K equals
            // K(K+N)^-1 N. The product retains small posterior variances
            // without subtracting two terms at the signal scale.
            Eigen::MatrixXd posterior = solve(latent_covariance_).transpose() *
                                        noise_variance_.asDiagonal();
            return 0.5 * (posterior + posterior.transpose()).eval();
        }
        const Eigen::MatrixXd solved =
            whitenPredictionCrossCovariance(cross_covariance);
        Eigen::MatrixXd posterior = query_prior - solved.transpose() * solved;
        if (linalg::stablePosteriorVarianceEnabled()) {
            posterior.diagonal() = linalg::borderedCholeskyDiagonalWith(
                query_prior.diagonal(), solved,
                [&] { return schurRelativeError(); });
        }
        return 0.5 * (posterior + posterior.transpose()).eval();
    }

    /// Relative forward error of a Schur complement formed from this
    /// posterior's lower factor (linalg::choleskySchurRelativeError). Needs
    /// the replicated factor; the dense copy is made on the call.
    [[nodiscard]] double schurRelativeError() const
    {
        requireLocalFactor();
        return linalg::denseCholeskySchurRelativeError(lower_.toLower());
    }

    /// Diagonal of the same conditional covariance without a query Gram matrix.
    [[nodiscard]] Eigen::VectorXd predictVariance(
        const Eigen::VectorXd& query_prior,
        const Eigen::MatrixXd& cross_covariance) const
    {
        requireCross(cross_covariance, query_prior.size());
        if (!query_prior.allFinite())
            throw std::invalid_argument("invalid conditional query variances");
        if (channels() == 0) return query_prior;
        requireLocalFactor();
        if (query_prior.size() == channels() &&
            (query_prior.array() == latent_covariance_.diagonal().array())
                .all() &&
            (cross_covariance.array() == latent_covariance_.array()).all())
            return solve(latent_covariance_)
                .diagonal()
                .cwiseProduct(noise_variance_);
        const Eigen::MatrixXd solved =
            whitenPredictionCrossCovariance(cross_covariance);
        if (!linalg::stablePosteriorVarianceEnabled())
            return query_prior - solved.colwise().squaredNorm().transpose();
        return linalg::borderedCholeskyDiagonalWith(
            query_prior, solved, [&] { return schurRelativeError(); });
    }

    /// Columns are L^-1 C(B,X), so their inner products give the covariance
    /// reduction at selected query channels without an all-pairs Gram matrix.
    [[nodiscard]] Eigen::MatrixXd whitenPredictionCrossCovariance(
        const Eigen::MatrixXd& cross_covariance) const
    {
        requireCross(cross_covariance, cross_covariance.rows());
        requireLocalFactor();
        Eigen::MatrixXd result = cross_covariance.transpose();
        lower_.forwardSolveInPlace(result);
        return result;
    }

private:
    [[nodiscard]] bool conditionImpl(const Eigen::MatrixXd& active_covariance,
                                     bool replicate_factor)
    {
        valid_ = false;
        lower_ = {};
        const Eigen::Index n = channels();
#ifndef GPR_LINALG_SCALAPACK
        (void)replicate_factor;
#endif
        if (active_covariance.rows() != n || active_covariance.cols() != n ||
            !active_covariance.allFinite() ||
            !active_covariance.isApprox(active_covariance.transpose(), 1e-12))
            return false;
        if (n == 0) {
            alpha_.resize(0);
            negative_log_likelihood_ = 0.0;
            valid_ = true;
            return true;
        }
        latent_covariance_ = background_covariance_ + active_covariance;
        Eigen::MatrixXd covariance = latent_covariance_;
        covariance.diagonal() += noise_variance_;
#ifdef GPR_LINALG_SCALAPACK
        if (distributed_factor_) {
            if (!distributed_factor_->factorise(covariance)) return false;
            covariance.resize(0, 0);
            if (!replicate_factor) {
                alpha_ = distributed_factor_->solve(residual_);
                negative_log_likelihood_ =
                    0.5 *
                    (residual_.dot(alpha_) + distributed_factor_->log_det() +
                     static_cast<double>(n) * std::log(2.0 * std::acos(-1.0)));
                valid_ = alpha_.allFinite() &&
                         std::isfinite(negative_log_likelihood_);
                return valid_;
            }
            lower_ = distributed_factor_->lowerFactorPanels();
        } else
#endif
        {
            const Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> factor(covariance);
            if (factor.info() != Eigen::Success) return false;
            lower_ = linalg::CholeskyPanels::fromLower(covariance);
        }
        covariance.resize(0, 0);
        alpha_ = solve(residual_);
        double half_log_det = 0.0;
        const auto& panels = lower_;
        for (Eigen::Index i = 0; i < panels.panelCount(); ++i) {
            const auto panel = panels.panel(i);
            if (panel.rows() < panel.cols()) return false;
            const auto diagonal = panel.topRows(panel.cols()).diagonal();
            if (!diagonal.allFinite() || (diagonal.array() <= 0.0).any())
                return false;
            half_log_det += diagonal.array().log().sum();
        }
        negative_log_likelihood_ =
            0.5 * residual_.dot(alpha_) + half_log_det +
            0.5 * static_cast<double>(n) * std::log(2.0 * std::acos(-1.0));
        valid_ = alpha_.allFinite() && std::isfinite(negative_log_likelihood_);
        return valid_;
    }

    [[nodiscard]] Eigen::MatrixXd solve(const Eigen::MatrixXd& rhs) const
    {
        requireLocalFactor();
        Eigen::MatrixXd result = rhs;
        lower_.solveInPlace(result);
        return result;
    }

    void requireLocalFactor() const
    {
        if (lower_.rows() != channels())
            throw std::logic_error(
                "conditional GP requires explicit local prediction "
                "preparation");
    }

    void requireValid() const
    {
        if (!valid_)
            throw std::logic_error(
                "conditional GP has no positive definite posterior");
    }

    void requireCross(const Eigen::MatrixXd& cross, Eigen::Index queries) const
    {
        requireValid();
        if (cross.rows() != queries || cross.cols() != channels() ||
            !cross.allFinite())
            throw std::invalid_argument("invalid conditional cross covariance");
    }

    Eigen::MatrixXd background_covariance_;
    Eigen::MatrixXd latent_covariance_;
    Eigen::VectorXd residual_;
    Eigen::VectorXd noise_variance_;
    linalg::CholeskyPanels lower_;
#ifdef GPR_LINALG_SCALAPACK
    std::optional<linalg::ScalapackPDPotrfInverse> distributed_factor_;
#endif
    Eigen::VectorXd alpha_;
    double negative_log_likelihood_ = 0.0;
    bool valid_ = false;
};

}  // namespace gpr

#endif
