// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_BO_DERIVATIVE_QUADRATURE_H_
#define GPR_BO_DERIVATIVE_QUADRATURE_H_

#include <Eigen/Dense>
#include <vector>

#include "gpr/bo/DerivativeGP.h"
#include "gpr/bo/KernelEmbedding.h"

namespace gpr::bo {

struct DerivativeIntegralPosterior {
    double mean = 0.0;
    double variance = 0.0;
    double prior_variance = 0.0;
    double explained_variance = 0.0;
    double basis_variance = 0.0;
    /// mean = weights . data, one weight per datum (value or derivative).
    Eigen::VectorXd weights;
    /// Kernel mean of each functional: z(x) or direction . grad z(x).
    Eigen::VectorXd kernel_means;
};

/// Bayesian quadrature for I = int f dmu from values and directional
/// derivatives of f. The kernel means of derivative data are exact:
/// Cov(I, direction . grad f(x)) = direction . grad z(x), where z is the
/// kernel mean of the value kernel.
class DerivativeQuadrature {
public:
    DerivativeQuadrature(KernelEmbedding embedding, EmbeddingMeasure measure,
                         DerivativeBasis basis = DerivativeBasis::None,
                         DerivativeGPConfig config = {});

    void setObservations(std::vector<DerivativeObservation> observations);

    [[nodiscard]] const DerivativeGP& process() const noexcept
    {
        return process_;
    }
    [[nodiscard]] const EmbeddingMeasure& measure() const noexcept
    {
        return measure_;
    }

    [[nodiscard]] DerivativeIntegralPosterior integral() const;

    /// Covariance of I with a candidate datum given the data, and the
    /// variance reduction c^2 / (s^2 + noise) from adding it (integrated
    /// variance reduction). An empty direction is a value datum.
    struct Acquisition {
        double covariance = 0.0;
        double predictive_variance = 0.0;
        double variance_reduction = 0.0;
    };
    [[nodiscard]] Acquisition acquisition(
        const Eigen::Ref<const Eigen::VectorXd>& point,
        const Eigen::Ref<const Eigen::VectorXd>& direction,
        double noise_variance) const;

    /// Covariance of the integral with each datum, prior to conditioning.
    [[nodiscard]] FunctionalVectors integralVectors() const;
    [[nodiscard]] double priorVariance() const;

private:
    [[nodiscard]] Eigen::VectorXd integralBasis() const;
    [[nodiscard]] double kernelMeanOf(
        const Eigen::Ref<const Eigen::VectorXd>& point,
        const Eigen::Ref<const Eigen::VectorXd>& direction) const;

    DerivativeGP process_;
    EmbeddingMeasure measure_;
    double prior_variance_ = 0.0;
};

}  // namespace gpr::bo

#endif  // GPR_BO_DERIVATIVE_QUADRATURE_H_
