// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "gpr/bo/DerivativeQuadrature.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gpr::bo {

DerivativeQuadrature::DerivativeQuadrature(KernelEmbedding embedding,
                                           EmbeddingMeasure measure,
                                           DerivativeBasis basis,
                                           DerivativeGPConfig config)
    : process_(embedding, basis, config), measure_(std::move(measure))
{
    if (measure_.dimension() != embedding.dimension()) {
        throw std::invalid_argument("measure and kernel dimensions differ");
    }
    prior_variance_ = embedding.doubleIntegral(measure_);
}

void DerivativeQuadrature::setObservations(
    std::vector<DerivativeObservation> observations)
{
    process_.setObservations(std::move(observations));
}

double DerivativeQuadrature::kernelMeanOf(
    const Eigen::Ref<const Eigen::VectorXd>& point,
    const Eigen::Ref<const Eigen::VectorXd>& direction) const
{
    const bool derivative = direction.size() > 0;
    const MeanJet jet =
        process_.embedding().kernelMean(measure_, point, derivative);
    return derivative ? direction.dot(jet.gradient) : jet.value;
}

Eigen::VectorXd DerivativeQuadrature::integralBasis() const
{
    switch (process_.basis()) {
        case DerivativeBasis::None:
            return Eigen::VectorXd(0);
        case DerivativeBasis::Constant: {
            Eigen::VectorXd basis(1);
            basis[0] = measure_.mass();
            return basis;
        }
        case DerivativeBasis::Affine: {
            const int dimension = measure_.dimension();
            Eigen::VectorXd basis(1 + dimension);
            basis[0] = measure_.mass();
            basis.tail(dimension) = measure_.firstMoment();
            return basis;
        }
    }
    throw std::invalid_argument("unknown derivative basis");
}

FunctionalVectors DerivativeQuadrature::integralVectors() const
{
    FunctionalVectors vectors;
    const auto& data = process_.observations();
    vectors.covariance =
        Eigen::VectorXd(static_cast<Eigen::Index>(data.size()));
    for (std::size_t i = 0; i < data.size(); ++i) {
        vectors.covariance[static_cast<Eigen::Index>(i)] =
            kernelMeanOf(data[i].point, data[i].direction);
    }
    vectors.basis = integralBasis();
    return vectors;
}

double DerivativeQuadrature::priorVariance() const
{
    return prior_variance_;
}

DerivativeIntegralPosterior DerivativeQuadrature::integral() const
{
    const FunctionalVectors vectors = integralVectors();
    const FunctionalPosterior posterior =
        process_.infer(vectors, prior_variance_);
    DerivativeIntegralPosterior result;
    result.mean = posterior.mean;
    result.variance = posterior.variance;
    result.prior_variance = posterior.prior_variance;
    result.explained_variance = posterior.explained_variance;
    result.basis_variance = posterior.basis_variance;
    result.weights = posterior.weights;
    result.kernel_means = vectors.covariance;
    return result;
}

DerivativeQuadrature::Acquisition DerivativeQuadrature::acquisition(
    const Eigen::Ref<const Eigen::VectorXd>& point,
    const Eigen::Ref<const Eigen::VectorXd>& direction,
    double noise_variance) const
{
    if (!(noise_variance >= 0.0) || !std::isfinite(noise_variance)) {
        throw std::invalid_argument("noise variance must be finite and >= 0");
    }
    FunctionalTerm term;
    term.point = point;
    term.direction = direction;
    const LinearFunctional candidate{term};
    const FunctionalVectors candidate_vectors = process_.vectors(candidate);
    const double candidate_prior = process_.covariance(candidate, candidate);
    const FunctionalPosterior candidate_posterior =
        process_.infer(candidate_vectors, candidate_prior);

    Acquisition result;
    result.covariance = process_.posteriorCovariance(
        integralVectors(), candidate_vectors, kernelMeanOf(point, direction));
    result.predictive_variance = candidate_posterior.variance + noise_variance;
    const double threshold =
        128.0 * std::numeric_limits<double>::epsilon() * candidate_prior;
    if (result.predictive_variance > threshold) {
        result.variance_reduction = std::min(
            integral().variance,
            result.covariance * result.covariance / result.predictive_variance);
    }
    return result;
}

}  // namespace gpr::bo
