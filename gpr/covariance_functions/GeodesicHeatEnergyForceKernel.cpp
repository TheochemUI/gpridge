// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "GeodesicHeatEnergyForceKernel.h"

#include <rgsafemath_exp.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "../auxiliary/Distance.h"
#include "../auxiliary/Gradient.h"
#include "../auxiliary/PairCutoff.h"

namespace gpr {

GeodesicHeatEnergyForceKernel
GeodesicHeatEnergyForceKernel::withCovarianceWeight(double weight) const
{
    if (!std::isfinite(weight) || weight < 0.0)
        throw std::invalid_argument(
            "geodesic covariance weight must be finite and nonnegative");
    auto result = *this;
    result.covariance_weight_ = weight;
    return result;
}

namespace {

double atomisticDistance(const Coord& left, const Coord& right,
                         const AtomsConfiguration& atoms_configuration,
                         const FieldMatrixd& length_scale)
{
    aux::Distance distance;
    FieldMatrixd value;
    distance.dist_at(left, right, atoms_configuration, length_scale, value);
    if (value.rows() != 1 || value.cols() != 1 || !std::isfinite(value(0, 0)) ||
        value(0, 0) < 0.0) {
        throw std::invalid_argument(
            "geodesic reference path has an invalid atomistic distance");
    }
    return value(0, 0);
}

}  // namespace

GeodesicHeatEnergyForceKernel::GeodesicHeatEnergyForceKernel(
    const Coord& reference_path, const AtomsConfiguration& atoms_configuration,
    const FieldMatrixd& atomistic_length_scale, double covariance_weight)
    : atoms_configuration_(atoms_configuration),
      atomistic_length_scale_(atomistic_length_scale),
      covariance_weight_(covariance_weight),
      dimensions_(reference_path.cols())
{
    if (reference_path.rows() <= 0 || dimensions_ <= 0 ||
        !reference_path.allFinite()) {
        throw std::invalid_argument(
            "geodesic heat kernel requires a finite reference path");
    }
    if (atoms_configuration_.n_pt <= 0 ||
        atomistic_length_scale_.size() != atoms_configuration_.n_pt ||
        !atomistic_length_scale_.allFinite() ||
        (atomistic_length_scale_.array() <= 0.0).any()) {
        throw std::invalid_argument(
            "geodesic heat kernel requires positive atomistic length scales");
    }
    if (!(covariance_weight_ >= 0.0) || !std::isfinite(covariance_weight_)) {
        throw std::invalid_argument(
            "geodesic heat covariance weight must be finite and nonnegative");
    }
    buildReferenceHeatFeatures(reference_path);
}

bool GeodesicHeatEnergyForceKernel::meanHessianVector(
    const Coord& training, const Eigen::VectorXd& weights,
    const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
    Eigen::VectorXd& action) const
{
    const Eigen::Index n = training.rows();
    if (n <= 0 || training.cols() != dimensions_ ||
        position.size() != dimensions_ || direction.size() != dimensions_ ||
        weights.size() != n * (dimensions_ + 1) || !training.allFinite() ||
        !position.allFinite() || !direction.allFinite() || !weights.allFinite())
        return false;
    action = Eigen::VectorXd::Zero(dimensions_);
    if (covariance_weight_ == 0.0 || reference_heat_features_.cols() == 0)
        return true;

    const Eigen::VectorXd feature_weights =
        jointEnergyGradientFeatures(training).transpose() * weights;
    const Eigen::VectorXd values = std::sqrt(covariance_weight_) *
                                   reference_heat_features_ * feature_weights;
    const auto reference_pairs =
        radialPairFeatures(reference_positions_, atoms_configuration_);
    const Coord query_position = position.transpose();
    const auto query_pairs =
        radialPairFeatures(query_position, atoms_configuration_);
    const auto& query = query_pairs.front();
    using Vector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
    using Matrix = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
    using Vector3 = Eigen::Matrix<long double, 3, 1>;
    const Eigen::Index count = reference_positions_.rows();
    Vector logits = Vector::Zero(count);
    Matrix gradients = Matrix::Zero(count, dimensions_);
    Matrix hessian_actions = Matrix::Zero(count, dimensions_);
    for (Eigen::Index row = 0; row < count; ++row) {
        forEachCutoffPair(
            reference_pairs[row], query,
            [&](const CutoffPairFeature* reference,
                const CutoffPairFeature* pair) {
                const Eigen::Index type =
                    reference ? reference->type : pair->type;
                const long double length = atomistic_length_scale_.data()[type];
                const long double inverse = 1.0L / (length * length);
                const long double delta =
                    (reference ? reference->value : 0.0L) -
                    (pair ? pair->value : 0.0L);
                logits(row) -= inverse * delta * delta;
                if (!pair) return;
                Vector3 velocity =
                    direction.segment<3>(3 * pair->first).cast<long double>();
                if (3 * pair->second < dimensions_)
                    velocity -= direction.segment<3>(3 * pair->second)
                                    .cast<long double>();
                const Vector3 gradient = pair->gradient.cast<long double>();
                const long double rate = gradient.dot(velocity);
                const Vector3 first = 2.0L * inverse * delta * gradient;
                const Vector3 second =
                    2.0L * inverse *
                    (delta * pair->hessian.cast<long double>() * velocity -
                     rate * gradient);
                gradients.row(row).segment<3>(3 * pair->first) +=
                    first.transpose();
                hessian_actions.row(row).segment<3>(3 * pair->first) +=
                    second.transpose();
                if (3 * pair->second < dimensions_) {
                    gradients.row(row).segment<3>(3 * pair->second) -=
                        first.transpose();
                    hessian_actions.row(row).segment<3>(3 * pair->second) -=
                        second.transpose();
                }
            });
    }
    Vector probability = (logits.array() - logits.maxCoeff()).exp().matrix();
    probability /= probability.sum();
    const Vector coefficients = values.cast<long double>();
    const long double mean = probability.dot(coefficients);
    const Vector mean_gradient = gradients.transpose() * probability;
    Vector result = Vector::Zero(dimensions_);
    for (Eigen::Index row = 0; row < count; ++row) {
        const Vector centered = gradients.row(row).transpose() - mean_gradient;
        result += probability(row) * (coefficients(row) - mean) *
                  (hessian_actions.row(row).transpose() +
                   centered * centered.dot(direction.cast<long double>()));
    }
    action = result.cast<double>();
    return action.allFinite();
}

void GeodesicHeatEnergyForceKernel::buildReferenceHeatFeatures(
    const Coord& reference_path)
{
    std::vector<Eigen::Index> retained;
    std::vector<double> edge_lengths;
    retained.reserve(static_cast<std::size_t>(reference_path.rows()));
    edge_lengths.reserve(static_cast<std::size_t>(
        std::max<Eigen::Index>(0, reference_path.rows() - 1)));
    retained.push_back(0);
    for (Eigen::Index row = 1; row < reference_path.rows(); ++row) {
        const Coord left = reference_path.middleRows(retained.back(), 1);
        const Coord right = reference_path.middleRows(row, 1);
        const double distance = atomisticDistance(
            left, right, atoms_configuration_, atomistic_length_scale_);
        if (distance == 0.0) continue;
        edge_lengths.push_back(distance);
        retained.push_back(row);
    }

    reference_positions_.resize(static_cast<Eigen::Index>(retained.size()),
                                dimensions_);
    for (Eigen::Index row = 0; row < static_cast<Eigen::Index>(retained.size());
         ++row) {
        reference_positions_.row(row) =
            reference_path.row(retained[static_cast<std::size_t>(row)]);
    }

    const Eigen::Index n = reference_positions_.rows();
    if (n == 1) {
        reference_heat_features_ = Eigen::MatrixXd::Zero(1, 0);
        return;
    }

    Eigen::VectorXd mass = Eigen::VectorXd::Zero(n);
    Eigen::MatrixXd stiffness = Eigen::MatrixXd::Zero(n, n);
    for (Eigen::Index edge = 0; edge < n - 1; ++edge) {
        const double length = edge_lengths[static_cast<std::size_t>(edge)];
        const double conductance = 1.0 / length;
        stiffness(edge, edge) += conductance;
        stiffness(edge + 1, edge + 1) += conductance;
        stiffness(edge, edge + 1) -= conductance;
        stiffness(edge + 1, edge) -= conductance;
        mass(edge) += 0.5 * length;
        mass(edge + 1) += 0.5 * length;
    }
    if (!mass.allFinite() || (mass.array() <= 0.0).any()) {
        throw std::invalid_argument(
            "geodesic reference path has nonpositive metric mass");
    }

    const Eigen::VectorXd inverse_sqrt_mass =
        mass.array().sqrt().inverse().matrix();
    const Eigen::MatrixXd laplacian = inverse_sqrt_mass.asDiagonal() *
                                      stiffness *
                                      inverse_sqrt_mass.asDiagonal();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(laplacian);
    if (eigensolver.info() != Eigen::Success) {
        throw std::runtime_error(
            "geodesic reference Laplacian eigensolve failed");
    }

    // A connected path graph has one mass-weighted constant null mode.
    // Normalized query affinities map it to a constant feature, whose
    // derivative is identically zero. The base GP already carries that
    // covariance through ConstantCF, so the geodesic component contains only
    // identifiable path-varying modes.
    //
    // The diffusion time is one relaxation time of the fundamental (Fiedler)
    // mode, t = 1/lambda_1. The mass-normalized path Laplacian eigenvalues
    // carry units of inverse squared metric arc length, so a fixed heat time
    // underflows every mode weight to zero on a finely spaced path. Measuring
    // the time in Fiedler units leaves the weights depending only on the
    // eigenvalue ratios lambda_k/lambda_1, invariant to the path metric scale.
    // Half-features carry exp(-t*lambda/2) = exp(-lambda/(2*lambda_1)).
    const double fiedler_eigenvalue =
        std::max(0.0, eigensolver.eigenvalues()(1));
    if (!(fiedler_eigenvalue > 0.0)) {
        // A degenerate path exposes no fundamental diffusion scale.
        reference_heat_features_ = Eigen::MatrixXd::Zero(n, 0);
        return;
    }
    Eigen::VectorXd heat_half(n - 1);
    for (Eigen::Index mode = 0; mode < heat_half.size(); ++mode) {
        const double lambda =
            std::max(0.0, eigensolver.eigenvalues()(mode + 1));
        heat_half(mode) =
            rgsafemath_exp_scalar(-0.5 * lambda / fiedler_eigenvalue);
    }
    reference_heat_features_ = inverse_sqrt_mass.asDiagonal() *
                               eigensolver.eigenvectors().rightCols(n - 1) *
                               heat_half.asDiagonal();
}

void GeodesicHeatEnergyForceKernel::validatePositions(
    const Coord& positions) const
{
    if (positions.cols() != dimensions_ || !positions.allFinite()) {
        throw std::invalid_argument(
            "geodesic heat covariance geometry has invalid shape or values");
    }
}

void GeodesicHeatEnergyForceKernel::validateChannel(Eigen::Index channel) const
{
    if (channel < -1 || channel >= dimensions_) {
        throw std::invalid_argument(
            "geodesic heat covariance channel is outside the geometry "
            "dimension");
    }
}

GeodesicHeatEnergyForceKernel::FeatureEvaluation
GeodesicHeatEnergyForceKernel::evaluateFeatures(const Coord& positions,
                                                bool with_jacobians) const
{
    validatePositions(positions);
    FeatureEvaluation evaluation;
    evaluation.values = Eigen::MatrixXd::Zero(positions.rows(),
                                              reference_heat_features_.cols());
    if (with_jacobians)
        evaluation.jacobians.assign(
            static_cast<std::size_t>(dimensions_),
            Eigen::MatrixXd::Zero(positions.rows(),
                                  reference_heat_features_.cols()));
    if (covariance_weight_ == 0.0) return evaluation;

    aux::Distance distance;
    FieldMatrixd distance_squared;
    distance.dist_at(positions, reference_positions_, atoms_configuration_,
                     atomistic_length_scale_, distance_squared);
    distance_squared = distance_squared.array().square().matrix();

    Eigen::MatrixXd probabilities(positions.rows(),
                                  reference_positions_.rows());
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const double min_distance_squared =
            distance_squared.row(row).minCoeff();
        probabilities.row(row) =
            (-0.5 * (distance_squared.row(row).array() - min_distance_squared))
                .exp()
                .matrix();
        const double normalizer = probabilities.row(row).sum();
        if (!(normalizer > 0.0) || !std::isfinite(normalizer)) {
            throw std::runtime_error(
                "geodesic query affinity normalization failed");
        }
        probabilities.row(row) /= normalizer;
    }
    evaluation.values.noalias() = probabilities * reference_heat_features_;
    if (!with_jacobians) return evaluation;

    aux::Gradient gradient;
    for (Eigen::Index channel = 0; channel < dimensions_; ++channel) {
        FieldMatrixIdx dims(1, 1);
        dims(0, 0) = channel + 1;
        Derivatives<std::vector<FieldMatrixd>> derivatives;
        Derivatives<std::vector<FieldMatrixd>> derivatives_per_pairtype;
        gradient.calculateDerivativesSameDim(
            positions, reference_positions_, atoms_configuration_,
            atomistic_length_scale_, dims, OptionsForGradCalculation::D1,
            derivatives, derivatives_per_pairtype);
        if (derivatives.D1.size() != 1 ||
            derivatives.D1.front().rows() != positions.rows() ||
            derivatives.D1.front().cols() != reference_positions_.rows()) {
            throw std::runtime_error(
                "geodesic atomistic affinity derivative has invalid shape");
        }
        const Eigen::MatrixXd log_affinity_gradient =
            -0.5 * derivatives.D1.front();
        Eigen::MatrixXd probability_gradient = probabilities;
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            const double weighted_mean =
                probabilities.row(row).dot(log_affinity_gradient.row(row));
            probability_gradient.row(row).array() *=
                log_affinity_gradient.row(row).array() - weighted_mean;
        }
        evaluation.jacobians[static_cast<std::size_t>(channel)].noalias() =
            probability_gradient * reference_heat_features_;
    }
    return evaluation;
}

const Eigen::MatrixXd& GeodesicHeatEnergyForceKernel::channelFeatures(
    const FeatureEvaluation& evaluation, Eigen::Index channel) const
{
    validateChannel(channel);
    return channel < 0
               ? evaluation.values
               : evaluation.jacobians[static_cast<std::size_t>(channel)];
}

Eigen::MatrixXd GeodesicHeatEnergyForceKernel::covarianceBlock(
    const Coord& left_positions, const Coord& right_positions,
    Eigen::Index left_channel, Eigen::Index right_channel) const
{
    validateChannel(left_channel);
    validateChannel(right_channel);
    const FeatureEvaluation left =
        evaluateFeatures(left_positions, left_channel >= 0);
    const FeatureEvaluation right =
        evaluateFeatures(right_positions, right_channel >= 0);
    return covariance_weight_ * channelFeatures(left, left_channel) *
           channelFeatures(right, right_channel).transpose();
}

Eigen::VectorXd GeodesicHeatEnergyForceKernel::energyDiagonal(
    const Coord& positions) const
{
    const auto evaluation = evaluateFeatures(positions, false);
    return covariance_weight_ * evaluation.values.rowwise().squaredNorm();
}

Eigen::MatrixXd
GeodesicHeatEnergyForceKernel::assembleJointEnergyGradientFeatures(
    const FeatureEvaluation& evaluation) const
{
    const Eigen::Index n = evaluation.values.rows();
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(
        n * (dimensions_ + 1), reference_heat_features_.cols());
    const auto channelOffset = [](Eigen::Index channel, Eigen::Index n) {
        return channel < 0 ? Eigen::Index{0} : n + channel * n;
    };
    const double amplitude = std::sqrt(covariance_weight_);
    for (Eigen::Index channel = -1; channel < dimensions_; ++channel) {
        const Eigen::Index row0 = channelOffset(channel, n);
        result.middleRows(row0, n) =
            amplitude * channelFeatures(evaluation, channel);
    }
    return result;
}

Eigen::MatrixXd
GeodesicHeatEnergyForceKernel::assembleJointEnergyGradientCovariance(
    const FeatureEvaluation& left, const FeatureEvaluation& right) const
{
    return assembleJointEnergyGradientFeatures(left) *
           assembleJointEnergyGradientFeatures(right).transpose();
}

Eigen::MatrixXd GeodesicHeatEnergyForceKernel::jointEnergyGradientFeatures(
    const Coord& positions) const
{
    return assembleJointEnergyGradientFeatures(evaluateFeatures(positions));
}

Eigen::MatrixXd GeodesicHeatEnergyForceKernel::jointEnergyGradientCovariance(
    const Coord& positions) const
{
    const FeatureEvaluation features = evaluateFeatures(positions);
    return assembleJointEnergyGradientCovariance(features, features);
}

Eigen::MatrixXd
GeodesicHeatEnergyForceKernel::jointEnergyGradientCrossCovariance(
    const Coord& left_positions, const Coord& right_positions) const
{
    return assembleJointEnergyGradientCovariance(
        evaluateFeatures(left_positions), evaluateFeatures(right_positions));
}

Eigen::MatrixXd GeodesicHeatEnergyForceKernel::jointEnergyForceCovariance(
    const Coord& positions) const
{
    Eigen::MatrixXd result = jointEnergyGradientCovariance(positions);
    const Eigen::Index energy_channels = positions.rows();
    if (result.rows() > energy_channels) {
        result.block(energy_channels, 0, result.rows() - energy_channels,
                     result.cols()) *= -1.0;
        result.block(0, energy_channels, result.rows(),
                     result.cols() - energy_channels) *= -1.0;
    }
    return result;
}

}  // namespace gpr
