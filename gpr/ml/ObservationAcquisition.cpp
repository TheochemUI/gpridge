// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ObservationAcquisition.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace gpr {
namespace {

Eigen::Index observationChannelIndex(Eigen::Index query, Eigen::Index channel,
                                     Eigen::Index query_count)
{
    return channel * query_count + query;
}

std::optional<JointObservationVarianceReduction>
jointObservationVarianceReductionImpl(
    const Eigen::MatrixXd& posterior_covariance, const Eigen::Index query_count,
    const Eigen::Index dimensions, const Eigen::Index candidate_query,
    const std::vector<Eigen::Index>& target_queries,
    const double noise_variance, const Eigen::Index first_target_channel)
{
    const Eigen::Index channels_per_query = dimensions + 1;
    const Eigen::Index total_channels = query_count * channels_per_query;
    if (query_count <= 0 || dimensions < 0 || candidate_query < 0 ||
        candidate_query >= query_count || target_queries.empty() ||
        first_target_channel < 0 ||
        first_target_channel >= channels_per_query ||
        posterior_covariance.rows() != total_channels ||
        posterior_covariance.cols() != total_channels ||
        !posterior_covariance.allFinite() || !std::isfinite(noise_variance) ||
        noise_variance < 0.0) {
        return std::nullopt;
    }

    std::vector<char> target_seen(static_cast<std::size_t>(query_count), 0);
    for (const Eigen::Index query: target_queries) {
        if (query < 0 || query >= query_count ||
            target_seen[static_cast<std::size_t>(query)] != 0) {
            return std::nullopt;
        }
        target_seen[static_cast<std::size_t>(query)] = 1;
    }

    Eigen::MatrixXd candidate_covariance(channels_per_query,
                                         channels_per_query);
    for (Eigen::Index row = 0; row < channels_per_query; ++row) {
        const Eigen::Index source_row =
            observationChannelIndex(candidate_query, row, query_count);
        for (Eigen::Index column = 0; column < channels_per_query; ++column) {
            const Eigen::Index source_column =
                observationChannelIndex(candidate_query, column, query_count);
            candidate_covariance(row, column) =
                posterior_covariance(source_row, source_column);
        }
    }
    const Eigen::Index target_channels_per_query =
        channels_per_query - first_target_channel;
    const Eigen::Index target_channel_count =
        static_cast<Eigen::Index>(target_queries.size()) *
        target_channels_per_query;
    Eigen::MatrixXd target_candidate_covariance(target_channel_count,
                                                channels_per_query);
    double target_variance = 0.0;
    Eigen::Index target_row = 0;
    for (const Eigen::Index target_query: target_queries) {
        for (Eigen::Index target_channel = first_target_channel;
             target_channel < channels_per_query;
             ++target_channel, ++target_row) {
            const Eigen::Index source_row = observationChannelIndex(
                target_query, target_channel, query_count);
            target_variance += posterior_covariance(source_row, source_row);
            for (Eigen::Index candidate_channel = 0;
                 candidate_channel < channels_per_query; ++candidate_channel) {
                const Eigen::Index source_column = observationChannelIndex(
                    candidate_query, candidate_channel, query_count);
                target_candidate_covariance(target_row, candidate_channel) =
                    posterior_covariance(source_row, source_column);
            }
        }
    }

    return jointObservationVarianceReduction(std::move(candidate_covariance),
                                             target_candidate_covariance,
                                             target_variance, noise_variance);
}

}  // namespace

std::optional<JointObservationVarianceReduction>
jointObservationVarianceReduction(
    Eigen::MatrixXd candidate_covariance,
    const Eigen::MatrixXd& target_candidate_covariance,
    const double target_variance, const double noise_variance)
{
    const Eigen::Index channels_per_query = candidate_covariance.rows();
    const Eigen::Index target_channel_count =
        target_candidate_covariance.rows();
    if (channels_per_query <= 0 || target_channel_count <= 0 ||
        candidate_covariance.cols() != channels_per_query ||
        target_candidate_covariance.cols() != channels_per_query ||
        !candidate_covariance.allFinite() ||
        !target_candidate_covariance.allFinite() ||
        !std::isfinite(target_variance) || !std::isfinite(noise_variance) ||
        noise_variance < 0.0)
        return std::nullopt;
    candidate_covariance =
        0.5 * (candidate_covariance + candidate_covariance.transpose()).eval();
    candidate_covariance.diagonal().array() += noise_variance;

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(candidate_covariance);
    if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite() ||
        !solver.eigenvectors().allFinite()) {
        return std::nullopt;
    }
    const double spectral_scale =
        std::max(1.0, solver.eigenvalues().cwiseAbs().maxCoeff());
    const double rank_tolerance =
        std::numeric_limits<double>::epsilon() *
        static_cast<double>(std::max<Eigen::Index>(channels_per_query, 1)) *
        spectral_scale;
    if (solver.eigenvalues().minCoeff() < -rank_tolerance) {
        return std::nullopt;
    }
    Eigen::VectorXd inverse_eigenvalues =
        Eigen::VectorXd::Zero(channels_per_query);
    for (Eigen::Index i = 0; i < channels_per_query; ++i) {
        if (solver.eigenvalues()(i) > rank_tolerance) {
            inverse_eigenvalues(i) = 1.0 / solver.eigenvalues()(i);
        }
    }
    const Eigen::MatrixXd candidate_inverse = solver.eigenvectors() *
                                              inverse_eigenvalues.asDiagonal() *
                                              solver.eigenvectors().transpose();

    const Eigen::MatrixXd weighted_cross =
        target_candidate_covariance * candidate_inverse;
    double variance_reduction =
        (weighted_cross.array() * target_candidate_covariance.array()).sum();
    const double reduction_tolerance =
        std::numeric_limits<double>::epsilon() *
        std::max(
            {1.0, std::abs(target_variance), std::abs(variance_reduction)}) *
        static_cast<double>(std::max<Eigen::Index>(target_channel_count, 1));
    if (variance_reduction < -reduction_tolerance ||
        !std::isfinite(variance_reduction) || !std::isfinite(target_variance)) {
        return std::nullopt;
    }
    if (variance_reduction < 0.0) variance_reduction = 0.0;

    return JointObservationVarianceReduction{variance_reduction,
                                             target_variance};
}

std::optional<JointObservationVarianceReduction>
jointObservationVarianceReduction(
    const Eigen::MatrixXd& posterior_covariance, const Eigen::Index query_count,
    const Eigen::Index dimensions, const Eigen::Index candidate_query,
    const std::vector<Eigen::Index>& target_queries,
    const double noise_variance)
{
    return jointObservationVarianceReductionImpl(
        posterior_covariance, query_count, dimensions, candidate_query,
        target_queries, noise_variance, /*first_target_channel=*/0);
}

std::optional<JointObservationVarianceReduction>
jointObservationForceVarianceReduction(
    const Eigen::MatrixXd& posterior_covariance, const Eigen::Index query_count,
    const Eigen::Index dimensions, const Eigen::Index candidate_query,
    const std::vector<Eigen::Index>& target_queries,
    const double noise_variance)
{
    if (dimensions <= 0) return std::nullopt;
    return jointObservationVarianceReductionImpl(
        posterior_covariance, query_count, dimensions, candidate_query,
        target_queries, noise_variance, /*first_target_channel=*/1);
}

}  // namespace gpr
