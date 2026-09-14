// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands

#include "SpeciesEnvironmentKernel.h"

#include <limits>

#include "../linalg/MpiCollectives.h"
#include "GaussianEnvironmentWeights.h"

namespace gpr {

namespace {
std::vector<Eigen::MatrixXd> environmentBlocks(
    const AtomicEnvironments& left, const AtomicEnvironments& right,
    const SpeciesEnvironmentKernel::LengthScales& length_scales,
    double magnitude_variance, const std::vector<int>& channels)
{
    const Eigen::Index dl = left.jacobians.front().rows();
    const Eigen::Index dr = right.jacobians.front().rows();
    std::vector<Eigen::MatrixXd> result(channels.size(),
                                        Eigen::MatrixXd::Zero(1 + dl, 1 + dr));
    if (magnitude_variance == 0.0) return result;
    std::vector<Eigen::MatrixXd> weighted_right(
        channels.size(), Eigen::MatrixXd(dr, right.values.cols()));
    std::vector<std::size_t> active;
    active.reserve(channels.size());
    for (Eigen::Index a = 0; a < left.values.rows(); ++a) {
        const int species = left.atomic_numbers[a];
        active.clear();
        for (std::size_t channel = 0; channel < channels.size(); ++channel) {
            if (channels[channel] == 0 || channels[channel] == species) {
                active.push_back(channel);
                weighted_right[channel].setZero();
            }
        }
        if (active.empty()) continue;
        const auto found = length_scales.find(species);
        const double length =
            found == length_scales.end() ? 1.0 : found->second;
        const double inverse_variance = 1.0 / (length * length);
        const auto& ja = left.jacobians[a];
        for (Eigen::Index b = 0; b < right.values.rows(); ++b) {
            if (species != right.atomic_numbers[b]) continue;
            const Eigen::VectorXd difference =
                (left.values.row(a) - right.values.row(b)).transpose();
            const double distance = inverse_variance * difference.squaredNorm();
            const double k = magnitude_variance * std::exp(-0.5 * distance);
            const detail::GaussianEnvironmentWeights weights{distance, k};
            const auto& jb = right.jacobians[b];
            const Eigen::VectorXd l = ja * difference;
            const Eigen::VectorXd r = jb * difference;
            for (const auto channel: active) {
                const bool derivative = channels[channel] != 0;
                const double energy_weight = weights.energy(derivative);
                const double gradient_weight = weights.gradient(derivative);
                const double product_weight = weights.product(derivative);
                auto& block = result[channel];
                block(0, 0) += energy_weight * k;
                block.block(1, 0, dl, 1).noalias() -=
                    gradient_weight * k * inverse_variance * l;
                block.block(0, 1, 1, dr).noalias() +=
                    gradient_weight * k * inverse_variance * r.transpose();
                weighted_right[channel].noalias() +=
                    (k * inverse_variance * gradient_weight) * jb;
                block.bottomRightCorner(dl, dr).noalias() -=
                    k * inverse_variance *
                    (product_weight * inverse_variance * l * r.transpose());
            }
        }
        // Linear Jacobian contraction uses one weighted Gram product for each
        // requested covariance or species derivative at this left environment.
        for (const auto channel: active)
            result[channel].bottomRightCorner(dl, dr).noalias() +=
                ja * weighted_right[channel].transpose();
    }
    return result;
}
}  // namespace

Eigen::MatrixXd SpeciesEnvironmentKernel::energyGradientBlock(
    const AtomicEnvironments& left, const AtomicEnvironments& right,
    const LengthScales& length_scales, double magnitude_variance,
    int log_length_species)
{
    validateEnvironments(left);
    validateEnvironments(right);
    if (left.values.cols() != right.values.cols())
        throw std::invalid_argument(
            "atomic descriptor feature dimensions differ");
    validateParameters(length_scales, magnitude_variance);
    auto blocks = environmentBlocks(left, right, length_scales,
                                    magnitude_variance, {log_length_species});
    return std::move(blocks.front());
}

std::vector<Eigen::MatrixXd> SpeciesEnvironmentKernel::jointChannels(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& channels, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution)
{
    if (context.nprocs <= 0 || context.rank < 0 ||
        context.rank >= context.nprocs ||
        (context.is_distributed() && context.comm == linalg::kMpiCommNull))
        throw std::invalid_argument(
            "invalid environment fitting process group");
    if (environments.empty())
        return std::vector<Eigen::MatrixXd>(channels.size());
    validateParameters(length_scales, magnitude_variance);
    const Eigen::Index dimensions = validateEnvironments(environments.front());
    const Eigen::Index features = environments.front().values.cols();
    for (const auto& environment: environments) {
        if (validateEnvironments(environment) != dimensions ||
            environment.values.cols() != features)
            throw std::invalid_argument(
                "environment rows have incompatible dimensions");
    }
    const Eigen::Index count = environments.size();
    std::vector<Eigen::MatrixXd> result(
        channels.size(),
        Eigen::MatrixXd(count * (dimensions + 1), count * (dimensions + 1)));
    if (context.is_distributed())
        for (auto& matrix: result)
            matrix.setZero();
    std::vector<std::pair<Eigen::Index, Eigen::Index>> pairs;
    Eigen::Index pair = 0;
    for (Eigen::Index i = 0; i < count; ++i) {
        for (Eigen::Index j = 0; j <= i; ++j) {
            if (pair++ % context.nprocs != context.rank) continue;
            pairs.emplace_back(i, j);
        }
    }
    std::exception_ptr failure;
    try {
        execution.forEach(pairs.size(), [&](std::size_t index) {
            const auto [i, j] = pairs[index];
            const auto blocks =
                environmentBlocks(environments[i], environments[j],
                                  length_scales, magnitude_variance, channels);
            for (std::size_t channel = 0; channel < channels.size();
                 ++channel) {
                const auto& block = blocks[channel];
                for (Eigen::Index a = 0; a <= dimensions; ++a)
                    for (Eigen::Index b = 0; b <= dimensions; ++b) {
                        result[channel](a * count + i, b * count + j) =
                            block(a, b);
                        result[channel](b * count + j, a * count + i) =
                            block(a, b);
                    }
            }
        });
    } catch (...) {
        failure = std::current_exception();
    }
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (context.is_distributed()) {
        int failed = failure ? 1 : 0;
        if (MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX,
                          context.comm) != MPI_SUCCESS)
            throw std::runtime_error(
                "could not share environment assembly status");
        if (failed && !failure)
            throw std::runtime_error(
                "environment assembly failed on another rank");
    }
#endif
    if (failure) std::rethrow_exception(failure);
    if (context.is_distributed()) {
        constexpr Eigen::Index maximum = std::numeric_limits<int>::max();
        for (auto& matrix: result)
            for (Eigen::Index offset = 0; offset < matrix.size();) {
                const int entries =
                    static_cast<int>(std::min(maximum, matrix.size() - offset));
                linalg::disjoint_sum_bcast(matrix.data() + offset, entries,
                                           context);
                offset += entries;
            }
    }
    return result;
}

Eigen::MatrixXd SpeciesEnvironmentKernel::jointFromEnvironments(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    int log_length_species)
{
    return jointFromEnvironments(environments, length_scales,
                                 magnitude_variance, log_length_species,
                                 linalg::LocalExecutor{});
}

Eigen::MatrixXd SpeciesEnvironmentKernel::jointFromEnvironments(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    int log_length_species, const linalg::LocalExecutor& execution)
{
    auto result = jointChannels(environments, length_scales, magnitude_variance,
                                {log_length_species},
                                linalg::MpiContext::local(), execution);
    return std::move(result.front());
}

std::vector<Eigen::MatrixXd>
SpeciesEnvironmentKernel::jointWithLogLengthDerivatives(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& species)
{
    return jointWithLogLengthDerivatives(environments, length_scales,
                                         magnitude_variance, species,
                                         linalg::MpiContext::local());
}

std::vector<Eigen::MatrixXd>
SpeciesEnvironmentKernel::jointWithLogLengthDerivatives(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& species, const linalg::MpiContext& context)
{
    return jointWithLogLengthDerivatives(environments, length_scales,
                                         magnitude_variance, species, context,
                                         linalg::LocalExecutor{});
}

std::vector<Eigen::MatrixXd>
SpeciesEnvironmentKernel::jointWithLogLengthDerivatives(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& species, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution)
{
    if (std::any_of(species.begin(), species.end(),
                    [](int value) { return value <= 0; }))
        throw std::invalid_argument(
            "log-length derivatives require positive species");
    std::vector<int> channels{0};
    channels.insert(channels.end(), species.begin(), species.end());
    return jointChannels(environments, length_scales, magnitude_variance,
                         channels, context, execution);
}

Eigen::MatrixXd SpeciesEnvironmentKernel::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    if (left_channel < -1 || left_channel >= left_positions.cols() ||
        right_channel < -1 || right_channel >= right_positions.cols())
        throw std::invalid_argument("atomic covariance channel is invalid");
    const auto left = evaluate(left_positions);
    const auto right = evaluate(right_positions);
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Zero(left_positions.rows(), right_positions.rows());
    execution_.forEach(result.size(), [&](std::size_t pair) {
        const Eigen::Index i = pair / result.cols();
        const Eigen::Index j = pair % result.cols();
        if (left[i].values.cols() != right[j].values.cols())
            throw std::invalid_argument(
                "atomic descriptor feature dimensions differ");
        for (Eigen::Index a = 0; a < left[i].values.rows(); ++a) {
            const int species = left[i].atomic_numbers[a];
            const auto found = length_scales_.find(species);
            const double length =
                found == length_scales_.end() ? 1.0 : found->second;
            const double inverse_variance = 1.0 / (length * length);
            for (Eigen::Index b = 0; b < right[j].values.rows(); ++b) {
                if (species != right[j].atomic_numbers[b]) continue;
                const Eigen::VectorXd difference =
                    (left[i].values.row(a) - right[j].values.row(b))
                        .transpose();
                const double k =
                    magnitude_variance_ * std::exp(-0.5 * inverse_variance *
                                                   difference.squaredNorm());
                // A selected channel contracts only its Jacobian row;
                // energy covariance requires no Jacobian product.
                if (left_channel < 0 && right_channel < 0) {
                    result(i, j) += k;
                    continue;
                }
                const auto& ja = left[i].jacobians[a];
                const auto& jb = right[j].jacobians[b];
                const double l = left_channel < 0
                                     ? 0.0
                                     : ja.row(left_channel).dot(difference);
                const double r = right_channel < 0
                                     ? 0.0
                                     : jb.row(right_channel).dot(difference);
                if (left_channel < 0)
                    result(i, j) += k * inverse_variance * r;
                else if (right_channel < 0)
                    result(i, j) -= k * inverse_variance * l;
                else
                    result(i, j) +=
                        k * inverse_variance *
                        (ja.row(left_channel).dot(jb.row(right_channel)) -
                         inverse_variance * l * r);
            }
        }
    });
    return result;
}

}  // namespace gpr
