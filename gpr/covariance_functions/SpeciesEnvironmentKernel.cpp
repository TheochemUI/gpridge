// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "SpeciesEnvironmentKernel.h"

#include <Eigen/QR>
#include <algorithm>
#include <limits>
#include <map>
#include <utility>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#include "../linalg/CollectiveAssembly.h"
#include "../linalg/CompensatedSum.h"
#include "../linalg/MpiCollectives.h"
#include "EnvironmentGpuApi.h"
#include "GaussianEnvironmentWeights.h"

namespace gpr {

namespace {
/// Both radial functions, including log-length weights, underflow to zero
/// past this length-scaled squared distance. Beyond it the polynomial
/// prefactor overflows and Inf * 0 becomes NaN.
constexpr double kVanishedRadialDistance = 1.0e8;

[[nodiscard]] bool vanishedRadialDistance(double distance) noexcept
{
    return !std::isfinite(distance) || distance > kVanishedRadialDistance;
}

/// Scratch storage belongs to one assembly worker and contains no query state.
struct EnvironmentBlockWorkspace {
    using FeatureRows =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    std::vector<Eigen::MatrixXd> result;
    std::vector<Eigen::MatrixXd> left_projected, right_projected;
    std::vector<std::pair<Eigen::Index, std::size_t>> contractions;
    struct ElementGroup {
        std::vector<Eigen::Index> left, right;
        Eigen::Index row_begin = 0, row_count = 0;
    };
    std::map<int, ElementGroup> elements;
    std::vector<Eigen::Index> contraction_offsets, contraction_counts;
    std::vector<Eigen::Index> left_ordinals, right_ordinals;
    Eigen::MatrixXd left_differences, right_differences;
    Eigen::MatrixXd distances, kernel_values, packed_right, jacobian_weights;
    FeatureRows weighted_right;
    Eigen::VectorXd inverse_variance;
};

void environmentBlocks(
    const AtomicEnvironments& left, const AtomicEnvironments& right,
    const SpeciesEnvironmentKernel::LengthScales& length_scales,
    double magnitude_variance, const std::vector<int>& channels,
    EnvironmentBlockWorkspace& workspace, bool matern52)
{
    const Eigen::Index dl = left.jacobians.front().rows();
    const Eigen::Index dr = right.jacobians.front().rows();
    auto& result = workspace.result;
    result.resize(channels.size());
    for (auto& block: result)
        block.setZero(1 + dl, 1 + dr);
    if (magnitude_variance == 0.0) return;
    const Eigen::Index na = left.values.rows(), nb = right.values.rows();
    const Eigen::Index features = left.values.cols();
    workspace.contractions.clear();
    workspace.contraction_offsets.resize(na);
    workspace.contraction_counts.resize(na);
    workspace.left_ordinals.resize(na);
    workspace.right_ordinals.resize(nb);
    workspace.inverse_variance.resize(na);
    for (auto& [species, group]: workspace.elements) {
        group.left.clear();
        group.right.clear();
    }
    for (Eigen::Index a = 0; a < na; ++a) {
        auto& group = workspace.elements[left.atomic_numbers[a]];
        workspace.left_ordinals[a] = group.left.size();
        group.left.push_back(a);
    }
    for (Eigen::Index b = 0; b < nb; ++b) {
        auto& group = workspace.elements[right.atomic_numbers[b]];
        workspace.right_ordinals[b] = group.right.size();
        group.right.push_back(b);
    }
    for (auto& [species, group]: workspace.elements) {
        group.row_begin = workspace.contractions.size();
        const auto found = length_scales.find(species);
        const double length =
            found == length_scales.end() ? 1.0 : found->second;
        for (const auto a: group.left) {
            workspace.inverse_variance(a) = 1.0 / (length * length);
            workspace.contraction_offsets[a] = workspace.contractions.size();
            for (std::size_t channel = 0; channel < channels.size(); ++channel)
                if (channels[channel] == 0 || channels[channel] == species)
                    workspace.contractions.emplace_back(a, channel);
            workspace.contraction_counts[a] = workspace.contractions.size() -
                                              workspace.contraction_offsets[a];
        }
        group.row_count = workspace.contractions.size() - group.row_begin;
    }
    if (workspace.contractions.empty()) return;

    workspace.left_projected.resize(na);
    workspace.right_projected.resize(nb);
    workspace.distances.resize(na, nb);
    workspace.kernel_values.resize(na, nb);
    workspace.weighted_right.setZero(workspace.contractions.size(),
                                     dr * features);
    for (const auto& [species, group]: workspace.elements) {
        if (group.left.empty() || group.right.empty() || group.row_count == 0)
            continue;
        const Eigen::Index nl = group.left.size(), nr = group.right.size();
        workspace.left_differences.resize(features, nr);
        workspace.right_differences.resize(features, nl);
        for (const auto a: group.left) {
            for (Eigen::Index j = 0; j < nr; ++j) {
                const auto b = group.right[j];
                workspace.left_differences.col(j) =
                    (left.values.row(a) - right.values.row(b)).transpose();
                const double distance =
                    workspace.inverse_variance(a) *
                    workspace.left_differences.col(j).squaredNorm();
                if (vanishedRadialDistance(distance)) {
                    workspace.left_differences.col(j).setZero();
                    workspace.distances(a, b) = 0.0;
                    workspace.kernel_values(a, b) = 0.0;
                } else {
                    workspace.distances(a, b) = distance;
                    workspace.kernel_values(a, b) =
                        detail::GaussianEnvironmentWeights::baseKernel(
                            magnitude_variance, distance, matern52);
                }
            }
            workspace.left_projected[a].noalias() =
                left.jacobians[a] * workspace.left_differences;
        }
        workspace.packed_right.resize(nr, dr * features);
        for (Eigen::Index j = 0; j < nr; ++j) {
            const auto b = group.right[j];
            for (Eigen::Index i = 0; i < nl; ++i) {
                workspace.right_differences.col(i) =
                    (left.values.row(group.left[i]) - right.values.row(b))
                        .transpose();
                const double distance =
                    workspace.inverse_variance(group.left[i]) *
                    workspace.right_differences.col(i).squaredNorm();
                if (vanishedRadialDistance(distance))
                    workspace.right_differences.col(i).setZero();
            }
            workspace.right_projected[b].noalias() =
                right.jacobians[b] * workspace.right_differences;
            const auto& jacobian = right.jacobians[b];
            workspace.packed_right.row(j) =
                Eigen::Map<const Eigen::VectorXd>(jacobian.data(),
                                                  jacobian.size())
                    .transpose();
        }
        workspace.jacobian_weights.resize(group.row_count, nr);
        for (Eigen::Index i = 0; i < group.row_count; ++i) {
            const auto [a, channel] =
                workspace.contractions[group.row_begin + i];
            for (Eigen::Index j = 0; j < nr; ++j) {
                const auto b = group.right[j];
                const double k = workspace.kernel_values(a, b);
                const detail::GaussianEnvironmentWeights weights{
                    workspace.distances(a, b), k, matern52};
                workspace.jacobian_weights(i, j) =
                    k * workspace.inverse_variance(a) *
                    weights.gradient(channels[channel] != 0);
            }
        }
        // Different central elements have zero covariance. Each product
        // forms weighted right Jacobians within one element block.
        workspace.weighted_right.middleRows(group.row_begin, group.row_count)
            .noalias() = workspace.jacobian_weights * workspace.packed_right;
    }
    for (Eigen::Index a = 0; a < na; ++a) {
        const double inverse_variance = workspace.inverse_variance(a);
        const auto& ja = left.jacobians[a];
        if (workspace.contraction_counts[a] == 0) continue;
        const auto end =
            workspace.contraction_offsets[a] + workspace.contraction_counts[a];
        for (Eigen::Index b = 0; b < nb; ++b) {
            if (left.atomic_numbers[a] != right.atomic_numbers[b]) continue;
            const double k = workspace.kernel_values(a, b);
            const detail::GaussianEnvironmentWeights weights{
                workspace.distances(a, b), k, matern52};
            const auto l =
                workspace.left_projected[a].col(workspace.right_ordinals[b]);
            const auto r =
                workspace.right_projected[b].col(workspace.left_ordinals[a]);
            for (Eigen::Index row = workspace.contraction_offsets[a]; row < end;
                 ++row) {
                const auto channel = workspace.contractions[row].second;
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
                block.bottomRightCorner(dl, dr).noalias() -=
                    k * inverse_variance *
                    (product_weight * inverse_variance * l * r.transpose());
            }
        }
        for (Eigen::Index row = workspace.contraction_offsets[a]; row < end;
             ++row) {
            const auto channel = workspace.contractions[row].second;
            const Eigen::Map<const Eigen::MatrixXd> weighted(
                workspace.weighted_right.data() + row * dr * features, dr,
                features);
            result[channel].bottomRightCorner(dl, dr).noalias() +=
                ja * weighted.transpose();
        }
    }
}
std::vector<Eigen::MatrixXd> environmentBlocks(
    const AtomicEnvironments& left, const AtomicEnvironments& right,
    const SpeciesEnvironmentKernel::LengthScales& length_scales,
    double magnitude_variance, const std::vector<int>& channels, bool matern52)
{
    EnvironmentBlockWorkspace workspace;
    environmentBlocks(left, right, length_scales, magnitude_variance, channels,
                      workspace, matern52);
    return std::move(workspace.result);
}

struct PackedEnvironments {
    std::vector<int> species;
    std::vector<double> values, jacobians, inverse_variance;
    detail::EnvironmentBatchView view{};

    PackedEnvironments(const std::vector<AtomicEnvironments>& environments,
                       const SpeciesEnvironmentKernel::LengthScales& lengths)
    {
        const auto& first = environments.front();
        Eigen::Index atoms = 0;
        for (const auto& row: environments)
            atoms = std::max(atoms, row.values.rows());
        const Eigen::Index dimensions = first.jacobians.front().rows();
        const Eigen::Index features = first.values.cols();
        for (const std::size_t extent:
             {environments.size(), std::size_t(atoms), std::size_t(dimensions),
              std::size_t(features)})
            if (extent > std::size_t(std::numeric_limits<int>::max()))
                throw std::length_error(
                    "GPU environment dimension exceeds its ABI");
        const std::size_t count = environments.size() * atoms;
        species.resize(count);
        inverse_variance.resize(count, 1.0);
        values.resize(count * features);
        jacobians.resize(count * dimensions * features);
        for (std::size_t configuration = 0; configuration < environments.size();
             ++configuration) {
            const auto& row = environments[configuration];
            if (row.values.cols() != features)
                throw std::invalid_argument(
                    "atomic descriptor feature dimensions differ");
            for (Eigen::Index atom = 0; atom < row.values.rows(); ++atom) {
                const std::size_t offset = configuration * atoms + atom;
                const int number = row.atomic_numbers[atom];
                species[offset] = number;
                const auto found = lengths.find(number);
                const double length =
                    found == lengths.end() ? 1.0 : found->second;
                inverse_variance[offset] = 1.0 / (length * length);
                for (Eigen::Index feature = 0; feature < features; ++feature)
                    values[offset * features + feature] =
                        row.values(atom, feature);
                const auto& jacobian = row.jacobians[atom];
                std::copy_n(jacobian.data(), jacobian.size(),
                            jacobians.data() + offset * dimensions * features);
            }
        }
        view = {static_cast<int>(environments.size()),
                static_cast<int>(atoms),
                static_cast<int>(dimensions),
                static_cast<int>(features),
                species.data(),
                values.data(),
                jacobians.data(),
                inverse_variance.data()};
    }
};

template <class Scatter>
void assemblePairs(
    const std::vector<AtomicEnvironments>& left,
    const std::vector<AtomicEnvironments>& right,
    const std::vector<std::pair<Eigen::Index, Eigen::Index>>& pairs,
    const SpeciesEnvironmentKernel::LengthScales& lengths, double magnitude,
    const std::vector<int>& channels, const linalg::LocalExecutor& execution,
    const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
    bool matern52, const Scatter& scatter)
{
    if (pairs.empty()) return;
    const Eigen::Index features = left.front().values.cols();
    for (const auto* environments: {&left, &right})
        for (const auto& environment: *environments)
            if (environment.values.cols() != features)
                throw std::invalid_argument(
                    "atomic descriptor feature dimensions differ");
    if (!device) {
        const std::size_t workers = std::min(
            pairs.size(), static_cast<std::size_t>(execution.concurrency()));
        execution.forEach(workers, [&](std::size_t worker) {
            EnvironmentBlockWorkspace workspace;
            for (std::size_t index = worker; index < pairs.size();
                 index += workers) {
                const auto [i, j] = pairs[index];
                environmentBlocks(left[i], right[j], lengths, magnitude,
                                  channels, workspace, matern52);
                for (std::size_t channel = 0; channel < channels.size();
                     ++channel)
                    scatter(i, j, channel, workspace.result[channel]);
            }
        });
        return;
    }
    const PackedEnvironments packed_left(left, lengths);
    const auto packed_right =
        &left == &right ? nullptr
                        : std::make_unique<PackedEnvironments>(right, lengths);
    std::vector<int> left_indices, right_indices;
    left_indices.reserve(pairs.size());
    right_indices.reserve(pairs.size());
    for (const auto& [i, j]: pairs) {
        left_indices.push_back(static_cast<int>(i));
        right_indices.push_back(static_cast<int>(j));
    }
    const detail::EnvironmentPairBatch batch{
        packed_left.view,
        packed_right ? packed_right->view : packed_left.view,
        left_indices.data(),
        right_indices.data(),
        channels.data(),
        static_cast<int>(channels.size()),
        pairs.size(),
        magnitude,
        matern52};
    const std::size_t dl = batch.left.dimensions, dr = batch.right.dimensions;
    const std::size_t block_size = (dl + 1) * (dr + 1);
    std::vector<double> blocks(pairs.size() * channels.size() * block_size);
    device->assemble(batch, blocks);
    execution.forEach(pairs.size(), [&](std::size_t index) {
        const auto [i, j] = pairs[index];
        for (std::size_t channel = 0; channel < channels.size(); ++channel) {
            const Eigen::Map<const Eigen::MatrixXd> block(
                blocks.data() +
                    (index * channels.size() + channel) * block_size,
                dl + 1, dr + 1);
            scatter(i, j, channel, block);
        }
    });
}

using linalg::assembleCollectively;

/// Configuration pairs this rank owns out of a rectangular index product.
std::vector<std::pair<Eigen::Index, Eigen::Index>> ownedPairs(
    Eigen::Index rows, Eigen::Index columns, bool lower_triangle,
    const linalg::MpiContext& context)
{
    std::vector<std::pair<Eigen::Index, Eigen::Index>> pairs;
    Eigen::Index pair = 0;
    for (Eigen::Index i = 0; i < rows; ++i)
        for (Eigen::Index j = 0; j < (lower_triangle ? i + 1 : columns); ++j) {
            if (pair++ % context.nprocs != context.rank) continue;
            pairs.emplace_back(i, j);
        }
    return pairs;
}
}  // namespace

Eigen::MatrixXd SpeciesEnvironmentKernel::energyGradientBlock(
    const AtomicEnvironments& left, const AtomicEnvironments& right,
    const LengthScales& length_scales, double magnitude_variance,
    int log_length_species, bool matern52)
{
    validateEnvironments(left);
    validateEnvironments(right);
    if (left.values.cols() != right.values.cols())
        throw std::invalid_argument(
            "atomic descriptor feature dimensions differ");
    validateParameters(length_scales, magnitude_variance);
    auto blocks =
        environmentBlocks(left, right, length_scales, magnitude_variance,
                          {log_length_species}, matern52);
    return std::move(blocks.front());
}

std::vector<Eigen::MatrixXd> SpeciesEnvironmentKernel::jointChannels(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& channels, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution,
    const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
    bool matern52)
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
        assemblePairs(environments, environments, pairs, length_scales,
                      magnitude_variance, channels, execution, device, matern52,
                      [&](Eigen::Index i, Eigen::Index j, std::size_t channel,
                          const auto& block) {
                          for (Eigen::Index a = 0; a <= dimensions; ++a)
                              for (Eigen::Index b = 0; b <= dimensions; ++b) {
                                  result[channel](a * count + i,
                                                  b * count + j) = block(a, b);
                                  result[channel](b * count + j,
                                                  a * count + i) = block(a, b);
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
    int log_length_species, bool matern52)
{
    return jointFromEnvironments(environments, length_scales,
                                 magnitude_variance, log_length_species,
                                 linalg::LocalExecutor{}, matern52);
}

Eigen::MatrixXd SpeciesEnvironmentKernel::jointFromEnvironments(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    int log_length_species, const linalg::LocalExecutor& execution,
    bool matern52)
{
    return jointFromEnvironments(
        environments, length_scales, magnitude_variance, log_length_species,
        execution, linalg::configuredEnvironmentGpu(), matern52);
}

Eigen::MatrixXd SpeciesEnvironmentKernel::jointFromEnvironments(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    int log_length_species, const linalg::LocalExecutor& execution,
    const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
    bool matern52)
{
    auto result = jointChannels(
        environments, length_scales, magnitude_variance, {log_length_species},
        linalg::MpiContext::local(), execution, device, matern52);
    return std::move(result.front());
}

std::vector<Eigen::MatrixXd>
SpeciesEnvironmentKernel::jointWithLogLengthDerivatives(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& species, bool matern52)
{
    return jointWithLogLengthDerivatives(environments, length_scales,
                                         magnitude_variance, species,
                                         linalg::MpiContext::local(), matern52);
}

std::vector<Eigen::MatrixXd>
SpeciesEnvironmentKernel::jointWithLogLengthDerivatives(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& species, const linalg::MpiContext& context,
    bool matern52)
{
    return jointWithLogLengthDerivatives(environments, length_scales,
                                         magnitude_variance, species, context,
                                         linalg::LocalExecutor{}, matern52);
}

std::vector<Eigen::MatrixXd>
SpeciesEnvironmentKernel::jointWithLogLengthDerivatives(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& species, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution, bool matern52)
{
    return jointWithLogLengthDerivatives(
        environments, length_scales, magnitude_variance, species, context,
        execution, linalg::configuredEnvironmentGpu(), matern52);
}

std::vector<Eigen::MatrixXd>
SpeciesEnvironmentKernel::jointWithLogLengthDerivatives(
    const std::vector<AtomicEnvironments>& environments,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& species, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution,
    const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
    bool matern52)
{
    if (std::any_of(species.begin(), species.end(),
                    [](int value) { return value <= 0; }))
        throw std::invalid_argument(
            "log-length derivatives require positive species");
    std::vector<int> channels{0};
    channels.insert(channels.end(), species.begin(), species.end());
    return jointChannels(environments, length_scales, magnitude_variance,
                         channels, context, execution, device, matern52);
}

namespace {
/// M <- scale (M + M^T), in place: the projected tensors are symmetric by
/// construction and a square temporary of their size is not affordable.
void symmetrizeInPlace(Eigen::MatrixXd& matrix, double scale)
{
    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
        for (Eigen::Index column = 0; column <= row; ++column) {
            const double value =
                scale * (matrix(row, column) + matrix(column, row));
            matrix(row, column) = value;
            matrix(column, row) = value;
        }
}

/// Distinct, in-range inducing configurations in ascending order.
std::vector<Eigen::Index> inducingRows(const std::vector<Eigen::Index>& rows,
                                       Eigen::Index count)
{
    std::vector<Eigen::Index> result = rows;
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    for (const auto row: result)
        if (row < 0 || row >= count)
            throw std::invalid_argument(
                "inducing configuration index is out of range");
    return result;
}
}  // namespace

std::vector<Eigen::MatrixXd>
SpeciesEnvironmentKernel::sparseJointWithLogLengthDerivatives(
    const std::vector<AtomicEnvironments>& environments,
    const std::vector<Eigen::Index>& inducing,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& species, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution,
    const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
    bool matern52)
{
    if (std::any_of(species.begin(), species.end(),
                    [](int value) { return value <= 0; }))
        throw std::invalid_argument(
            "log-length derivatives require positive species");
    const Eigen::Index count = static_cast<Eigen::Index>(environments.size());
    const auto rows = inducingRows(inducing, count);
    const Eigen::Index basis_count = static_cast<Eigen::Index>(rows.size());
    // Every configuration inducing is the exact model; take the exact path so
    // that small fixtures and early iterations keep their present tensors.
    if (basis_count >= count || basis_count == 0)
        return jointWithLogLengthDerivatives(
            environments, length_scales, magnitude_variance, species, context,
            execution, device, matern52);
    if (context.nprocs <= 0 || context.rank < 0 ||
        context.rank >= context.nprocs ||
        (context.is_distributed() && context.comm == linalg::kMpiCommNull))
        throw std::invalid_argument(
            "invalid environment fitting process group");
    validateParameters(length_scales, magnitude_variance);
    const Eigen::Index dimensions = validateEnvironments(environments.front());
    const Eigen::Index features = environments.front().values.cols();
    for (const auto& environment: environments)
        if (validateEnvironments(environment) != dimensions ||
            environment.values.cols() != features)
            throw std::invalid_argument(
                "environment rows have incompatible dimensions");
    std::vector<int> channels{0};
    channels.insert(channels.end(), species.begin(), species.end());
    const std::size_t channel_count = channels.size();
    const Eigen::Index blocks = dimensions + 1;

    std::vector<AtomicEnvironments> basis;
    basis.reserve(rows.size());
    for (const auto row: rows)
        basis.push_back(environments[row]);

    // K(P, Z) and its log-length derivatives: one configuration pair per
    // (configuration, inducing configuration) instead of one per pair.
    std::vector<Eigen::MatrixXd> cross(
        channel_count,
        Eigen::MatrixXd::Zero(count * blocks, basis_count * blocks));
    assembleCollectively(context, cross, [&] {
        assemblePairs(
            environments, basis, ownedPairs(count, basis_count, false, context),
            length_scales, magnitude_variance, channels, execution, device,
            matern52,
            [&](Eigen::Index i, Eigen::Index j, std::size_t channel,
                const auto& block) {
                for (Eigen::Index a = 0; a <= dimensions; ++a)
                    for (Eigen::Index b = 0; b <= dimensions; ++b)
                        cross[channel](a * count + i, b * basis_count + j) =
                            block(a, b);
            });
    });

    // Each configuration's own block, which the projection reproduces only
    // for the inducing configurations.
    std::vector<Eigen::MatrixXd> self(
        channel_count, Eigen::MatrixXd::Zero(count * blocks, blocks));
    assembleCollectively(context, self, [&] {
        std::vector<std::pair<Eigen::Index, Eigen::Index>> pairs;
        for (Eigen::Index i = 0; i < count; ++i)
            if (i % context.nprocs == context.rank) pairs.emplace_back(i, i);
        assemblePairs(environments, environments, pairs, length_scales,
                      magnitude_variance, channels, execution, device, matern52,
                      [&](Eigen::Index i, Eigen::Index, std::size_t channel,
                          const auto& block) {
                          for (Eigen::Index a = 0; a <= dimensions; ++a)
                              for (Eigen::Index b = 0; b <= dimensions; ++b)
                                  self[channel](a * count + i, b) = block(a, b);
                      });
    });

    // K(Z, Z) and its derivatives are the inducing rows of the cross tensors.
    std::vector<Eigen::MatrixXd> inner(channel_count);
    for (std::size_t channel = 0; channel < channel_count; ++channel) {
        inner[channel].resize(basis_count * blocks, basis_count * blocks);
        for (Eigen::Index a = 0; a <= dimensions; ++a)
            for (Eigen::Index p = 0; p < basis_count; ++p)
                inner[channel].row(a * basis_count + p) = cross[channel].row(
                    a * count + rows[static_cast<std::size_t>(p)]);
    }

    Eigen::MatrixXd gram =
        0.5 * (inner.front() + inner.front().transpose().eval());
    // Descriptor Jacobians give the inducing covariance exact null modes.
    // Its minimum-norm solve projects onto the supported features without
    // adding observation noise to the inducing configurations.
    const Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> factor(gram);
    // A = K(P, Z) K(Z, Z)^+; the projection is A K(Z, P).
    const Eigen::MatrixXd weights =
        factor.solve(cross.front().transpose()).transpose();
    if (!weights.allFinite())
        throw std::runtime_error(
            "inducing environment covariance solve is not finite");
    std::vector<Eigen::MatrixXd> result(channel_count);
    for (std::size_t channel = 0; channel < channel_count; ++channel) {
        Eigen::MatrixXd& out = result[channel];
        if (channel == 0) {
            out.noalias() = weights * cross.front().transpose();
            symmetrizeInPlace(out, 0.5);
        } else {
            // dQ = dK_PZ A^T + A dK_ZP - A dK_ZZ A^T, which is C A^T + A C^T
            // for C = dK_PZ - A dK_ZZ / 2: one product against the wide
            // factor per parameter rather than three, and no square
            // temporary.
            Eigen::MatrixXd narrow = cross[channel];
            narrow.noalias() -= 0.5 * (weights * inner[channel]);
            out.noalias() = narrow * weights.transpose();
            symmetrizeInPlace(out, 1.0);
        }
        // A block touching an inducing configuration is exactly its supplied
        // cross covariance. Retain those entries and their derivatives
        // directly so the projection solve cannot perturb conditioning data.
        for (Eigen::Index p = 0; p < basis_count; ++p) {
            const Eigen::Index j = rows[static_cast<std::size_t>(p)];
            for (Eigen::Index i = 0; i < count; ++i)
                for (Eigen::Index a = 0; a <= dimensions; ++a)
                    for (Eigen::Index b = 0; b <= dimensions; ++b) {
                        const double entry =
                            cross[channel](a * count + i, b * basis_count + p);
                        out(a * count + i, b * count + j) = entry;
                        out(b * count + j, a * count + i) = entry;
                    }
        }
        // The Nystrom gap is positive semidefinite, and block diagonal in the
        // configurations once each configuration's own block is restored, so
        // the prior stays a covariance and every single-geometry variance is
        // the exact one.
        // The write order mirrors the exact assembly's, so an inducing
        // configuration's own block is the exact one entry for entry.
        for (Eigen::Index i = 0; i < count; ++i)
            for (Eigen::Index a = 0; a <= dimensions; ++a)
                for (Eigen::Index b = 0; b <= dimensions; ++b) {
                    const double entry = self[channel](a * count + i, b);
                    out(a * count + i, b * count + i) = entry;
                    out(b * count + i, a * count + i) = entry;
                }
    }
    return result;
}

Eigen::MatrixXd SpeciesEnvironmentKernel::sparseJointFromEnvironments(
    const std::vector<AtomicEnvironments>& environments,
    const std::vector<Eigen::Index>& inducing,
    const LengthScales& length_scales, double magnitude_variance,
    const linalg::LocalExecutor& execution,
    const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
    bool matern52)
{
    auto result = sparseJointWithLogLengthDerivatives(
        environments, inducing, length_scales, magnitude_variance, {},
        linalg::MpiContext::local(), execution, device, matern52);
    return std::move(result.front());
}

namespace {

std::size_t defaultPreparedCacheBudgetBytes() noexcept
{
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        const std::size_t total = static_cast<std::size_t>(pages) *
                                  static_cast<std::size_t>(page_size);
        // Use at most 1/32 of physical host RAM for the fit-scoped cache.
        return std::max<std::size_t>(total / 32, 16ULL * 1024ULL * 1024ULL);
    }
#endif
    return 128ULL * 1024ULL * 1024ULL;
}

SpeciesEnvironmentKernel::PreparedSparseJoint::ConfigPairCache
buildConfigPairCache(const AtomicEnvironments& left,
                     const AtomicEnvironments& right, Eigen::Index li,
                     Eigen::Index rj)
{
    SpeciesEnvironmentKernel::PreparedSparseJoint::ConfigPairCache out;
    out.left = li;
    out.right = rj;
    const Eigen::Index na = left.values.rows();
    const Eigen::Index nb = right.values.rows();
    const Eigen::Index dim = left.jacobians.front().rows();
    std::map<int,
             std::pair<std::vector<Eigen::Index>, std::vector<Eigen::Index>>>
        groups;
    for (Eigen::Index a = 0; a < na; ++a)
        groups[left.atomic_numbers[a]].first.push_back(a);
    for (Eigen::Index b = 0; b < nb; ++b)
        groups[right.atomic_numbers[b]].second.push_back(b);

    std::size_t total_pairs = 0;
    for (const auto& [sp, lr]: groups)
        total_pairs += lr.first.size() * lr.second.size();
    out.pairs.reserve(total_pairs);

    const Eigen::Index features = left.values.cols();
    for (const auto& [sp, lr]: groups) {
        const auto& la = lr.first;
        const auto& rb = lr.second;
        if (la.empty() || rb.empty()) continue;
        const Eigen::Index nl = static_cast<Eigen::Index>(la.size());
        const Eigen::Index nr = static_cast<Eigen::Index>(rb.size());
        // Stack all Jacobians for this element into two contiguous matrices and
        // compute all J_a J_b^T blocks in ONE BLAS GEMM.
        Eigen::MatrixXd j_left(nl * dim, features);
        Eigen::MatrixXd j_right(nr * dim, features);
        for (Eigen::Index i = 0; i < nl; ++i)
            j_left.middleRows(i * dim, dim) = left.jacobians[la[i]];
        for (Eigen::Index j = 0; j < nr; ++j)
            j_right.middleRows(j * dim, dim) = right.jacobians[rb[j]];
        const Eigen::MatrixXd all_grams = j_left * j_right.transpose();

        Eigen::VectorXd diff(features);
        for (Eigen::Index i = 0; i < nl; ++i) {
            const Eigen::Index a = la[i];
            for (Eigen::Index j = 0; j < nr; ++j) {
                const Eigen::Index b = rb[j];
                diff.noalias() =
                    (left.values.row(a) - right.values.row(b)).transpose();
                SpeciesEnvironmentKernel::PreparedSparseJoint::AtomPairInvariant
                    item;
                item.species = sp;
                item.raw_dist2 = diff.squaredNorm();
                item.left_proj.noalias() = left.jacobians[a] * diff;
                item.right_proj.noalias() = right.jacobians[b] * diff;
                item.gram = all_grams.block(i * dim, j * dim, dim, dim);
                out.pairs.push_back(std::move(item));
            }
        }
    }
    return out;
}

void evaluateCachedConfigPair(
    const SpeciesEnvironmentKernel::PreparedSparseJoint::ConfigPairCache& cache,
    Eigen::Index dim,
    const SpeciesEnvironmentKernel::LengthScales& length_scales,
    double magnitude_variance, const std::vector<int>& channels, bool matern52,
    std::vector<Eigen::MatrixXd>& blocks)
{
    blocks.resize(channels.size());
    for (auto& block: blocks)
        block.setZero(1 + dim, 1 + dim);
    if (magnitude_variance == 0.0) return;

    for (const auto& item: cache.pairs) {
        const auto found = length_scales.find(item.species);
        const double length =
            found == length_scales.end() ? 1.0 : found->second;
        const double inv_var = 1.0 / (length * length);
        const double distance = inv_var * item.raw_dist2;
        if (vanishedRadialDistance(distance)) continue;
        const double k = detail::GaussianEnvironmentWeights::baseKernel(
            magnitude_variance, distance, matern52);
        const detail::GaussianEnvironmentWeights weights{distance, k, matern52};
        const double k_inv = k * inv_var;
        for (std::size_t ch = 0; ch < channels.size(); ++ch) {
            if (channels[ch] != 0 && channels[ch] != item.species) continue;
            const bool deriv = channels[ch] != 0;
            const double ew = weights.energy(deriv);
            const double gw = weights.gradient(deriv);
            const double pw = weights.product(deriv);
            auto& block = blocks[ch];
            block(0, 0) += ew * k;
            const double gw_k_inv = gw * k_inv;
            block.block(1, 0, dim, 1).noalias() -= gw_k_inv * item.left_proj;
            block.block(0, 1, 1, dim).noalias() +=
                gw_k_inv * item.right_proj.transpose();
            block.bottomRightCorner(dim, dim).noalias() +=
                gw_k_inv * item.gram -
                (pw * k_inv * inv_var) *
                    (item.left_proj * item.right_proj.transpose());
        }
    }
}

}  // namespace

SpeciesEnvironmentKernel::PreparedSparseJoint
SpeciesEnvironmentKernel::prepareSparseJoint(
    const std::vector<AtomicEnvironments>& environments,
    const std::vector<Eigen::Index>& inducing,
    const linalg::MpiContext& context, const linalg::LocalExecutor& execution,
    const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
    std::size_t max_cache_bytes)
{
    PreparedSparseJoint prepared;
    if (environments.empty() || device != nullptr) return prepared;
    if (context.nprocs <= 0 || context.rank < 0 ||
        context.rank >= context.nprocs ||
        (context.is_distributed() && context.comm == linalg::kMpiCommNull))
        throw std::invalid_argument(
            "invalid environment fitting process group");

    const Eigen::Index count = static_cast<Eigen::Index>(environments.size());
    const Eigen::Index dimensions = validateEnvironments(environments.front());
    const Eigen::Index features = environments.front().values.cols();
    for (const auto& env: environments)
        if (validateEnvironments(env) != dimensions ||
            env.values.cols() != features)
            throw std::invalid_argument(
                "environment rows have incompatible dimensions");

    const auto rows = inducingRows(inducing, count);
    const Eigen::Index basis_count = static_cast<Eigen::Index>(rows.size());
    const bool exact_full = (basis_count >= count || basis_count == 0);

    // Widest same-species count across every geometry. The first
    // geometry alone underestimates mixed-size training sets.
    std::map<int, std::size_t> max_species_counts;
    for (const auto& env: environments) {
        std::map<int, std::size_t> counts;
        for (int species: env.atomic_numbers)
            ++counts[species];
        for (const auto& [species, atoms]: counts) {
            auto& widest = max_species_counts[species];
            if (atoms > widest) widest = atoms;
        }
    }
    std::size_t atom_pairs_per_config_pair = 0;
    for (const auto& entry: max_species_counts) {
        const std::size_t atoms = entry.second;
        if (atoms != 0 &&
            atoms > std::numeric_limits<std::size_t>::max() / atoms) {
            atom_pairs_per_config_pair =
                std::numeric_limits<std::size_t>::max();
            break;
        }
        const std::size_t pairs = atoms * atoms;
        if (atom_pairs_per_config_pair >
            std::numeric_limits<std::size_t>::max() - pairs) {
            atom_pairs_per_config_pair =
                std::numeric_limits<std::size_t>::max();
            break;
        }
        atom_pairs_per_config_pair += pairs;
    }

    const auto cross_pair_list =
        exact_full ? ownedPairs(count, count, true, context)
                   : ownedPairs(count, basis_count, false, context);
    std::vector<std::pair<Eigen::Index, Eigen::Index>> self_pair_list;
    if (!exact_full) {
        for (Eigen::Index i = 0; i < count; ++i)
            if (i % context.nprocs == context.rank)
                self_pair_list.emplace_back(i, i);
    }

    const std::size_t total_config_pairs =
        cross_pair_list.size() + self_pair_list.size();
    const std::size_t bytes_per_atom_pair =
        (static_cast<std::size_t>(dimensions) *
             static_cast<std::size_t>(dimensions) +
         2 * static_cast<std::size_t>(dimensions) + 4) *
        sizeof(double);
    const std::size_t budget = max_cache_bytes > 0
                                   ? max_cache_bytes
                                   : defaultPreparedCacheBudgetBytes();
    std::size_t estimated_bytes = std::numeric_limits<std::size_t>::max();
    if (atom_pairs_per_config_pair == 0 || total_config_pairs == 0) {
        estimated_bytes = 0;
    } else if (total_config_pairs <= std::numeric_limits<std::size_t>::max() /
                                         atom_pairs_per_config_pair) {
        const std::size_t atom_pairs =
            total_config_pairs * atom_pairs_per_config_pair;
        if (bytes_per_atom_pair != 0 &&
            atom_pairs <=
                std::numeric_limits<std::size_t>::max() / bytes_per_atom_pair)
            estimated_bytes = atom_pairs * bytes_per_atom_pair;
    }
    bool enable_cache = estimated_bytes <= budget;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (context.is_distributed()) {
        int enable = enable_cache ? 1 : 0;
        if (MPI_Allreduce(MPI_IN_PLACE, &enable, 1, MPI_INT, MPI_MIN,
                          context.comm) != MPI_SUCCESS)
            throw std::runtime_error(
                "could not agree on the environment geometry cache");
        enable_cache = enable != 0;
    }
#endif
    if (!enable_cache) return prepared;

    prepared.count = count;
    prepared.dimensions = dimensions;
    prepared.inducing_rows = rows;
    prepared.exact_full = exact_full;
    prepared.cross_pairs.resize(cross_pair_list.size());
    execution.forEach(cross_pair_list.size(), [&](std::size_t idx) {
        const auto [i, j] = cross_pair_list[idx];
        const Eigen::Index r_env =
            exact_full ? j : rows[static_cast<std::size_t>(j)];
        prepared.cross_pairs[idx] =
            buildConfigPairCache(environments[i], environments[r_env], i, j);
    });
    if (!exact_full) {
        prepared.self_pairs.resize(self_pair_list.size());
        execution.forEach(self_pair_list.size(), [&](std::size_t idx) {
            const Eigen::Index i = self_pair_list[idx].first;
            prepared.self_pairs[idx] =
                buildConfigPairCache(environments[i], environments[i], i, i);
        });
    }
    prepared.active = true;
    return prepared;
}

std::vector<Eigen::MatrixXd>
SpeciesEnvironmentKernel::evaluatePreparedSparseJoint(
    const PreparedSparseJoint& prepared,
    const std::vector<AtomicEnvironments>& environments,
    const std::vector<Eigen::Index>& inducing,
    const LengthScales& length_scales, double magnitude_variance,
    const std::vector<int>& species, const linalg::MpiContext& context,
    const linalg::LocalExecutor& execution,
    const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
    bool matern52)
{
    if (!prepared.active)
        return sparseJointWithLogLengthDerivatives(
            environments, inducing, length_scales, magnitude_variance, species,
            context, execution, device, matern52);
    if (static_cast<Eigen::Index>(environments.size()) != prepared.count ||
        inducingRows(inducing, prepared.count) != prepared.inducing_rows)
        throw std::invalid_argument(
            "prepared environment cache does not match its configurations");
    if (std::any_of(species.begin(), species.end(),
                    [](int value) { return value <= 0; }))
        throw std::invalid_argument(
            "log-length derivatives require positive species");
    validateParameters(length_scales, magnitude_variance);

    const Eigen::Index count = prepared.count;
    const Eigen::Index dimensions = prepared.dimensions;
    const Eigen::Index blocks = dimensions + 1;
    std::vector<int> channels{0};
    channels.insert(channels.end(), species.begin(), species.end());
    const std::size_t channel_count = channels.size();

    if (prepared.exact_full) {
        std::vector<Eigen::MatrixXd> result(
            channel_count,
            Eigen::MatrixXd::Zero(count * blocks, count * blocks));
        assembleCollectively(context, result, [&] {
            const std::size_t n_pairs = prepared.cross_pairs.size();
            const std::size_t workers = std::min(
                n_pairs, static_cast<std::size_t>(execution.concurrency()));
            execution.forEach(workers, [&](std::size_t worker) {
                std::vector<Eigen::MatrixXd> local_blocks;
                for (std::size_t idx = worker; idx < n_pairs; idx += workers) {
                    const auto& pc = prepared.cross_pairs[idx];
                    evaluateCachedConfigPair(pc, dimensions, length_scales,
                                             magnitude_variance, channels,
                                             matern52, local_blocks);
                    const Eigen::Index i = pc.left;
                    const Eigen::Index j = pc.right;
                    for (std::size_t ch = 0; ch < channel_count; ++ch) {
                        const auto& blk = local_blocks[ch];
                        for (Eigen::Index a = 0; a <= dimensions; ++a)
                            for (Eigen::Index b = 0; b <= dimensions; ++b) {
                                result[ch](a * count + i, b * count + j) =
                                    blk(a, b);
                                result[ch](b * count + j, a * count + i) =
                                    blk(a, b);
                            }
                    }
                }
            });
        });
        return result;
    }

    const auto& rows = prepared.inducing_rows;
    const Eigen::Index basis_count = static_cast<Eigen::Index>(rows.size());
    std::vector<Eigen::MatrixXd> cross(
        channel_count,
        Eigen::MatrixXd::Zero(count * blocks, basis_count * blocks));
    assembleCollectively(context, cross, [&] {
        const std::size_t n_pairs = prepared.cross_pairs.size();
        const std::size_t workers = std::min(
            n_pairs, static_cast<std::size_t>(execution.concurrency()));
        execution.forEach(workers, [&](std::size_t worker) {
            std::vector<Eigen::MatrixXd> local_blocks;
            for (std::size_t idx = worker; idx < n_pairs; idx += workers) {
                const auto& pc = prepared.cross_pairs[idx];
                evaluateCachedConfigPair(pc, dimensions, length_scales,
                                         magnitude_variance, channels, matern52,
                                         local_blocks);
                for (std::size_t ch = 0; ch < channel_count; ++ch) {
                    const auto& blk = local_blocks[ch];
                    for (Eigen::Index a = 0; a <= dimensions; ++a)
                        for (Eigen::Index b = 0; b <= dimensions; ++b)
                            cross[ch](a * count + pc.left,
                                      b * basis_count + pc.right) = blk(a, b);
                }
            }
        });
    });

    std::vector<Eigen::MatrixXd> self(
        channel_count, Eigen::MatrixXd::Zero(count * blocks, blocks));
    assembleCollectively(context, self, [&] {
        const std::size_t n_self = prepared.self_pairs.size();
        const std::size_t workers =
            std::min(n_self, static_cast<std::size_t>(execution.concurrency()));
        execution.forEach(workers, [&](std::size_t worker) {
            std::vector<Eigen::MatrixXd> local_blocks;
            for (std::size_t idx = worker; idx < n_self; idx += workers) {
                const auto& pc = prepared.self_pairs[idx];
                evaluateCachedConfigPair(pc, dimensions, length_scales,
                                         magnitude_variance, channels, matern52,
                                         local_blocks);
                for (std::size_t ch = 0; ch < channel_count; ++ch) {
                    const auto& blk = local_blocks[ch];
                    for (Eigen::Index a = 0; a <= dimensions; ++a)
                        for (Eigen::Index b = 0; b <= dimensions; ++b)
                            self[ch](a * count + pc.left, b) = blk(a, b);
                }
            }
        });
    });

    std::vector<Eigen::MatrixXd> inner(channel_count);
    for (std::size_t ch = 0; ch < channel_count; ++ch) {
        inner[ch].resize(basis_count * blocks, basis_count * blocks);
        for (Eigen::Index a = 0; a <= dimensions; ++a)
            for (Eigen::Index p = 0; p < basis_count; ++p)
                inner[ch].row(a * basis_count + p) = cross[ch].row(
                    a * count + rows[static_cast<std::size_t>(p)]);
    }

    Eigen::MatrixXd gram =
        0.5 * (inner.front() + inner.front().transpose().eval());
    const Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> factor(gram);
    const Eigen::MatrixXd weights =
        factor.solve(cross.front().transpose()).transpose();
    if (!weights.allFinite())
        throw std::runtime_error(
            "inducing environment covariance solve is not finite");
    std::vector<Eigen::MatrixXd> result(channel_count);
    for (std::size_t ch = 0; ch < channel_count; ++ch) {
        Eigen::MatrixXd& out = result[ch];
        if (ch == 0) {
            out.noalias() = weights * cross.front().transpose();
            symmetrizeInPlace(out, 0.5);
        } else {
            Eigen::MatrixXd narrow = cross[ch];
            narrow.noalias() -= 0.5 * (weights * inner[ch]);
            out.noalias() = narrow * weights.transpose();
            symmetrizeInPlace(out, 1.0);
        }
        for (Eigen::Index p = 0; p < basis_count; ++p) {
            const Eigen::Index j = rows[static_cast<std::size_t>(p)];
            for (Eigen::Index i = 0; i < count; ++i)
                for (Eigen::Index a = 0; a <= dimensions; ++a)
                    for (Eigen::Index b = 0; b <= dimensions; ++b) {
                        const double entry =
                            cross[ch](a * count + i, b * basis_count + p);
                        out(a * count + i, b * count + j) = entry;
                        out(b * count + j, a * count + i) = entry;
                    }
        }
        for (Eigen::Index i = 0; i < count; ++i)
            for (Eigen::Index a = 0; a <= dimensions; ++a)
                for (Eigen::Index b = 0; b <= dimensions; ++b) {
                    const double entry = self[ch](a * count + i, b);
                    out(a * count + i, b * count + i) = entry;
                    out(b * count + i, a * count + i) = entry;
                }
    }
    return result;
}

Eigen::MatrixXd SpeciesEnvironmentKernel::assemble(
    const std::vector<AtomicEnvironments>& left,
    const std::vector<AtomicEnvironments>& right, Eigen::Index dl,
    Eigen::Index dr) const
{
    const Eigen::Index nl = left.size(), nr = right.size();
    Eigen::MatrixXd result(nl * (1 + dl), nr * (1 + dr));
    std::vector<std::pair<Eigen::Index, Eigen::Index>> pairs;
    pairs.reserve(nl * nr);
    for (Eigen::Index i = 0; i < nl; ++i)
        for (Eigen::Index j = 0; j < nr; ++j)
            pairs.emplace_back(i, j);
    assemblePairs(
        left, right, pairs, length_scales_, magnitude_variance_, {0},
        execution_, device_, matern52_,
        [&](Eigen::Index i, Eigen::Index j, std::size_t, const auto& block) {
            for (Eigen::Index a = 0; a <= dl; ++a)
                for (Eigen::Index b = 0; b <= dr; ++b)
                    result(a * nl + i, b * nr + j) = block(a, b);
        });
    return result;
}

std::vector<Eigen::MatrixXd> SpeciesEnvironmentKernel::forceFeatureWeights(
    const std::vector<AtomicEnvironments>& environments,
    const Eigen::VectorXd& weights) const
{
    const Eigen::Index count = environments.size();
    std::vector<Eigen::MatrixXd> contracted(count);
    if (count == 0) return contracted;
    const Eigen::Index dimensions =
        environments.front().jacobians.front().rows();
    execution_.forEach(count, [&](std::size_t row) {
        Eigen::VectorXd coefficients(dimensions);
        for (Eigen::Index d = 0; d < dimensions; ++d)
            coefficients(d) = weights((d + 1) * count + row);
        contracted[row].resize(environments[row].values.rows(),
                               environments[row].values.cols());
        for (Eigen::Index atom = 0; atom < environments[row].values.rows();
             ++atom)
            contracted[row].row(atom).noalias() =
                coefficients.transpose() * environments[row].jacobians[atom];
    });
    return contracted;
}

std::shared_ptr<const SpeciesEnvironmentKernel::MeanBasis>
SpeciesEnvironmentKernel::prepareMeanBasis(const Eigen::MatrixXd& training,
                                           const Eigen::VectorXd& weights) const
{
    const Eigen::Index rows = training.rows(), dimensions = training.cols();
    if (dimensions <= 0 || !training.allFinite() ||
        weights.size() != rows * (dimensions + 1) || !weights.allFinite())
        throw std::invalid_argument("invalid environment mean coefficients");
    auto basis = std::make_shared<MeanBasis>();
    if (rows > 0) {
        const auto environments = evaluate(training);
        const auto projected = forceFeatureWeights(environments, weights);
        const Eigen::Index features = environments.front().values.cols();
        Eigen::Index atoms = 0;
        for (const auto& environment: environments) {
            if (environment.values.cols() != features)
                throw std::invalid_argument(
                    "atomic descriptor feature dimensions differ");
            atoms += environment.values.rows();
        }
        basis->values.resize(atoms, features);
        basis->force_weights.resize(atoms, features);
        basis->energy_weights.resize(atoms);
        basis->species.reserve(atoms);
        Eigen::Index offset = 0;
        for (Eigen::Index row = 0; row < rows; ++row) {
            const auto& environment = environments[row];
            const Eigen::Index count = environment.values.rows();
            basis->values.middleRows(offset, count) = environment.values;
            basis->force_weights.middleRows(offset, count) = projected[row];
            basis->energy_weights.segment(offset, count)
                .setConstant(weights(row));
            basis->species.insert(basis->species.end(),
                                  environment.atomic_numbers.begin(),
                                  environment.atomic_numbers.end());
            offset += count;
        }
    }
    return basis;
}

KernelOperator::CrossCovarianceFunction
SpeciesEnvironmentKernel::prepareCrossCovariance(
    const Eigen::MatrixXd& training) const
{
    // Centers and Jacobians specify the fixed energy and force observation
    // functionals in descriptor space. They belong to the fitted operator.
    return [kernel = *this,
            right = std::make_shared<const std::vector<AtomicEnvironments>>(
                evaluate(training)),
            dimensions = training.cols()](
               const Eigen::MatrixXd& query) -> Eigen::MatrixXd {
        if (query.cols() != dimensions || !query.allFinite())
            throw std::invalid_argument("invalid fitted covariance query");
        return kernel.assemble(kernel.evaluate(query), *right, dimensions,
                               dimensions);
    };
}

KernelOperator::MeanFunction SpeciesEnvironmentKernel::prepareMean(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    // Feature centers and Hermite coefficients define the fitted scalar mean.
    // Training Jacobians and query results are not retained by this value.
    return [kernel = *this, basis = prepareMeanBasis(training, weights)](
               const Eigen::MatrixXd& query) -> Eigen::VectorXd {
        return kernel.applyMeanBasis(query, *basis);
    };
}

Eigen::VectorXd SpeciesEnvironmentKernel::applyJointCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions,
    const Eigen::VectorXd& weights) const
{
    if (left_positions.cols() <= 0 || !left_positions.allFinite())
        throw std::invalid_argument(
            "invalid environment covariance product inputs");
    return prepareMean(right_positions, weights)(left_positions);
}

Eigen::VectorXd SpeciesEnvironmentKernel::applyMeanBasis(
    const Eigen::MatrixXd& left_positions, const MeanBasis& basis) const
{
    const Eigen::Index nl = left_positions.rows(), dl = left_positions.cols();
    if (dl <= 0 || !left_positions.allFinite())
        throw std::invalid_argument("invalid environment mean query");
    Eigen::VectorXd result = Eigen::VectorXd::Zero(nl * (dl + 1));
    if (nl == 0 || basis.values.rows() == 0) return result;
    const auto left = evaluate(left_positions);
    const Eigen::Index features = basis.values.cols();
    for (const auto& environment: left)
        if (environment.values.cols() != features)
            throw std::invalid_argument(
                "atomic descriptor feature dimensions differ");
    std::vector<std::pair<Eigen::Index, Eigen::Index>> tasks;
    for (Eigen::Index row = 0; row < nl; ++row)
        for (Eigen::Index atom = 0; atom < left[row].values.rows(); ++atom)
            tasks.emplace_back(row, atom);
    std::vector<Eigen::VectorXd> partial(tasks.size());
    execution_.forEach(tasks.size(), [&](std::size_t task) {
        const auto [i, atom] = tasks[task];
        const auto& query = left[i];
        const int species = query.atomic_numbers[atom];
        const auto found = length_scales_.find(species);
        const double length =
            found == length_scales_.end() ? 1.0 : found->second;
        const double inverse_variance = 1.0 / (length * length);
        double energy = 0.0;
        Eigen::VectorXd feature_gradient = Eigen::VectorXd::Zero(features);
        Eigen::VectorXd difference(features);
        const bool matern52 = matern52_;
        for (Eigen::Index term = 0; term < basis.values.rows(); ++term) {
            if (basis.species[term] != species) continue;
            difference =
                (query.values.row(atom) - basis.values.row(term)).transpose();
            const auto force = basis.force_weights.row(term).transpose();
            const double dist = inverse_variance * difference.squaredNorm();
            if (vanishedRadialDistance(dist)) continue;
            const double k = detail::GaussianEnvironmentWeights::baseKernel(
                magnitude_variance_, dist, matern52);
            const detail::GaussianEnvironmentWeights weights{dist, k, matern52};
            const double e_w = weights.energy(false);
            const double g_w = weights.gradient(false);
            const double p_w = weights.product(false);
            const double df = inverse_variance * difference.dot(force);
            energy += k * (e_w * basis.energy_weights(term) + g_w * df);
            feature_gradient.noalias() +=
                (inverse_variance * k) *
                (g_w * force -
                 (g_w * basis.energy_weights(term) + p_w * df) * difference);
        }
        partial[task].resize(dl + 1);
        partial[task](0) = energy;
        // Cartesian cancellation carries descriptor translation nullspaces.
        // Retain product residuals through the feature contraction.
        std::vector<linalg::CompensatedSum> cartesian(dl);
        for (Eigen::Index feature = 0; feature < features; ++feature)
            for (Eigen::Index coordinate = 0; coordinate < dl; ++coordinate)
                cartesian[coordinate].addProduct(
                    query.jacobians[atom](coordinate, feature),
                    feature_gradient(feature));
        for (Eigen::Index coordinate = 0; coordinate < dl; ++coordinate)
            partial[task](coordinate + 1) = cartesian[coordinate].value();
    });
    // Each worker owns one atom contribution; the channel-major reduction
    // follows descriptor order independently of the worker count.
    std::vector<linalg::CompensatedSum> accumulated(result.size());
    for (std::size_t task = 0; task < tasks.size(); ++task)
        for (Eigen::Index channel = 0; channel <= dl; ++channel)
            accumulated[channel * nl + tasks[task].first].add(
                partial[task](channel));
    for (Eigen::Index entry = 0; entry < result.size(); ++entry)
        result(entry) = accumulated[entry].value();
    return result;
}

Eigen::VectorXd SpeciesEnvironmentKernel::energyDiagonal(
    const Eigen::MatrixXd& positions) const
{
    if (positions.cols() <= 0 || !positions.allFinite())
        throw std::invalid_argument(
            "atomic covariance positions have invalid shape or values");
    const Eigen::Index n = positions.rows();
    Eigen::VectorXd result = Eigen::VectorXd::Zero(n);
    if (n == 0) return result;
    const auto environments = evaluate(positions);
    const bool matern52 = matern52_;
    for (Eigen::Index row = 0; row < n; ++row) {
        const auto& env = environments[static_cast<std::size_t>(row)];
        const Eigen::Index atoms = env.values.rows();
        double sum = 0.0;
        for (Eigen::Index a = 0; a < atoms; ++a) {
            const int species = env.atomic_numbers[static_cast<std::size_t>(a)];
            const auto found = length_scales_.find(species);
            const double length =
                found == length_scales_.end() ? 1.0 : found->second;
            const double inverse_variance = 1.0 / (length * length);
            sum += magnitude_variance_;
            for (Eigen::Index b = a + 1; b < atoms; ++b) {
                if (species != env.atomic_numbers[static_cast<std::size_t>(b)])
                    continue;
                const double dist =
                    inverse_variance *
                    (env.values.row(a) - env.values.row(b)).squaredNorm();
                if (vanishedRadialDistance(dist)) continue;
                const double k = detail::GaussianEnvironmentWeights::baseKernel(
                    magnitude_variance_, dist, matern52);
                const detail::GaussianEnvironmentWeights weights{dist, k,
                                                                 matern52};
                sum += 2.0 * k * weights.energy(false);
            }
        }
        result(row) = sum;
    }
    return result;
}

Eigen::MatrixXd SpeciesEnvironmentKernel::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    if (left_channel < -1 || left_channel >= left_positions.cols() ||
        right_channel < -1 || right_channel >= right_positions.cols())
        throw std::invalid_argument("atomic covariance channel is invalid");
    if (device_) {
        const Eigen::MatrixXd joint =
            jointEnergyGradientCrossCovariance(left_positions, right_positions);
        return joint.block((left_channel + 1) * left_positions.rows(),
                           (right_channel + 1) * right_positions.rows(),
                           left_positions.rows(), right_positions.rows());
    }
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
            const bool matern52 = matern52_;
            for (Eigen::Index b = 0; b < right[j].values.rows(); ++b) {
                if (species != right[j].atomic_numbers[b]) continue;
                const Eigen::VectorXd difference =
                    (left[i].values.row(a) - right[j].values.row(b))
                        .transpose();
                const double dist = inverse_variance * difference.squaredNorm();
                if (vanishedRadialDistance(dist)) continue;
                const double k = detail::GaussianEnvironmentWeights::baseKernel(
                    magnitude_variance_, dist, matern52);
                const detail::GaussianEnvironmentWeights weights{dist, k,
                                                                 matern52};
                const double e_val = k * weights.energy(false);
                const double g_val = k * weights.gradient(false);
                const double p_val = k * weights.product(false);
                // A selected channel contracts only its Jacobian row;
                // energy covariance requires no Jacobian product.
                if (left_channel < 0 && right_channel < 0) {
                    result(i, j) += e_val;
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
                    result(i, j) += g_val * inverse_variance * r;
                else if (right_channel < 0)
                    result(i, j) -= g_val * inverse_variance * l;
                else
                    result(i, j) +=
                        inverse_variance *
                        (g_val *
                             ja.row(left_channel).dot(jb.row(right_channel)) -
                         p_val * inverse_variance * l * r);
            }
        }
    });
    return result;
}

}  // namespace gpr
