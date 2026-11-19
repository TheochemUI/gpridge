// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "EnvironmentKokkosAssembly.h"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "../linalg/KokkosDeviceOps.h"

namespace gpr::kokkos_environment {

namespace kd = ::gpr::linalg::detail;

using ExecutionSpace = kd::exec_space;
using MemorySpace = kd::mem_space;
template <class T>
using DeviceArray = Kokkos::View<T*, MemorySpace>;
using Index = Kokkos::IndexType<std::size_t>;

namespace detail {

struct EnvironmentStorage {
    DeviceArray<int> species;
    DeviceArray<double> values, jacobians, inverse_variance;
    gpr::detail::EnvironmentBatchView view{};
};

// Named, not anonymous: the CUDA compiler rejects extended lambdas in
// functions with internal linkage.
namespace impl {

template <class T>
DeviceArray<T> copy(const T* source, std::size_t count,
                    const std::string& label)
{
    DeviceArray<T> device(label, count);
    Kokkos::View<const T*, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        host(source, count);
    kd::audited_deep_copy(device, host, count * sizeof(T),
                          kd::CopyRole::ToExecution);
    return device;
}

template <class Work>
void execute(std::size_t count, const Work& work)
{
    Kokkos::parallel_for(
        "gpr environment work",
        Kokkos::RangePolicy<ExecutionSpace, Index>(0, count),
        KOKKOS_LAMBDA(const std::size_t index) { work(index); });
    Kokkos::fence();
}

/// One task per Gram entry: C(i, j) = sum_f A(i, f) W(j, f) for column-major
/// A (dl x features) and W (dr x features), one matrix per left atom.
struct GramEntries {
    gpr::detail::EnvironmentPairBatch batch;
    const double* weighted;
    double* grams;

    KOKKOS_FUNCTION void operator()(std::size_t index) const
    {
        const auto left = batch.left, right = batch.right;
        const std::size_t dl = left.dimensions, dr = right.dimensions;
        const std::size_t entries = dl * dr;
        const std::size_t matrix = index / entries, entry = index % entries;
        const std::size_t i = entry % dl, j = entry / dl;
        const std::size_t a = matrix % left.atoms;
        const std::size_t pair = matrix / (left.atoms * batch.channel_count);
        const double* A =
            left.jacobians +
            (std::size_t(batch.left_indices[pair]) * left.atoms + a) * dl *
                left.features;
        const double* W = weighted + matrix * dr * right.features;
        double value = 0.0;
        for (int f = 0; f < left.features; ++f)
            value += A[f * dl + i] * W[f * dr + j];
        grams[index] = value;
    }
};

}  // namespace impl

using namespace impl;
}  // namespace detail

DeviceEnvironments upload(const gpr::detail::EnvironmentBatchView& source)
{
    if (source.configurations <= 0 || source.atoms <= 0 ||
        source.dimensions <= 0 || source.features <= 0 || !source.species ||
        !source.values || !source.jacobians || !source.inverse_variance)
        throw std::invalid_argument("invalid environment view");
    kd::ensure_kokkos();
    const std::size_t atoms = std::size_t(source.configurations) * source.atoms;
    auto result = std::make_shared<detail::EnvironmentStorage>();
    result->species = detail::copy(source.species, atoms, "gpr species");
    result->values =
        detail::copy(source.values, atoms * source.features, "gpr values");
    result->jacobians = detail::copy(
        source.jacobians, atoms * source.dimensions * source.features,
        "gpr jacobians");
    result->inverse_variance =
        detail::copy(source.inverse_variance, atoms, "gpr inverse variance");
    result->view = source;
    result->view.species = result->species.data();
    result->view.values = result->values.data();
    result->view.jacobians = result->jacobians.data();
    result->view.inverse_variance = result->inverse_variance.data();
    return DeviceEnvironments(std::move(result));
}

struct PairScratch {
    std::size_t jet = 0, weighted = 0, gram = 0, block = 0, bytes = 0;
};

PairScratch pairScratch(const gpr::detail::EnvironmentBatchView& left,
                        const gpr::detail::EnvironmentBatchView& right,
                        int channel_count)
{
    if (channel_count <= 0)
        throw std::invalid_argument("invalid environment chunk shape");
    const std::size_t al = left.atoms, ar = right.atoms;
    const std::size_t dl = left.dimensions, dr = right.dimensions;
    const std::size_t features = left.features;
    const std::size_t nc = static_cast<std::size_t>(channel_count);
    PairScratch scratch;
    scratch.jet = al * ar * (2 + dl + dr);
    scratch.weighted = nc * al * dr * features;
    scratch.gram = nc * al * dl * dr;
    scratch.block = nc * (1 + dl) * (1 + dr);
    const std::size_t doubles =
        scratch.jet + scratch.weighted + scratch.gram + scratch.block;
    if (doubles == 0 ||
        doubles > std::numeric_limits<std::size_t>::max() / sizeof(double))
        throw std::overflow_error("environment pair scratch overflows");
    scratch.bytes = doubles * sizeof(double);
    return scratch;
}

std::size_t pairsPerChunk(const DeviceEnvironments& left_environments,
                          const DeviceEnvironments& right_environments,
                          int channel_count, std::size_t scratch_bytes)
{
    if (left_environments.empty() || right_environments.empty())
        throw std::invalid_argument("invalid environment chunk shape");
    const PairScratch scratch =
        pairScratch(left_environments.storage()->view,
                    right_environments.storage()->view, channel_count);
    if (scratch.bytes > scratch_bytes)
        throw std::invalid_argument(
            "one environment pair exceeds the scratch budget");
    return scratch_bytes / scratch.bytes;
}

Eigen::VectorXd assemble(const DeviceEnvironments& left_environments,
                         const DeviceEnvironments& right_environments,
                         const gpr::detail::EnvironmentPairBatch& batch,
                         std::size_t scratch_bytes)
{
    if (left_environments.empty() || right_environments.empty())
        throw std::invalid_argument("empty device environments");
    const auto& left = *left_environments.storage();
    const auto& right = *right_environments.storage();
    if (batch.pair_count == 0) return Eigen::VectorXd(0);
    if (!batch.left_indices || !batch.right_indices || !batch.channels ||
        batch.channel_count <= 0 || left.view.features != right.view.features)
        throw std::invalid_argument("invalid environment pairs");
    for (std::size_t pair = 0; pair < batch.pair_count; ++pair)
        if (batch.left_indices[pair] < 0 ||
            batch.left_indices[pair] >= left.view.configurations ||
            batch.right_indices[pair] < 0 ||
            batch.right_indices[pair] >= right.view.configurations)
            throw std::invalid_argument("environment pair index is invalid");

    const std::size_t al = left.view.atoms, ar = right.view.atoms;
    const std::size_t nc = static_cast<std::size_t>(batch.channel_count);
    const std::size_t count = batch.pair_count;
    const PairScratch one =
        pairScratch(left.view, right.view, batch.channel_count);
    const std::size_t jet_size = one.jet;
    const std::size_t weighted_size = one.weighted;
    const std::size_t gram_size = one.gram;
    const std::size_t block_size = one.block;

    // Every work item reads one pair and writes one entry, so a chunk of
    // pairs gives the bits the whole batch would. The scratch holds one
    // chunk and is reused; only the finished blocks cross to the host.
    // A single pair that does not fit is an error, not a silent allocation
    // past the budget.
    const std::size_t chunk =
        std::min(count, pairsPerChunk(left_environments, right_environments,
                                      batch.channel_count, scratch_bytes));
    const auto channels = detail::copy(batch.channels, nc, "gpr channels");
    DeviceArray<double> jets(std::string("gpr jets"), chunk * jet_size);
    DeviceArray<double> weighted(std::string("gpr weighted"),
                                 chunk * weighted_size);
    DeviceArray<double> grams(std::string("gpr grams"), chunk * gram_size);
    DeviceArray<double> blocks(std::string("gpr blocks"), chunk * block_size);

    Eigen::VectorXd result(static_cast<Eigen::Index>(count * block_size));
    for (std::size_t first = 0; first < count; first += chunk) {
        const std::size_t pairs = std::min(chunk, count - first);
        const auto left_indices =
            detail::copy(batch.left_indices + first, pairs, "gpr left indices");
        const auto right_indices = detail::copy(batch.right_indices + first,
                                                pairs, "gpr right indices");
        const gpr::detail::EnvironmentPairBatch device{left.view,
                                                       right.view,
                                                       left_indices.data(),
                                                       right_indices.data(),
                                                       channels.data(),
                                                       batch.channel_count,
                                                       pairs,
                                                       batch.magnitude};
        detail::execute(pairs * al * ar,
                        gpr::detail::EnvironmentPairJets{device, jets.data()});
        detail::execute(pairs * weighted_size,
                        gpr::detail::EnvironmentWeightedJacobians{
                            device, jets.data(), weighted.data()});
        detail::execute(
            pairs * gram_size,
            detail::GramEntries{device, weighted.data(), grams.data()});
        detail::execute(pairs * block_size,
                        gpr::detail::EnvironmentBlockEntries{
                            device, jets.data(), grams.data(), blocks.data()});
        const std::size_t length = pairs * block_size;
        Kokkos::View<double*, Kokkos::HostSpace,
                     Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            host(result.data() + first * block_size, length);
        const auto block =
            Kokkos::subview(blocks, std::make_pair(std::size_t(0), length));
        kd::audited_deep_copy(host, block, length * sizeof(double),
                              kd::CopyRole::ToHost);
    }
    return result;
}

}  // namespace gpr::kokkos_environment
