// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cstdio>
#include <execution>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "EnvironmentGpuApi.h"

namespace {
using namespace gpr::detail;

void cudaCheck(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void blasCheck(cublasStatus_t status)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
}

struct Workspace {
    cublasHandle_t handle = nullptr;
    std::mutex mutex;
    Workspace()
    {
        blasCheck(cublasCreate(&handle));
    }
    ~Workspace()
    {
        if (handle) cublasDestroy(handle);
    }
};

struct DeviceEnvironments {
    std::vector<int> species;
    std::vector<double> values, jacobians, inverse_variance;
    EnvironmentBatchView view;

    explicit DeviceEnvironments(EnvironmentBatchView source)
    {
        if (source.configurations <= 0 || source.atoms <= 0 ||
            source.dimensions <= 0 || source.features <= 0 || !source.species ||
            !source.values || !source.jacobians || !source.inverse_variance)
            throw std::invalid_argument("invalid GPU environment view");
        const std::size_t atoms =
            std::size_t(source.configurations) * source.atoms;
        species.assign(source.species, source.species + atoms);
        values.assign(source.values, source.values + atoms * source.features);
        jacobians.assign(
            source.jacobians,
            source.jacobians + atoms * source.dimensions * source.features);
        inverse_variance.assign(source.inverse_variance,
                                source.inverse_variance + atoms);
        view = source;
        view.species = species.data();
        view.values = values.data();
        view.jacobians = jacobians.data();
        view.inverse_variance = inverse_variance.data();
    }
};

template <class Work>
void execute(std::size_t count, Work work)
{
    const auto begin = thrust::make_counting_iterator<std::size_t>(0);
    std::for_each(std::execution::par_unseq, begin, begin + count, work);
    cudaCheck(cudaDeviceSynchronize());
}

void assemble(Workspace& workspace, const EnvironmentPairBatch& input,
              double* output)
{
    if (input.pair_count == 0) return;
    if (!output || !input.left_indices || !input.right_indices ||
        !input.channels || input.channel_count <= 0 ||
        input.left.features != input.right.features)
        throw std::invalid_argument("invalid GPU environment pairs");
    std::lock_guard<std::mutex> guard(workspace.mutex);
    DeviceEnvironments left(input.left), right(input.right);
    std::vector<int> left_indices(input.left_indices,
                                  input.left_indices + input.pair_count);
    std::vector<int> right_indices(input.right_indices,
                                   input.right_indices + input.pair_count);
    std::vector<int> channels(input.channels,
                              input.channels + input.channel_count);
    for (std::size_t pair = 0; pair < input.pair_count; ++pair)
        if (left_indices[pair] < 0 ||
            left_indices[pair] >= left.view.configurations ||
            right_indices[pair] < 0 ||
            right_indices[pair] >= right.view.configurations)
            throw std::invalid_argument(
                "GPU environment pair index is invalid");
    const std::size_t al = left.view.atoms, ar = right.view.atoms;
    const std::size_t dl = left.view.dimensions, dr = right.view.dimensions;
    const std::size_t features = left.view.features, nc = input.channel_count;
    const std::size_t jet_size = al * ar * (2 + dl + dr);
    const std::size_t weighted_size = nc * al * dr * features;
    const std::size_t gram_size = nc * al * dl * dr;
    const std::size_t block_size = nc * (1 + dl) * (1 + dr);
    std::size_t free_bytes = 0, total_bytes = 0;
    cudaCheck(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t bytes_per_pair =
        sizeof(double) * (jet_size + weighted_size + gram_size + block_size);
    const std::size_t tile_size =
        std::min(input.pair_count,
                 std::min(std::size_t{32}, free_bytes / 4 / bytes_per_pair));
    if (tile_size == 0)
        throw std::runtime_error("GPU memory cannot hold one environment pair");
    std::vector<double> jets(tile_size * jet_size),
        weighted(tile_size * weighted_size);
    std::vector<double> grams(tile_size * gram_size),
        blocks(tile_size * block_size);
    for (std::size_t begin = 0; begin < input.pair_count; begin += tile_size) {
        const std::size_t count = std::min(tile_size, input.pair_count - begin);
        const EnvironmentPairBatch batch{left.view,
                                         right.view,
                                         left_indices.data() + begin,
                                         right_indices.data() + begin,
                                         channels.data(),
                                         input.channel_count,
                                         count,
                                         input.magnitude,
                                         input.matern52};
        execute(count * al * ar, EnvironmentPairJets{batch, jets.data()});
        execute(
            count * weighted_size,
            EnvironmentWeightedJacobians{batch, jets.data(), weighted.data()});
        const double one = 1.0, zero = 0.0;
        for (std::size_t pair = 0; pair < count; ++pair)
            for (std::size_t channel = 0; channel < nc; ++channel) {
                const std::size_t matrix = (pair * nc + channel) * al;
                const double* a =
                    left.view.jacobians +
                    std::size_t(input.left_indices[begin + pair]) * al * dl *
                        features;
                blasCheck(cublasDgemmStridedBatched(
                    workspace.handle, CUBLAS_OP_N, CUBLAS_OP_T, dl, dr,
                    features, &one, a, dl, dl * features,
                    weighted.data() + matrix * dr * features, dr, dr * features,
                    &zero, grams.data() + matrix * dl * dr, dl, dl * dr, al));
            }
        cudaCheck(cudaDeviceSynchronize());
        execute(count * block_size,
                EnvironmentBlockEntries{batch, jets.data(), grams.data(),
                                        blocks.data()});
        std::copy_n(blocks.data(), count * block_size,
                    output + begin * block_size);
    }
}

void report(char* error, std::size_t capacity, const char* message) noexcept
{
    if (error && capacity) std::snprintf(error, capacity, "%s", message);
}
}  // namespace

extern "C" void* gpr_stdpar_environment_create_v1(char* error,
                                                  std::size_t capacity) noexcept
{
    try {
        return new Workspace;
    } catch (const std::exception& failure) {
        report(error, capacity, failure.what());
    } catch (...) {
        report(error, capacity, "unknown GPU workspace error");
    }
    return nullptr;
}

extern "C" void gpr_stdpar_environment_destroy_v1(void* workspace) noexcept
{
    delete static_cast<Workspace*>(workspace);
}

extern "C" int gpr_stdpar_environment_blocks_v1(
    void* workspace, const gpr::detail::EnvironmentPairBatch* batch,
    double* blocks, char* error, std::size_t capacity) noexcept
{
    try {
        if (!workspace || !batch)
            throw std::invalid_argument("GPU workspace and batch are required");
        assemble(*static_cast<Workspace*>(workspace), *batch, blocks);
        return 0;
    } catch (const std::exception& failure) {
        report(error, capacity, failure.what());
    } catch (...) {
        report(error, capacity, "unknown GPU environment error");
    }
    return 1;
}
