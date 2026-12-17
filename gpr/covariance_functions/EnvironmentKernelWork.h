// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <cstddef>

#include "GaussianEnvironmentWeights.h"

namespace gpr::detail {

/// Flat non-owning views. Values are atom-major feature vectors; each atomic
/// Jacobian is a column-major dimensions-by-features matrix. Species zero
/// denotes padding. Device callers supply device-accessible storage.
struct EnvironmentBatchView {
    int configurations;
    int atoms;
    int dimensions;
    int features;
    const int* species;
    const double* values;
    const double* jacobians;
    const double* inverse_variance;
};

struct EnvironmentPairBatch {
    EnvironmentBatchView left;
    EnvironmentBatchView right;
    const int* left_indices;
    const int* right_indices;
    const int* channels;
    int channel_count;
    std::size_t pair_count;
    double magnitude;
    bool matern52 = false;
};

/// One task owns the complete scalar kernel and projected descriptor
/// differences for one pair of central atoms. No shared accumulation occurs.
struct EnvironmentPairJets {
    EnvironmentPairBatch batch;
    double* jets;

    GPR_ENVIRONMENT_FUNCTION void operator()(std::size_t index) const noexcept
    {
        const auto left = batch.left, right = batch.right;
        const std::size_t b = index % right.atoms;
        const std::size_t a = (index / right.atoms) % left.atoms;
        const std::size_t pair = index / (left.atoms * right.atoms);
        const std::size_t la = batch.left_indices[pair] * left.atoms + a;
        const std::size_t rb = batch.right_indices[pair] * right.atoms + b;
        if (left.species[la] == 0 || left.species[la] != right.species[rb])
            return;
        const double* lv = left.values + la * left.features;
        const double* rv = right.values + rb * right.features;
        const double* lj =
            left.jacobians + la * left.dimensions * left.features;
        const double* rj =
            right.jacobians + rb * right.dimensions * right.features;
        double* jet = jets + index * (2 + left.dimensions + right.dimensions);
        double norm = 0.0;
        for (int feature = 0; feature < left.features; ++feature) {
            const double difference = lv[feature] - rv[feature];
            norm += difference * difference;
        }
        jet[0] = left.inverse_variance[la] * norm;
        jet[1] = GaussianEnvironmentWeights::baseKernel(batch.magnitude, jet[0],
                                                        batch.matern52);
        for (int dimension = 0; dimension < left.dimensions; ++dimension) {
            double value = 0.0;
            for (int feature = 0; feature < left.features; ++feature)
                value += lj[feature * left.dimensions + dimension] *
                         (lv[feature] - rv[feature]);
            jet[2 + dimension] = value;
        }
        for (int dimension = 0; dimension < right.dimensions; ++dimension) {
            double value = 0.0;
            for (int feature = 0; feature < right.features; ++feature)
                value += rj[feature * right.dimensions + dimension] *
                         (lv[feature] - rv[feature]);
            jet[2 + left.dimensions + dimension] = value;
        }
    }
};

/// Each task writes one weighted-Jacobian entry. Matrix batches are ordered
/// by geometry pair, derivative channel, then left central atom.
struct EnvironmentWeightedJacobians {
    EnvironmentPairBatch batch;
    const double* jets;
    double* weighted;

    GPR_ENVIRONMENT_FUNCTION void operator()(std::size_t index) const noexcept
    {
        const auto left = batch.left, right = batch.right;
        const std::size_t stride = right.dimensions * right.features;
        const std::size_t matrix = index / stride, entry = index % stride;
        const std::size_t a = matrix % left.atoms;
        const std::size_t channel = (matrix / left.atoms) % batch.channel_count;
        const std::size_t pair = matrix / (left.atoms * batch.channel_count);
        const std::size_t la = batch.left_indices[pair] * left.atoms + a;
        const int species = left.species[la];
        const bool derivative = batch.channels[channel] != 0;
        double value = 0.0;
        if (species != 0 &&
            (!derivative || batch.channels[channel] == species)) {
            const double q = left.inverse_variance[la];
            for (int b = 0; b < right.atoms; ++b) {
                const std::size_t rb =
                    batch.right_indices[pair] * right.atoms + b;
                if (right.species[rb] != species) continue;
                const double* jet =
                    jets + ((pair * left.atoms + a) * right.atoms + b) *
                               (2 + left.dimensions + right.dimensions);
                const GaussianEnvironmentWeights weights{jet[0], jet[1],
                                                         batch.matern52};
                value += (weights.kernel * q * weights.gradient(derivative)) *
                         right.jacobians[rb * stride + entry];
            }
        }
        weighted[index] = value;
    }
};

/// Complete covariance blocks, with one writer per entry. The Gram matrices
/// contract each left Jacobian with its weighted right Jacobian. Each output
/// preserves the ordered central-atom sums independently of task scheduling.
struct EnvironmentBlockEntries {
    EnvironmentPairBatch batch;
    const double* jets;
    const double* grams;
    double* blocks;

    GPR_ENVIRONMENT_FUNCTION void operator()(std::size_t index) const noexcept
    {
        const auto left = batch.left, right = batch.right;
        const std::size_t block_size =
            (left.dimensions + 1) * (right.dimensions + 1);
        const std::size_t block = index / block_size,
                          entry = index % block_size;
        const std::size_t pair = block / batch.channel_count;
        const std::size_t channel = block % batch.channel_count;
        const int row = entry % (left.dimensions + 1);
        const int column = entry / (left.dimensions + 1);
        const bool derivative = batch.channels[channel] != 0;
        double value = 0.0;
        for (int a = 0; a < left.atoms; ++a) {
            const std::size_t la = batch.left_indices[pair] * left.atoms + a;
            const int species = left.species[la];
            if (species == 0 ||
                (derivative && batch.channels[channel] != species))
                continue;
            const double q = left.inverse_variance[la];
            for (int b = 0; b < right.atoms; ++b) {
                const std::size_t rb =
                    batch.right_indices[pair] * right.atoms + b;
                if (species != right.species[rb]) continue;
                const double* jet =
                    jets + ((pair * left.atoms + a) * right.atoms + b) *
                               (2 + left.dimensions + right.dimensions);
                const GaussianEnvironmentWeights weights{jet[0], jet[1],
                                                         batch.matern52};
                if (row == 0 && column == 0)
                    value += weights.energy(derivative) * weights.kernel;
                else if (column == 0)
                    value -= weights.gradient(derivative) * weights.kernel * q *
                             jet[1 + row];
                else if (row == 0)
                    value += weights.gradient(derivative) * weights.kernel * q *
                             jet[1 + left.dimensions + column];
                else
                    value -= weights.kernel * q *
                             (weights.product(derivative) * q * jet[1 + row] *
                              jet[1 + left.dimensions + column]);
            }
            if (row != 0 && column != 0) {
                const std::size_t matrix =
                    (pair * batch.channel_count + channel) * left.atoms + a;
                value += grams[matrix * left.dimensions * right.dimensions +
                               (column - 1) * left.dimensions + row - 1];
            }
        }
        blocks[index] = value;
    }
};

}  // namespace gpr::detail
