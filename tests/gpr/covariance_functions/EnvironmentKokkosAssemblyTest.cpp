// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The blocks assembled as Kokkos kernels equal, bit for bit, the blocks of
// the same work items run one after another on the host. Each work item has
// one writer per entry and a fixed summation order, so the execution space
// and its scheduling cannot change a bit; EnvironmentKernelWorkTest ties the
// host work items to the analytic blocks.

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <vector>

#include "../../../gpr/covariance_functions/EnvironmentKokkosAssembly.h"

namespace {

using gpr::detail::EnvironmentBatchView;
using gpr::detail::EnvironmentPairBatch;

struct Storage {
    int configurations, atoms, dimensions, features;
    std::vector<int> species;
    std::vector<double> values, jacobians, inverse_variance;
    EnvironmentBatchView view;

    Storage(int configurations_, int atoms_, int dimensions_, int features_,
            double phase)
        : configurations(configurations_),
          atoms(atoms_),
          dimensions(dimensions_),
          features(features_)
    {
        const std::size_t total = std::size_t(configurations) * atoms;
        species.resize(total);
        values.resize(total * features);
        jacobians.resize(total * dimensions * features);
        inverse_variance.resize(total);
        for (std::size_t atom = 0; atom < total; ++atom) {
            // Species zero pads the last slot of every configuration.
            const bool padding = (atom % atoms) == std::size_t(atoms - 1);
            species[atom] = padding ? 0 : (atom % 2 == 0 ? 1 : 8);
            const double length = species[atom] == 1 ? 0.7 : 1.1;
            inverse_variance[atom] = 1.0 / (length * length);
            for (int f = 0; f < features; ++f) {
                values[atom * features + f] =
                    std::sin(phase + 0.11 * (1 + atom + 3 * f));
                for (int d = 0; d < dimensions; ++d)
                    jacobians[(atom * features + f) * dimensions + d] =
                        std::cos(phase + 0.13 * (1 + atom + 3 * f + d));
            }
        }
        view = {configurations,   atoms,
                dimensions,       features,
                species.data(),   values.data(),
                jacobians.data(), inverse_variance.data()};
    }
};

std::vector<double> host_blocks(const EnvironmentPairBatch& batch)
{
    const std::size_t al = batch.left.atoms, ar = batch.right.atoms;
    const std::size_t dl = batch.left.dimensions, dr = batch.right.dimensions;
    const std::size_t features = batch.left.features;
    const std::size_t nc = batch.channel_count, count = batch.pair_count;
    std::vector<double> jets(count * al * ar * (2 + dl + dr));
    std::vector<double> weighted(count * nc * al * dr * features);
    std::vector<double> grams(count * nc * al * dl * dr);
    std::vector<double> blocks(count * nc * (1 + dl) * (1 + dr));
    for (std::size_t i = 0; i < count * al * ar; ++i)
        gpr::detail::EnvironmentPairJets{batch, jets.data()}(i);
    for (std::size_t i = 0; i < weighted.size(); ++i)
        gpr::detail::EnvironmentWeightedJacobians{batch, jets.data(),
                                                  weighted.data()}(i);
    for (std::size_t matrix = 0; matrix < count * nc * al; ++matrix) {
        const std::size_t a = matrix % al;
        const std::size_t pair = matrix / (al * nc);
        const double* A =
            batch.left.jacobians +
            (std::size_t(batch.left_indices[pair]) * al + a) * dl * features;
        const double* W = weighted.data() + matrix * dr * features;
        for (std::size_t j = 0; j < dr; ++j)
            for (std::size_t i = 0; i < dl; ++i) {
                double value = 0.0;
                for (std::size_t f = 0; f < features; ++f)
                    value += A[f * dl + i] * W[f * dr + j];
                grams[matrix * dl * dr + j * dl + i] = value;
            }
    }
    for (std::size_t i = 0; i < blocks.size(); ++i)
        gpr::detail::EnvironmentBlockEntries{batch, jets.data(), grams.data(),
                                             blocks.data()}(i);
    return blocks;
}

}  // namespace

TEST(EnvironmentKokkosAssemblyTest, BlocksEqualTheHostWorkItemsBitForBit)
{
    const Storage left(3, 5, 4, 7, 0.0), right(2, 4, 5, 7, 0.4);
    const int left_indices[]{0, 2, 1, 2};
    const int right_indices[]{1, 0, 1, 0};
    const int channels[]{0, 1, 8};
    const EnvironmentPairBatch batch{
        left.view, right.view, left_indices, right_indices, channels,
        3,         4,          1.7};

    const auto expected = host_blocks(batch);

    const auto device_left = gpr::kokkos_environment::upload(left.view);
    const auto device_right = gpr::kokkos_environment::upload(right.view);
    const Eigen::VectorXd blocks =
        gpr::kokkos_environment::assemble(device_left, device_right, batch);
    ASSERT_EQ(std::size_t(blocks.size()), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_EQ(blocks(i), expected[i]) << "entry " << i;
}

TEST(EnvironmentKokkosAssemblyTest, AssemblyRepeatsBitForBit)
{
    const Storage left(2, 4, 3, 5, 0.2), right(2, 4, 3, 5, 0.9);
    const int indices[]{0, 1};
    const int channels[]{0, 1};
    const EnvironmentPairBatch batch{left.view, right.view, indices, indices,
                                     channels,  2,          2,       0.8};
    const auto dl = gpr::kokkos_environment::upload(left.view);
    const auto dr = gpr::kokkos_environment::upload(right.view);
    const Eigen::VectorXd first =
        gpr::kokkos_environment::assemble(dl, dr, batch);
    const Eigen::VectorXd second =
        gpr::kokkos_environment::assemble(dl, dr, batch);
    EXPECT_EQ(first, second);
}

TEST(EnvironmentKokkosAssemblyTest, RejectsAnOutOfRangePairIndex)
{
    const Storage side(2, 3, 3, 4, 0.0);
    const int bad[]{0, 2};
    const int good[]{0, 1};
    const int channels[]{0};
    const EnvironmentPairBatch batch{side.view, side.view, bad, good,
                                     channels,  1,         2,   1.0};
    const auto device = gpr::kokkos_environment::upload(side.view);
    EXPECT_THROW(static_cast<void>(
                     gpr::kokkos_environment::assemble(device, device, batch)),
                 std::invalid_argument);
}
