// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The blocks assembled as Kokkos kernels equal the blocks of the same work
// items run one after another on the host. Each work item has one writer per
// entry and a fixed summation order, so on one device the scheduling and the
// chunking cannot change a bit; a GPU against the host agrees to rounding,
// since its compiler contracts multiply-add pairs. The functors are shared by the host
// and the device, so that comparison cannot see an error in them; the blocks
// are also compared with a reference that restates the kernel from its
// definition, with plain loops and none of the functors.

#include <limits>
#include <gtest/gtest.h>

#include <Eigen/Core>
#include <algorithm>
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

// The covariance of two environment sets, written from the definition. For
// a central atom pair of one species, with d = x_l - x_r, q the inverse
// variance of the left atom and k = magnitude * exp(-q |d|^2 / 2), the
// energy-energy term is k and every derivative adds the Jacobians J_l, J_r:
//   dk/dr_l  = -k q J_l d          dk/dr_r = +k q J_r d
//   d2k      = k q (J_l J_r^T - q (J_l d)(J_r d)^T)
// A nonzero channel multiplies the terms by the log-length weights
// (|d|^2 q, |d|^2 q - 2, |d|^2 q - 4) and keeps only atoms of its species.
// The Jacobian contraction sums over the right atoms first, as written
// here, where the work items form the weighted Jacobian per left atom, so
// the two agree to rounding and not bitwise.
std::vector<double> independent_blocks(const EnvironmentPairBatch& batch)
{
    const auto& L = batch.left;
    const auto& R = batch.right;
    const int dl = L.dimensions, dr = R.dimensions, features = L.features;
    const int block_rows = dl + 1, block_columns = dr + 1;
    std::vector<double> blocks(
        batch.pair_count * batch.channel_count * block_rows * block_columns,
        0.0);
    for (std::size_t pair = 0; pair < batch.pair_count; ++pair)
        for (int channel = 0; channel < batch.channel_count; ++channel) {
            const int tag = batch.channels[channel];
            const bool derivative = tag != 0;
            double* block = &blocks[(pair * batch.channel_count + channel) *
                                    block_rows * block_columns];
            for (int a = 0; a < L.atoms; ++a) {
                const std::size_t la = batch.left_indices[pair] * L.atoms + a;
                const int species = L.species[la];
                if (species == 0 || (derivative && tag != species)) continue;
                const double q = L.inverse_variance[la];
                for (int b = 0; b < R.atoms; ++b) {
                    const std::size_t rb =
                        batch.right_indices[pair] * R.atoms + b;
                    if (R.species[rb] != species) continue;
                    std::vector<double> d(features);
                    double squared = 0.0;
                    for (int f = 0; f < features; ++f) {
                        d[f] = L.values[la * features + f] -
                               R.values[rb * features + f];
                        squared += d[f] * d[f];
                    }
                    const double distance = q * squared;
                    const double k =
                        batch.magnitude * std::exp(-0.5 * distance);
                    const double energy = derivative ? distance : 1.0;
                    const double gradient = derivative ? distance - 2.0 : 1.0;
                    const double product = derivative ? distance - 4.0 : 1.0;
                    const double* Jl = L.jacobians + la * dl * features;
                    const double* Jr = R.jacobians + rb * dr * features;
                    std::vector<double> gl(dl, 0.0), gr(dr, 0.0);
                    for (int f = 0; f < features; ++f) {
                        for (int i = 0; i < dl; ++i)
                            gl[i] += Jl[f * dl + i] * d[f];
                        for (int j = 0; j < dr; ++j)
                            gr[j] += Jr[f * dr + j] * d[f];
                    }
                    block[0] += energy * k;
                    for (int i = 0; i < dl; ++i)
                        block[1 + i] -= gradient * k * q * gl[i];
                    for (int j = 0; j < dr; ++j)
                        block[(1 + j) * block_rows] += gradient * k * q * gr[j];
                    for (int j = 0; j < dr; ++j)
                        for (int i = 0; i < dl; ++i) {
                            double contraction = 0.0;
                            for (int f = 0; f < features; ++f)
                                contraction += Jl[f * dl + i] * Jr[f * dr + j];
                            block[(1 + j) * block_rows + 1 + i] +=
                                k * q * gradient * contraction -
                                k * q * product * q * gl[i] * gr[j];
                        }
                }
            }
        }
    return blocks;
}

// The device and the host evaluate the same expression, but a GPU contracts
// multiply-add pairs and an entry is a sum of terms that partly cancel, so
// they agree to rounding at the scale of the terms, which the largest entry
// of the batch bounds, and not in every bit or relative to each entry.
void expectEqualToRounding(const Eigen::VectorXd& device,
                           const std::vector<double>& host)
{
    ASSERT_EQ(std::size_t(device.size()), host.size());
    double largest = 0.0;
    for (const double value: host)
        largest = std::max(largest, std::abs(value));
    const double tolerance =
        64.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, largest);
    for (std::size_t i = 0; i < host.size(); ++i)
        EXPECT_NEAR(device(Eigen::Index(i)), host[i], tolerance)
            << "entry " << i;
}

}  // namespace

TEST(EnvironmentKokkosAssemblyTest, BlocksEqualTheHostWorkItemsToRounding)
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
    expectEqualToRounding(blocks, expected);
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

TEST(EnvironmentKokkosAssemblyTest, BlocksMatchAnIndependentReference)
{
    const Storage left(3, 5, 4, 7, 0.0), right(2, 4, 5, 7, 0.4);
    const int left_indices[]{0, 2, 1, 2};
    const int right_indices[]{1, 0, 1, 0};
    const int channels[]{0, 1, 8};
    const EnvironmentPairBatch batch{
        left.view, right.view, left_indices, right_indices, channels,
        3,         4,          1.7};

    const auto reference = independent_blocks(batch);
    const auto host = host_blocks(batch);
    const auto device_left = gpr::kokkos_environment::upload(left.view);
    const auto device_right = gpr::kokkos_environment::upload(right.view);
    const Eigen::VectorXd device =
        gpr::kokkos_environment::assemble(device_left, device_right, batch);
    ASSERT_EQ(reference.size(), host.size());
    ASSERT_EQ(std::size_t(device.size()), reference.size());
    double largest = 0.0;
    for (const double value: reference)
        largest = std::max(largest, std::abs(value));
    ASSERT_GT(largest, 0.1);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double tolerance = 1.0e-13 * largest;
        EXPECT_NEAR(host[i], reference[i], tolerance) << "host entry " << i;
        EXPECT_NEAR(device(i), reference[i], tolerance) << "device entry " << i;
    }
}

TEST(EnvironmentKokkosAssemblyTest, ChunkSizeDoesNotChangeTheBlocks)
{
    const Storage left(3, 5, 4, 7, 0.0), right(2, 4, 5, 7, 0.4);
    const int left_indices[]{0, 2, 1, 2, 0};
    const int right_indices[]{1, 0, 1, 0, 0};
    const int channels[]{0, 1, 8};
    const std::size_t pairs = 5;
    const EnvironmentPairBatch batch{left.view,     right.view, left_indices,
                                     right_indices, channels,   3,
                                     pairs,         1.7};
    const auto device_left = gpr::kokkos_environment::upload(left.view);
    const auto device_right = gpr::kokkos_environment::upload(right.view);

    // Doubles of scratch one pair needs: jets, weighted Jacobians, Grams
    // and blocks.
    const std::size_t al = 5, ar = 4, dl = 4, dr = 5, features = 7, nc = 3;
    const std::size_t pair_bytes =
        sizeof(double) * (al * ar * (2 + dl + dr) + nc * al * dr * features +
                          nc * al * dl * dr + nc * (1 + dl) * (1 + dr));

    EXPECT_EQ(gpr::kokkos_environment::pairsPerChunk(
                  device_left, device_right, 3,
                  gpr::kokkos_environment::default_scratch_bytes),
              gpr::kokkos_environment::default_scratch_bytes / pair_bytes);
    EXPECT_EQ(
        gpr::kokkos_environment::pairsPerChunk(device_left, device_right, 3, 0),
        1u);
    EXPECT_EQ(gpr::kokkos_environment::pairsPerChunk(device_left, device_right,
                                                     3, 3 * pair_bytes - 1),
              2u);

    const Eigen::VectorXd whole = gpr::kokkos_environment::assemble(
        device_left, device_right, batch, pairs * pair_bytes);
    ASSERT_GT(whole.size(), 0);
    for (const std::size_t chunk: {std::size_t(1), std::size_t(2),
                                   std::size_t(3), std::size_t(4), pairs}) {
        ASSERT_EQ(gpr::kokkos_environment::pairsPerChunk(
                      device_left, device_right, 3, chunk * pair_bytes),
                  chunk);
        const Eigen::VectorXd tiled = gpr::kokkos_environment::assemble(
            device_left, device_right, batch, chunk * pair_bytes);
        EXPECT_EQ(tiled, whole) << "chunk of " << chunk << " pairs";
    }
    EXPECT_EQ(
        gpr::kokkos_environment::assemble(device_left, device_right, batch, 0),
        whole);
    EXPECT_EQ(
        gpr::kokkos_environment::assemble(device_left, device_right, batch),
        whole);
    expectEqualToRounding(whole, host_blocks(batch));
}
