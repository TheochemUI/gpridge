// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include "../../../gpr/covariance_functions/EnvironmentKernelWork.h"
#include "../../../gpr/covariance_functions/SpeciesEnvironmentKernel.h"

namespace {
gpr::AtomicEnvironments fixture(int atoms, int dimensions)
{
    gpr::AtomicEnvironments result;
    result.values.resize(atoms, 7);
    for (int atom = 0; atom < atoms; ++atom) {
        result.atomic_numbers.push_back(atom % 2 == 0 ? 1 : 8);
        Eigen::MatrixXd jacobian(dimensions, 7);
        for (int feature = 0; feature < 7; ++feature) {
            result.values(atom, feature) =
                std::sin(0.11 * (1 + atom + 3 * feature));
            for (int coordinate = 0; coordinate < dimensions; ++coordinate)
                jacobian(coordinate, feature) =
                    std::cos(0.13 * (1 + atom + 3 * feature + coordinate));
        }
        result.jacobians.push_back(std::move(jacobian));
    }
    return result;
}

struct Storage {
    std::vector<int> species;
    std::vector<double> values, jacobians, inverse_variance;
    gpr::detail::EnvironmentBatchView view;

    explicit Storage(const gpr::AtomicEnvironments& environment)
    {
        const int atoms = environment.atomic_numbers.size() + 1;
        const int dimensions = environment.jacobians.front().rows();
        const int features = environment.values.cols();
        species.resize(atoms);
        values.resize(atoms * features);
        jacobians.resize(atoms * dimensions * features);
        inverse_variance.resize(atoms, 1.0);
        for (int atom = 0; atom < atoms - 1; ++atom) {
            species[atom] = environment.atomic_numbers[atom];
            const double length = species[atom] == 1 ? 0.7 : 1.1;
            inverse_variance[atom] = 1.0 / (length * length);
            for (int feature = 0; feature < features; ++feature)
                values[atom * features + feature] =
                    environment.values(atom, feature);
            std::copy_n(environment.jacobians[atom].data(),
                        dimensions * features,
                        jacobians.data() + atom * dimensions * features);
        }
        view = {1,
                atoms,
                dimensions,
                features,
                species.data(),
                values.data(),
                jacobians.data(),
                inverse_variance.data()};
    }
};
}  // namespace

TEST(EnvironmentKernelWorkTest, FlatWorkMatchesRectangularAnalyticBlocks)
{
    const auto left = fixture(2, 4), right = fixture(3, 5);
    const Storage ls(left), rs(right);
    const int indices[]{0, 0};
    const int channels[]{0, 1, 8};
    for (const bool matern52: {false, true}) {
        const gpr::detail::EnvironmentPairBatch batch{
            ls.view, rs.view, indices, indices, channels, 3, 2, 1.7, matern52};
        const int maximum =
            gpr::linalg::LocalExecutor::parallelAvailable() ? 4 : 1;
        for (int threads = 1; threads <= maximum; ++threads) {
            const gpr::linalg::LocalExecutor executor(threads);
            std::vector<double> jets(2 * ls.view.atoms * rs.view.atoms * 11);
            std::vector<double> weighted(2 * 3 * ls.view.atoms * 5 * 7);
            std::vector<double> grams(2 * 3 * ls.view.atoms * 4 * 5);
            std::vector<double> blocks(2 * 3 * 5 * 6);
            executor.forEach(
                2 * ls.view.atoms * rs.view.atoms,
                gpr::detail::EnvironmentPairJets{batch, jets.data()});
            executor.forEach(weighted.size(),
                             gpr::detail::EnvironmentWeightedJacobians{
                                 batch, jets.data(), weighted.data()});
            for (int matrix = 0; matrix < 2 * 3 * ls.view.atoms; ++matrix) {
                const int atom = matrix % ls.view.atoms;
                const Eigen::Map<const Eigen::MatrixXd> a(
                    ls.jacobians.data() + atom * 4 * 7, 4, 7);
                const Eigen::Map<const Eigen::MatrixXd> b(
                    weighted.data() + matrix * 5 * 7, 5, 7);
                Eigen::Map<Eigen::MatrixXd> c(grams.data() + matrix * 4 * 5, 4,
                                              5);
                c.noalias() = a * b.transpose();
            }
            executor.forEach(
                blocks.size(),
                gpr::detail::EnvironmentBlockEntries{
                    batch, jets.data(), grams.data(), blocks.data()});
            for (int pair = 0; pair < 2; ++pair)
                for (int channel = 0; channel < 3; ++channel) {
                    const auto expected =
                        gpr::SpeciesEnvironmentKernel::energyGradientBlock(
                            left, right, {{1, 0.7}, {8, 1.1}}, 1.7,
                            channels[channel], matern52);
                    const Eigen::Map<const Eigen::MatrixXd> actual(
                        blocks.data() + (pair * 3 + channel) * 30, 5, 6);
                    EXPECT_LE((actual - expected).cwiseAbs().maxCoeff(), 1e-12);
                }
        }
    }
}
