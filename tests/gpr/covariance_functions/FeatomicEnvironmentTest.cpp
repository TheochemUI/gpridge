// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include "../../../gpr/covariance_functions/FeatomicEnvironmentDescriptor.h"
#include "../../../gpr/ml/AtomicInducingPosterior.h"

TEST(FeatomicEnvironmentTest, NormalizedSoapHasCartesianPositionDerivatives)
{
    gpr::FeatomicEnvironmentDescriptor descriptor({8, 1, 1});
    Eigen::VectorXd positions(9);
    positions << 0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0;
    const auto center = descriptor(positions);
    EXPECT_EQ(center.atomic_numbers, (std::vector<int>{8, 1, 1}));
    ASSERT_EQ(center.values.rows(), 3);
    const double step = 1e-5;
    for (Eigen::Index d = 0; d < positions.size(); ++d) {
        auto plus = positions, minus = positions;
        plus(d) += step;
        minus(d) -= step;
        const auto left = descriptor(plus), right = descriptor(minus);
        for (Eigen::Index atom = 0; atom < 3; ++atom) {
            EXPECT_NEAR(center.values.row(atom).norm(), 1.0, 1e-13);
            const Eigen::RowVectorXd numerical =
                (left.values.row(atom) - right.values.row(atom)) / (2 * step);
            EXPECT_LT((center.jacobians[atom].row(d) - numerical).norm(), 2e-8);
        }
    }
}

TEST(FeatomicEnvironmentTest, MeanProductPreservesSoapForcesAndTranslations)
{
    const gpr::FeatomicEnvironmentDescriptor descriptor({8, 1, 1});
    const auto environments = [&descriptor](const Eigen::VectorXd& position) {
        return descriptor(position);
    };
    const gpr::SpeciesEnvironmentKernel kernel(environments,
                                               {{1, 0.03}, {8, 0.05}}, 1.7);
    Eigen::MatrixXd training(3, 9);
    training << 0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0, 0, 0, 0, 0.98, 0.03, 0,
        -0.23, 0.90, 0.02, 0, 0, 0, 0.91, 0.01, 0.02, -0.20, 0.96, 0;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(30, -1.5, 2.0);
    const Eigen::MatrixXd query = training.bottomRows(2).array() + 0.1;
    const Eigen::VectorXd expected =
        kernel.jointEnergyGradientCrossCovariance(query, training) * weights;
    const auto actual =
        kernel.applyJointCrossCovariance(query, training, weights);
    EXPECT_LT((actual - expected).norm(), 1e-12 * expected.norm());
    for (Eigen::Index axis = 0; axis < 3; ++axis) {
        const Eigen::VectorXd net = actual.segment((1 + axis) * 2, 2) +
                                    actual.segment((4 + axis) * 2, 2) +
                                    actual.segment((7 + axis) * 2, 2);
        EXPECT_LT(net.norm(), 1e-11);
    }
}

TEST(FeatomicEnvironmentTest,
     HermiteActionPreservesWorkerCountAndForceDerivative)
{
    using Executor = gpr::linalg::LocalExecutor;
    const gpr::FeatomicEnvironmentDescriptor descriptor({8, 1, 1});
    const auto environments = [&descriptor](const Eigen::VectorXd& position) {
        return descriptor(position);
    };
    const gpr::SpeciesEnvironmentKernel::LengthScales lengths{{1, 0.03},
                                                              {8, 0.05}};
    Eigen::MatrixXd training(2, 9);
    training << 0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0, 0, 0, 0, 0.98, 0.03, 0,
        -0.23, 0.90, 0.02;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -1.5, 2.0);
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.5, 0.7);
    const Eigen::VectorXd position = training.row(0).transpose();
    const gpr::SpeciesEnvironmentKernel serial(environments, lengths, 1.7,
                                               Executor(1));
    Eigen::VectorXd expected;
    ASSERT_TRUE(serial.meanHessianVector(training, weights, position, direction,
                                         expected));
    const Eigen::MatrixXd plus = (position + 1e-6 * direction).transpose();
    const Eigen::MatrixXd minus = (position - 1e-6 * direction).transpose();
    const Eigen::VectorXd derivative =
        ((serial.jointEnergyGradientCrossCovariance(plus, training) -
          serial.jointEnergyGradientCrossCovariance(minus, training)) *
         weights)
            .tail(9) /
        2e-6;
    EXPECT_LT((expected - derivative).norm(), 2e-7 * expected.norm());
    const int maximum = Executor::parallelAvailable() ? 4 : 1;
    for (int workers = 1; workers <= maximum; ++workers) {
        const gpr::SpeciesEnvironmentKernel kernel(environments, lengths, 1.7,
                                                   Executor(workers));
        Eigen::VectorXd actual;
        ASSERT_TRUE(kernel.meanHessianVector(training, weights, position,
                                             direction, actual));
        EXPECT_EQ((actual - expected).cwiseAbs().maxCoeff(), 0.0);
    }
}

TEST(FeatomicEnvironmentTest, NeighborSpeciesVocabularySurvivesCutoffCrossings)
{
    gpr::FeatomicEnvironmentDescriptor descriptor({1, 1, 8});
    Eigen::VectorXd near(9), far(9);
    near << 0, 0, 0, 0.74, 0, 0, 0, 1.0, 0;
    far = near;
    far(7) = 8.0;
    const auto bonded = descriptor(near), separated = descriptor(far);
    ASSERT_EQ(bonded.values.cols(), separated.values.cols());
    EXPECT_GT((bonded.values.row(0) - separated.values.row(0)).norm(), 0.1);
    const auto repeated = descriptor(near);
    EXPECT_TRUE(repeated.values.isApprox(bonded.values, 1e-13));
    for (Eigen::Index atom = 0; atom < 3; ++atom)
        EXPECT_TRUE(
            repeated.jacobians[atom].isApprox(bonded.jacobians[atom], 1e-13));
}

TEST(FeatomicEnvironmentTest, FrozenEnvironmentRetainsOnlyMovingDerivatives)
{
    gpr::AtomsConfiguration configuration;
    configuration.positions.resize(1, 9);
    configuration.positions << 0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0;
    configuration.atomicNrs.resize(1, 3);
    configuration.atomicNrs << 8, 1, 1;
    configuration.is_frozen.resize(1, 3);
    configuration.is_frozen << FROZEN_ATOM, MOVING_ATOM, FROZEN_ATOM;
    configuration.atoms_mov.resize(1);
    const auto descriptor =
        gpr::FeatomicEnvironmentDescriptor::forConfiguration(configuration);
    Eigen::VectorXd positions =
        configuration.positions.middleCols(3, 3).transpose();
    const auto center = descriptor(positions);
    ASSERT_EQ(center.values.rows(), 3);
    ASSERT_EQ(center.jacobians[0].rows(), 3);
    EXPECT_GT(center.jacobians[0].norm(), 0.0);
    constexpr double step = 1e-5;
    for (Eigen::Index dimension = 0; dimension < 3; ++dimension) {
        auto plus = positions, minus = positions;
        plus(dimension) += step;
        minus(dimension) -= step;
        const auto left = descriptor(plus), right = descriptor(minus);
        for (Eigen::Index atom = 0; atom < 3; ++atom)
            EXPECT_LT(
                (center.jacobians[atom].row(dimension) -
                 (left.values.row(atom) - right.values.row(atom)) / (2 * step))
                    .norm(),
                2e-8);
    }
    const gpr::SpeciesEnvironmentKernel kernel(descriptor,
                                               {{1, 0.3}, {8, 0.4}});
    EXPECT_GT(kernel.jointEnergyGradientCovariance(positions.transpose())
                  .bottomRightCorner(3, 3)
                  .norm(),
              0.0);
}

TEST(FeatomicEnvironmentTest, SelectedRowsPreserveFullSystemCovariance)
{
    gpr::AtomsConfiguration configuration;
    configuration.positions.resize(1, 12);
    configuration.positions << 0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0, 0.2, 0.4,
        1.1;
    configuration.atomicNrs.resize(1, 4);
    configuration.atomicNrs << 8, 1, 6, 1;
    configuration.is_frozen.resize(1, 4);
    configuration.is_frozen << FROZEN_ATOM, MOVING_ATOM, FROZEN_ATOM,
        MOVING_ATOM;
    configuration.atoms_mov.resize(2);
    const auto selected =
        gpr::FeatomicEnvironmentDescriptor::forConfiguration(configuration);
    const gpr::FeatomicEnvironmentDescriptor full({8, 1, 6, 1});
    Eigen::MatrixXd all(2, 12), moving(2, 6);
    all.row(0) = configuration.positions;
    all.row(1) = all.row(0);
    all(1, 3) += 0.04;
    all(1, 10) -= 0.03;
    moving.leftCols(3) = all.middleCols(3, 3);
    moving.rightCols(3) = all.rightCols(3);
    for (Eigen::Index sample = 0; sample < all.rows(); ++sample) {
        const auto expected = full(all.row(sample).transpose());
        const auto actual = selected(moving.row(sample).transpose());
        EXPECT_EQ(actual.atomic_numbers, expected.atomic_numbers);
        EXPECT_TRUE(actual.values.isApprox(expected.values, 1e-13));
        ASSERT_EQ(actual.jacobians.size(), 4);
        for (Eigen::Index center = 0; center < 4; ++center) {
            ASSERT_EQ(actual.jacobians[center].rows(), 6);
            ASSERT_EQ(actual.jacobians[center].cols(), expected.values.cols());
            EXPECT_TRUE(actual.jacobians[center].topRows(3).isApprox(
                expected.jacobians[center].middleRows(3, 3), 1e-13));
            EXPECT_TRUE(actual.jacobians[center].bottomRows(3).isApprox(
                expected.jacobians[center].bottomRows(3), 1e-13));
        }
        EXPECT_GT(actual.jacobians[0].norm(), 0.0);
        EXPECT_GT(actual.jacobians[2].norm(), 0.0);
    }
    const gpr::SpeciesEnvironmentKernel::LengthScales lengths{
        {1, 0.3}, {6, 0.5}, {8, 0.4}};
    const gpr::SpeciesEnvironmentKernel full_kernel(
        [&full](const Eigen::VectorXd& x) { return full(x); }, lengths, 1.7);
    const gpr::SpeciesEnvironmentKernel selected_kernel(selected, lengths, 1.7);
    const Eigen::MatrixXd expected =
        full_kernel.jointEnergyGradientCovariance(all);
    const Eigen::MatrixXd actual =
        selected_kernel.jointEnergyGradientCovariance(moving);
    const std::array<Eigen::Index, 7> channels{0, 4, 5, 6, 10, 11, 12};
    ASSERT_EQ(actual.rows(), 14);
    ASSERT_EQ(actual.cols(), 14);
    for (Eigen::Index row = 0; row < actual.rows(); ++row)
        for (Eigen::Index col = 0; col < actual.cols(); ++col)
            EXPECT_NEAR(actual(row, col),
                        expected(2 * channels[row / 2] + row % 2,
                                 2 * channels[col / 2] + col % 2),
                        1e-11);
}

TEST(FeatomicEnvironmentTest, AllMovingConfigurationPreservesEveryGradientRow)
{
    gpr::AtomsConfiguration configuration;
    configuration.atomicNrs.resize(1, 3);
    configuration.atomicNrs << 8, 1, 1;
    configuration.atoms_mov.resize(3);
    const auto configured =
        gpr::FeatomicEnvironmentDescriptor::forConfiguration(configuration);
    const gpr::FeatomicEnvironmentDescriptor direct({8, 1, 1});
    Eigen::VectorXd positions(9);
    positions << 0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0;
    const auto actual = configured(positions), expected = direct(positions);
    EXPECT_TRUE(actual.values.isApprox(expected.values, 1e-13));
    ASSERT_EQ(actual.jacobians.size(), expected.jacobians.size());
    for (Eigen::Index center = 0; center < 3; ++center) {
        ASSERT_EQ(actual.jacobians[center].rows(), 9);
        EXPECT_TRUE(actual.jacobians[center].isApprox(
            expected.jacobians[center], 1e-13));
    }
}

TEST(FeatomicEnvironmentTest, SlabWrappingPreservesDescriptorsAndJacobians)
{
    Eigen::Matrix3d cell = Eigen::Matrix3d::Zero();
    cell(0, 0) = 5.0;
    cell(1, 0) = 1.2;
    cell(1, 1) = 4.0;
    gpr::FeatomicEnvironmentDescriptor descriptor({1, 8}, 3.0, cell,
                                                  {true, true, false});
    Eigen::VectorXd positions(6);
    positions << 0.2, 0.2, 1.0, 4.6, 0.1, 1.2;
    auto wrapped = positions;
    wrapped.segment<3>(3) -= cell.row(0).transpose();
    const auto first = descriptor(positions), second = descriptor(wrapped);
    EXPECT_TRUE(first.values.isApprox(second.values, 1e-12));
    for (Eigen::Index atom = 0; atom < 2; ++atom)
        EXPECT_TRUE(
            first.jacobians[atom].isApprox(second.jacobians[atom], 1e-11));
}

TEST(FeatomicEnvironmentTest,
     LinearMoleculeHasFiniteTranslationInvariantForceCovariance)
{
    auto descriptor = std::make_shared<gpr::FeatomicEnvironmentDescriptor>(
        std::vector<int>{1, 6, 7});
    gpr::SpeciesEnvironmentKernel kernel(
        [descriptor](const Eigen::VectorXd& positions) {
            return (*descriptor)(positions);
        },
        {{1, 0.3}, {6, 0.4}, {7, 0.5}});
    Eigen::MatrixXd positions(1, 9);
    positions << 0, 0, 0, 1.06, 0, 0, 2.22, 0, 0;
    const auto covariance = kernel.jointEnergyGradientCovariance(positions);
    ASSERT_TRUE(covariance.allFinite());
    for (Eigen::Index axis = 0; axis < 3; ++axis) {
        const Eigen::RowVectorXd translation = covariance.row(1 + axis) +
                                               covariance.row(4 + axis) +
                                               covariance.row(7 + axis);
        EXPECT_LT(translation.norm(), 1e-11);
    }
}

TEST(FeatomicEnvironmentTest,
     SoapHermiteHessianIsLinearInPeriodicCartesianSpace)
{
    Eigen::Matrix3d cell = Eigen::Matrix3d::Zero();
    cell(0, 0) = 5.0;
    cell(1, 0) = 1.2;
    cell(1, 1) = 4.0;
    auto descriptor = std::make_shared<gpr::FeatomicEnvironmentDescriptor>(
        std::vector<int>{1, 8}, 3.0, cell,
        std::array<bool, 3>{true, true, false});
    const gpr::SpeciesEnvironmentKernel kernel(
        [descriptor](const Eigen::VectorXd& position) {
            return (*descriptor)(position);
        },
        {{1, 0.03}, {8, 0.05}}, 0.7);
    gpr::Coord training(2, 6);
    training << 0.2, 0.2, 1.0, 4.6, 0.1, 1.2, 0.2, 0.2, 1.0, 4.65, 0.13, 1.22;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(14, -0.3, 0.4);
    Eigen::VectorXd x = training.row(0).transpose(), v(6), action;
    x(3) += 0.015;
    v << 0.2, -0.4, 0.5, -0.3, 0.7, 0.9;
    Eigen::MatrixXd hessian(6, 6);
    for (Eigen::Index d = 0; d < 6; ++d) {
        ASSERT_TRUE(kernel.meanHessianVector(
            training, weights, x, Eigen::VectorXd::Unit(6, d), action));
        hessian.col(d) = action;
    }
    ASSERT_GT(hessian.norm(), 1.0);
    EXPECT_LT((hessian - hessian.transpose()).norm(), 1e-9 * hessian.norm());
    ASSERT_TRUE(kernel.meanHessianVector(training, weights, x, v, action));
    EXPECT_LT((action - hessian * v).norm(), 1e-9 * hessian.norm());
    const gpr::Coord plus = (x + 1e-6 * v).transpose();
    const gpr::Coord minus = (x - 1e-6 * v).transpose();
    const Eigen::VectorXd reference =
        ((kernel.jointEnergyGradientCrossCovariance(plus, training) -
          kernel.jointEnergyGradientCrossCovariance(minus, training)) *
         weights)
            .tail(6) /
        2e-6;
    EXPECT_LT((action - reference).norm(), 2e-7 * hessian.norm());
}

TEST(FeatomicEnvironmentTest, ValuesOnlyPreservesFeaturesAcrossCutoffCrossings)
{
    const gpr::FeatomicEnvironmentDescriptor descriptor({1, 1, 8});
    Eigen::VectorXd positions(9);
    positions << 0.0, 0.0, 0.0, 0.74, 0.0, 0.0, 0.0, 1.0, 0.0;
    Eigen::Index features = 0;
    for (double separation: {1.0, 8.0}) {
        positions(7) = separation;
        const auto expected = descriptor(positions);
        const auto values = descriptor(positions, false);
        EXPECT_EQ(values.atomic_numbers, expected.atomic_numbers);
        EXPECT_EQ(values.values, expected.values);
        EXPECT_TRUE(values.jacobians.empty());
        ASSERT_EQ(expected.jacobians.size(), 3U);
        if (features == 0) features = values.values.cols();
        EXPECT_EQ(values.values.cols(), features);
        for (Eigen::Index atom = 0; atom < values.values.rows(); ++atom) {
            EXPECT_NEAR(values.values.row(atom).norm(), 1.0, 1e-13);
            EXPECT_EQ(expected.jacobians[atom].rows(), positions.size());
        }
    }
}

TEST(FeatomicEnvironmentTest, ValuesOnlyPreservesFrozenPeriodicEnvironments)
{
    gpr::AtomsConfiguration configuration;
    configuration.positions.resize(1, 12);
    configuration.positions << 0.2, 0.2, 0.0, 4.6, 0.1, 0.2, 0.5, 0.8, 1.0, 2.1,
        0.5, 1.1;
    configuration.atomicNrs.resize(1, 4);
    configuration.atomicNrs << 78, 78, 1, 1;
    configuration.is_frozen.resize(1, 4);
    configuration.is_frozen << FROZEN_ATOM, FROZEN_ATOM, MOVING_ATOM,
        MOVING_ATOM;
    configuration.atoms_mov.resize(2);
    std::fill(std::begin(configuration.cell), std::end(configuration.cell),
              0.0);
    configuration.cell[0] = 5.0;
    configuration.cell[3] = 1.2;
    configuration.cell[4] = 4.0;
    const auto full = gpr::FeatomicEnvironmentDescriptor::forConfiguration(
        configuration, 3.0);
    const auto values_only =
        gpr::FeatomicEnvironmentDescriptor::forConfiguration(configuration, 3.0,
                                                             false);
    Eigen::VectorXd positions =
        configuration.positions.rightCols(6).transpose();
    for (double wrap: {0.0, -5.0}) {
        positions(0) = configuration.positions(0, 6) + wrap;
        const auto expected = full(positions);
        const auto values = values_only(positions);
        EXPECT_EQ(values.atomic_numbers, expected.atomic_numbers);
        EXPECT_EQ(values.values, expected.values);
        EXPECT_TRUE(values.jacobians.empty());
        ASSERT_EQ(expected.jacobians.size(), 4U);
        for (const auto& jacobian: expected.jacobians)
            EXPECT_EQ(jacobian.rows(), 6);
        EXPECT_GT(expected.jacobians[0].norm(), 0.0);
        EXPECT_GT(expected.jacobians[1].norm(), 0.0);
    }
}

TEST(FeatomicEnvironmentTest, SupportedRowsOmitDistantAtomsAndKeepDerivatives)
{
    const gpr::FeatomicEnvironmentDescriptor descriptor({78, 78, 78, 78}, 2.5);
    Eigen::VectorXd positions(12);
    positions << 0.0, 0.0, 0.0, 1.1, 0.2, 0.1, 10.0, 0.0, 0.0, 11.0, 0.3, 0.2;
    const auto rows = descriptor.supported(positions);
    const auto dense = descriptor(positions);
    EXPECT_EQ(rows.dimensions, 12);
    EXPECT_EQ(rows.atomic_numbers, dense.atomic_numbers);
    EXPECT_EQ(rows.values, dense.values);
    ASSERT_EQ(rows.support.size(), 4U);
    std::size_t stored = 0;
    for (Eigen::Index atom = 0; atom < 4; ++atom) {
        ASSERT_EQ(rows.jacobians[atom].rows(), rows.support[atom].size());
        ASSERT_LE(rows.support[atom].size(), 6U);
        Eigen::MatrixXd expanded =
            Eigen::MatrixXd::Zero(12, rows.values.cols());
        Eigen::Index previous = -1;
        for (std::size_t row = 0; row < rows.support[atom].size(); ++row) {
            const auto coordinate = rows.support[atom][row];
            EXPECT_GT(coordinate, previous);
            previous = coordinate;
            EXPECT_EQ(coordinate / 6, atom / 2);
            expanded.row(coordinate) = rows.jacobians[atom].row(row);
        }
        EXPECT_EQ(expanded, dense.jacobians[atom]);
        stored += rows.jacobians[atom].size();
    }
    EXPECT_LT(stored, 4U * 12U * static_cast<std::size_t>(rows.values.cols()));
    constexpr double step = 1e-5;
    for (Eigen::Index coordinate = 0; coordinate < positions.size();
         ++coordinate) {
        auto plus = positions, minus = positions;
        plus(coordinate) += step;
        minus(coordinate) -= step;
        const auto left = descriptor(plus, false),
                   right = descriptor(minus, false);
        for (Eigen::Index atom = 0; atom < 4; ++atom)
            EXPECT_LT(
                (dense.jacobians[atom].row(coordinate) -
                 (left.values.row(atom) - right.values.row(atom)) / (2 * step))
                    .norm(),
                2e-8);
    }
}

TEST(FeatomicEnvironmentTest, SupportedRowsTrackFrozenPeriodicAndCutoffGeometry)
{
    gpr::AtomsConfiguration configuration;
    configuration.positions.resize(1, 12);
    configuration.positions << 0.2, 0.2, 0.0, 4.6, 0.1, 0.2, 0.5, 0.8, 1.0, 2.1,
        0.5, 1.1;
    configuration.atomicNrs.resize(1, 4);
    configuration.atomicNrs << 78, 78, 1, 1;
    configuration.is_frozen.resize(1, 4);
    configuration.is_frozen << FROZEN_ATOM, MOVING_ATOM, FROZEN_ATOM,
        MOVING_ATOM;
    configuration.atoms_mov.resize(2);
    std::fill(std::begin(configuration.cell), std::end(configuration.cell),
              0.0);
    configuration.cell[0] = 5.0;
    configuration.cell[3] = 1.2;
    configuration.cell[4] = 4.0;
    const auto supported =
        gpr::FeatomicEnvironmentDescriptor::forConfigurationSupported(
            configuration, 3.0);
    const auto full = gpr::FeatomicEnvironmentDescriptor::forConfiguration(
        configuration, 3.0);
    Eigen::VectorXd positions(6);
    positions.head<3>() = configuration.positions.middleCols(3, 3).transpose();
    positions.tail<3>() = configuration.positions.rightCols(3).transpose();
    const auto original = supported(positions);
    positions.head<3>() += Eigen::Vector3d(1.2, 4.0, 0.0);
    const auto wrapped = supported(positions);
    const auto dense = full(positions);
    EXPECT_EQ(wrapped.dimensions, 6);
    EXPECT_TRUE(wrapped.values.isApprox(original.values, 1e-13));
    for (std::size_t atom = 0; atom < wrapped.jacobians.size(); ++atom) {
        EXPECT_EQ(wrapped.support[atom], original.support[atom]);
        EXPECT_TRUE(
            wrapped.jacobians[atom].isApprox(original.jacobians[atom], 1e-13));
        Eigen::MatrixXd expanded =
            Eigen::MatrixXd::Zero(6, wrapped.values.cols());
        for (std::size_t row = 0; row < wrapped.support[atom].size(); ++row)
            expanded.row(wrapped.support[atom][row]) =
                wrapped.jacobians[atom].row(row);
        EXPECT_EQ(expanded, dense.jacobians[atom]);
    }
    EXPECT_GT(wrapped.jacobians[0].norm(), 0.0);
    EXPECT_GT(wrapped.jacobians[2].norm(), 0.0);
    constexpr double step = 1e-5;
    for (Eigen::Index coordinate = 0; coordinate < 6; ++coordinate) {
        auto plus = positions, minus = positions;
        plus(coordinate) += step;
        minus(coordinate) -= step;
        const auto left = supported(plus), right = supported(minus);
        for (Eigen::Index atom = 0; atom < 4; ++atom)
            EXPECT_LT(
                (dense.jacobians[atom].row(coordinate) -
                 (left.values.row(atom) - right.values.row(atom)) / (2 * step))
                    .norm(),
                2e-8);
    }
    const gpr::FeatomicEnvironmentDescriptor isolated({1, 1}, 2.0);
    Eigen::VectorXd pair(6);
    pair << 0.0, 0.0, 0.0, 0.9, 0.1, 0.0;
    const auto near = isolated.supported(pair);
    pair(3) = 5.0;
    const auto far = isolated.supported(pair);
    EXPECT_EQ(near.values.cols(), far.values.cols());
    EXPECT_GT(near.support[0].size(), far.support[0].size());
    EXPECT_EQ(far.jacobians[0].norm(), 0.0);
    pair(3) = 0.9;
    const auto repeated = isolated.supported(pair);
    EXPECT_EQ(repeated.support, near.support);
    EXPECT_EQ(repeated.values, near.values);
}

TEST(FeatomicEnvironmentTest, SupportedSoapConditionsTheCompleteAtomicPosterior)
{
    const auto soap = std::make_shared<gpr::FeatomicEnvironmentDescriptor>(
        std::vector<int>{78, 78, 78}, 2.5);
    const auto dense_descriptor = [soap](const Eigen::VectorXd& x) {
        return (*soap)(x);
    };
    const auto supported_descriptor = [soap](const Eigen::VectorXd& x) {
        return soap->supported(x);
    };
    const auto values_descriptor = [soap](const Eigen::VectorXd& x) {
        return (*soap)(x, false);
    };
    gpr::Observation data;
    data.R.resize(3, 9);
    data.R << 0.0, 0.0, 0.0, 1.0, 0.2, 0.0, -0.4, 1.0, 0.1, 0.0, 0.0, 0.0, 1.1,
        0.2, 0.0, -0.3, 1.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.3, 0.0, -0.4, 0.9, 0.1;
    data.E.resize(1, 3);
    data.E << 1.0, 1.2, 0.9;
    data.G = 0.2 * data.R;
    const auto first = values_descriptor(data.R.row(0).transpose());
    const gpr::AtomicInducingPosterior::Basis centers{first.atomic_numbers,
                                                      first.values};
    gpr::AtomicInducingPosterior dense, supported;
    dense.prepare(data, dense_descriptor, centers, 1e-8);
    supported.prepare(data, {}, centers, 1e-8, std::nullopt, values_descriptor,
                      supported_descriptor);
    const Eigen::VectorXd theta =
        dense.initialParameters(1.3, {{78, 0.2}}, 0.1, 0.2);
    const auto a = dense.evaluate(theta), b = supported.evaluate(theta);
    ASSERT_TRUE(std::isfinite(a.value));
    EXPECT_EQ(a.value, b.value);
    EXPECT_EQ(a.gradient, b.gradient);
    EXPECT_EQ(supported.observationCount(), 30);
    EXPECT_EQ(supported.cachedJacobianElements(),
              dense.cachedJacobianElements());
    ASSERT_TRUE(dense.fit(theta));
    ASSERT_TRUE(supported.fit(theta));
    gpr::Observation expected, actual;
    expected.R = actual.R = data.R;
    dense.calculatePotential(expected);
    supported.calculatePotential(actual);
    EXPECT_EQ(actual.E, expected.E);
    EXPECT_EQ(actual.G, expected.G);
    dense.calculateVariance(expected);
    supported.calculateVariance(actual);
    EXPECT_EQ(actual.E, expected.E);
    EXPECT_EQ(actual.G, expected.G);
    gpr::EigenMatrix ca, cb;
    dense.calculateCovariance(data.R, ca);
    supported.calculateCovariance(data.R, cb);
    EXPECT_EQ(ca, cb);
    Eigen::RowVectorXd energy;
    supported.calculateEnergyVariance(data.R, energy);
    EXPECT_TRUE(energy.isApprox(actual.E, 2e-10));
}
