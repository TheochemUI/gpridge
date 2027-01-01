// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include "../../../gpr/covariance_functions/RgdescEnvironmentDescriptor.h"
#include "../../../gpr/ml/AtomicInducingPosterior.h"

TEST(RgdescEnvironmentTest, NormalizedSoapHasCartesianPositionDerivatives)
{
    gpr::RgdescEnvironmentDescriptor descriptor({8, 1, 1});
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
            EXPECT_LT((center.jacobians[atom].row(d) - numerical).norm(), 2e-7);
        }
    }
}

TEST(RgdescEnvironmentTest, MeanProductPreservesSoapForcesAndTranslations)
{
    const gpr::RgdescEnvironmentDescriptor descriptor({8, 1, 1});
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

TEST(RgdescEnvironmentTest, NeighborSpeciesVocabularySurvivesCutoffCrossings)
{
    gpr::RgdescEnvironmentDescriptor descriptor({1, 1, 8});
    Eigen::VectorXd near(9), far(9);
    near << 0, 0, 0, 0.74, 0, 0, 0, 1.0, 0;
    far = near;
    far(7) = 8.0;
    const auto bonded = descriptor(near), separated = descriptor(far);
    ASSERT_EQ(bonded.values.cols(), separated.values.cols());
    EXPECT_GT((bonded.values.row(0) - separated.values.row(0)).norm(), 0.05);
    const auto repeated = descriptor(near);
    EXPECT_TRUE(repeated.values.isApprox(bonded.values, 1e-13));
    for (Eigen::Index atom = 0; atom < 3; ++atom)
        EXPECT_TRUE(
            repeated.jacobians[atom].isApprox(bonded.jacobians[atom], 1e-13));
}

TEST(RgdescEnvironmentTest, SparseBlocksIndexMovingAtomsAcrossFrozenCenters)
{
    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 15);
    cfg.positions << 0, 0, 0, 0.96, 0, 0, 8, 0, 0, -0.24, 0.93, 0, 16, 0, 0;
    cfg.atomicNrs.resize(1, 5);
    cfg.atomicNrs << 8, 1, 1, 1, 8;
    cfg.is_frozen.resize(1, 5);
    cfg.is_frozen << FROZEN_ATOM, MOVING_ATOM, MOVING_ATOM, MOVING_ATOM,
        FROZEN_ATOM;
    cfg.atoms_mov.type.setZero(1, 3);
    using Soap = gpr::RgdescEnvironmentDescriptor;
    const auto sparse = Soap::forConfigurationSupported(cfg);
    const auto dense = Soap::forConfiguration(cfg);
    const auto values = Soap::forConfigurationSupported(cfg, 4.0, false);
    Eigen::VectorXd moving = cfg.positions.middleCols(3, 9).transpose();
    const auto check = [&](const Eigen::VectorXd& query) {
        const auto rows = sparse(query);
        const auto full = dense(query);
        const auto energy = values(query);
        ASSERT_EQ(rows.dimensions, query.size());
        ASSERT_EQ(rows.support.size(), 5u);
        ASSERT_EQ(rows.jacobians.size(), 5u);
        ASSERT_EQ(full.jacobians.size(), 5u);
        EXPECT_EQ(rows.atomic_numbers, (std::vector<int>{8, 1, 1, 1, 8}));
        EXPECT_TRUE(rows.values.isApprox(full.values, 1e-13));
        EXPECT_TRUE(rows.values.isApprox(energy.values, 1e-13));
        EXPECT_TRUE(energy.jacobians.empty());
        EXPECT_TRUE(energy.support.empty());
        for (std::size_t atom = 0; atom < rows.support.size(); ++atom) {
            const auto& indices = rows.support[atom];
            ASSERT_EQ(rows.jacobians[atom].rows(),
                      static_cast<Eigen::Index>(indices.size()));
            Eigen::MatrixXd expanded =
                Eigen::MatrixXd::Zero(query.size(), rows.values.cols());
            for (std::size_t k = 0; k < indices.size(); ++k) {
                ASSERT_GE(indices[k], 0);
                ASSERT_LT(indices[k], query.size());
                if (k > 0) EXPECT_GT(indices[k], indices[k - 1]);
                expanded.row(indices[k]) = rows.jacobians[atom].row(k);
            }
            EXPECT_TRUE(expanded.isApprox(full.jacobians[atom], 1e-13));
        }
    };
    const auto isolated = sparse(moving);
    ASSERT_EQ(isolated.support.size(), 5u);
    EXPECT_EQ(isolated.support[0],
              (std::vector<Eigen::Index>{0, 1, 2, 6, 7, 8}));
    EXPECT_TRUE(isolated.support[2].empty());
    EXPECT_TRUE(isolated.support[4].empty());
    check(moving);
    moving.segment<3>(3) << 0.4, 1.2, -0.5;
    check(moving);
    EXPECT_EQ(sparse(moving).support[0].size(), 9u);
}

TEST(RgdescEnvironmentTest, FrozenEnvironmentRetainsOnlyMovingDerivatives)
{
    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 9);
    cfg.positions << 0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0;
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs << 8, 1, 1;
    cfg.is_frozen.resize(1, 3);
    cfg.is_frozen << FROZEN_ATOM, MOVING_ATOM, MOVING_ATOM;
    cfg.atoms_mov.type.setZero(1, 2);
    const auto desc = gpr::RgdescEnvironmentDescriptor::forConfiguration(cfg);
    Eigen::VectorXd moving(6);
    moving << 0.96, 0, 0, -0.24, 0.93, 0;
    const auto env = desc(moving);
    ASSERT_EQ(env.values.rows(), 3);
    ASSERT_EQ(env.jacobians.size(), 3u);
    for (const auto& j: env.jacobians) {
        EXPECT_EQ(j.rows(), 6);
        EXPECT_EQ(j.cols(), env.values.cols());
    }
    const double step = 1e-5;
    for (Eigen::Index d = 0; d < moving.size(); ++d) {
        auto plus = moving, minus = moving;
        plus(d) += step;
        minus(d) -= step;
        const auto left = desc(plus), right = desc(minus);
        for (Eigen::Index atom = 0; atom < 3; ++atom) {
            const Eigen::RowVectorXd numerical =
                (left.values.row(atom) - right.values.row(atom)) / (2 * step);
            EXPECT_LT((env.jacobians[atom].row(d) - numerical).norm(), 2e-7);
        }
    }
}

TEST(RgdescEnvironmentTest, NormalizedAceHasCartesianPositionDerivatives)
{
    gpr::RgdescEnvironmentDescriptor descriptor(
        {8, 1, 1}, 4.0, Eigen::Matrix3d::Zero(), {false, false, false}, 4u, 4u,
        0.35, gpr::RgdescEnvironmentDescriptor::Kind::Ace);
    EXPECT_EQ(descriptor.kind(), gpr::RgdescEnvironmentDescriptor::Kind::Ace);
    Eigen::VectorXd positions(9);
    positions << 0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0;
    const auto center = descriptor(positions);
    EXPECT_EQ(center.atomic_numbers, (std::vector<int>{8, 1, 1}));
    ASSERT_EQ(center.values.rows(), 3);
    ASSERT_GT(center.values.cols(), 0);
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
            EXPECT_LT((center.jacobians[atom].row(d) - numerical).norm(), 2e-7);
        }
    }
}

TEST(RgdescEnvironmentTest, MeanProductPreservesAceForcesAndTranslations)
{
    const gpr::RgdescEnvironmentDescriptor descriptor(
        {8, 1, 1}, 4.0, Eigen::Matrix3d::Zero(), {false, false, false}, 4u, 4u,
        0.35, gpr::RgdescEnvironmentDescriptor::Kind::Ace);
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

TEST(RgdescEnvironmentTest, AceSparseBlocksIndexMovingAtomsAcrossFrozenCenters)
{
    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 15);
    cfg.positions << 0, 0, 0, 0.96, 0, 0, 8, 0, 0, -0.24, 0.93, 0, 16, 0, 0;
    cfg.atomicNrs.resize(1, 5);
    cfg.atomicNrs << 8, 1, 1, 1, 8;
    cfg.is_frozen.resize(1, 5);
    cfg.is_frozen << FROZEN_ATOM, MOVING_ATOM, MOVING_ATOM, MOVING_ATOM,
        FROZEN_ATOM;
    cfg.atoms_mov.type.setZero(1, 3);
    using Desc = gpr::RgdescEnvironmentDescriptor;
    const auto sparse =
        Desc::forConfigurationSupported(cfg, 4.0, true, Desc::Kind::Ace);
    const auto dense = Desc::forConfiguration(cfg, 4.0, true, Desc::Kind::Ace);
    const auto values =
        Desc::forConfigurationSupported(cfg, 4.0, false, Desc::Kind::Ace);
    Eigen::VectorXd moving = cfg.positions.middleCols(3, 9).transpose();
    const auto check = [&](const Eigen::VectorXd& query) {
        const auto rows = sparse(query);
        const auto full = dense(query);
        const auto energy = values(query);
        ASSERT_EQ(rows.dimensions, query.size());
        ASSERT_EQ(rows.support.size(), 5u);
        ASSERT_EQ(rows.jacobians.size(), 5u);
        ASSERT_EQ(full.jacobians.size(), 5u);
        EXPECT_EQ(rows.atomic_numbers, (std::vector<int>{8, 1, 1, 1, 8}));
        EXPECT_TRUE(rows.values.isApprox(full.values, 1e-13));
        EXPECT_TRUE(rows.values.isApprox(energy.values, 1e-13));
        EXPECT_TRUE(energy.jacobians.empty());
        EXPECT_TRUE(energy.support.empty());
        for (std::size_t atom = 0; atom < rows.support.size(); ++atom) {
            const auto& indices = rows.support[atom];
            ASSERT_EQ(rows.jacobians[atom].rows(),
                      static_cast<Eigen::Index>(indices.size()));
            Eigen::MatrixXd expanded =
                Eigen::MatrixXd::Zero(query.size(), rows.values.cols());
            for (std::size_t k = 0; k < indices.size(); ++k) {
                ASSERT_GE(indices[k], 0);
                ASSERT_LT(indices[k], query.size());
                if (k > 0) EXPECT_GT(indices[k], indices[k - 1]);
                expanded.row(indices[k]) = rows.jacobians[atom].row(k);
            }
            EXPECT_TRUE(expanded.isApprox(full.jacobians[atom], 1e-13));
        }
    };
    const auto isolated = sparse(moving);
    ASSERT_EQ(isolated.support.size(), 5u);
    EXPECT_NEAR(isolated.values.row(0).norm(), 1.0, 1e-13);
    EXPECT_EQ(isolated.values.row(2).norm(), 0.0);
    EXPECT_EQ(isolated.values.row(4).norm(), 0.0);
    EXPECT_EQ(isolated.support[0],
              (std::vector<Eigen::Index>{0, 1, 2, 6, 7, 8}));
    EXPECT_TRUE(isolated.support[2].empty());
    EXPECT_TRUE(isolated.support[4].empty());
    check(moving);
    moving.segment<3>(3) << 0.4, 1.2, -0.5;
    check(moving);
    EXPECT_EQ(sparse(moving).support[0].size(), 9u);
}
