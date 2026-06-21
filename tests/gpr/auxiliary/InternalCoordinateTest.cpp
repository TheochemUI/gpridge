// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "../../../gpr/auxiliary/InternalCoordinates.h"

namespace {

Eigen::VectorXd referencePositions()
{
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        1.0, 1.0, 0.0,
        1.0, 1.0, 1.0;
    return x;
}

TEST(InternalCoordinateTest, PrimitiveValuesMatchSellaReferenceGeometry)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    const std::vector<PrimitiveInternal> primitives = {
        PrimitiveInternal::bond(0, 1),
        PrimitiveInternal::angle(0, 1, 2),
        PrimitiveInternal::dihedral(0, 1, 2, 3),
    };
    InternalCoordinateSet coords(4, {}, primitives);

    const Eigen::VectorXd q = coords.values(referencePositions());

    ASSERT_EQ(q.size(), 3);
    EXPECT_NEAR(q(0), 1.0, 1.0e-15);
    EXPECT_NEAR(q(1), M_PI / 2.0, 1.0e-15);
    EXPECT_NEAR(q(2), M_PI / 2.0, 1.0e-15);
}

TEST(InternalCoordinateTest, JacobianMatchesCentralDifference)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    const std::vector<PrimitiveInternal> primitives = {
        PrimitiveInternal::bond(0, 1),
        PrimitiveInternal::angle(0, 1, 2),
        PrimitiveInternal::dihedral(0, 1, 2, 3),
    };
    InternalCoordinateSet coords(4, {}, primitives);
    const Eigen::VectorXd x = referencePositions();
    const Eigen::MatrixXd J = coords.jacobian(x);

    ASSERT_EQ(J.rows(), 3);
    ASSERT_EQ(J.cols(), x.size());
    EXPECT_NEAR(J(0, 0), -1.0, 1.0e-13);
    EXPECT_NEAR(J(0, 3), 1.0, 1.0e-13);

    const double eps = std::sqrt(std::numeric_limits<double>::epsilon());
    for (Eigen::Index row = 0; row < J.rows(); ++row) {
        for (Eigen::Index col = 0; col < J.cols(); ++col) {
            Eigen::VectorXd xp = x;
            Eigen::VectorXd xm = x;
            xp(col) += eps;
            xm(col) -= eps;
            const double fd = (coords.values(xp)(row) -
                               coords.values(xm)(row)) /
                              (2.0 * eps);
            EXPECT_NEAR(J(row, col), fd, 2.0e-7)
                << "row " << row << " col " << col;
        }
    }
}

TEST(InternalCoordinateTest, ActiveJacobianRemovesFrozenAtomColumns)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    const std::vector<char> moving_atoms = {1, 1, 0, 1};
    InternalCoordinateSet coords(
        4, moving_atoms,
        {PrimitiveInternal::bond(1, 2),
         PrimitiveInternal::angle(0, 1, 2),
         PrimitiveInternal::dihedral(0, 1, 2, 3)});

    const Eigen::MatrixXd J = coords.activeJacobian(referencePositions());
    const auto active = coords.activeColumns();

    ASSERT_EQ(J.cols(), 9);
    ASSERT_EQ(active.size(), 9u);
    for (const Eigen::Index col: active) {
        EXPECT_TRUE(col < 6 || col >= 9);
    }
}

TEST(InternalCoordinateTest, GraphTopologyBuildsBondsAnglesAndDihedrals)
{
    const std::vector<std::pair<int, int>> bonds = {
        {0, 1}, {1, 2}, {2, 3},
    };

    const auto primitives =
        gpr::geometry::primitiveTopologyFromBondGraph(4, bonds);

    EXPECT_EQ(gpr::geometry::countBonds(primitives), 3);
    EXPECT_EQ(gpr::geometry::countAngles(primitives), 2);
    EXPECT_EQ(gpr::geometry::countDihedrals(primitives), 1);
}

TEST(InternalCoordinateTest, GabrielGraphUsesActiveAtomsWithoutDistanceCutoff)
{
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        3.0, 0.0, 0.0;

    const std::vector<std::pair<int, int>> all_bonds =
        gpr::geometry::gabrielBondGraph(3, x);
    const std::vector<std::pair<int, int>> moving_bonds =
        gpr::geometry::gabrielBondGraph(3, x, {1, 0, 0});

    ASSERT_EQ(all_bonds.size(), 2u);
    EXPECT_EQ(all_bonds[0], std::make_pair(0, 1));
    EXPECT_EQ(all_bonds[1], std::make_pair(1, 2));
    ASSERT_EQ(moving_bonds.size(), 1u);
    EXPECT_EQ(moving_bonds[0], std::make_pair(0, 1));
}

TEST(InternalCoordinateTest, GeometryTopologyExpandsGabrielGraph)
{
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0,
        2.0, 0.0, 0.0,
        3.0, 0.0, 0.0;

    const auto primitives =
        gpr::geometry::primitiveTopologyFromGeometry(4, x);

    EXPECT_EQ(gpr::geometry::countBonds(primitives), 3);
    EXPECT_EQ(gpr::geometry::countAngles(primitives), 2);
    EXPECT_EQ(gpr::geometry::countDihedrals(primitives), 1);
}

TEST(InternalCoordinateTest, LinearizedRetractionPreservesFrozenAtoms)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    const std::vector<char> moving_atoms = {1, 1, 0, 1};
    InternalCoordinateSet coords(
        4, moving_atoms,
        {PrimitiveInternal::bond(0, 1),
         PrimitiveInternal::angle(0, 1, 2),
         PrimitiveInternal::dihedral(0, 1, 2, 3)});

    const Eigen::VectorXd x = referencePositions();
    Eigen::VectorXd step = Eigen::VectorXd::Zero(x.size());
    step << 0.02, -0.01, 0.03,
        -0.03, 0.02, -0.01,
        0.50, -0.40, 0.25,
        -0.02, 0.01, 0.04;

    const Eigen::VectorXd moved = coords.retractLinearized(x, step);
    const Eigen::VectorXd active_step = coords.activeStep(step);
    const Eigen::VectorXd target =
        coords.values(x) + coords.activeJacobian(x) * active_step;

    EXPECT_TRUE(moved.segment<3>(6).isApprox(x.segment<3>(6), 1.0e-14));
    EXPECT_TRUE(coords.values(moved).isApprox(target, 2.0e-7));
}

TEST(InternalCoordinateTest, ConstraintFreeBasisSpansNullspace)
{
    Eigen::MatrixXd C(2, 4);
    C << 1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 1.0, 0.0;

    const Eigen::MatrixXd Ufree =
        gpr::geometry::constraintFreeBasis(C);

    ASSERT_EQ(Ufree.rows(), 4);
    ASSERT_EQ(Ufree.cols(), 2);
    EXPECT_TRUE((C * Ufree).isZero(1.0e-13));
    EXPECT_TRUE((Ufree.transpose() * Ufree)
                    .isApprox(Eigen::MatrixXd::Identity(2, 2), 1.0e-13));
}

}  // namespace
