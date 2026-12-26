// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "../../../data_types/Coord.h"
#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/auxiliary/MinImage.h"
#include "../../../gpr/dimer/Dimer.h"
#include "../../../gpr/optimization/QuadraticFrame.h"
#include "../../../managers/io/ReadConLoader.h"
#include "readcon-core.h"

namespace {

Eigen::VectorXd referencePositions()
{
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0;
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
            const double fd =
                (coords.values(xp)(row) - coords.values(xm)(row)) / (2.0 * eps);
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
        {PrimitiveInternal::bond(1, 2), PrimitiveInternal::angle(0, 1, 2),
         PrimitiveInternal::dihedral(0, 1, 2, 3)});

    const Eigen::MatrixXd J = coords.activeJacobian(referencePositions());
    const auto active = coords.activeColumns();

    ASSERT_EQ(J.cols(), 9);
    ASSERT_EQ(active.size(), 9u);
    for (const Eigen::Index col: active) {
        EXPECT_TRUE(col < 6 || col >= 9);
    }
}

TEST(InternalCoordinateTest, BakerScaleJacobianMatchesCentralDifference)
{
    const int n_atoms = 8;
    Eigen::VectorXd x(3 * n_atoms);
    x << 0.000, 0.000, 0.000, 1.180, 0.080, 0.030, 1.760, 1.030, -0.110, 0.820,
        1.760, 0.210, -0.280, 1.240, -0.160, -0.560, 0.210, 0.180, 2.660, 1.420,
        0.260, 0.320, 2.780, -0.240;

    const std::vector<std::pair<int, int>> bonds = {
        {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5},
        {5, 0}, {2, 6}, {3, 7}, {1, 5}, {2, 5},
    };
    const auto primitives =
        gpr::geometry::primitiveTopologyFromBondGraph(n_atoms, bonds);
    gpr::geometry::InternalCoordinateSet coords(n_atoms, {}, primitives);

    const Eigen::MatrixXd J = coords.jacobian(x);

    ASSERT_EQ(J.rows(), static_cast<Eigen::Index>(primitives.size()));
    ASSERT_EQ(J.cols(), x.size());
    const double eps = std::sqrt(std::numeric_limits<double>::epsilon());
    for (Eigen::Index row = 0; row < J.rows(); ++row) {
        for (Eigen::Index col = 0; col < J.cols(); ++col) {
            Eigen::VectorXd xp = x;
            Eigen::VectorXd xm = x;
            xp(col) += eps;
            xm(col) -= eps;
            const double fd =
                (coords.values(xp)(row) - coords.values(xm)(row)) / (2.0 * eps);
            EXPECT_NEAR(J(row, col), fd, 5.0e-7)
                << "row " << row << " col " << col;
        }
    }
}

TEST(InternalCoordinateTest, GraphTopologyBuildsBondsAnglesAndDihedrals)
{
    const std::vector<std::pair<int, int>> bonds = {
        {0, 1},
        {1, 2},
        {2, 3},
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
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0;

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
    // Zig-zag chain: three Gabriel bonds, two valence angles, one dihedral.
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.5, 0.9, 0.0, 2.5, 0.9, 0.3;

    const auto primitives = gpr::geometry::primitiveTopologyFromGeometry(4, x);

    EXPECT_EQ(gpr::geometry::countBonds(primitives), 3);
    EXPECT_EQ(gpr::geometry::countAngles(primitives), 2);
    EXPECT_EQ(gpr::geometry::countDihedrals(primitives), 1);

    // On the exactly linear chain the angles are cones and the dihedral
    // plane is undefined: the topology carries linear bends instead.
    Eigen::VectorXd linear(12);
    linear << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    const auto resolved =
        gpr::geometry::primitiveTopologyFromGeometry(4, linear);
    EXPECT_EQ(gpr::geometry::countBonds(resolved), 3);
    EXPECT_EQ(gpr::geometry::countAngles(resolved), 0);
    EXPECT_EQ(gpr::geometry::countDihedrals(resolved), 0);
    EXPECT_EQ(static_cast<int>(resolved.size()), 3 + 4);
}

bool hasNormalizedBond(const std::vector<std::pair<int, int>>& bonds, int a,
                       int b)
{
    const auto edge = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
    return std::find(bonds.begin(), bonds.end(), edge) != bonds.end();
}

TEST(InternalCoordinateTest, RelativeNeighborhoodIsStrictGabrielSubgraph)
{
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.6, 0.0;

    const auto gabriel = gpr::geometry::gabrielBondGraph(3, x);
    const auto rng = gpr::geometry::relativeNeighborhoodBondGraph(3, x);

    ASSERT_EQ(gabriel.size(), 3u);
    EXPECT_TRUE(hasNormalizedBond(gabriel, 0, 1));
    ASSERT_EQ(rng.size(), 2u);
    EXPECT_FALSE(hasNormalizedBond(rng, 0, 1));
    EXPECT_TRUE(hasNormalizedBond(rng, 0, 2));
    EXPECT_TRUE(hasNormalizedBond(rng, 1, 2));
    for (const auto& edge: rng) {
        EXPECT_TRUE(hasNormalizedBond(gabriel, edge.first, edge.second));
    }
}

TEST(InternalCoordinateTest, RelativeNeighborhoodUsesActiveAtomsWithoutCutoff)
{
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0;

    const auto all_bonds = gpr::geometry::relativeNeighborhoodBondGraph(3, x);
    const auto moving_bonds =
        gpr::geometry::relativeNeighborhoodBondGraph(3, x, {1, 0, 0});

    ASSERT_EQ(all_bonds.size(), 2u);
    EXPECT_EQ(all_bonds[0], std::make_pair(0, 1));
    EXPECT_EQ(all_bonds[1], std::make_pair(1, 2));
    ASSERT_EQ(moving_bonds.size(), 1u);
    EXPECT_EQ(moving_bonds[0], std::make_pair(0, 1));
}

TEST(InternalCoordinateTest, UnionBondGraphKeepsEndpointOnlyEdge)
{
    Eigen::VectorXd reactant(9);
    reactant << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 0.8, 0.1;
    Eigen::VectorXd product(9);
    product << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.4, 0.1;

    const auto reactant_bonds = gpr::geometry::gabrielBondGraph(3, reactant);
    const auto product_bonds = gpr::geometry::gabrielBondGraph(3, product);
    const auto union_bonds =
        gpr::geometry::unionBondGraph(3, {reactant, product});

    ASSERT_TRUE(hasNormalizedBond(reactant_bonds, 0, 2));
    EXPECT_FALSE(hasNormalizedBond(product_bonds, 0, 2));
    EXPECT_TRUE(hasNormalizedBond(union_bonds, 0, 2));
    EXPECT_GE(union_bonds.size(), reactant_bonds.size());
    EXPECT_GE(union_bonds.size(), product_bonds.size());
}

TEST(InternalCoordinateTest, LinearizedRetractionPreservesFrozenAtoms)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    const std::vector<char> moving_atoms = {1, 1, 0, 1};
    InternalCoordinateSet coords(
        4, moving_atoms,
        {PrimitiveInternal::bond(0, 1), PrimitiveInternal::angle(0, 1, 2),
         PrimitiveInternal::dihedral(0, 1, 2, 3)});

    const Eigen::VectorXd x = referencePositions();
    Eigen::VectorXd step = Eigen::VectorXd::Zero(x.size());
    step << 0.02, -0.01, 0.03, -0.03, 0.02, -0.01, 0.50, -0.40, 0.25, -0.02,
        0.01, 0.04;

    const Eigen::VectorXd moved = coords.retractLinearized(x, step);
    const Eigen::VectorXd active_step = coords.activeStep(step);
    const Eigen::VectorXd target =
        coords.values(x) + coords.activeJacobian(x) * active_step;

    EXPECT_TRUE(moved.segment<3>(6).isApprox(x.segment<3>(6), 1.0e-14));
    EXPECT_TRUE(coords.values(moved).isApprox(target, 2.0e-7));
}

TEST(InternalCoordinateTest, RestrictedStepKeepsABondInsideSellaTrust)
{
    // Sella MaxInternalStep + retraction: a Cartesian clash along a 1.5 A
    // bond is scaled to the 0.2 A bond radius and retracted, so the oracle
    // never sees the 0.1 A contact the raw step would produce.
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    InternalCoordinateSet coords(2, {}, {PrimitiveInternal::bond(0, 1)});
    Eigen::VectorXd x(6);
    x << 0.0, 0.0, 0.0, 1.5, 0.0, 0.0;
    Eigen::VectorXd step = Eigen::VectorXd::Zero(6);
    step(3) = -1.4;
    const Eigen::VectorXd naive = x + step;
    const Eigen::VectorXd retracted =
        gpr::geometry::retractRestrictedStep(coords, x, step);
    const double naive_bond =
        (naive.segment<3>(3) - naive.segment<3>(0)).norm();
    const double retracted_bond =
        (retracted.segment<3>(3) - retracted.segment<3>(0)).norm();
    EXPECT_NEAR(naive_bond, 0.1, 1.0e-12);
    EXPECT_GE(retracted_bond, 1.5 - 0.2 - 1.0e-9);
    EXPECT_LE(retracted_bond, 1.5 + 1.0e-9);
    EXPECT_TRUE(retracted.allFinite());
}

TEST(InternalCoordinateTest, LinearizedRetractionHandlesLinearTopology)
{
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    const std::vector<std::pair<int, int>> bonds = {
        {0, 1},
        {1, 2},
        {2, 3},
    };
    gpr::geometry::InternalCoordinateSet coords(
        4, {1, 1, 1, 0},
        gpr::geometry::primitiveTopologyFromBondGraph(4, bonds));
    Eigen::VectorXd step = Eigen::VectorXd::Zero(12);
    step << 0.01, -0.02, 0.00, -0.02, 0.01, 0.00, 0.01, 0.02, 0.00, 0.40, -0.30,
        0.20;

    const Eigen::VectorXd moved = coords.retractLinearized(x, step);

    EXPECT_TRUE(moved.allFinite());
    EXPECT_TRUE(moved.segment<3>(9).isApprox(x.segment<3>(9), 1.0e-14));
}

TEST(InternalCoordinateTest, ConstraintFreeBasisSpansNullspace)
{
    Eigen::MatrixXd C(2, 4);
    C << 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0;

    const Eigen::MatrixXd Ufree = gpr::geometry::constraintFreeBasis(C);

    ASSERT_EQ(Ufree.rows(), 4);
    ASSERT_EQ(Ufree.cols(), 2);
    EXPECT_TRUE((C * Ufree).isZero(1.0e-13));
    EXPECT_TRUE((Ufree.transpose() * Ufree)
                    .isApprox(Eigen::MatrixXd::Identity(2, 2), 1.0e-13));
}

TEST(InternalCoordinateTest, RedundantRetractionStopsAtStationarity)
{
    // Six distances plus two angles and a dihedral over-determine the six
    // internal degrees of freedom of four moving atoms, so the linearized
    // target is inconsistent and the residual has a floor far above
    // epsilon. The Gauss-Newton iteration must end at least-squares
    // stationarity, not at the iteration cap.
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    const std::vector<char> moving_atoms = {1, 1, 1, 1};
    InternalCoordinateSet coords(
        4, moving_atoms,
        {PrimitiveInternal::bond(0, 1), PrimitiveInternal::bond(1, 2),
         PrimitiveInternal::bond(2, 3), PrimitiveInternal::bond(0, 2),
         PrimitiveInternal::bond(1, 3), PrimitiveInternal::bond(0, 3),
         PrimitiveInternal::angle(0, 1, 2), PrimitiveInternal::angle(1, 2, 3),
         PrimitiveInternal::dihedral(0, 1, 2, 3)});
    const Eigen::VectorXd x = referencePositions();
    Eigen::VectorXd step(12);
    // A band-step sized displacement: the regime the inner relaxation
    // retracts on every accepted step.
    step << 0.02, -0.01, 0.03, -0.03, 0.02, -0.01, 0.025, -0.04, 0.015, -0.02,
        0.01, 0.04;
    const auto report = coords.retractLinearizedReport(x, step);
    ASSERT_TRUE(report.positions.allFinite());
    EXPECT_LT(report.iterations,
              static_cast<int>(coords.activeColumns().size()));
    // Least-squares stationarity of the min-norm Gauss-Newton fixed point:
    // the residual is orthogonal to the range of the active Jacobian.
    const Eigen::VectorXd active_step = coords.activeStep(step);
    const Eigen::VectorXd target =
        coords.values(x) + coords.activeJacobian(x) * active_step;
    const Eigen::VectorXd residual = target - coords.values(report.positions);
    const Eigen::MatrixXd J = coords.activeJacobian(report.positions);
    const double stationarity = (J.transpose() * residual).norm();
    EXPECT_LE(stationarity, 1.0e-8 * J.norm() * std::max(1.0, residual.norm()));
    EXPECT_GT(residual.norm(),
              1.0e3 * std::numeric_limits<double>::epsilon() * target.norm());
}

TEST(InternalCoordinateTest, RetractionContractsToLinearizedTarget)
{
    // p0fy gap (2): the Gauss-Newton retraction converges to the requested
    // linearized internal-coordinate target, far tighter than the raw Cartesian
    // step whose error is the O(step^2) curvature of the internal map.
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    const std::vector<char> moving_atoms = {1, 1, 0, 1};
    InternalCoordinateSet coords(
        4, moving_atoms,
        {PrimitiveInternal::bond(0, 1), PrimitiveInternal::angle(0, 1, 2),
         PrimitiveInternal::dihedral(0, 1, 2, 3)});

    const Eigen::VectorXd x = referencePositions();
    Eigen::VectorXd step(12);
    step << 0.03, -0.02, 0.04, -0.05, 0.03, -0.02, 0.0, 0.0, 0.0, -0.03, 0.04,
        0.02;

    const Eigen::VectorXd active_step = coords.activeStep(step);
    const Eigen::VectorXd target =
        coords.values(x) + coords.activeJacobian(x) * active_step;
    const Eigen::VectorXd retracted = coords.retractLinearized(x, step);
    const Eigen::VectorXd naive = x + step;  // un-retracted Cartesian step

    const double res_ret = (coords.values(retracted) - target).norm();
    const double res_naive = (coords.values(naive) - target).norm();

    EXPECT_GT(res_naive, 1.0e-6);  // naive step carries real curvature error
    EXPECT_LT(res_ret, 1.0e-7);    // retraction reaches the target
    EXPECT_LT(res_ret, 0.05 * res_naive);  // and strictly contracts it
}

TEST(InternalCoordinateTest, PlanarRetractionPreservesNormalMotionToFirstOrder)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    std::vector<PrimitiveInternal> primitives;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j)
            primitives.push_back(PrimitiveInternal::bond(i, j));
    const InternalCoordinateSet coordinates(4, {}, primitives);
    Eigen::VectorXd anchor(12), normal = Eigen::VectorXd::Zero(12);
    anchor << 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0;
    normal(2) = normal(11) = 0.5;
    normal(5) = normal(8) = -0.5;
    ASSERT_LT((coordinates.jacobian(anchor) * normal).norm(), 1e-14);
    for (const double step_size: {1e-2, 1e-3, 1e-4}) {
        SCOPED_TRACE(step_size);
        const Eigen::VectorXd step = step_size * normal;
        const Eigen::VectorXd actual =
            coordinates.retractLinearized(anchor, step) - anchor;
        EXPECT_NEAR(actual.dot(normal), step_size, 2e-14);
        EXPECT_LT((actual - step).norm(), 3 * step_size * step_size);
    }
}

TEST(InternalCoordinateTest, RetractionIsStepFollowingNotMinimumNorm)
{
    // p0fy gap (3): characterizes the geodesic question. retractLinearized is
    // NOT a minimum-norm (geodesic) step: it FOLLOWS the requested Cartesian
    // step and only corrects the internal-coordinate target, so its
    // displacement keeps the requested motion in the constraint nullspace
    // rather than zeroing it. This test pins that behaviour: the nullspace
    // component of the retracted step equals the nullspace component of the
    // requested step (step-following), and is decidedly non-zero (so it is not
    // the COD min-norm solution). Whether a true min-norm geodesic retraction
    // is preferable for the band optimizer is a design question raised in the
    // tracker; this asserts the current contract.
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    const std::vector<char> moving_atoms = {1, 1, 0, 1};
    InternalCoordinateSet coords(
        4, moving_atoms,
        {PrimitiveInternal::bond(0, 1), PrimitiveInternal::angle(0, 1, 2),
         PrimitiveInternal::dihedral(0, 1, 2, 3)});

    const Eigen::VectorXd x = referencePositions();
    Eigen::VectorXd step(12);
    step << 0.03, -0.02, 0.04, -0.05, 0.03, -0.02, 0.0, 0.0, 0.0, -0.03, 0.04,
        0.02;

    const Eigen::VectorXd d_full = coords.retractLinearized(x, step) - x;
    const std::vector<Eigen::Index>& cols = coords.activeColumns();
    Eigen::VectorXd d_active(static_cast<Eigen::Index>(cols.size()));
    for (Eigen::Index k = 0; k < d_active.size(); ++k) {
        d_active(k) = d_full(cols[k]);
    }
    const Eigen::VectorXd requested_active = coords.activeStep(step);

    const Eigen::MatrixXd Ja = coords.activeJacobian(x);
    const Eigen::MatrixXd N = gpr::geometry::constraintFreeBasis(Ja);
    ASSERT_GT(N.cols(), 0);  // 9 active dof, 3 internals => 6-dim nullspace

    const Eigen::VectorXd null_retracted = N.transpose() * d_active;
    const Eigen::VectorXd null_requested = N.transpose() * requested_active;

    // approximately step-following: the retraction preserves the requested
    // nullspace motion up to the small nonlinear Gauss-Newton drift (~4e-4
    // here).
    EXPECT_LT((null_retracted - null_requested).norm(), 1.0e-3);
    // and it is decidedly NOT the min-norm/geodesic solution: the nullspace
    // part is large (~0.05 here), i.e. it does not take the shortest internal
    // path.
    EXPECT_GT(null_retracted.norm(), 1.0e-2);
}

TEST(InternalCoordinateTest, TangentChartIsOrthonormalAtAnchor)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    const auto internals = std::make_shared<InternalCoordinateSet>(
        4, std::vector<char>{},
        std::vector<PrimitiveInternal>{
            PrimitiveInternal::bond(0, 1),
            PrimitiveInternal::bond(1, 2),
            PrimitiveInternal::bond(2, 3),
            PrimitiveInternal::angle(0, 1, 2),
            PrimitiveInternal::angle(1, 2, 3),
            PrimitiveInternal::dihedral(0, 1, 2, 3),
        });
    const Eigen::VectorXd anchor = referencePositions();
    InternalCoordinateChart chart(internals, anchor);

    ASSERT_TRUE(chart.valid());
    ASSERT_EQ(chart.rank(), 6);
    EXPECT_TRUE(chart.coordinates(anchor).isZero(1.0e-14));

    const Eigen::MatrixXd J = chart.jacobian(anchor);
    const Eigen::MatrixXd P = chart.tangentProjector();
    EXPECT_TRUE(
        (J * J.transpose()).isApprox(Eigen::MatrixXd::Identity(6, 6), 1.0e-12));
    EXPECT_TRUE(P.isApprox(P.transpose(), 1.0e-13));
    EXPECT_TRUE((P * P).isApprox(P, 1.0e-12));
    EXPECT_TRUE((J.transpose() * J).isApprox(P, 1.0e-12));
}

TEST(InternalCoordinateTest, TangentChartAnnihilatesRigidMotion)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;

    const Eigen::VectorXd anchor = referencePositions();
    auto internals = std::make_shared<InternalCoordinateSet>(
        4, std::vector<char>{},
        gpr::geometry::primitiveTopologyFromGeometry(4, anchor));
    InternalCoordinateChart chart(internals, anchor);
    ASSERT_TRUE(chart.valid());

    Eigen::VectorXd translation = Eigen::VectorXd::Zero(anchor.size());
    for (Eigen::Index atom = 0; atom < 4; ++atom) {
        translation.segment<3>(3 * atom) << 0.3, -0.2, 0.4;
    }

    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (Eigen::Index atom = 0; atom < 4; ++atom) {
        centroid += anchor.segment<3>(3 * atom);
    }
    centroid /= 4.0;
    Eigen::VectorXd rotation = Eigen::VectorXd::Zero(anchor.size());
    const Eigen::Vector3d axis(0.0, 0.0, 1.0);
    for (Eigen::Index atom = 0; atom < 4; ++atom) {
        const Eigen::Vector3d relative = anchor.segment<3>(3 * atom) - centroid;
        rotation.segment<3>(3 * atom) = axis.cross(relative);
    }

    const Eigen::MatrixXd J = chart.jacobian(anchor);
    EXPECT_TRUE((J * translation).isZero(1.0e-12));
    EXPECT_TRUE((J * rotation).isZero(1.0e-12));
}

TEST(InternalCoordinateTest, TangentChartJacobianMatchesCoordinates)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;

    const Eigen::VectorXd anchor = referencePositions();
    auto internals = std::make_shared<InternalCoordinateSet>(
        4, std::vector<char>{},
        gpr::geometry::primitiveTopologyFromGeometry(4, anchor));
    InternalCoordinateChart chart(internals, anchor);
    ASSERT_TRUE(chart.valid());

    Eigen::VectorXd x = anchor;
    x << 0.01, -0.02, 0.03, 1.02, 0.01, -0.01, 0.98, 1.03, 0.02, 1.01, 0.97,
        1.04;
    const Eigen::MatrixXd J = chart.jacobian(x);
    const double eps = std::sqrt(std::numeric_limits<double>::epsilon());
    for (Eigen::Index col = 0; col < x.size(); ++col) {
        Eigen::VectorXd xp = x;
        Eigen::VectorXd xm = x;
        xp(col) += eps;
        xm(col) -= eps;
        const Eigen::VectorXd finite_difference =
            (chart.coordinates(xp) - chart.coordinates(xm)) / (2.0 * eps);
        EXPECT_TRUE(finite_difference.isApprox(J.col(col), 5.0e-7))
            << "column " << col;
    }
}

bool primitiveHasBond(
    const std::vector<gpr::geometry::PrimitiveInternal>& primitives, int a,
    int b)
{
    for (const auto& primitive: primitives) {
        if (primitive.kind != gpr::geometry::PrimitiveKind::Bond) continue;
        const int x = primitive.atoms[0];
        const int y = primitive.atoms[1];
        if ((x == a && y == b) || (x == b && y == a)) return true;
    }
    return false;
}

Eigen::VectorXd cyclizationReactant()
{
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0, 1.0, 0.15, 0.0, 2.0, -0.12, 0.0, 3.0, 0.08, 0.0;
    return x;
}

Eigen::VectorXd cyclizationProduct()
{
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.1, 0.9, 0.0, 0.15, 0.85, 0.0;
    return x;
}

Eigen::VectorXd cyclizationClimbingImage()
{
    return 0.5 * (cyclizationReactant() + cyclizationProduct());
}

TEST(InternalCoordinateTest, RelativeNeighborhoodGraphIsStrictGabrielSubgraph)
{
    const Eigen::VectorXd product = cyclizationProduct();
    const auto gabriel = gpr::geometry::gabrielBondGraph(4, product);
    const auto rng = gpr::geometry::relativeNeighborhoodBondGraph(4, product);

    ASSERT_EQ(gabriel.size(), 5u);
    ASSERT_EQ(rng.size(), 4u);
    EXPECT_TRUE(hasNormalizedBond(gabriel, 1, 3));
    EXPECT_FALSE(hasNormalizedBond(rng, 1, 3));
    for (const auto& bond: rng) {
        EXPECT_TRUE(hasNormalizedBond(gabriel, bond.first, bond.second));
    }
}

TEST(InternalCoordinateTest, UnionBondGraphKeepsEndpointFormingBond)
{
    const Eigen::VectorXd reactant = cyclizationReactant();
    const Eigen::VectorXd product = cyclizationProduct();
    const Eigen::VectorXd climbing = cyclizationClimbingImage();

    const auto reactant_bonds = gpr::geometry::gabrielBondGraph(4, reactant);
    const auto climbing_bonds = gpr::geometry::gabrielBondGraph(4, climbing);
    const auto product_bonds = gpr::geometry::gabrielBondGraph(4, product);
    const auto union_bonds =
        gpr::geometry::unionBondGraph(4, {reactant, product, climbing});

    EXPECT_FALSE(hasNormalizedBond(reactant_bonds, 0, 3));
    EXPECT_FALSE(hasNormalizedBond(climbing_bonds, 0, 3));
    EXPECT_TRUE(hasNormalizedBond(product_bonds, 0, 3));
    EXPECT_TRUE(hasNormalizedBond(union_bonds, 0, 3));
    EXPECT_TRUE(hasNormalizedBond(union_bonds, 1, 2));
}

TEST(InternalCoordinateTest, SharedUnionChartRankIsStableAcrossPath)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;

    const Eigen::VectorXd reactant = cyclizationReactant();
    const Eigen::VectorXd product = cyclizationProduct();
    const Eigen::VectorXd climbing = cyclizationClimbingImage();
    const auto union_bonds =
        gpr::geometry::unionBondGraph(4, {reactant, product, climbing});
    auto internals = std::make_shared<InternalCoordinateSet>(
        4, std::vector<char>{},
        gpr::geometry::primitiveTopologyFromBondGraph(4, union_bonds));

    InternalCoordinateChart reactant_chart(internals, reactant);
    InternalCoordinateChart climbing_chart(internals, climbing);
    InternalCoordinateChart product_chart(internals, product);

    ASSERT_TRUE(reactant_chart.valid());
    ASSERT_TRUE(climbing_chart.valid());
    ASSERT_TRUE(product_chart.valid());
    EXPECT_EQ(reactant_chart.rank(), climbing_chart.rank());
    EXPECT_EQ(reactant_chart.rank(), product_chart.rank());
    EXPECT_TRUE(primitiveHasBond(internals->primitives(), 0, 3));

    const auto ci_only =
        gpr::geometry::primitiveTopologyFromGeometry(4, climbing);
    EXPECT_FALSE(primitiveHasBond(ci_only, 0, 3));
}

TEST(InternalCoordinateTest, CubicCellBondAtHalfPlusEpsWraps)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    const double L = 10.0;
    const double eps = 0.1;
    const std::array<double, 9> cell = {L, 0.0, 0.0, 0.0, L, 0.0, 0.0, 0.0, L};
    InternalCoordinateSet coords(2, {}, {PrimitiveInternal::bond(0, 1)}, cell);

    Eigen::VectorXd x(6);
    x << 0.0, 0.0, 0.0, L / 2.0 + eps, 0.0, 0.0;
    const Eigen::VectorXd q = coords.values(x);
    ASSERT_EQ(q.size(), 1);
    EXPECT_NEAR(q(0), L / 2.0 - eps, 1.0e-12);
    EXPECT_GT(std::abs(q(0) - (L / 2.0 + eps)), 1.0e-6);
}

TEST(InternalCoordinateTest, ZeroCellBakerGeometryMatchesCartesian)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    const int n_atoms = 8;
    Eigen::VectorXd x(3 * n_atoms);
    x << 0.000, 0.000, 0.000, 1.180, 0.080, 0.030, 1.760, 1.030, -0.110, 0.820,
        1.760, 0.210, -0.280, 1.240, -0.160, -0.560, 0.210, 0.180, 2.660, 1.420,
        0.260, 0.320, 2.780, -0.240;
    const std::vector<std::pair<int, int>> bonds = {
        {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5},
        {5, 0}, {2, 6}, {3, 7}, {1, 5}, {2, 5},
    };
    const auto primitives =
        gpr::geometry::primitiveTopologyFromBondGraph(n_atoms, bonds);
    InternalCoordinateSet coords(n_atoms, {}, primitives);
    const Eigen::VectorXd q = coords.values(x);

    ASSERT_EQ(q.size(), static_cast<Eigen::Index>(primitives.size()));
    int bond_row = 0;
    for (const auto& primitive: primitives) {
        if (primitive.kind != gpr::geometry::PrimitiveKind::Bond) continue;
        const int a = primitive.atoms[0];
        const int b = primitive.atoms[1];
        const Eigen::Vector3d ra(x[3 * a], x[3 * a + 1], x[3 * a + 2]);
        const Eigen::Vector3d rb(x[3 * b], x[3 * b + 1], x[3 * b + 2]);
        EXPECT_EQ(q(bond_row), (rb - ra).norm()) << "bond " << a << "-" << b;
        ++bond_row;
    }
}

TEST(InternalCoordinateTest, VacuumBoxIsNotAMicLattice)
{
    const std::array<double, 9> vacuum = {25.0, 0.0, 0.0, 0.0, 25.0,
                                          0.0,  0.0, 0.0, 25.0};
    const std::array<double, 9> cubic = {10.0, 0.0, 0.0, 0.0, 10.0,
                                         0.0,  0.0, 0.0, 10.0};
    EXPECT_TRUE(gpr::geometry::cellIsVacuumBox(vacuum));
    EXPECT_FALSE(gpr::geometry::cellIsMicLattice(vacuum));
    std::array<double, 9> leftover = vacuum;
    leftover[3] = 1.5308084989341915e-15;
    leftover[6] = 1.5308084989341915e-15;
    leftover[7] = 1.5308084989341915e-15;
    EXPECT_TRUE(gpr::geometry::cellIsVacuumBox(leftover));
    EXPECT_FALSE(gpr::geometry::cellIsMicLattice(leftover));
    EXPECT_TRUE(gpr::geometry::cellIsZero(gpr::geometry::micLattice(vacuum)));
    EXPECT_TRUE(gpr::geometry::cellIsMicLattice(cubic));
    EXPECT_EQ(gpr::geometry::micLattice(cubic)[0], 10.0);
    EXPECT_TRUE(gpr::geometry::cellIsZero(std::array<double, 9>{}));
    EXPECT_FALSE(gpr::geometry::cellIsMicLattice(std::array<double, 9>{}));
}

TEST(InternalCoordinateTest, BakerConLoadStaysCartesian)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(
        "bench_data/baker/endpoints/01_hcn/reactant.con");
    ASSERT_NE(frame, nullptr);
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    ASSERT_NE(cf, nullptr);
    gpr::AtomsConfiguration atoms_config;
    gpr::Coord R_init;
    gpr::InputParameters parameters;
    gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms_config, R_init,
                                             parameters);
    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);

    EXPECT_DOUBLE_EQ(parameters.cell_dimensions.value[0], 25.0);
    EXPECT_DOUBLE_EQ(parameters.cell_dimensions.value[4], 25.0);
    EXPECT_DOUBLE_EQ(parameters.cell_dimensions.value[8], 25.0);
    for (int i = 0; i < 9; ++i) {
        EXPECT_EQ(atoms_config.cell[i], 0.0) << "cell[" << i << "]";
    }

    const int n_atoms = static_cast<int>(R_init.cols() / 3);
    ASSERT_EQ(n_atoms, 3);
    Eigen::VectorXd x(R_init.cols());
    for (Eigen::Index k = 0; k < R_init.cols(); ++k)
        x[k] = R_init(0, k);
    std::array<double, 9> cell{};
    for (int i = 0; i < 9; ++i)
        cell[i] = atoms_config.cell[i];
    InternalCoordinateSet coords(
        n_atoms, {},
        {PrimitiveInternal::bond(0, 1), PrimitiveInternal::bond(1, 2),
         PrimitiveInternal::bond(0, 2)},
        cell);
    const Eigen::VectorXd q = coords.values(x);
    ASSERT_EQ(q.size(), 3);
    for (int bond = 0; bond < 3; ++bond) {
        const int a = bond == 2 ? 0 : bond;
        const int b = bond == 2 ? 2 : bond + 1;
        const Eigen::Vector3d ra(x[3 * a], x[3 * a + 1], x[3 * a + 2]);
        const Eigen::Vector3d rb(x[3 * b], x[3 * b + 1], x[3 * b + 2]);
        EXPECT_EQ(q(bond), (rb - ra).norm()) << "bond " << a << "-" << b;
    }
}

TEST(InternalCoordinateTest, LinearBendJacobianMatchesCentralDifference)
{
    // Slightly bent triple: the valence angle is defined here too, so the
    // linear bend must reproduce its own central difference exactly.
    Eigen::VectorXd x(9);
    x << -1.1, 0.02, -0.01, 0.0, 0.0, 0.0, 1.05, 0.03, 0.02;
    const Eigen::Vector3d n1(0.0, 1.0, 0.0);
    const Eigen::Vector3d n2(0.0, 0.0, 1.0);
    const gpr::geometry::InternalCoordinateSet set(
        3, {},
        {gpr::geometry::PrimitiveInternal::linearBend(0, 1, 2, n1),
         gpr::geometry::PrimitiveInternal::linearBend(0, 1, 2, n2)});
    const Eigen::MatrixXd J = set.jacobian(x);
    ASSERT_EQ(J.rows(), 2);
    constexpr double h = 1.0e-6;
    for (Eigen::Index col = 0; col < x.size(); ++col) {
        Eigen::VectorXd xp = x, xm = x;
        xp(col) += h;
        xm(col) -= h;
        const Eigen::VectorXd fd =
            (set.values(xp) - set.values(xm)) / (2.0 * h);
        for (Eigen::Index row = 0; row < 2; ++row) {
            EXPECT_NEAR(J(row, col), fd(row), 1.0e-8) << row << "," << col;
        }
    }
}

TEST(InternalCoordinateTest, CollinearAnglesResolveToLinearBendPairs)
{
    // Exactly linear H-C-C-H: both valence angles are collinear and the
    // dihedral plane is undefined. The resolved topology carries two linear
    // bends per angle and no dihedral, and its chart is valid with the
    // 3N - 5 = 7 internal dimensions of a linear molecule.
    Eigen::VectorXd x(12);
    x << -1.06, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 2.26, 0.0, 0.0;
    const auto primitives = gpr::geometry::primitiveTopologyFromGeometry(4, x);
    EXPECT_EQ(gpr::geometry::countBonds(primitives), 3);
    EXPECT_EQ(gpr::geometry::countAngles(primitives), 0);
    EXPECT_EQ(gpr::geometry::countDihedrals(primitives), 0);
    int linear_bends = 0;
    for (const auto& p: primitives) {
        if (p.kind == gpr::geometry::PrimitiveKind::LinearBend) {
            ++linear_bends;
            EXPECT_NEAR(p.reference.norm(), 1.0, 1.0e-12);
            EXPECT_NEAR(p.reference(0), 0.0, 1.0e-12);
        }
    }
    EXPECT_EQ(linear_bends, 4);

    // A topology built without positions (bond graph only) must be repaired
    // by the chart at a collinear anchor instead of throwing.
    auto raw = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        4, std::vector<char>{},
        gpr::geometry::primitiveTopologyFromBondGraph(
            4, gpr::geometry::gabrielBondGraph(4, x)));
    EXPECT_THROW((void)raw->jacobian(x), std::invalid_argument);
    const gpr::geometry::InternalCoordinateChart chart(raw, x);
    ASSERT_TRUE(chart.valid());
    EXPECT_EQ(chart.tangentBasis().cols(), 7);
    EXPECT_EQ(
        gpr::geometry::countDihedrals(chart.internalCoordinates().primitives()),
        0);
    // Bending the molecule out of line is a smooth chart move.
    Eigen::VectorXd bent = x;
    bent(1) += 0.05;
    bent(10) -= 0.03;
    const Eigen::VectorXd q = chart.coordinates(bent);
    EXPECT_TRUE(q.allFinite());
    EXPECT_GT(q.norm(), 0.0);
}

TEST(InternalCoordinateTest, CollinearityAnywhereOnAPathResolvesTheAngle)
{
    // Bent at the first geometry, exactly linear at the second: a chart
    // built from the path topology is evaluated at both, so the valence
    // angle must already be the bend pair even though the anchor is bent.
    Eigen::VectorXd bent(9), linear(9);
    bent << -1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0;
    linear << -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    const std::vector<gpr::geometry::PrimitiveInternal> raw = {
        gpr::geometry::PrimitiveInternal::bond(0, 1),
        gpr::geometry::PrimitiveInternal::bond(1, 2),
        gpr::geometry::PrimitiveInternal::angle(0, 1, 2)};
    const auto at_bent = gpr::geometry::resolveCollinearAngles(raw, bent);
    EXPECT_EQ(gpr::geometry::countAngles(at_bent), 1);
    const auto on_path = gpr::geometry::resolveCollinearAngles(
        raw, std::vector<Eigen::VectorXd>{bent, linear});
    EXPECT_EQ(gpr::geometry::countAngles(on_path), 0);
    EXPECT_EQ(static_cast<int>(on_path.size()), 4);
    auto set = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        3, std::vector<char>{}, on_path);
    const gpr::geometry::InternalCoordinateChart chart(set, bent);
    ASSERT_TRUE(chart.valid());
    EXPECT_TRUE(chart.coordinates(linear).allFinite());
    EXPECT_TRUE(chart.coordinates(bent).allFinite());
}

TEST(InternalCoordinateTest, NearLinearTopologyPreservesCartesianMotion)
{
    // A nearly linear substitution axis must use the same regular chart
    // whether its angle is tested during topology construction or evaluation.
    Eigen::VectorXd x(18);
    x << 15.087093001115081, 14.798682738157668, 14.928274571111626,
        14.959415143144962, 14.142862412964737, 14.091014369962927,
        14.962747231931592, 14.400186073671303, 15.91404264748112,
        14.969114843047034, 15.853824619571149, 14.778028290911861,
        17.195925151512423, 14.796562439097221, 14.92969269730613,
        13.024330629248896, 14.800756716537922, 14.926887423226328;
    const auto raw = std::vector<gpr::geometry::PrimitiveInternal>{
        gpr::geometry::PrimitiveInternal::angle(4, 0, 5)};
    for (const auto& resolved: {gpr::geometry::resolveCollinearAngles(raw, x),
                                gpr::geometry::resolveCollinearAngles(
                                    raw, std::vector<Eigen::VectorXd>{x})}) {
        EXPECT_EQ(gpr::geometry::countAngles(resolved), 0);
        EXPECT_EQ(resolved.size(), 2u);
    }
    const gpr::geometry::InternalCoordinateSet coordinates(
        6, {}, gpr::geometry::primitiveTopologyFromGeometry(6, x));
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(x.size());
    direction(1) = 1.0;
    for (const double length: {1e-3, 1e-4}) {
        const Eigen::VectorXd step = length * direction;
        const Eigen::VectorXd actual =
            gpr::geometry::retractRestrictedStep(coordinates, x, step) - x;
        EXPECT_LT((actual - step).norm(), 10.0 * length * length);
    }
}

TEST(InternalCoordinateTest, RetractionPreservesCartesianStepOutsideAngleChart)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    // Crossing a linear configuration is valid Cartesian motion. Its
    // linearized valence-angle target lies outside the angle's image.
    for (const double side: {-1.0, 1.0}) {
        Eigen::VectorXd x(9), step = Eigen::VectorXd::Zero(9);
        x << side, 0, 0, 0, 0, 0, 2, 1e-4, 0;
        step(7) = -2e-4;
        const InternalCoordinateSet coordinates(
            3, {}, {PrimitiveInternal::angle(0, 1, 2)});
        const double target =
            (coordinates.values(x) + coordinates.jacobian(x) * step)(0);
        ASSERT_TRUE(target < 0.0 || target > M_PI);
        const Eigen::VectorXd moved =
            gpr::geometry::retractRestrictedStep(coordinates, x, step);
        EXPECT_EQ(moved, x + step);
        const auto report = coordinates.retractLinearizedReport(x, step);
        EXPECT_EQ(report.positions, moved);
        EXPECT_TRUE(std::isinf(report.residual));
        EXPECT_EQ(report.status, gpr::geometry::RetractionStatus::AngleDomain);
    }
}

TEST(InternalCoordinateTest, CollinearQueryUsesTheLimitGradient)
{
    // An angle bent on the path but exactly linear at a later query: the
    // Jacobian at the query is the finite one-sided limit in the recorded
    // bending plane, matching the analytic gradient just off the cone.
    Eigen::VectorXd bent(9), linear(9);
    bent << -1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0;
    linear << -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    const std::vector<gpr::geometry::PrimitiveInternal> raw = {
        gpr::geometry::PrimitiveInternal::angle(0, 1, 2)};
    const auto kept = gpr::geometry::resolveCollinearAngles(raw, bent);
    ASSERT_EQ(kept.size(), 1u);
    EXPECT_NEAR(kept[0].reference.norm(), 1.0, 1e-12);
    const gpr::geometry::InternalCoordinateSet set(3, {}, kept);
    const Eigen::MatrixXd J_lin = set.jacobian(linear);
    ASSERT_TRUE(J_lin.allFinite());
    // Compare with the analytic gradient slightly off the cone on the bent
    // side: the limit must be approached continuously.
    Eigen::VectorXd almost = linear;
    almost(1) += 1e-4;
    almost(7) += 1e-4;
    const Eigen::MatrixXd J_near = set.jacobian(almost);
    EXPECT_LT((J_lin - J_near).norm(), 1e-3 * J_near.norm());
    EXPECT_NEAR(set.values(linear)(0), M_PI, 1e-12);
}

TEST(InternalCoordinateTest, PeriodicPairBoxPreservesDistantImages)
{
    const std::array<double, 9> cell = {10.0, 0.0, 0.0, 0.0, 10.0,
                                        0.0,  0.0, 0.0, 10.0};
    const gpr::geometry::PairBox box(cell);
    const Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    const Eigen::Vector3d expected(2.0, -3.0, 4.0);
    for (int shift: {-5, 0, 5}) {
        SCOPED_TRACE(shift);
        const Eigen::Vector3d point =
            expected +
            Eigen::Vector3d(10.0 * shift, -20.0 * shift, 30.0 * shift);
        EXPECT_NEAR((box.displacement(origin, point) - expected).norm(), 0.0,
                    1e-12);
        EXPECT_NEAR(box.dist2(origin, point), expected.squaredNorm(), 1e-12);
    }
}

TEST(InternalCoordinateTest, SkewCellBondUsesNearestEuclideanImage)
{
    const double height = std::sqrt(75.0);
    const std::array<double, 9> cell = {10.0, 0.0, 0.0, 5.0, height,
                                        0.0,  0.0, 0.0, 10.0};
    const Eigen::Vector3d a(10.0, 0.0, 0.0), b(5.0, height, 0.0),
        c(0.0, 0.0, 10.0);
    const Eigen::Vector3d point = 0.43 * a + 0.49 * b + 0.41 * c;
    Eigen::Vector3d nearest = point;
    for (int i = -2; i <= 2; ++i)
        for (int j = -2; j <= 2; ++j)
            for (int k = -2; k <= 2; ++k) {
                const Eigen::Vector3d candidate = point + i * a + j * b + k * c;
                if (candidate.squaredNorm() < nearest.squaredNorm())
                    nearest = candidate;
            }
    ASSERT_LT(nearest.squaredNorm(), point.squaredNorm());
    const gpr::geometry::PairBox box(cell);
    const gpr::geometry::InternalCoordinateSet coordinates(
        2, {}, {gpr::geometry::PrimitiveInternal::bond(0, 1)}, cell);
    const Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    for (int shift: {-5, 0, 5}) {
        SCOPED_TRACE(shift);
        const Eigen::Vector3d image = point + shift * (a - 2.0 * b + c);
        EXPECT_NEAR((box.displacement(origin, image) - nearest).norm(), 0.0,
                    1e-12);
        EXPECT_NEAR(box.dist2(origin, image), nearest.squaredNorm(), 1e-12);
        Eigen::VectorXd x(6);
        x << origin, image;
        EXPECT_NEAR(coordinates.values(x)(0), nearest.norm(), 1e-12);
        const Eigen::MatrixXd jacobian = coordinates.jacobian(x);
        EXPECT_NEAR(
            (jacobian.block<1, 3>(0, 0).transpose() + nearest.normalized())
                .norm(),
            0.0, 1e-12);
        EXPECT_NEAR(
            (jacobian.block<1, 3>(0, 3).transpose() - nearest.normalized())
                .norm(),
            0.0, 1e-12);
    }
}

TEST(InternalCoordinateTest, PeriodicGabrielGraphUsesMinimumImage)
{
    // Cubic box of edge 10: atoms at x = 0.5 and x = 9.5 are 1.0 apart under
    // the minimum image and 9.0 apart in vacuum, where the atom at x = 5.0
    // sits inside their diametric ball.
    Eigen::VectorXd x(9);
    x << 0.5, 0.0, 0.0, 9.5, 0.0, 0.0, 5.0, 0.0, 0.0;
    const std::array<double, 9> cell = {10.0, 0.0, 0.0, 0.0, 10.0,
                                        0.0,  0.0, 0.0, 10.0};
    const auto vacuum = gpr::geometry::gabrielBondGraph(3, x);
    const auto periodic = gpr::geometry::gabrielBondGraph(3, x, {}, cell);
    ASSERT_EQ(vacuum.size(), 2u);
    EXPECT_EQ(vacuum[0], std::make_pair(0, 2));
    EXPECT_EQ(vacuum[1], std::make_pair(1, 2));
    ASSERT_EQ(periodic.size(), 3u);
    EXPECT_EQ(periodic[0], std::make_pair(0, 1));
    EXPECT_EQ(periodic[1], std::make_pair(0, 2));
    EXPECT_EQ(periodic[2], std::make_pair(1, 2));
}

TEST(InternalCoordinateTest, SortedPrefixGraphsMatchBruteForce)
{
    // The sorted-prefix blocker scan must reproduce the all-atoms definition
    // of both graphs, in vacuum and under a periodic cell.
    constexpr int n = 14;
    Eigen::VectorXd x(3 * n);
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        x(i) = 6.0 * static_cast<double>(state >> 11) /
               static_cast<double>(1ull << 53);
    }
    const std::array<double, 9> vacuum_cell = {};
    const std::array<double, 9> periodic_cell = {6.0, 0.0, 0.0, 0.0, 6.0,
                                                 0.0, 0.0, 0.0, 6.0};
    for (const auto& cell: {vacuum_cell, periodic_cell}) {
        const gpr::geometry::PairBox box(cell);
        std::vector<std::pair<int, int>> gabriel_ref, rng_ref;
        for (int a = 0; a < n; ++a) {
            const Eigen::Vector3d xa = x.segment<3>(3 * a);
            for (int b = a + 1; b < n; ++b) {
                const Eigen::Vector3d d =
                    box.displacement(xa, x.segment<3>(3 * b));
                const double dab2 = d.squaredNorm();
                const Eigen::Vector3d mid = xa + 0.5 * d;
                const Eigen::Vector3d xb = xa + d;
                bool gabriel_blocked = false, rng_blocked = false;
                for (int c = 0; c < n; ++c) {
                    if (c == a || c == b) continue;
                    const Eigen::Vector3d xc = x.segment<3>(3 * c);
                    if (box.dist2(mid, xc) < 0.25 * dab2)
                        gabriel_blocked = true;
                    if (std::max(box.dist2(xa, xc), box.dist2(xb, xc)) < dab2)
                        rng_blocked = true;
                }
                if (!gabriel_blocked) gabriel_ref.emplace_back(a, b);
                if (!rng_blocked) rng_ref.emplace_back(a, b);
            }
        }
        EXPECT_EQ(gpr::geometry::gabrielBondGraph(n, x, {}, cell), gabriel_ref);
        EXPECT_EQ(gpr::geometry::relativeNeighborhoodBondGraph(n, x, {}, cell),
                  rng_ref);
    }
}

gpr::geometry::InternalCoordinateSet::RetractionReport denseRetraction(
    const gpr::geometry::InternalCoordinateSet& coords,
    const Eigen::VectorXd& positions, const Eigen::VectorXd& step)
{
    using gpr::geometry::PrimitiveKind;
    const Eigen::VectorXd active_step = coords.activeStep(step);
    const Eigen::MatrixXd anchor = coords.activeJacobian(positions);
    const Eigen::VectorXd target =
        coords.values(positions) + anchor * active_step;
    Eigen::VectorXd x = positions;
    const auto& columns = coords.activeColumns();
    for (Eigen::Index col = 0; col < active_step.size(); ++col)
        x(columns[static_cast<std::size_t>(col)]) +=
            step(columns[static_cast<std::size_t>(col)]);
    gpr::geometry::InternalCoordinateSet::RetractionReport report;
    const double rank_threshold =
        std::sqrt(std::numeric_limits<double>::epsilon());
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(anchor, Eigen::ComputeThinV);
    svd.setThreshold(rank_threshold);
    if (svd.rank() == 0) return report;
    const Eigen::MatrixXd basis = svd.matrixV().leftCols(svd.rank());
    const double eps = std::numeric_limits<double>::epsilon();
    const double residual_tol =
        eps * std::max(1.0, target.norm()) *
        std::max<double>(1.0,
                         static_cast<double>(target.size() + columns.size()));
    auto residual_of = [&](const Eigen::VectorXd& current) {
        Eigen::VectorXd residual = target - current;
        const auto& primitives = coords.primitives();
        for (Eigen::Index row = 0; row < residual.size(); ++row) {
            const auto kind = primitives[static_cast<std::size_t>(row)].kind;
            if (kind == PrimitiveKind::Angle || kind == PrimitiveKind::Dihedral)
                residual(row) = std::remainder(residual(row), 2.0 * M_PI);
        }
        return residual;
    };
    Eigen::VectorXd best = x;
    Eigen::VectorXd current = coords.values(x);
    double best_residual = residual_of(current).norm();
    const int max_steps = std::max<int>(1, static_cast<int>(columns.size()));
    for (int iter = 0; iter < max_steps; ++iter) {
        report.iterations = iter + 1;
        const Eigen::VectorXd residual = residual_of(current);
        if (residual.norm() <= residual_tol) break;
        const Eigen::MatrixXd J = coords.activeJacobian(x);
        const Eigen::MatrixXd correction = J * basis;
        if ((correction.transpose() * residual).norm() <=
            eps * correction.norm() * residual.norm())
            break;
        Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> cod(correction);
        cod.setThreshold(rank_threshold);
        if (cod.rank() == 0) break;
        const Eigen::VectorXd delta = basis * cod.solve(residual);
        if (!delta.allFinite() || delta.norm() == 0.0) break;
        const double coordinate_scale = std::max(1.0, x.norm());
        if (delta.norm() <= eps * coordinate_scale) break;
        const double residual_before = best_residual;
        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < std::numeric_limits<double>::digits; ++ls) {
            if (alpha * delta.norm() <= eps * coordinate_scale) break;
            Eigen::VectorXd trial = x;
            for (Eigen::Index col = 0; col < delta.size(); ++col)
                trial(columns[static_cast<std::size_t>(col)]) +=
                    alpha * delta(col);
            if (!trial.allFinite()) {
                alpha *= 0.5;
                continue;
            }
            Eigen::VectorXd trial_values;
            try {
                trial_values = coords.values(trial);
            } catch (const std::invalid_argument&) {
                alpha *= 0.5;
                continue;
            }
            const double trial_residual = residual_of(trial_values).norm();
            if (std::isfinite(trial_residual) &&
                trial_residual < best_residual) {
                x = trial;
                best = trial;
                best_residual = trial_residual;
                current = trial_values;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted || best_residual <= residual_tol) break;
        if (residual_before - best_residual <= eps * residual_before) break;
    }
    report.positions = best;
    report.residual = best_residual;
    report.status = gpr::geometry::RetractionStatus::Retracted;
    return report;
}

TEST(InternalCoordinateTest, SmallRetractionMatchesDenseFactorization)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    const std::vector<char> moving = {1, 1, 0, 1};
    InternalCoordinateSet coords(
        4, moving,
        {PrimitiveInternal::bond(0, 1), PrimitiveInternal::angle(0, 1, 2),
         PrimitiveInternal::dihedral(0, 1, 2, 3)});
    const Eigen::VectorXd x = referencePositions();
    Eigen::VectorXd step(12);
    step << 0.03, -0.02, 0.04, -0.05, 0.03, -0.02, 0.0, 0.0, 0.0, -0.03, 0.04,
        0.02;
    const auto dense = denseRetraction(coords, x, step);
    const auto sparse = coords.retractLinearizedReport(x, step);
    ASSERT_EQ(sparse.status, gpr::geometry::RetractionStatus::Retracted);
    ASSERT_EQ(sparse.positions.size(), dense.positions.size());
    EXPECT_LT((sparse.positions - dense.positions).norm(), 1.0e-8);
    EXPECT_TRUE(coords.values(sparse.positions)
                    .isApprox(coords.values(dense.positions), 1.0e-8));
}

TEST(InternalCoordinateTest, FailedLineSearchDoesNotDependOnTheOrigin)
{
    // A bond step the line search cannot improve. Near the origin the
    // iteration already fails. The same geometry translated by 1e8 used to
    // look retracted, with the raw Cartesian trial and a residual of 1,
    // because the roundoff floor scaled with x.norm().
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    using gpr::geometry::RetractionStatus;
    const InternalCoordinateSet coords(2, {}, {PrimitiveInternal::bond(0, 1)});
    Eigen::VectorXd step(6);
    step << 0.0, 0.0, 0.0, -1.0 + 1e-8, 1.0, 0.0;
    RetractionStatus first = RetractionStatus::Retracted;
    for (const double shift: {0.0, 1.0e8}) {
        SCOPED_TRACE(shift);
        Eigen::VectorXd x(6);
        x << shift, 0.0, 0.0, shift + 1.0, 0.0, 0.0;
        const auto report = coords.retractLinearizedReport(x, step);
        const bool raw_trial_with_unit_residual =
            report.status == RetractionStatus::Retracted &&
            report.positions.size() == x.size() &&
            std::abs(report.residual - 1.0) <= 1e-6 &&
            report.positions.isApprox(x + step, 0.0);
        EXPECT_FALSE(raw_trial_with_unit_residual);
        EXPECT_EQ(report.status, RetractionStatus::Failed);
        EXPECT_EQ(report.positions.size(), 0);
        if (shift == 0.0) first = report.status;
        EXPECT_EQ(report.status, first);
    }
}

TEST(InternalCoordinateTest, SingularAngleGradientIsNotARetraction)
{
    // The linearized target is pi. The Cartesian trial is still bent, so
    // the first normal matrix exists, and the accepted Gauss-Newton point
    // lies on the collinear cone: the angle has a value and no gradient.
    // That state is a failure, not a retracted geometry.
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    using gpr::geometry::RetractionStatus;
    Eigen::VectorXd x(9);
    x << -1.0, 0.05, 0.0, 0.0, 0.0, 0.0, 1.0, 0.05, 0.0;
    const InternalCoordinateSet coords(3, {},
                                       {PrimitiveInternal::angle(0, 1, 2)});
    const double theta = coords.values(x)(0);
    const Eigen::VectorXd gradient = coords.jacobian(x).row(0).transpose();
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(9);
    direction(1) = -1.0;
    direction(7) = -1.0;
    const double slope = gradient.dot(direction);
    ASSERT_NE(slope, 0.0);
    const Eigen::VectorXd step = ((M_PI - theta) / slope) * direction;
    ASSERT_NEAR(theta + gradient.dot(step), M_PI, 1e-12);
    ASSERT_NO_THROW((void)coords.jacobian(x + step));
    const auto report = coords.retractLinearizedReport(x, step);
    EXPECT_EQ(report.status, RetractionStatus::Failed);
    EXPECT_EQ(report.positions.size(), 0);
}

TEST(InternalCoordinateTest, FailedRetractionDoesNotReturnCartesian)
{
    using gpr::geometry::InternalCoordinateSet;
    Eigen::VectorXd x(6);
    x << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    Eigen::VectorXd step = Eigen::VectorXd::Zero(6);
    step(3) = -0.2;
    const InternalCoordinateSet coords(2, {}, {});
    const auto report = coords.retractLinearizedReport(x, step);
    EXPECT_EQ(report.status, gpr::geometry::RetractionStatus::Failed);
    EXPECT_EQ(report.positions.size(), 0);
    EXPECT_THROW((void)coords.retractLinearized(x, step), std::runtime_error);
    EXPECT_THROW((void)gpr::geometry::retractRestrictedStep(coords, x, step),
                 std::runtime_error);
}

TEST(InternalCoordinateTest, CollinearTrialWithRegularAnchorFailsClosed)
{
    using gpr::geometry::InternalCoordinateRetractionFailed;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    Eigen::VectorXd x(9);
    x << -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0;
    Eigen::VectorXd step = Eigen::VectorXd::Zero(9);
    step(7) = -0.1;
    const InternalCoordinateSet coords(3, {},
                                       {PrimitiveInternal::angle(0, 1, 2)});
    const double target =
        (coords.values(x) + coords.linearizedChange(x, step))(0);
    ASSERT_GT(target, 0.0);
    ASSERT_LT(target, M_PI);
    ASSERT_NEAR(coords.values(x + step)(0), M_PI, 1.0e-12);
    const auto report = coords.retractLinearizedReport(x, step);
    EXPECT_EQ(report.status, gpr::geometry::RetractionStatus::Failed);
    EXPECT_EQ(report.positions.size(), 0);
    EXPECT_THROW((void)coords.retractLinearized(x, step),
                 InternalCoordinateRetractionFailed);
    EXPECT_THROW((void)gpr::geometry::retractRestrictedStep(coords, x, step),
                 InternalCoordinateRetractionFailed);
}

TEST(InternalCoordinateTest, ThousandDofRetractionStaysWithinBudget)
{
    // Periodic FCC supercell, 320 atoms, 960 mobile degrees of freedom.
    // The Gabriel primitive set is the same redundant bond/angle/dihedral
    // complex that makes a dense Wilson factorisation stall.
    const double lattice = 3.92;
    const int nx = 5, ny = 4, nz = 4;
    const double basis[4][3] = {
        {0.0, 0.0, 0.0},
        {0.5, 0.5, 0.0},
        {0.5, 0.0, 0.5},
        {0.0, 0.5, 0.5},
    };
    const int n_atoms = nx * ny * nz * 4;
    Eigen::VectorXd positions(3 * n_atoms);
    int atom = 0;
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int iz = 0; iz < nz; ++iz) {
                for (int b = 0; b < 4; ++b, ++atom) {
                    positions(3 * atom) = (ix + basis[b][0]) * lattice;
                    positions(3 * atom + 1) = (iy + basis[b][1]) * lattice;
                    positions(3 * atom + 2) = (iz + basis[b][2]) * lattice;
                }
            }
        }
    }
    const std::array<double, 9> cell = {
        nx * lattice, 0, 0, 0, ny * lattice, 0, 0, 0, nz * lattice};
    auto primitives = gpr::geometry::primitiveTopologyFromGeometry(
        n_atoms, positions, {}, gpr::geometry::BondGraphKind::Gabriel, cell);
    ASSERT_EQ(3 * n_atoms, 960);
    ASSERT_GT(static_cast<int>(primitives.size()), 100000);
    const std::size_t primitive_count = primitives.size();
    gpr::geometry::InternalCoordinateSet coords(n_atoms, {},
                                                std::move(primitives), cell);
    Eigen::VectorXd step = Eigen::VectorXd::Zero(positions.size());
    step(0) = 0.02;
    step(1) = -0.01;
    const auto report = coords.retractLinearizedReport(positions, step);
    EXPECT_EQ(report.status, gpr::geometry::RetractionStatus::Retracted);
    EXPECT_TRUE(report.positions.allFinite());
    EXPECT_EQ(report.positions.size(), positions.size());
    EXPECT_LT(report.iterations, 40);
    // Anchor pass, the Cartesian trial, and one pass per Gauss-Newton
    // iteration.
    EXPECT_GT(report.wilson_rows_evaluated, primitive_count);
    EXPECT_LE(
        report.wilson_rows_evaluated,
        primitive_count * static_cast<std::size_t>(report.iterations + 2));
}

Eigen::Index denseWilsonRank(const Eigen::MatrixXd& wilson)
{
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(wilson, Eigen::ComputeThinV);
    svd.setThreshold(
        std::numeric_limits<double>::epsilon() *
        static_cast<double>(std::max(wilson.rows(), wilson.cols())));
    return svd.rank();
}

// Rigid component of the Gauss-Newton correction. The correction is the
// displacement from the Cartesian trial, which is where a leaked null mode
// shows up. The trial itself may carry rigid motion.
double rigidCorrection(const Eigen::VectorXd& positions,
                       const Eigen::VectorXd& step,
                       const Eigen::VectorXd& retracted)
{
    gpr::Coord coordinates(1, positions.size());
    coordinates.row(0) = positions.transpose();
    const Eigen::MatrixXd rigid = dimer::rigid_motion_basis(coordinates);
    const Eigen::VectorXd correction = retracted - (positions + step);
    return (rigid.transpose() * correction).norm();
}

void expectRigidMotionAtRoundoff(
    const gpr::geometry::InternalCoordinateSet& coords,
    const Eigen::VectorXd& positions, const Eigen::VectorXd& step,
    Eigen::Index expected_rank)
{
    const Eigen::MatrixXd wilson = coords.activeJacobian(positions);
    const Eigen::Index dense_rank = denseWilsonRank(wilson);
    EXPECT_EQ(dense_rank, expected_rank);
    const auto report = coords.retractLinearizedReport(positions, step);
    ASSERT_EQ(report.status, gpr::geometry::RetractionStatus::Retracted)
        << "anchor_rank=" << report.anchor_rank << " dense_rank=" << dense_rank;
    ASSERT_EQ(report.positions.size(), positions.size());
    EXPECT_EQ(report.anchor_rank, dense_rank);
    const double leak = rigidCorrection(positions, step, report.positions);
    EXPECT_LT(leak, 1e-12) << "anchor_rank=" << report.anchor_rank
                           << " dense_rank=" << dense_rank;
}

// Reproducible uniform numbers in [0, 1).
struct UniformDraws {
    std::uint64_t state = 0x9E3779B97F4A7C15ull;
    double operator()()
    {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(state >> 11) /
               static_cast<double>(1ull << 53);
    }
};

TEST(InternalCoordinateTest, FreeMoleculeRetractionExcludesRigidMotion)
{
    // No frozen atoms. The dense-parity retraction freezes one atom, so a
    // rigid null mode that leaks through the Gram cutoff never appears
    // there. Pair distances only: a valence angle at this bend is collinear
    // and would be replaced rather than kept as a near-null row.
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    {
        const double bend = 1e-8;
        Eigen::VectorXd positions(12);
        positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, bend, 0.0, 3.0,
            -0.7 * bend, 0.3 * bend;
        std::vector<PrimitiveInternal> distances;
        for (int a = 0; a < 4; ++a) {
            for (int b = a + 1; b < 4; ++b)
                distances.push_back(PrimitiveInternal::bond(a, b));
        }
        const InternalCoordinateSet coords(4, {}, distances);
        gpr::Coord coordinates(1, positions.size());
        coordinates.row(0) = positions.transpose();
        const Eigen::MatrixXd rigid = dimer::rigid_motion_basis(coordinates);
        ASSERT_EQ(rigid.cols(), 6);
        Eigen::VectorXd step = 1e-3 * rigid.col(rigid.cols() - 1);
        step(7) += 1e-4;
        // The bend is above the chart cutoff, so the dense rank stays above
        // the exactly-linear distance rank N-1 = 3. A Gram cutoff at
        // eps * lambda_max mixes that soft row with a rigid null mode.
        const Eigen::MatrixXd bend_wilson = coords.activeJacobian(positions);
        const Eigen::Index dense_rank = denseWilsonRank(bend_wilson);
        ASSERT_GT(dense_rank, 3);
        expectRigidMotionAtRoundoff(coords, positions, step, dense_rank);
        if (HasFailure()) return;
    }

    // Two hundred random five-atom molecules. A Gram cutoff at
    // eps * lambda_max keeps a rigid eigenvalue on some of these draws and
    // reports rank 10. The chart factorisation reports 3N - 6 = 9.
    UniformDraws draw;
    int accepted = 0;
    int draws = 0;
    while (accepted < 200 && draws < 2000) {
        ++draws;
        Eigen::VectorXd positions(15);
        for (Eigen::Index i = 0; i < positions.size(); ++i)
            positions(i) = 3.0 * draw();
        double minimum = std::numeric_limits<double>::infinity();
        for (int a = 0; a < 5; ++a) {
            for (int b = a + 1; b < 5; ++b) {
                minimum = std::min(minimum, (positions.segment<3>(3 * a) -
                                             positions.segment<3>(3 * b))
                                                .norm());
            }
        }
        if (!(minimum >= 0.4)) continue;
        std::vector<PrimitiveInternal> distances;
        for (int a = 0; a < 5; ++a) {
            for (int b = a + 1; b < 5; ++b)
                distances.push_back(PrimitiveInternal::bond(a, b));
        }
        const InternalCoordinateSet coords(5, {}, distances);
        Eigen::VectorXd step(15);
        for (Eigen::Index i = 0; i < step.size(); ++i)
            step(i) = 0.02 * (draw() - 0.5);
        expectRigidMotionAtRoundoff(coords, positions, step, 9);
        if (HasFailure()) return;
        ++accepted;
    }
    EXPECT_EQ(accepted, 200);
}

constexpr int kWideAtoms = 60;

// Sixty atoms on a jittered 3 x 4 x 5 grid. ~gap~ moves the second half of
// them away.
Eigen::VectorXd jitteredGrid(double gap, UniformDraws& draw)
{
    Eigen::VectorXd positions(3 * kWideAtoms);
    for (int atom = 0; atom < kWideAtoms; ++atom) {
        const int cell[3] = {atom / 20, (atom / 5) % 4, atom % 5};
        for (int axis = 0; axis < 3; ++axis)
            positions(3 * atom + axis) =
                2.4 * cell[axis] + 0.8 * (draw() - 0.5);
        if (2 * atom >= kWideAtoms) positions(3 * atom) += gap;
    }
    return positions;
}

// Bonds between all atoms closer than ~cutoff~. Without a cutoff each atom is
// bonded to the next one.
std::vector<gpr::geometry::PrimitiveInternal> gridBonds(
    const Eigen::VectorXd& positions, double cutoff)
{
    std::vector<gpr::geometry::PrimitiveInternal> bonds;
    for (int a = 0; a < kWideAtoms; ++a) {
        for (int b = a + 1; b < kWideAtoms; ++b) {
            const double distance =
                (positions.segment<3>(3 * a) - positions.segment<3>(3 * b))
                    .norm();
            if (cutoff > 0.0 ? distance < cutoff : b == a + 1)
                bonds.push_back(gpr::geometry::PrimitiveInternal::bond(a, b));
        }
    }
    return bonds;
}

TEST(InternalCoordinateTest, WideRetractionMatchesDenseFactorization)
{
    // More than 160 active coordinates. A free cluster leaves its rigid
    // motions unresolved, one frozen atom the rotations about it, and three
    // frozen atoms nothing. Two fragments also move against each other, and
    // a tree of bonds resolves no more than its bonds.
    struct Case {
        const char* name;
        double gap;
        double cutoff;
        int frozen;
        Eigen::Index rank;
    };
    const Case cases[] = {
        {"free cluster", 0.0, 4.2, 0, 3 * kWideAtoms - 6},
        {"one frozen atom", 0.0, 4.2, 1, 3 * kWideAtoms - 6},
        {"three frozen atoms", 0.0, 4.2, 3, 3 * kWideAtoms - 9},
        {"two fragments", 50.0, 4.2, 0, 3 * kWideAtoms - 12},
        {"tree of bonds", 0.0, 0.0, 0, kWideAtoms - 1},
    };
    UniformDraws draw;
    for (const Case& system: cases) {
        SCOPED_TRACE(system.name);
        const Eigen::VectorXd positions = jitteredGrid(system.gap, draw);
        std::vector<char> moving(kWideAtoms, 1);
        for (int atom = 0; atom < system.frozen; ++atom)
            moving[static_cast<std::size_t>(20 * atom)] = 0;
        const gpr::geometry::InternalCoordinateSet coords(
            kWideAtoms, moving, gridBonds(positions, system.cutoff));
        ASSERT_GT(coords.activeColumns().size(), 160u);
        Eigen::VectorXd step(positions.size());
        for (Eigen::Index i = 0; i < step.size(); ++i)
            step(i) = 0.2 * (draw() - 0.5);

        const auto wide = coords.retractLinearizedReport(positions, step);
        const auto dense = denseRetraction(coords, positions, step);
        ASSERT_EQ(wide.status, gpr::geometry::RetractionStatus::Retracted);
        ASSERT_EQ(wide.positions.size(), dense.positions.size());
        EXPECT_EQ(wide.anchor_rank, system.rank);
        EXPECT_LT((wide.positions - dense.positions).norm(), 1.0e-8);
        EXPECT_NEAR(wide.residual, dense.residual, 1.0e-12);
        EXPECT_LT(wide.iterations, 20);
        if (system.frozen == 0) {
            EXPECT_LT(rigidCorrection(positions, step, wide.positions), 1e-12);
        }
    }
}

TEST(InternalCoordinateTest, WideRetractionStaysWhereItsPrimitivesAreDefined)
{
    // A cluster and a separate triple with a valence angle, which has no
    // gradient at pi.
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    using gpr::geometry::RetractionStatus;
    UniformDraws draw;
    Eigen::VectorXd cluster = jitteredGrid(0.0, draw);
    std::vector<PrimitiveInternal> primitives = gridBonds(cluster, 4.2);
    primitives.push_back(
        PrimitiveInternal::angle(kWideAtoms, kWideAtoms + 1, kWideAtoms + 2));
    for (int atom = 0; atom < kWideAtoms; ++atom)
        cluster(3 * atom) += 50.0;
    const InternalCoordinateSet coords(kWideAtoms + 3, {},
                                       std::move(primitives));
    Eigen::VectorXd positions(cluster.size() + 9);
    Eigen::VectorXd step(positions.size());
    for (Eigen::Index i = 0; i < step.size(); ++i)
        step(i) = 0.2 * (draw() - 0.5);

    // The Cartesian trial is collinear.
    positions << cluster, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0;
    step.tail<9>().setZero();
    step(step.size() - 2) = -0.1;
    const auto undefined = coords.retractLinearizedReport(positions, step);
    EXPECT_EQ(undefined.status, RetractionStatus::Failed);
    EXPECT_EQ(undefined.positions.size(), 0);

    // The trial is bent, and the target is pi.
    const InternalCoordinateSet triple(3, {},
                                       {PrimitiveInternal::angle(0, 1, 2)});
    Eigen::VectorXd bent(9);
    bent << -1.0, 0.05, 0.0, 0.0, 0.0, 0.0, 1.0, 0.05, 0.0;
    const double theta = triple.values(bent)(0);
    const Eigen::VectorXd gradient = triple.jacobian(bent).row(0).transpose();
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(9);
    direction(1) = -1.0;
    direction(7) = -1.0;
    positions.tail<9>() = bent;
    step.tail<9>() = ((M_PI - theta) / gradient.dot(direction)) * direction;
    const auto report = coords.retractLinearizedReport(positions, step);
    ASSERT_EQ(report.status, RetractionStatus::Retracted);
    EXPECT_NO_THROW((void)coords.jacobian(report.positions));
    const Eigen::VectorXd values = coords.values(report.positions);
    EXPECT_NEAR(values(values.size() - 1), M_PI, 1.0e-6);
}

}  // namespace

TEST(InternalCoordinatePrecisionTest, NearlyLinearChartKeepsThreeInternalModes)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    Eigen::VectorXd x(9);
    x << 15.0, 15.000001, 15.037845, 15.0, 15.000027, 16.107822, 15.0,
        14.999973, 13.892178;
    const auto primitives = gpr::geometry::primitiveTopologyFromBondGraph(
        3, {{0, 1}, {0, 2}, {1, 2}});
    const auto coordinates = std::make_shared<InternalCoordinateSet>(
        3, std::vector<char>{}, primitives);
    const InternalCoordinateChart chart(coordinates, x);
    ASSERT_TRUE(chart.valid());
    EXPECT_EQ(chart.rank(), 3);
}

TEST(InternalCoordinatePrecisionTest,
     NearLinearFourAtomChartMatchesDenseSvdToOneInTenBillion)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    const std::vector<PrimitiveInternal> distances = {
        PrimitiveInternal::bond(0, 1), PrimitiveInternal::bond(0, 2),
        PrimitiveInternal::bond(0, 3), PrimitiveInternal::bond(1, 2),
        PrimitiveInternal::bond(1, 3), PrimitiveInternal::bond(2, 3)};
    const auto coordinates = std::make_shared<InternalCoordinateSet>(
        4, std::vector<char>{}, distances);

    for (const double bend: {1.0e-3, 1.0e-5, 1.0e-7, 2.5e-8}) {
        Eigen::VectorXd x(12);
        x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, bend, 0.0, 3.0, -0.7 * bend,
            0.3 * bend;
        const Eigen::MatrixXd dense_wilson = coordinates->jacobian(x);
        Eigen::JacobiSVD<Eigen::MatrixXd> dense(
            dense_wilson, Eigen::ComputeThinU | Eigen::ComputeThinV);
        dense.setThreshold(std::numeric_limits<double>::epsilon() *
                           static_cast<double>(std::max(dense_wilson.rows(),
                                                        dense_wilson.cols())));
        const Eigen::Index rank = dense.rank();
        ASSERT_GT(rank, 3) << "bend=" << bend;
        const Eigen::MatrixXd dense_basis = dense.matrixV().leftCols(rank);
        const Eigen::MatrixXd dense_projector =
            dense_basis * dense_basis.transpose();

        const InternalCoordinateChart chart(coordinates, x);
        ASSERT_EQ(chart.rank(), rank) << "bend=" << bend;
        const Eigen::MatrixXd basis_alignment =
            chart.tangentBasis().transpose() * dense_basis;
        const double relative_error =
            (dense_wilson * (chart.tangentProjector() - dense_projector))
                .norm() /
            dense_wilson.norm();
        EXPECT_LT(relative_error, 1.0e-10)
            << "bend=" << bend << " sigma_ratio="
            << dense.singularValues()(rank - 1) / dense.singularValues()(0);

        Eigen::VectorXd query = x;
        query(4) += 1.0e-3;
        query(8) -= 2.0e-3;
        query(11) += 1.5e-3;
        Eigen::VectorXd dense_coordinates =
            dense.matrixU().leftCols(rank).transpose() *
            (coordinates->values(query) - coordinates->values(x));
        dense_coordinates.array() /= dense.singularValues().head(rank).array();
        dense_coordinates = basis_alignment * dense_coordinates;
        const Eigen::VectorXd sparse_coordinates = chart.coordinates(query);
        const double coordinate_error =
            (sparse_coordinates - dense_coordinates).norm();
        const double coordinate_relative_error =
            coordinate_error / dense_coordinates.norm();
        EXPECT_LT(coordinate_relative_error, 2.0e-7)
            << "bend=" << bend << " coordinate_error=" << coordinate_error;

        Eigen::MatrixXd dense_jacobian =
            basis_alignment * dense.matrixV().leftCols(rank).transpose();
        const double jacobian_error =
            (chart.jacobian(x) - dense_jacobian).norm();
        EXPECT_LT(jacobian_error, 2.0e-7)
            << "bend=" << bend << " sigma_ratio="
            << dense.singularValues()(rank - 1) / dense.singularValues()(0);
    }
}

TEST(InternalCoordinatePrecisionTest, NearLinearAngleGradientHasUnitArcScale)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    Eigen::VectorXd x(9);
    x << 15.0, 15.000001, 15.037845, 15.0, 15.000027, 16.107822, 15.0,
        14.999973, 13.892178;
    const InternalCoordinateSet coordinates(
        3, {}, {PrimitiveInternal::angle(1, 0, 2)});
    const Eigen::MatrixXd jacobian = coordinates.jacobian(x);
    for (const int atom: {1, 2}) {
        const double leg_length = (x.segment<3>(3 * atom) - x.head<3>()).norm();
        EXPECT_NEAR((jacobian.block<1, 3>(0, 3 * atom).norm()),
                    1.0 / leg_length, 1e-12);
    }
}

TEST(InternalCoordinatePrecisionTest, AngleValueResolvesSmallBends)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    const InternalCoordinateSet coordinates(
        3, {}, {PrimitiveInternal::angle(1, 0, 2)});
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1e-10, 0.0;
    EXPECT_NEAR(coordinates.values(x)(0), 1e-10, 1e-20);
    x(6) = -1.0;
    x(7) = 1e-7;
    EXPECT_NEAR(coordinates.values(x)(0), std::acos(-1.0) - 1e-7, 1e-14);
}

namespace {

struct CurvatureFixture {
    std::vector<gpr::geometry::PrimitiveInternal> primitives;
    Eigen::VectorXd positions;
    Eigen::VectorXd u, v;
};

CurvatureFixture curvatureFixture()
{
    using gpr::geometry::PrimitiveInternal;
    CurvatureFixture f;
    f.primitives = {
        PrimitiveInternal::bond(0, 1),
        PrimitiveInternal::bond(2, 3),
        PrimitiveInternal::angle(0, 1, 2),
        PrimitiveInternal::dihedral(0, 1, 2, 3),
        PrimitiveInternal::linearBend(1, 2, 3, Eigen::Vector3d(0.0, 0.6, 0.8)),
    };
    f.positions.resize(12);
    f.positions << 0.1, -0.2, 0.05, 1.05, 0.1, -0.1, 1.3, 1.1, 0.2, 2.1, 1.4,
        0.9;
    f.u.resize(12);
    f.v.resize(12);
    f.u << 0.3, -0.1, 0.2, -0.5, 0.4, 0.1, 0.2, 0.3, -0.6, 0.1, -0.2, 0.5;
    f.v << -0.2, 0.5, 0.1, 0.3, -0.3, 0.4, -0.1, 0.2, 0.3, 0.6, 0.1, -0.4;
    return f;
}

Eigen::MatrixXd richardsonJacobianDerivative(
    const gpr::geometry::InternalCoordinateSet& set, const Eigen::VectorXd& x,
    const Eigen::VectorXd& v, double h)
{
    const auto central = [&](double step) {
        return Eigen::MatrixXd(
            (set.jacobian(x + step * v) - set.jacobian(x - step * v)) /
            (2.0 * step));
    };
    return (4.0 * central(0.5 * h) - central(h)) / 3.0;
}

TEST(InternalCoordinateCurvatureTest, DirectionalJacobianMatchesRichardson)
{
    const CurvatureFixture f = curvatureFixture();
    const gpr::geometry::InternalCoordinateSet set(4, {}, f.primitives);
    const Eigen::MatrixXd exact = set.directionalJacobian(f.positions, f.v);
    const Eigen::MatrixXd fd =
        richardsonJacobianDerivative(set, f.positions, f.v, 1e-3);
    ASSERT_EQ(exact.rows(), 5);
    EXPECT_LE((exact - fd).cwiseAbs().maxCoeff(),
              1e-8 * exact.cwiseAbs().maxCoeff());
}

TEST(InternalCoordinateCurvatureTest, PrimitiveHessiansAreSymmetric)
{
    const CurvatureFixture f = curvatureFixture();
    const gpr::geometry::InternalCoordinateSet set(4, {}, f.primitives);
    const Eigen::VectorXd uhv = set.directionalJacobian(f.positions, f.v) * f.u;
    const Eigen::VectorXd vhu = set.directionalJacobian(f.positions, f.u) * f.v;
    EXPECT_LE((uhv - vhu).cwiseAbs().maxCoeff(),
              1e-14 * uhv.cwiseAbs().maxCoeff());
}

TEST(InternalCoordinateCurvatureTest, BondCurvatureMatchesClosedForm)
{
    using gpr::geometry::PrimitiveInternal;
    const CurvatureFixture f = curvatureFixture();
    const gpr::geometry::InternalCoordinateSet set(
        4, {}, {PrimitiveInternal::bond(0, 1)});
    const Eigen::Vector3d d = f.positions.segment<3>(3) - f.positions.head<3>();
    const double r = d.norm();
    const Eigen::Matrix3d block =
        (Eigen::Matrix3d::Identity() - d * d.transpose() / (r * r)) / r;
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(12, 12);
    hessian.block<3, 3>(0, 0) = block;
    hessian.block<3, 3>(3, 3) = block;
    hessian.block<3, 3>(0, 3) = -block;
    hessian.block<3, 3>(3, 0) = -block;
    const Eigen::RowVectorXd expected = (hessian * f.v).transpose();
    const Eigen::MatrixXd exact = set.directionalJacobian(f.positions, f.v);
    EXPECT_LE((exact.row(0) - expected).cwiseAbs().maxCoeff(),
              1e-14 * expected.cwiseAbs().maxCoeff());
}

TEST(InternalCoordinateCurvatureTest, MinimumImageLegsKeepTheirCurvature)
{
    using gpr::geometry::PrimitiveInternal;
    constexpr double L = 4.0;
    const std::array<double, 9> cell = {L, 0.0, 0.0, 0.0, L, 0.0, 0.0, 0.0, L};
    const std::vector<PrimitiveInternal> primitives = {
        PrimitiveInternal::bond(0, 1), PrimitiveInternal::angle(0, 1, 2),
        PrimitiveInternal::dihedral(0, 1, 2, 3)};
    const gpr::geometry::InternalCoordinateSet periodic(4, {}, primitives,
                                                        cell);
    const gpr::geometry::InternalCoordinateSet open(4, {}, primitives);
    CurvatureFixture f = curvatureFixture();
    Eigen::VectorXd wrapped = f.positions;
    wrapped(0) += L;
    wrapped(7) -= L;
    EXPECT_LE((periodic.directionalJacobian(wrapped, f.v) -
               open.directionalJacobian(f.positions, f.v))
                  .cwiseAbs()
                  .maxCoeff(),
              1e-13);
}

TEST(InternalCoordinateCurvatureTest, CollinearAngleRefusesCurvature)
{
    using gpr::geometry::PrimitiveInternal;
    gpr::geometry::InternalCoordinateSet set(
        3, {}, {PrimitiveInternal::angle(0, 1, 2)});
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    const Eigen::VectorXd v = Eigen::VectorXd::Ones(9);
    EXPECT_THROW((void)set.directionalJacobian(x, v),
                 gpr::geometry::UndefinedInternalCoordinate);
}

TEST(InternalCoordinateCurvatureTest, ChartCurvatureIsNormalOperatorTimesSet)
{
    const CurvatureFixture f = curvatureFixture();
    const auto set = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        4, std::vector<char>{}, f.primitives);
    const gpr::geometry::InternalCoordinateChart chart(set, f.positions);
    ASSERT_TRUE(chart.valid());
    Eigen::VectorXd x = f.positions + 0.02 * f.u;
    const Eigen::MatrixXd exact = chart.directionalJacobian(x, f.v);
    const auto central = [&](double step) {
        return Eigen::MatrixXd(
            (chart.jacobian(x + step * f.v) - chart.jacobian(x - step * f.v)) /
            (2.0 * step));
    };
    const Eigen::MatrixXd fd = (4.0 * central(5e-4) - central(1e-3)) / 3.0;
    EXPECT_LE((exact - fd).cwiseAbs().maxCoeff(),
              1e-8 * exact.cwiseAbs().maxCoeff());
    const gpr::geometry::AffineCoordinateChart affine(f.positions,
                                                      Eigen::MatrixXd(0, 12));
    EXPECT_EQ(affine.directionalJacobian(x, f.v).cwiseAbs().maxCoeff(), 0.0);
}

TEST(InternalCoordinateCurvatureTest, WeightedHessianContractsEveryPrimitive)
{
    // Column c of the weighted Hessian is the derivative of the weighted
    // gradient along Cartesian coordinate c.
    const CurvatureFixture f = curvatureFixture();
    const gpr::geometry::InternalCoordinateSet set(4, {}, f.primitives);
    Eigen::VectorXd weights(5);
    weights << 0.7, -1.3, 0.4, 2.1, -0.6;
    Eigen::MatrixXd expected(12, 12);
    for (Eigen::Index c = 0; c < 12; ++c)
        expected.col(c) =
            set.directionalJacobian(f.positions, Eigen::VectorXd::Unit(12, c))
                .transpose() *
            weights;
    const Eigen::MatrixXd hessian = set.weightedHessian(f.positions, weights);
    ASSERT_EQ(hessian.rows(), 12);
    ASSERT_EQ(hessian.cols(), 12);
    EXPECT_LE((hessian - expected).cwiseAbs().maxCoeff(),
              1e-13 * expected.cwiseAbs().maxCoeff());
    EXPECT_EQ((hessian - hessian.transpose()).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_THROW((void)set.weightedHessian(f.positions, weights.head(4)),
                 std::invalid_argument);
}

TEST(InternalCoordinateCurvatureTest, ChartWeightedHessianMatchesRichardson)
{
    const CurvatureFixture f = curvatureFixture();
    const auto set = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        4, std::vector<char>{}, f.primitives);
    const gpr::geometry::InternalCoordinateChart chart(set, f.positions);
    ASSERT_TRUE(chart.valid());
    const Eigen::VectorXd x = f.positions + 0.02 * f.u;
    Eigen::VectorXd weights(chart.rank());
    for (Eigen::Index a = 0; a < weights.size(); ++a)
        weights(a) = 0.5 - 0.37 * static_cast<double>(a);
    const Eigen::MatrixXd hessian = chart.weightedHessian(x, weights);
    ASSERT_EQ(hessian.rows(), 12);
    const auto central = [&](double step) {
        return Eigen::VectorXd(
            (chart.jacobian(x + step * f.v) - chart.jacobian(x - step * f.v))
                .transpose() *
            weights / (2.0 * step));
    };
    const Eigen::VectorXd fd = (4.0 * central(5e-4) - central(1e-3)) / 3.0;
    EXPECT_LE((hessian * f.v - fd).cwiseAbs().maxCoeff(),
              1e-8 * fd.cwiseAbs().maxCoeff());
    EXPECT_THROW((void)chart.weightedHessian(x, Eigen::VectorXd::Ones(1)),
                 std::invalid_argument);
}

TEST(InternalCoordinateCurvatureTest, CollinearAngleRefusesWeightedHessian)
{
    using gpr::geometry::PrimitiveInternal;
    const gpr::geometry::InternalCoordinateSet set(
        3, {}, {PrimitiveInternal::angle(0, 1, 2)});
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    EXPECT_THROW((void)set.weightedHessian(x, Eigen::VectorXd::Ones(1)),
                 gpr::geometry::UndefinedInternalCoordinate);
}

/// Hydrogen peroxide with springs on its six internal coordinates. The
/// energy is quadratic in them, so a model in their chart is exact at every
/// geometry the dihedral reaches without wrapping.
struct SpringPeroxide {
    std::shared_ptr<const gpr::geometry::InternalCoordinateSet> set;
    Eigen::VectorXd anchor;
    Eigen::VectorXd root_masses;
    Eigen::VectorXd slope;
    Eigen::MatrixXd stiffness;

    SpringPeroxide()
        : set(std::make_shared<const gpr::geometry::InternalCoordinateSet>(
              4, std::vector<char>{},
              std::vector<gpr::geometry::PrimitiveInternal>{
                  gpr::geometry::PrimitiveInternal::bond(0, 1),
                  gpr::geometry::PrimitiveInternal::bond(1, 2),
                  gpr::geometry::PrimitiveInternal::bond(2, 3),
                  gpr::geometry::PrimitiveInternal::angle(0, 1, 2),
                  gpr::geometry::PrimitiveInternal::angle(1, 2, 3),
                  gpr::geometry::PrimitiveInternal::dihedral(0, 1, 2, 3)})),
          anchor(12),
          root_masses(12),
          slope(6),
          stiffness(6, 6)
    {
        anchor << -0.25, 0.92, 0.10, 0.0, 0.0, 0.0, 1.45, 0.0, 0.0, 1.70, 0.30,
            0.88;
        for (Eigen::Index k = 0; k < 12; ++k)
            root_masses(k) =
                std::sqrt(k / 3 == 1 || k / 3 == 2 ? 15.999 : 1.008);
        slope << 0.4, -0.3, 0.2, 0.15, -0.1, 0.05;
        stiffness = Eigen::VectorXd(
                        (Eigen::VectorXd(6) << 30.0, 25.0, 31.0, 5.0, 6.0, -0.1)
                            .finished())
                        .asDiagonal();
        stiffness(0, 1) = stiffness(1, 0) = 1.5;
        stiffness(1, 3) = stiffness(3, 1) = 0.8;
        stiffness(3, 5) = stiffness(5, 3) = 0.05;
    }
    [[nodiscard]] Eigen::VectorXd change(const Eigen::VectorXd& x) const
    {
        Eigen::VectorXd out = set->values(x) - set->values(anchor);
        out(5) = std::remainder(out(5), 2.0 * M_PI);
        return out;
    }
    [[nodiscard]] double energy(const Eigen::VectorXd& x) const
    {
        const Eigen::VectorXd q = change(x);
        return q.dot(slope + 0.5 * stiffness * q);
    }
    /// Mass-weighted gradient and Hessian.
    [[nodiscard]] Eigen::VectorXd gradient(const Eigen::VectorXd& x) const
    {
        return (set->jacobian(x).transpose() * (slope + stiffness * change(x)))
            .cwiseQuotient(root_masses);
    }
    [[nodiscard]] Eigen::MatrixXd hessian(const Eigen::VectorXd& x) const
    {
        const Eigen::MatrixXd wilson = set->jacobian(x);
        return root_masses.cwiseInverse().asDiagonal() *
               (wilson.transpose() * stiffness * wilson +
                set->weightedHessian(x, slope + stiffness * change(x))) *
               root_masses.cwiseInverse().asDiagonal();
    }
    /// Shortest mass-weighted tangent step with the given coordinate change.
    [[nodiscard]] Eigen::VectorXd tangent(const Eigen::VectorXd& q) const
    {
        const Eigen::MatrixXd wilson =
            set->jacobian(anchor) * root_masses.cwiseInverse().asDiagonal();
        return Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd>(wilson)
            .solve(q);
    }
};

TEST(QuadraticFrameTest, InternalFrameIsExactForSpringsOnItsCoordinates)
{
    const SpringPeroxide molecule;
    const auto chart =
        std::make_shared<const gpr::geometry::InternalCoordinateChart>(
            molecule.set, molecule.anchor);
    const gpr::optim::QuadraticFrame frame(chart, molecule.root_masses);
    ASSERT_TRUE(frame.internal());
    const Eigen::VectorXd gradient = molecule.gradient(molecule.anchor);
    const Eigen::MatrixXd split =
        frame.coordinateHessian(molecule.hessian(molecule.anchor), gradient);
    ASSERT_EQ(split.rows(), 12);

    // A turn by more than a radian beside small stretches and bends: the
    // geometry reached has exactly those coordinate changes.
    Eigen::VectorXd turn(6);
    turn << 0.03, -0.02, 0.01, 0.05, -0.04, 1.1;
    const Eigen::VectorXd step = molecule.tangent(turn);
    const Eigen::VectorXd reached = frame.reach(step);
    ASSERT_EQ(reached.size(), 12);
    EXPECT_LE((molecule.change(reached) - turn).cwiseAbs().maxCoeff(), 1e-6);

    const auto arrival = frame.predict(split, gradient, reached);
    ASSERT_TRUE(arrival.valid);
    const Eigen::VectorXd measured = molecule.gradient(reached);
    EXPECT_NEAR(arrival.energy_change, molecule.energy(reached), 1e-10);
    EXPECT_LE((arrival.gradient - measured).cwiseAbs().maxCoeff(), 1e-10);

    // The transported model already reproduces the measured gradient change
    // over the step that the secant update receives, and with the curvature
    // of the coordinates under the measured gradient it is the Hessian there.
    int updates = 0;
    const Eigen::MatrixXd carried = frame.carryHessian(
        split, arrival, measured,
        [&](Eigen::MatrixXd& hessian, const Eigen::VectorXd& secant_step,
            const Eigen::VectorXd& change) {
            ++updates;
            EXPECT_LE((hessian * secant_step - change).cwiseAbs().maxCoeff(),
                      1e-10);
            EXPECT_NEAR(
                (arrival.jacobian * secant_step - arrival.coordinates).norm(),
                0.0, 1e-10);
        });
    EXPECT_EQ(updates, 1);
    ASSERT_EQ(carried.rows(), 12);
    const Eigen::MatrixXd exact = molecule.hessian(reached);
    EXPECT_LE((carried - exact).cwiseAbs().maxCoeff(),
              1e-10 * exact.cwiseAbs().maxCoeff());

    // A direction arrives with the coordinate change it left with.
    const Eigen::VectorXd direction = step.normalized();
    const Eigen::VectorXd turned = frame.carryDirection(direction, arrival);
    EXPECT_NEAR(turned.norm(), 1.0, 1e-14);
    const Eigen::VectorXd left = (chart->tangentBasis().transpose() *
                                  direction.cwiseQuotient(molecule.root_masses))
                                     .normalized();
    EXPECT_LE(((arrival.jacobian * turned).normalized() - left).norm(), 1e-10);

    // The quadratic in Cartesian displacements stretches both O-H bonds.
    const gpr::optim::QuadraticFrame straight(molecule.anchor,
                                              molecule.root_masses);
    ASSERT_FALSE(straight.internal());
    const auto missed =
        straight.predict(molecule.hessian(molecule.anchor), gradient, reached);
    ASSERT_TRUE(missed.valid);
    EXPECT_GT((missed.gradient - measured).norm(), 1.0);
}

TEST(QuadraticFrameTest, CartesianFrameIsThePlainQuadratic)
{
    const SpringPeroxide molecule;
    const Eigen::VectorXd gradient = molecule.gradient(molecule.anchor);
    const Eigen::MatrixXd hessian = molecule.hessian(molecule.anchor);
    const gpr::optim::QuadraticFrame frame(molecule.anchor,
                                           molecule.root_masses);
    EXPECT_EQ(frame.coordinateHessian(hessian, gradient), hessian);
    const Eigen::VectorXd step = Eigen::VectorXd::LinSpaced(12, -0.2, 0.3)
                                     .cwiseProduct(molecule.root_masses);
    const Eigen::VectorXd reached = frame.reach(step);
    EXPECT_EQ(reached,
              Eigen::VectorXd(molecule.anchor +
                              step.cwiseQuotient(molecule.root_masses)));
    const auto arrival = frame.predict(hessian, gradient, reached);
    ASSERT_TRUE(arrival.valid);
    EXPECT_NEAR(arrival.energy_change,
                step.dot(gradient + 0.5 * hessian * step), 1e-12);
    EXPECT_LE(
        (arrival.gradient - gradient - hessian * step).cwiseAbs().maxCoeff(),
        1e-12);
    const Eigen::VectorXd measured = arrival.gradient + step;
    const Eigen::MatrixXd carried = frame.carryHessian(
        hessian, arrival, measured,
        [&](Eigen::MatrixXd& updated, const Eigen::VectorXd& secant_step,
            const Eigen::VectorXd& change) {
            EXPECT_LE((secant_step - step).cwiseAbs().maxCoeff(), 1e-14);
            EXPECT_LE((change - measured + gradient).cwiseAbs().maxCoeff(),
                      1e-14);
            updated.diagonal().array() += 1.0;
        });
    EXPECT_LE((carried * step - measured + gradient).cwiseAbs().maxCoeff(),
              1e-12);
    const Eigen::VectorXd direction = 3.0 * Eigen::VectorXd::Unit(12, 4);
    EXPECT_EQ(frame.carryDirection(direction, arrival),
              Eigen::VectorXd(Eigen::VectorXd::Unit(12, 4)));
}

TEST(QuadraticFrameTest, InternalFrameCarriesUnlessTheGradientProvesAnother)
{
    // The torsion of the molecule, turned by 0.4 rad: each hydrogen moves
    // along its own arc by about half of that.
    const SpringPeroxide molecule;
    std::vector<gpr::optim::QuadraticFrame> frames;
    frames.emplace_back(molecule.anchor, molecule.root_masses);
    frames.emplace_back(
        std::make_shared<const gpr::geometry::InternalCoordinateChart>(
            molecule.set, molecule.anchor),
        molecule.root_masses);
    const Eigen::VectorXd torsion =
        molecule.tangent(Eigen::VectorXd::Unit(6, 5));
    const Eigen::VectorXd reached = frames[1].reach(0.4 * torsion);
    ASSERT_EQ(reached.size(), 12);
    const Eigen::VectorXd gradient = molecule.gradient(molecule.anchor);
    std::vector<gpr::optim::QuadraticFrame::Prediction> arrivals;
    for (const auto& frame: frames) {
        arrivals.push_back(
            frame.predict(frame.coordinateHessian(
                              molecule.hessian(molecule.anchor), gradient),
                          gradient, reached));
        ASSERT_TRUE(arrivals.back().valid);
    }
    // The molecule is exact in its own coordinates. An error of the model
    // along the step moves the gradient away from both predictions; it stays
    // nearer to the Cartesian one here, and only within half the distance
    // between the two does it prove that one.
    const Eigen::VectorXd straight = arrivals[0].gradient;
    const Eigen::VectorXd apart = arrivals[1].gradient - straight;
    ASSERT_GT(apart.norm(), 0.1);
    Eigen::VectorXd across = Eigen::VectorXd::Unit(12, 7);
    across -= across.dot(apart) / apart.squaredNorm() * apart;
    across *= apart.norm() / across.norm();
    const auto carrier = [&](const Eigen::VectorXd& measured) {
        return gpr::optim::carryingFrame(frames, arrivals, measured);
    };
    EXPECT_EQ(carrier(molecule.gradient(reached)), 1u);
    EXPECT_EQ(carrier(straight + 0.6 * across), 1u);
    EXPECT_EQ(carrier(straight + 0.4 * across), 0u);
    EXPECT_EQ(carrier(straight), 0u);

    // The torsion direction that arrives in internal coordinates leaves both
    // O-H bonds alone. Taken along straight it stretches them.
    const auto stretch = [&](std::size_t frame) {
        const Eigen::VectorXd rate =
            molecule.set->jacobian(reached) *
            frames[frame]
                .carryDirection(torsion, arrivals[frame])
                .cwiseQuotient(molecule.root_masses);
        return std::max(std::abs(rate(0)), std::abs(rate(2)));
    };
    EXPECT_LE(stretch(1), 1e-10);
    EXPECT_GT(stretch(0), 0.05);

    // A frame without coordinates for the geometry carries nothing.
    arrivals[1].valid = false;
    EXPECT_EQ(carrier(molecule.gradient(reached)), 0u);
    arrivals[1].valid = true;
    arrivals[0].valid = false;
    EXPECT_EQ(carrier(straight), 1u);
    arrivals[0].valid = true;
    frames.pop_back();
    arrivals.pop_back();
    EXPECT_EQ(carrier(molecule.gradient(reached)), 0u);
}

TEST(QuadraticFrameTest, SpanningChartCoversEveryVibrationOrIsNull)
{
    const std::array<double, 9> vacuum{};
    const SpringPeroxide molecule;
    const auto peroxide = gpr::optim::spanningInternalChart(
        molecule.anchor, {1, 8, 8, 1}, vacuum, 6);
    ASSERT_NE(peroxide, nullptr);
    EXPECT_EQ(peroxide->rank(), 6);
    // Without species the bonds come from the geometry alone.
    const auto unnamed =
        gpr::optim::spanningInternalChart(molecule.anchor, {}, vacuum, 6);
    ASSERT_NE(unnamed, nullptr);
    EXPECT_EQ(unnamed->rank(), 6);
    // Frozen atoms leave every coordinate of the moving ones a vibration.
    EXPECT_EQ(gpr::optim::spanningInternalChart(molecule.anchor, {1, 8, 8, 1},
                                                vacuum, 12),
              nullptr);
    // Two fragments 3 A apart.
    Eigen::VectorXd pair(12);
    pair << 0.0, 0.0, 0.0, 1.20, 0.0, 0.0, -3.0, 0.37, 0.0, -3.0, -0.37, 0.0;
    const auto fragments =
        gpr::optim::spanningInternalChart(pair, {6, 8, 1, 1}, vacuum, 6);
    ASSERT_NE(fragments, nullptr);
    EXPECT_EQ(fragments->rank(), 6);
    // Bonds and angles of a planar star do not see its center leave the
    // plane, and it has no dihedral.
    Eigen::VectorXd star(12);
    star << 0.0, 0.0, 0.0, 1.31, 0.0, 0.0, -0.655, 1.13449, 0.0, -0.655,
        -1.13449, 0.0;
    EXPECT_EQ(gpr::optim::spanningInternalChart(star, {5, 9, 9, 9}, vacuum, 6),
              nullptr);
}

}  // namespace
