// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/auxiliary/MinImage.h"
#ifdef USE_READCON
#include "../../../managers/io/ReadConLoader.h"
#include "readcon-core.h"
#endif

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
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0;

    const auto primitives = gpr::geometry::primitiveTopologyFromGeometry(4, x);

    EXPECT_EQ(gpr::geometry::countBonds(primitives), 3);
    EXPECT_EQ(gpr::geometry::countAngles(primitives), 2);
    EXPECT_EQ(gpr::geometry::countDihedrals(primitives), 1);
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

#ifdef USE_READCON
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
#endif

}  // namespace

TEST(InternalCoordinatePrecisionTest, NearlyLinearChartKeepsThreeInternalModes)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    Eigen::VectorXd x(9);
    x << 15.0, 15.000001, 15.037845,
        15.0, 15.000027, 16.107822,
        15.0, 14.999973, 13.892178;
    const auto primitives = gpr::geometry::primitiveTopologyFromBondGraph(
        3, {{0, 1}, {0, 2}, {1, 2}});
    const auto coordinates =
        std::make_shared<InternalCoordinateSet>(3, std::vector<char>{}, primitives);
    const InternalCoordinateChart chart(coordinates, x);
    ASSERT_TRUE(chart.valid());
    EXPECT_EQ(chart.rank(), 3);
}

TEST(InternalCoordinatePrecisionTest, NearLinearAngleGradientHasUnitArcScale)
{
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    Eigen::VectorXd x(9);
    x << 15.0, 15.000001, 15.037845,
        15.0, 15.000027, 16.107822,
        15.0, 14.999973, 13.892178;
    const InternalCoordinateSet coordinates(
        3, {}, {PrimitiveInternal::angle(1, 0, 2)});
    const Eigen::MatrixXd jacobian = coordinates.jacobian(x);
    for (const int atom: {1, 2}) {
        const double leg_length =
            (x.segment<3>(3 * atom) - x.head<3>()).norm();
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
