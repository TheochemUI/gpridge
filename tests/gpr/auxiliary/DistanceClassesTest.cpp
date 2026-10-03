// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "gpr/Enums.h"
#include "gpr/auxiliary/Distance.h"
#include "gpr/auxiliary/distance/EmdDistance.h"
#include "gpr/auxiliary/distance/MahalanobisDistance.h"
#include "gpr/auxiliary/distance/Max1DLogDistance.h"
#include "gpr/auxiliary/distance/RmsdDistance.h"

namespace {

gpr::AtomsConfiguration two_atom_configuration()
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type << 0, 0;
    conf.pairtype.resize(1, 1);
    conf.pairtype << 0;
    conf.n_pt = 1;
    return conf;
}

void two_points(gpr::Coord& left, gpr::Coord& right)
{
    left.resize(1, 6);
    right.resize(1, 6);
    left << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    right << 0.0, 0.0, 0.0, 1.2, 0.3, 0.0;
}

void expect_matches_engine(
    const aux::distance::DistanceBase& metric,
    void (aux::Distance::*method)(const gpr::Coord&, const gpr::Coord&,
                                  const gpr::AtomsConfiguration&,
                                  gpr::FieldMatrixd&))
{
    const gpr::AtomsConfiguration conf = two_atom_configuration();
    gpr::Coord left, right;
    two_points(left, right);

    gpr::FieldMatrixd got;
    gpr::FieldMatrixd expected;
    metric.distance(left, right, conf, got);
    aux::Distance engine;
    (engine.*method)(left, right, conf, expected);

    ASSERT_EQ(got.rows(), 1);
    ASSERT_EQ(got.cols(), 1);
    ASSERT_EQ(expected.rows(), 1);
    ASSERT_EQ(expected.cols(), 1);
    EXPECT_TRUE(std::isfinite(got(0, 0)));
    EXPECT_GT(got(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(got(0, 0), expected(0, 0));
}

}  // namespace

TEST(DistanceClasses, Max1DLogRunsOnTwoPoints)
{
    expect_matches_engine(aux::distance::Max1DLogDistance(),
                          &aux::Distance::dist_max1Dlog);
}

TEST(DistanceClasses, RmsdRunsOnTwoPoints)
{
    expect_matches_engine(aux::distance::RmsdDistance(),
                          &aux::Distance::dist_rmsd);
}

TEST(DistanceClasses, EmdRunsOnTwoPoints)
{
    expect_matches_engine(aux::distance::EmdDistance(),
                          &aux::Distance::dist_emd);
}

TEST(DistanceClasses, MahalanobisIdentityIsEuclidean)
{
    const gpr::AtomsConfiguration conf = two_atom_configuration();
    gpr::Coord left, right;
    two_points(left, right);
    const double euclidean = (left.row(0) - right.row(0)).norm();

    aux::distance::MahalanobisDistance metric(Eigen::MatrixXd::Identity(6, 6));
    gpr::FieldMatrixd got;
    metric.distance(left, right, conf, got);

    ASSERT_EQ(got.rows(), 1);
    ASSERT_EQ(got.cols(), 1);
    EXPECT_NEAR(got(0, 0), euclidean, 1e-12);

    Eigen::MatrixXd stretched = Eigen::MatrixXd::Identity(6, 6);
    stretched(3, 3) = 4.0;
    aux::distance::MahalanobisDistance scaled(stretched);
    gpr::FieldMatrixd scaled_got;
    scaled.distance(left, right, conf, scaled_got);
    EXPECT_GT(std::fabs(scaled_got(0, 0) - euclidean), 1e-8);

    const aux::distance::DistanceBase& as_base = metric;
    gpr::FieldMatrixd through_base;
    as_base.distance(left, right, conf, through_base);
    EXPECT_NEAR(through_base(0, 0), euclidean, 1e-12);

    // The example is not a campaign metric. EMD remains the third enumerator.
    EXPECT_EQ(static_cast<int>(DistanceMetricType::MAX_1D_LOG), 0);
    EXPECT_EQ(static_cast<int>(DistanceMetricType::RMSD), 1);
    EXPECT_EQ(static_cast<int>(DistanceMetricType::EMD), 2);
}
