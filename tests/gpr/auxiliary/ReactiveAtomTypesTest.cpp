// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include <gtest/gtest.h>

#include <algorithm>
#include <utility>
#include <vector>

#include "../../../gpr/auxiliary/ReactiveAtomTypes.h"

namespace {

// H2 + CO -> H2CO: atoms C0 O1 H2 H3. In the reactant the hydrogens are a
// bonded pair 3 A from the carbon; in the product each is bonded to the
// carbon and the H-H bond is gone.
Eigen::VectorXd h2coReactant()
{
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0, 1.20, 0.0, 0.0, -3.0, 0.37, 0.0, -3.0, -0.37, 0.0;
    return x;
}

Eigen::VectorXd h2coProduct()
{
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0, 1.20, 0.0, 0.0, -0.55, 0.95, 0.0, -0.55, -0.95, 0.0;
    return x;
}

const std::vector<int> kZ = {6, 8, 1, 1};
const std::vector<gpr::Index_t> kTypes = {0, 1, 2, 2};
const std::unordered_map<std::string, gpr::Index_t> kNames = {
    {"Z6", 0}, {"Z8", 1}, {"Z1", 2}};

}  // namespace

TEST(ReactiveAtomTypes, CovalentRadiiAreTheCorderoValues)
{
    EXPECT_DOUBLE_EQ(gpr::geometry::covalentRadius(1), 0.31);
    EXPECT_DOUBLE_EQ(gpr::geometry::covalentRadius(6), 0.76);
    EXPECT_DOUBLE_EQ(gpr::geometry::covalentRadius(8), 0.66);
    EXPECT_DOUBLE_EQ(gpr::geometry::covalentRadius(14), 1.11);
    EXPECT_THROW((void)gpr::geometry::covalentRadius(0), std::invalid_argument);
}

TEST(ReactiveAtomTypes, BondGraphFollowsCovalentRadii)
{
    const auto react = gpr::geometry::covalentBondGraph(h2coReactant(), kZ);
    ASSERT_EQ(react.size(), 2u);
    EXPECT_EQ(react[0], std::make_pair(0, 1));
    EXPECT_EQ(react[1], std::make_pair(2, 3));
    const auto prod = gpr::geometry::covalentBondGraph(h2coProduct(), kZ);
    ASSERT_EQ(prod.size(), 3u);
    EXPECT_EQ(prod[0], std::make_pair(0, 1));
    EXPECT_EQ(prod[1], std::make_pair(0, 2));
    EXPECT_EQ(prod[2], std::make_pair(0, 3));
}

TEST(ReactiveAtomTypes, ConnectedBondGraphLinksSeparateFragments)
{
    // The hydrogens are equally far from the carbon and nearer to it than to
    // the oxygen, so both of their links to it join the fragments.
    auto react = gpr::geometry::connectedBondGraph(h2coReactant(), kZ);
    std::sort(react.begin(), react.end());
    EXPECT_EQ(react, (std::vector<std::pair<int, int>>{
                         {0, 1}, {0, 2}, {0, 3}, {2, 3}}));
    // A molecule in one piece keeps its covalent bonds.
    EXPECT_EQ(gpr::geometry::connectedBondGraph(h2coProduct(), kZ),
              gpr::geometry::covalentBondGraph(h2coProduct(), kZ));
}

TEST(ReactiveAtomTypes, ReactiveAtomsGetTheirElementsStarType)
{
    const auto out = gpr::geometry::assignReactiveAtomTypes(
        h2coReactant(), h2coProduct(), kZ, kTypes, kNames);
    // The carbon gains two bonds, both hydrogens swap partners; the oxygen
    // keeps its single C-O bond.
    ASSERT_EQ(out.reactive_atoms, (std::vector<int>{0, 2, 3}));
    ASSERT_EQ(out.atomtypes.size(), 5u);
    ASSERT_TRUE(out.atomtypes.count("Z6*"));
    ASSERT_TRUE(out.atomtypes.count("Z1*"));
    EXPECT_EQ(out.types[0], out.atomtypes.at("Z6*"));
    EXPECT_EQ(out.types[1], 1u);
    EXPECT_EQ(out.types[2], out.atomtypes.at("Z1*"));
    EXPECT_EQ(out.types[3], out.atomtypes.at("Z1*"));
    EXPECT_NE(out.types[0], 0u);
    EXPECT_NE(out.types[2], 2u);
    // Fresh indices continue past the existing ones.
    EXPECT_GE(out.atomtypes.at("Z6*"), 3u);
    EXPECT_GE(out.atomtypes.at("Z1*"), 3u);
    EXPECT_NE(out.atomtypes.at("Z6*"), out.atomtypes.at("Z1*"));
}

TEST(ReactiveAtomTypes, ConformationalChangeLeavesTypesAlone)
{
    // Rotate the H2 fragment around the carbon at fixed bond graph: no atom
    // is reactive and the types come back unchanged.
    Eigen::VectorXd rotated = h2coReactant();
    rotated.segment<3>(6) << 0.37, -3.0, 0.0;
    rotated.segment<3>(9) << -0.37, -3.0, 0.0;
    const auto out = gpr::geometry::assignReactiveAtomTypes(
        h2coReactant(), rotated, kZ, kTypes, kNames);
    EXPECT_TRUE(out.reactive_atoms.empty());
    EXPECT_EQ(out.types, kTypes);
    EXPECT_EQ(out.atomtypes.size(), 3u);
}

TEST(ReactiveAtomTypes, BondsAcrossTheCellBoundaryCount)
{
    // A C-H pair split by the periodic boundary of a 10 A cubic cell is
    // bonded under the minimum image; unwrapping it in the product changes
    // nothing, so no atom is reactive.
    const std::array<double, 9> cell = {10.0, 0.0, 0.0, 0.0, 10.0,
                                        0.0,  0.0, 0.0, 10.0};
    Eigen::VectorXd wrapped(6), unwrapped(6);
    wrapped << 9.8, 0.0, 0.0, 0.3, 0.0, 0.0;
    unwrapped << 9.8, 0.0, 0.0, 10.3, 0.0, 0.0;
    const std::vector<int> Z = {6, 1};
    const std::vector<gpr::Index_t> types = {0, 1};
    const std::unordered_map<std::string, gpr::Index_t> names = {{"Z6", 0},
                                                                 {"Z1", 1}};
    ASSERT_EQ(gpr::geometry::covalentBondGraph(wrapped, Z, cell).size(), 1u);
    ASSERT_TRUE(gpr::geometry::covalentBondGraph(wrapped, Z).empty());
    const auto out = gpr::geometry::assignReactiveAtomTypes(
        wrapped, unwrapped, Z, types, names, cell);
    EXPECT_TRUE(out.reactive_atoms.empty());
}

TEST(ReactiveAtomTypes, MismatchedInputsThrow)
{
    EXPECT_THROW((void)gpr::geometry::assignReactiveAtomTypes(
                     h2coReactant(), h2coProduct().head(9), kZ, kTypes, kNames),
                 std::invalid_argument);
}
