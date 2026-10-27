// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Unit tests for gpr::priors::CovalentBondPrior.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>

#include "../../../gpr/prior/CovalentBondPrior.h"
#include "../../../structures/Structures.h"

namespace gpr {
namespace tests {

namespace {

/// Build a minimal AtomsConfiguration with 1 moving atom of type 0
/// (Z=1, H) and 1 active-frozen atom of type 1 (Z=29, Cu). Pairtype:
///   pairtype(0, 0) = 0   // H-H
///   pairtype(0, 1) = 1   // H-Cu
///   pairtype(1, 0) = 1
///   pairtype(1, 1) = 2   // Cu-Cu
/// n_pt = 3.
gpr::AtomsConfiguration make_h_cu_config()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 1);
    cfg.atoms_mov.type(0, 0) = 0;
    cfg.atomicNrs.resize(1, 1);
    cfg.atomicNrs(0, 0) = 1;  // H

    cfg.atoms_froz_active.type.resize(1, 1);
    cfg.atoms_froz_active.type(0, 0) = 1;
    // Note: atoms_froz_active doesn't have its own atomicNrs slice in
    // the current AtomsConfiguration layout; tests that need a frozen
    // species rely on the pairtype + the type_to_Z mapping the prior
    // builds. So we pin the second species via the pairtype path:
    // there is no second moving atom, so type 1's Z is unresolved
    // unless the prior is told. Use the static bondLength helper for
    // the H-Cu / Cu-Cu cases; lengthScalePerPairtype is exercised on
    // a single-type config below.

    cfg.pairtype.resize(2, 2);
    cfg.pairtype(0, 0) = 0;
    cfg.pairtype(0, 1) = 1;
    cfg.pairtype(1, 0) = 1;
    cfg.pairtype(1, 1) = 2;
    cfg.n_pt = 3;
    return cfg;
}

/// Single-type config with two moving H atoms (Z=1, type 0). One
/// pairtype, k=0 = H-H.
gpr::AtomsConfiguration make_h2_config()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type(0, 0) = 0;
    cfg.atoms_mov.type(0, 1) = 0;
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs(0, 0) = 1;
    cfg.atomicNrs(0, 1) = 1;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

}  // namespace

TEST(CovalentBondPrior, BondLength_HH_MatchesCordero)
{
    // Cordero r(H) = 31 pm = 0.31 A. Sum = 0.62 A.
    EXPECT_NEAR(gpr::priors::CovalentBondPrior::bondLength(1, 1), 0.62, 1e-9);
}

TEST(CovalentBondPrior, BondLength_CuH_MatchesCordero)
{
    // Cordero r(Cu) = 132 pm, r(H) = 31 pm. Sum = 1.63 A.
    EXPECT_NEAR(gpr::priors::CovalentBondPrior::bondLength(29, 1), 1.63, 1e-9);
}

TEST(CovalentBondPrior, BondLength_CC_MatchesCordero)
{
    // Cordero r(C) = 76 pm. Sum = 1.52 A (single C-C bond ~1.54 A).
    EXPECT_NEAR(gpr::priors::CovalentBondPrior::bondLength(6, 6), 1.52, 1e-9);
}

TEST(CovalentBondPrior, BondLength_AlphaScaling)
{
    // alpha=2.0 doubles the sum.
    EXPECT_NEAR(gpr::priors::CovalentBondPrior::bondLength(1, 1, 2.0), 1.24,
                1e-9);
}

TEST(CovalentBondPrior, BondLength_OutOfRangeReturnsZeroContribution)
{
    // Z=0 (sentinel) and Z=200 (out of table) contribute 0.
    EXPECT_NEAR(gpr::priors::CovalentBondPrior::bondLength(0, 1), 0.31, 1e-9);
    EXPECT_NEAR(gpr::priors::CovalentBondPrior::bondLength(200, 1), 0.31, 1e-9);
}

TEST(CovalentBondPrior, LengthScalePerPairtype_H2_SinglePairtype)
{
    auto cfg = make_h2_config();
    gpr::priors::CovalentBondPrior prior(cfg);
    Eigen::VectorXd ls = prior.lengthScalePerPairtype();
    ASSERT_EQ(ls.size(), cfg.n_pt);
    EXPECT_NEAR(ls(0), 0.62, 1e-9)
        << "pairtype 0 = H-H should map to Cordero(H) + Cordero(H) = 0.62 A";
}

TEST(CovalentBondPrior, LengthScalePerPairtype_HCu_PartialResolution)
{
    // make_h_cu_config has Z=1 for type 0 only; type 1's Z is not
    // recorded in atomicNrs (frozen atoms aren't covered by the
    // moving-atoms slice in the current AtomsConfiguration layout).
    // The prior must not crash on the unresolved entries; it falls
    // back to a non-zero default length scale for those slots.
    auto cfg = make_h_cu_config();
    gpr::priors::CovalentBondPrior prior(cfg);
    Eigen::VectorXd ls = prior.lengthScalePerPairtype();
    ASSERT_EQ(ls.size(), cfg.n_pt);
    // pairtype 0 = H-H is fully resolved; should match.
    EXPECT_NEAR(ls(0), 0.62, 1e-9);
    // Pairtypes 1 (H-Cu) and 2 (Cu-Cu) cannot resolve type 1's Z; the
    // prior emits the fallback default. The contract is "non-zero,
    // non-NaN, deterministic" -- not "physically right" -- because
    // the caller is responsible for populating Z for all atom types.
    for (Eigen::Index k = 0; k < ls.size(); ++k) {
        EXPECT_TRUE(std::isfinite(ls(k)));
        EXPECT_GT(ls(k), 0.0);
    }
}

}  // namespace tests
}  // namespace gpr

TEST(CovalentBondPrior, FullAtomMetadataPreservesFrozenAndMovingElements)
{
    gpr::AtomsConfiguration config;
    config.type.resize(1, 2);
    config.type << 1, 0;
    config.atomicNrs.resize(1, 2);
    config.atomicNrs << 29, 1;
    config.atoms_mov.type = gpr::FieldMatrixIdx::Zero(1, 1);
    config.atoms_froz_active.type = gpr::FieldMatrixIdx::Ones(1, 1);
    config.pairtype.resize(2, 2);
    config.pairtype << 0, 1, 1, 2;
    config.n_pt = 3;
    const auto lengths =
        gpr::priors::CovalentBondPrior(config).lengthScalePerPairtype();
    EXPECT_NEAR(lengths(0), 0.62, 1e-14);
    EXPECT_NEAR(lengths(1), 1.63, 1e-14);
    EXPECT_NEAR(lengths(2), 2.64, 1e-14);
}

TEST(CovalentBondPrior, EnvironmentTypeNumbersAreNotLimitedToAnElementTable)
{
    gpr::AtomsConfiguration config;
    config.type = gpr::FieldMatrixIdx::Constant(1, 2, 300);
    config.atomicNrs = gpr::FieldMatrixi::Ones(1, 2);
    config.atoms_mov.type = config.type;
    config.pairtype = gpr::FieldMatrixi::Constant(301, 301, -1);
    config.pairtype(300, 300) = 0;
    config.n_pt = 1;
    const auto lengths =
        gpr::priors::CovalentBondPrior(config).lengthScalePerPairtype();
    EXPECT_NEAR(lengths(0), 0.62, 1e-14);
}
