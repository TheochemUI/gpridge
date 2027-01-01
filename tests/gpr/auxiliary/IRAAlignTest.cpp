// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Gates for the gprn endpoint pre-assignment helper (IRAAlign):
//  - identical-ordering inputs produce the identity assignment and the
//    caller-visible contract is bit-equal pass-through (aligned stays
//    empty, identity == true);
//  - a permuted product is recovered (the permutation maps reactant
//    slot i onto the matching product atom);
//  - a rotated + translated + permuted product maps back onto the
//    reactant frame within tight tolerance.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "../../../gpr/auxiliary/IRAAlign.h"
#include "../../../gpr/auxiliary/LebedevLaikov.h"
#include "readcon-core.h"

namespace {

// Asymmetric 5-atom fixture (a bent HCN + 2 He markers) so the match is
// unique: no internal symmetry, all pair distances distinct.
struct Fixture {
    std::vector<int> types{1, 6, 7, 2, 2};
    Eigen::VectorXd positions;
    Fixture()
    {
        positions.resize(15);
        positions << 0.0, 0.0, 0.0,  // H
            1.07, 0.0, 0.0,          // C
            2.22, 0.31, 0.0,         // N
            0.5, 2.0, 0.7,           // He
            -1.3, -0.4, 1.9;         // He
    }
};

TEST(IRAAlignTest, IdenticalOrderingIsIdentityNoOp)
{
    Fixture f;
    const auto res = aux::alignProductToReactant(f.positions, f.positions,
                                                 f.types, f.types, 1.8);
    if (!res.available) GTEST_SKIP() << "built without WITH_IRA";
    ASSERT_EQ(res.error, 0);
    ASSERT_TRUE(res.applied);
    EXPECT_TRUE(res.identity);
    // Contract: identity leaves `aligned` empty; the caller keeps the
    // original buffer untouched, which is bit-equal by construction.
    EXPECT_EQ(res.aligned.size(), 0);
    for (size_t i = 0; i < res.permutation.size(); ++i)
        EXPECT_EQ(res.permutation[i], static_cast<int>(i));
}

TEST(IRAAlignTest, PermutedProductIsReassigned)
{
    Fixture f;
    // Scramble: product order {N, He2, H, C, He1} of the reactant atoms
    // {H, C, N, He1, He2}.
    const std::vector<int> scramble{2, 4, 0, 1, 3};
    std::vector<int> ptypes(5);
    Eigen::VectorXd ppos(15);
    for (int i = 0; i < 5; ++i) {
        ptypes[static_cast<size_t>(i)] =
            f.types[static_cast<size_t>(scramble[static_cast<size_t>(i)])];
        for (int d = 0; d < 3; ++d)
            ppos[3 * i + d] =
                f.positions[3 * scramble[static_cast<size_t>(i)] + d];
    }

    const auto res =
        aux::alignProductToReactant(f.positions, ppos, f.types, ptypes, 1.8);
    if (!res.available) GTEST_SKIP() << "built without WITH_IRA";
    ASSERT_EQ(res.error, 0);
    ASSERT_TRUE(res.applied);
    EXPECT_FALSE(res.identity);
    ASSERT_EQ(res.aligned.size(), 15);
    for (int k = 0; k < 15; ++k)
        EXPECT_NEAR(res.aligned[k], f.positions[k], 1e-8) << "component " << k;
}

TEST(IRAAlignTest, CollinearMoleculeFallsBackToCshdaSvd)
{
    // Linear HCN: the IRA basis construction fails on collinear
    // structures, so the helper must route through the cshda_svd
    // fallback and still recover a scrambled ordering.
    std::vector<int> types{6, 7, 1};
    Eigen::VectorXd pos(9);
    pos << 0.0, 0.0, -1.096,  // C
        0.0, 0.0, 0.068,      // N
        0.0, 0.0, 1.066;      // H
    const std::vector<int> scramble{2, 0, 1};
    std::vector<int> ptypes(3);
    Eigen::VectorXd ppos(9);
    for (int i = 0; i < 3; ++i) {
        const int s = scramble[static_cast<size_t>(i)];
        ptypes[static_cast<size_t>(i)] = types[static_cast<size_t>(s)];
        ppos.segment<3>(3 * i) = pos.segment<3>(3 * s);
    }

    const auto res = aux::alignProductToReactant(pos, ppos, types, ptypes, 1.8);
    if (!res.available) GTEST_SKIP() << "built without WITH_IRA";
    ASSERT_EQ(res.error, 0);
    ASSERT_TRUE(res.applied);
    EXPECT_STREQ(res.method, "cshda_svd");
    EXPECT_FALSE(res.identity);
    ASSERT_EQ(res.aligned.size(), 9);
    for (int k = 0; k < 9; ++k)
        EXPECT_NEAR(res.aligned[k], pos[k], 1e-8) << "component " << k;

    // Identity input must still come back as the bit-equal no-op
    // through the fallback path.
    const auto idres = aux::alignProductToReactant(pos, pos, types, types, 1.8);
    ASSERT_EQ(idres.error, 0);
    EXPECT_TRUE(idres.identity);
    EXPECT_EQ(idres.aligned.size(), 0);
}

TEST(IRAAlignTest, RotatedTranslatedPermutedProductMapsBack)
{
    Fixture f;
    // Rotation about z by 40 degrees, then a translation, then the same
    // scramble as above.
    const double th = 40.0 * M_PI / 180.0;
    Eigen::Matrix3d R;
    R << std::cos(th), -std::sin(th), 0.0,  //
        std::sin(th), std::cos(th), 0.0,    //
        0.0, 0.0, 1.0;
    const Eigen::Vector3d t(0.7, -1.1, 2.3);

    const std::vector<int> scramble{2, 4, 0, 1, 3};
    std::vector<int> ptypes(5);
    Eigen::VectorXd ppos(15);
    for (int i = 0; i < 5; ++i) {
        const int s = scramble[static_cast<size_t>(i)];
        ptypes[static_cast<size_t>(i)] = f.types[static_cast<size_t>(s)];
        const Eigen::Vector3d v = R * f.positions.segment<3>(3 * s) + t;
        ppos.segment<3>(3 * i) = v;
    }

    const auto res =
        aux::alignProductToReactant(f.positions, ppos, f.types, ptypes, 1.8);
    if (!res.available) GTEST_SKIP() << "built without WITH_IRA";
    ASSERT_EQ(res.error, 0);
    ASSERT_TRUE(res.applied);
    EXPECT_FALSE(res.identity);
    ASSERT_EQ(res.aligned.size(), 15);
    EXPECT_LT(res.hausdorff, 1e-6);
    for (int k = 0; k < 15; ++k)
        EXPECT_NEAR(res.aligned[k], f.positions[k], 1e-6) << "component " << k;
}

// Spec-v2 round trip: a scrambled product .con goes through the IRA
// assignment, the tracked atom ids follow their atoms through the
// permutation, the chain writer emits the tracked ids plus a JSON
// metadata line, and reading the file back restores the original
// file's atom identities and the per-frame energy.
TEST(IRAAlignTest, ScrambledConRoundTripRestoresAtomIdsAndEnergy)
{
    Fixture f;
    const std::string dir = ::testing::TempDir();
    const std::string reactant_path = dir + "/ira_reactant.con";
    const std::string product_path = dir + "/ira_product_scrambled.con";
    const std::string out_path = dir + "/ira_out.con";

    const double cell[3] = {25.0, 25.0, 25.0};
    const double angles[3] = {90.0, 90.0, 90.0};
    const char* symbols[5] = {"H", "C", "N", "He", "He"};
    const double masses[5] = {1.008, 12.011, 14.007, 4.0026, 4.0026};

    auto write_frame = [&](const std::string& path,
                           const std::vector<int>& order, const char* meta) {
        readcon::RKRConFrameWriter* writer =
            readcon::create_writer_from_path_c(path.c_str());
        ASSERT_NE(writer, nullptr);
        readcon::RKRConFrameBuilder* builder =
            readcon::rkr_frame_new(cell, angles, "IRAAlignTest", meta, "", "");
        ASSERT_NE(builder, nullptr);
        if (meta != nullptr && meta[0] != '\0') {
            ASSERT_EQ(
                readcon::rkr_frame_builder_set_metadata_json(builder, meta),
                readcon::RKR_STATUS_SUCCESS);
        }
        for (size_t i = 0; i < order.size(); ++i) {
            const int s = order[i];
            // ids follow the atoms: slot i carries original index s.
            ASSERT_EQ(readcon::rkr_frame_add_atom(
                          builder, symbols[s], f.positions[3 * s],
                          f.positions[3 * s + 1], f.positions[3 * s + 2], false,
                          static_cast<uint64_t>(s), masses[s]),
                      0);
        }
        readcon::RKRConFrame* frame =
            readcon::rkr_frame_builder_build(&builder);
        ASSERT_NE(frame, nullptr);
        const readcon::RKRConFrame* frames[] = {frame};
        ASSERT_EQ(readcon::rkr_writer_extend(writer, frames, 1), 0);
        readcon::free_rkr_frame(frame);
        readcon::free_rkr_writer(writer);
    };

    write_frame(reactant_path, {0, 1, 2, 3, 4}, "");
    // Spec-v3 metadata: the writer emits the units object itself, and a
    // string-valued units key fails schema validation.
    write_frame(product_path, {2, 4, 0, 1, 3}, "{\"energy\": -1.25}");

    // Read both back the way gprn's loadCon does.
    struct Loaded {
        Eigen::VectorXd pos;
        std::vector<int> types;
        std::vector<uint64_t> ids;
    };
    auto load = [](const std::string& path) {
        Loaded out;
        readcon::RKRConFrame* frame =
            readcon::rkr_read_first_frame(path.c_str());
        EXPECT_NE(frame, nullptr);
        readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
        EXPECT_NE(cf, nullptr);
        const int n = static_cast<int>(cf->num_atoms);
        out.pos.resize(3 * n);
        out.types.resize(static_cast<size_t>(n));
        out.ids.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            out.pos[3 * i] = cf->atoms[i].x;
            out.pos[3 * i + 1] = cf->atoms[i].y;
            out.pos[3 * i + 2] = cf->atoms[i].z;
            out.types[static_cast<size_t>(i)] =
                static_cast<int>(cf->atoms[i].atomic_number);
            out.ids[static_cast<size_t>(i)] = cf->atoms[i].atom_id;
        }
        readcon::free_c_frame(cf);
        readcon::free_rkr_frame(frame);
        return out;
    };

    const auto reactant = load(reactant_path);
    const auto product = load(product_path);

    // The scrambled product must carry the ids that followed the atoms.
    // Caution: the readcon builder groups atoms by element symbol in
    // encounter order, so the on-disk order is the type-grouped version
    // of the scramble; the id column preserves the original identity.
    ASSERT_EQ(product.ids.size(), 5u);

    // The product-frame metadata energy survives the writer (readcon-core
    // regenerates line 2 from builder metadata).
    {
        readcon::RKRConFrame* frame =
            readcon::rkr_read_first_frame(product_path.c_str());
        ASSERT_NE(frame, nullptr);
        const double e = readcon::rkr_frame_energy(frame);
        readcon::free_rkr_frame(frame);
        EXPECT_NEAR(e, -1.25, 1e-12);
    }

    const auto res = aux::alignProductToReactant(
        reactant.pos, product.pos, reactant.types, product.types, 1.8);
    if (!res.available) GTEST_SKIP() << "built without WITH_IRA";
    ASSERT_EQ(res.error, 0);
    ASSERT_TRUE(res.applied);
    ASSERT_FALSE(res.identity);

    // Ids follow atoms through the assignment: reactant slot i takes
    // product atom permutation[i], so the permuted product ids must
    // equal the reactant's ids (both files label atoms identically).
    std::vector<uint64_t> assigned_ids(5);
    for (size_t i = 0; i < 5; ++i)
        assigned_ids[i] = product.ids[static_cast<size_t>(res.permutation[i])];
    EXPECT_EQ(assigned_ids, reactant.ids);

    // Write the aligned product with the tracked ids + energy metadata
    // (what gprn's writePathCon does per image) and read it back.
    {
        readcon::RKRConFrameWriter* writer =
            readcon::create_writer_from_path_c(out_path.c_str());
        ASSERT_NE(writer, nullptr);
        const char* out_meta =
            "{\"energy\": -2.5, \"neb_band\": 0, \"neb_bead\": 7}";
        readcon::RKRConFrameBuilder* builder = readcon::rkr_frame_new(
            cell, angles, "Generated by gprn", out_meta, "", "");
        ASSERT_NE(builder, nullptr);
        ASSERT_EQ(
            readcon::rkr_frame_builder_set_metadata_json(builder, out_meta),
            readcon::RKR_STATUS_SUCCESS);
        for (size_t i = 0; i < 5; ++i) {
            const int t = reactant.types[i];
            const char* sym = (t == 1)   ? "H"
                              : (t == 6) ? "C"
                              : (t == 7) ? "N"
                                         : "He";
            ASSERT_EQ(readcon::rkr_frame_add_atom(
                          builder, sym, res.aligned[3 * i],
                          res.aligned[3 * i + 1], res.aligned[3 * i + 2], false,
                          assigned_ids[i], masses[assigned_ids[i]]),
                      0);
        }
        readcon::RKRConFrame* frame =
            readcon::rkr_frame_builder_build(&builder);
        ASSERT_NE(frame, nullptr);
        const readcon::RKRConFrame* frames[] = {frame};
        ASSERT_EQ(readcon::rkr_writer_extend(writer, frames, 1), 0);
        readcon::free_rkr_frame(frame);
        readcon::free_rkr_writer(writer);
    }

    const auto round = load(out_path);
    EXPECT_EQ(round.ids, reactant.ids);
    EXPECT_EQ(round.types, reactant.types);
    for (int k = 0; k < 15; ++k)
        EXPECT_NEAR(round.pos[k], reactant.pos[k], 1e-6);
    {
        readcon::RKRConFrame* frame =
            readcon::rkr_read_first_frame(out_path.c_str());
        ASSERT_NE(frame, nullptr);
        EXPECT_NEAR(readcon::rkr_frame_energy(frame), -2.5, 1e-12);
        EXPECT_EQ(readcon::rkr_frame_spec_version(frame),
                  static_cast<unsigned>(CON_SPEC_VERSION));
        readcon::free_rkr_frame(frame);
    }
}

}  // namespace

// trans-butadiene rotation endpoints (Baker set, plain ordering): the
// reaction changes no covalent bond, but the minimum-total-distance
// assignment in the identity-anchored frame swaps two hydrogens between
// carbons, which breaks and forms four bonds. The input ordering wins.
TEST(IRAAlignTest, MinDistRepairingThatAddsBondChangesKeepsIdentity)
{
    const std::vector<int> types{6, 6, 6, 6, 1, 1, 1, 1, 1, 1};
    Eigen::VectorXd reactant(30), product(30);
    reactant << 13.233254, 13.045581, 12.529234, 11.767550, 13.043024,
        12.482078, 14.013402, 11.963818, 12.536004, 10.987483, 11.961165,
        12.457483, 13.713326, 14.035050, 12.560421, 11.284602, 14.031706,
        12.465594, 15.104375, 12.043776, 12.572768, 13.594085, 10.950770,
        12.503555, 9.896818, 12.044175, 12.418220, 11.404852, 10.947010,
        12.473554;
    product << 13.145302, 12.398237, 12.819640, 11.855123, 12.415693, 12.179939,
        14.311554, 12.418693, 12.160829, 10.688881, 12.394548, 12.839410,
        13.140366, 12.363811, 13.921540, 11.858120, 12.448050, 11.077655,
        15.271848, 12.406061, 12.684946, 14.342385, 12.450932, 11.064859,
        9.728739, 12.409054, 12.315042, 10.657427, 12.360996, 13.935052;
    const auto res =
        aux::alignProductToReactantMinDist(reactant, product, types, types);
    ASSERT_TRUE(res.applied);
    EXPECT_TRUE(res.bond_graph_kept_identity);
    EXPECT_EQ(res.bond_changes_identity, 0);
    EXPECT_EQ(res.bond_changes_assigned, 4);
    ASSERT_EQ(res.permutation.size(), 10u);
    for (size_t i = 0; i < res.permutation.size(); ++i)
        EXPECT_EQ(res.permutation[i], static_cast<int>(i));
    EXPECT_STREQ(res.method, "kabsch_identity");
}

// An acetate takes a hydrogen atom on one oxygen. The product file names
// the protonated oxygen 1 and places it where the reactant's oxygen 2 sits.
// The two oxygens are equivalent in the reactant, so exchanging them renames
// the reactant and leaves the reaction unchanged: the re-pairing stands.
TEST(IRAAlignTest, MinDistRepairingByAReactantSymmetryStands)
{
    const std::vector<int> types{6, 8, 8, 1, 6, 1, 1, 1};
    Eigen::VectorXd reactant(24), product(24);
    reactant << 0.0, 0.0, 0.0, 1.1, 0.6, 0.0, -1.1, 0.6, 0.0, 0.0, 1.6, 0.9,
        0.0, -1.5, 0.0, 1.0, -1.9, 0.2, -0.6, -1.9, 0.8, -0.4, -1.9, -0.95;
    product << 0.0, 0.0, 0.0, -1.1, 0.6, 0.0, 1.1, 0.6, 0.0, -1.6, 1.3, 0.3,
        0.0, -1.5, 0.0, 1.0, -1.9, 0.2, -0.6, -1.9, 0.8, -0.4, -1.9, -0.95;
    const auto res =
        aux::alignProductToReactantMinDist(reactant, product, types, types);
    ASSERT_TRUE(res.applied);
    EXPECT_FALSE(res.bond_graph_kept_identity);
    EXPECT_EQ(res.bond_changes_identity, 1);
    EXPECT_EQ(res.bond_changes_assigned, 1);
    const std::vector<int> expected{0, 2, 1, 3, 4, 5, 6, 7};
    EXPECT_EQ(res.permutation, expected);
}

// Ester hydrolysis with two waters (Birkholz 14). The supplied ordering
// encodes a proton relay: H13 leaves the attacking water for the second
// water and H14 leaves the second water for the ether oxygen, six bond
// changes. Exchanging the two hydrogens shortens the total displacement and
// leaves four bond changes, the direct four-centre transfer: a different
// reaction with a higher barrier. The supplied correspondence stands.
TEST(IRAAlignTest, MinDistRepairingThatChangesTheReactionKeepsIdentity)
{
    const std::vector<int> types{6, 6, 6, 6, 1, 1, 1, 1, 1, 1,
                                 1, 1, 1, 1, 1, 1, 8, 8, 8, 8};
    Eigen::VectorXd reactant(60), product(60);
    reactant << 15.138821, 12.918003, 15.462921, 16.120519, 14.048811,
        15.366718, 16.455137, 16.353250, 15.878379, 16.101686, 17.057993,
        14.583884, 14.317144, 13.138238, 14.774022, 14.729721, 12.838018,
        16.472070, 15.627967, 11.990499, 15.169638, 16.200888, 16.958561,
        16.751735, 17.513892, 16.091546, 15.919726, 16.381947, 16.446590,
        13.724229, 16.638792, 18.009501, 14.526630, 15.027887, 17.253952,
        14.528054, 12.486108, 14.909491, 13.070151, 12.868049, 15.285659,
        14.517083, 13.828634, 15.371248, 16.466424, 12.630437, 16.233576,
        16.929849, 15.677000, 15.145672, 16.038343, 17.162564, 14.032418,
        14.770378, 13.238319, 15.085949, 13.641098, 12.862076, 15.456166,
        16.414602;
    product << 12.049238, 13.692487, 14.917442, 13.550611, 13.600333, 14.857156,
        17.411312, 14.014715, 15.323723, 17.665558, 12.666891, 14.684985,
        11.645052, 13.751912, 13.904051, 11.757389, 14.604840, 15.444096,
        11.649368, 12.821021, 15.432493, 18.354948, 14.490728, 15.617253,
        16.786213, 13.900510, 16.218096, 16.717655, 12.190349, 14.424162,
        18.197495, 12.014613, 15.383468, 18.271498, 12.780555, 13.781904,
        15.092289, 14.535749, 14.201949, 14.547394, 16.600334, 14.930724,
        16.619405, 15.736726, 14.740905, 15.225636, 17.985387, 14.871275,
        16.744017, 14.848458, 14.367007, 14.206914, 12.704018, 15.326300,
        14.097827, 14.642746, 14.211069, 15.312173, 17.103469, 15.243836;
    const auto res =
        aux::alignProductToReactantMinDist(reactant, product, types, types);
    ASSERT_TRUE(res.applied);
    EXPECT_TRUE(res.bond_graph_kept_identity);
    EXPECT_EQ(res.bond_changes_identity, 6);
    EXPECT_EQ(res.bond_changes_assigned, 4);
    ASSERT_EQ(res.permutation.size(), 20u);
    for (size_t i = 0; i < res.permutation.size(); ++i)
        EXPECT_EQ(res.permutation[i], static_cast<int>(i));
}

TEST(LebedevLaikov, GridWeightsSumToOne)
{
    for (const int order: {6, 14, 26}) {
        const std::vector<aux::LebedevNode> nodes =
            aux::lebedevLaikovGrid(order);
        EXPECT_EQ(static_cast<int>(nodes.size()), order);
        EXPECT_NEAR(aux::lebedevWeightSum(order), 1.0, 1.0e-12);
        double direct = 0.0;
        for (const aux::LebedevNode& node: nodes) {
            direct += node.weight;
            const double radius =
                std::sqrt(node.x * node.x + node.y * node.y + node.z * node.z);
            EXPECT_NEAR(radius, 1.0, 1.0e-12);
        }
        EXPECT_NEAR(direct, 1.0, 1.0e-12);
    }
}

TEST(LebedevLaikov, RotatedIdenticalGeometryUnchangedWhenAlignOff)
{
    Eigen::VectorXd reference(9);
    reference << 0.0, 0.0, 0.0, 1.1, 0.2, 0.0, 0.3, 1.4, 0.5;
    Eigen::Matrix3d quarter_turn;
    quarter_turn << 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    Eigen::VectorXd rotated(9);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> src(
        reference.data(), 3, 3);
    Eigen::Map<Eigen::Matrix<double, 3, Eigen::Dynamic>> dst(rotated.data(), 3,
                                                             3);
    dst = quarter_turn * src;

    const std::vector<int> types{1, 6, 8};
    const aux::OracleOrientation out = aux::orientGeometryForOracle(
        rotated, reference, types, /*align=*/false, 1.8);

    EXPECT_TRUE(out.passthrough);
    ASSERT_EQ(out.positions.size(), rotated.size());
    for (Eigen::Index i = 0; i < rotated.size(); ++i) {
        EXPECT_EQ(out.positions[i], rotated[i]);
    }
    EXPECT_TRUE(out.rotation.isIdentity(0.0));
    EXPECT_EQ(out.translation.norm(), 0.0);
}

TEST(IRAAlignTest, SpeciesCoverageMustBeCompleteForAReaction)
{
    Eigen::VectorXd positions(9);
    positions << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0;
    const std::vector<int> left{1, 6, 1};
    const std::vector<int> right{1, 6, 6};
    const std::array<double, 9> cell{4, 0, 0, 0, 4, 0, 0, 0, 0};
    for (const auto& match:
         {aux::alignProductToReactantMinDist(positions, positions, left, right),
          aux::alignProductPeriodicMinImage(positions, positions, left, right,
                                            cell)}) {
        EXPECT_FALSE(match.applied);
        EXPECT_TRUE(match.permutation.empty());
        EXPECT_EQ(match.error, -3);
    }
}

TEST(IRAAlignTest, SlabMatchesAcrossAnEdgeAndKeepsTheOpenAxis)
{
    const std::array<double, 9> cell{4, 0, 0, 0, 4, 0, 0, 0, 0};
    const std::vector<int> types{1, 1};
    Eigen::VectorXd left(6), right(6);
    left << 0.0, 0.0, 0.0, 1.0, 0.0, 4.0;
    right << 5.0, 0.0, 0.0, 4.0, 0.0, 4.0;
    const auto match =
        aux::alignProductPeriodicMinImage(left, right, types, types, cell);
    ASSERT_TRUE(match.applied);
    EXPECT_EQ(match.permutation, (std::vector<int>{0, 1}));
    ASSERT_EQ(match.aligned.size(), 6);
    EXPECT_EQ(match.aligned[0], 1.0);
    EXPECT_EQ(match.aligned[2], 0.0);
    EXPECT_EQ(match.aligned[3], 0.0);
    EXPECT_EQ(match.aligned[5], 4.0);
    EXPECT_EQ(match.hausdorff, 1.0);
}

TEST(IRAAlignTest, PeriodicEndpointsUnwrapWithoutARotation)
{
    const std::vector<int> types{29, 29};
    Eigen::VectorXd reactant(6), product(6);
    reactant << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    product << 0.0, 4.0, 0.0, -1.2, 0.0, 0.0;
    std::array<double, 9> cell{};
    cell[0] = 4.0;
    cell[4] = 4.0;
    cell[8] = 4.0;

    const auto aligned = aux::alignProductPeriodicMinImage(reactant, product,
                                                           types, types, cell);
    ASSERT_TRUE(aligned.applied);
    EXPECT_FALSE(aligned.identity);
    ASSERT_EQ(aligned.aligned.size(), 6);
    EXPECT_NEAR(aligned.aligned(0), 0.0, 1.0e-12);
    EXPECT_NEAR(aligned.aligned(1), 0.0, 1.0e-12);
    EXPECT_NEAR(aligned.aligned(3), 2.8, 1.0e-12);
    EXPECT_NEAR(aligned.rotation[0], 1.0, 0.0);
    EXPECT_NEAR(aligned.translation[1], 0.0, 0.0);

    const Eigen::VectorXd unwrapped =
        aux::unwrapEndpointsMinimumImage(reactant, product, cell);
    EXPECT_NEAR(unwrapped(1), 0.0, 1.0e-12);
    EXPECT_NEAR(unwrapped(3), 2.8, 1.0e-12);
}
