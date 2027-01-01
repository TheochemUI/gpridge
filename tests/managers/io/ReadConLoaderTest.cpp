// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "readcon-core.hpp"
#ifdef USE_READCON_DB
#include "readcon-db.h"
#endif

#include "../../../gpr/Enums.h"
#include "../../../gpr/auxiliary/MinImage.h"
#include "../../../gpr/auxiliary/ProblemSetUp.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/potentials/GprMeanPotential.h"
#include "../../../managers/io/ReadConLoader.h"
#include "../../../managers/io/ReadconAbi.h"
#include "readcon-core.h"

namespace {

TEST(ReadConLoaderTest,
     FrozenSelectionUsesTheLatticeBeforeSeedingAndDuringMigration)
{
    for (const bool translated: {false, true}) {
        for (const int policy: {0, 1, 2}) {
            SCOPED_TRACE(::testing::Message() << translated << ':' << policy);
            gpr::AtomsConfiguration atoms;
            atoms.positions.resize(1, 12);
            atoms.positions << 0.1, 0, 0, 9.9, 0, 0, 1, 0, 0, 5, 0, 0;
            if (translated) {
                atoms.positions(0, 0) += 3;
                atoms.positions(0, 1) += 8;
            }
            atoms.is_frozen.resize(1, 4);
            atoms.is_frozen << MOVING_ATOM, FROZEN_ATOM, FROZEN_ATOM,
                FROZEN_ATOM;
            atoms.type.resize(1, 4);
            atoms.type.setZero();
            gpr::InputParameters parameters;
            parameters.actdist_fro.value = 0.4;
            parameters.nn_frozen.value = policy == 1 ? 1 : 0;
            parameters.nn_auto.value = 0;
            parameters.evict_frozen.value = policy == 2;
            parameters.cell_dimensions.value[0] = 10;
            parameters.cell_dimensions.value[3] = 3;
            parameters.cell_dimensions.value[4] = 8;
            gpr::io::initializeAtomsConfiguration(atoms.positions, parameters,
                                                  {{"Pt", 0}}, atoms);
            ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
            EXPECT_DOUBLE_EQ(atoms.atoms_froz_active.positions(0, 0), 9.9);
            gpr::Coord migrated = atoms.atoms_mov.positions;
            migrated(0, 0) += 1;
            aux::ProblemSetUp setup;
            EXPECT_TRUE(setup.activateFrozenAtoms(migrated, 0.4, atoms));
            const Eigen::Index expected = policy == 0 ? 2 : 1;
            ASSERT_EQ(atoms.atoms_froz_active.type.size(), expected);
            EXPECT_DOUBLE_EQ(
                atoms.atoms_froz_active.positions(0, 3 * (expected - 1)), 1);
            EXPECT_FALSE(setup.activateFrozenAtoms(migrated, 0.4, atoms));
            EXPECT_EQ(atoms.atoms_mov.positions.cols(), 3);
        }
    }
}

TEST(ReadConLoaderTest, RadiusSeedsNearestCountAcrossPeriodicBoundary)
{
    gpr::AtomsConfiguration atoms;
    atoms.positions.resize(1, 9);
    atoms.positions << 0.1, 0, 0, 9.9, 0, 0, 1, 0, 0;
    atoms.is_frozen.resize(1, 3);
    atoms.is_frozen << MOVING_ATOM, FROZEN_ATOM, FROZEN_ATOM;
    atoms.type.resize(1, 3);
    atoms.type.setZero();
    gpr::InputParameters parameters;
    parameters.actdist_fro.value = 0.4;
    parameters.cell_dimensions.value[0] = 10;
    gpr::io::initializeAtomsConfiguration(atoms.positions, parameters,
                                          {{"Pt", 0}}, atoms);
    EXPECT_EQ(atoms.nn_frozen, 1);
    ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
    EXPECT_DOUBLE_EQ(atoms.atoms_froz_active.positions(0, 0), 9.9);
}

TEST(ReadConLoaderTest, FrozenSelectionHonorsExplicitOpenAxesBeforeSeeding)
{
    for (const bool explicit_count: {false, true}) {
        SCOPED_TRACE(explicit_count);
        gpr::AtomsConfiguration atoms;
        atoms.positions.resize(1, 9);
        atoms.positions << 0, 0, 0.1, 0, 0, 9.9, 1, 0, 0.1;
        atoms.is_frozen.resize(1, 3);
        atoms.is_frozen << MOVING_ATOM, FROZEN_ATOM, FROZEN_ATOM;
        atoms.type.resize(1, 3);
        atoms.type.setZero();
        gpr::InputParameters parameters;
        parameters.actdist_fro.value = 1.1;
        parameters.nn_frozen.value = explicit_count ? 1 : 0;
        parameters.nn_auto.value = !explicit_count;
        for (const int diagonal: {0, 4, 8})
            parameters.cell_dimensions.value[diagonal] = 10.0;
        parameters.cell_periodic.value[2] = 0;

        gpr::io::initializeAtomsConfiguration(atoms.positions, parameters,
                                              {{"Pt", 0}}, atoms);

        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
        EXPECT_EQ(atoms.nn_frozen, 1);
        EXPECT_DOUBLE_EQ(atoms.atoms_froz_active.positions(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(atoms.atoms_froz_active.positions(0, 2), 0.1);
        EXPECT_DOUBLE_EQ(atoms.cell[0], 10.0);
        EXPECT_DOUBLE_EQ(atoms.cell[4], 10.0);
        for (int entry = 6; entry < 9; ++entry)
            EXPECT_DOUBLE_EQ(atoms.cell[entry], 0.0);
        EXPECT_DOUBLE_EQ(parameters.cell_dimensions.value[8], 10.0);
    }
}

TEST(ReadConLoaderTest, InitializeAtomsConfigurationPreservesFrozenTypes)
{
    gpr::AtomsConfiguration atoms_config;
    atoms_config.clear();

    atoms_config.positions.resize(1, 12);
    atoms_config.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        0.0, 1.0;
    atoms_config.is_frozen.resize(1, 4);
    atoms_config.is_frozen << FROZEN_ATOM, MOVING_ATOM, FROZEN_ATOM,
        MOVING_ATOM;
    atoms_config.type.resize(1, 4);
    atoms_config.type << 7, 1, 8, 1;
    atoms_config.id.resize(1, 4);
    atoms_config.id << 0, 1, 2, 3;
    atoms_config.atomicNrs.resize(1, 4);
    atoms_config.atomicNrs << 29, 1, 8, 1;

    gpr::InputParameters parameters;
    parameters.actdist_fro.value = -1.0;
    gpr::Coord midpoint = atoms_config.positions;
    std::unordered_map<std::string, gpr::Index_t> atomtypes = {
        {"Z29", 7}, {"Z1", 1}, {"Z8", 8}};

    gpr::io::initializeAtomsConfiguration(midpoint, parameters, atomtypes,
                                          atoms_config);

    ASSERT_EQ(atoms_config.atoms_mov.type.size(), 2);
    EXPECT_EQ(atoms_config.atoms_mov.type(0, 0), 1);
    EXPECT_EQ(atoms_config.atoms_mov.type(0, 1), 1);

    const gpr::Index_t n_frozen_inactive =
        static_cast<gpr::Index_t>(atoms_config.atoms_froz_inactive.type.size());
    const gpr::Index_t n_frozen_active =
        static_cast<gpr::Index_t>(atoms_config.atoms_froz_active.type.size());
    ASSERT_EQ(n_frozen_inactive + n_frozen_active, 2);

    std::vector<gpr::Index_t> frozen_types;
    frozen_types.reserve(2);
    for (gpr::Index_t i = 0; i < atoms_config.atoms_froz_inactive.type.size();
         ++i)
        frozen_types.push_back(atoms_config.atoms_froz_inactive.type(0, i));
    for (gpr::Index_t i = 0; i < atoms_config.atoms_froz_active.type.size();
         ++i)
        frozen_types.push_back(atoms_config.atoms_froz_active.type(0, i));
    std::sort(frozen_types.begin(), frozen_types.end());

    EXPECT_EQ(frozen_types[0], 7);
    EXPECT_EQ(frozen_types[1], 8);

    // The largest type number sizes the pair matrix. The three pairs that
    // occur are numbered, all others stay empty.
    ASSERT_EQ(atoms_config.pairtype.rows(), 9);
    ASSERT_EQ(atoms_config.pairtype.cols(), 9);
    EXPECT_EQ(atoms_config.n_pt, 3);
    EXPECT_EQ(atoms_config.pairtype(1, 1), 0);
    EXPECT_EQ(atoms_config.pairtype(1, 7), 1);
    EXPECT_EQ(atoms_config.pairtype(7, 1), 1);
    EXPECT_EQ(atoms_config.pairtype(1, 8), 2);
    EXPECT_EQ(atoms_config.pairtype(8, 1), 2);
    EXPECT_EQ((atoms_config.pairtype.array() != EMPTY).count(), 5);
}

TEST(ReadConLoaderTest, AtomsConfigurationCopyAndClearOwnTopLevelTypeMetadata)
{
    gpr::AtomsConfiguration atoms_config;
    atoms_config.positions.resize(1, 6);
    atoms_config.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    atoms_config.is_frozen.resize(1, 2);
    atoms_config.is_frozen << MOVING_ATOM, MOVING_ATOM;
    atoms_config.id.resize(1, 2);
    atoms_config.id << 17, 18;
    atoms_config.atomicNrs.resize(1, 2);
    atoms_config.atomicNrs << 6, 1;
    atoms_config.type.resize(1, 2);
    atoms_config.type << 0, 1;
    atoms_config.atoms_mov.resize(2);
    atoms_config.pairtype.resize(2, 2);
    atoms_config.pairtype << 0, 1, 1, 2;
    atoms_config.n_pt = 3;

    gpr::AtomsConfiguration copied;
    copied.copy(atoms_config);

    ASSERT_EQ(copied.atomicNrs.rows(), 1);
    ASSERT_EQ(copied.atomicNrs.cols(), 2);
    EXPECT_EQ(copied.atomicNrs(0, 0), 6);
    EXPECT_EQ(copied.atomicNrs(0, 1), 1);
    ASSERT_EQ(copied.type.rows(), 1);
    ASSERT_EQ(copied.type.cols(), 2);
    EXPECT_EQ(copied.type(0, 0), 0);
    EXPECT_EQ(copied.type(0, 1), 1);

    atoms_config.clear();

    EXPECT_EQ(atoms_config.atomicNrs.size(), 0);
    EXPECT_EQ(atoms_config.type.size(), 0);
    EXPECT_EQ(atoms_config.n_pt, 0);
}

TEST(ReadConLoaderTest, CellLengthsAndAnglesExpandToFullMatrix)
{
    gpr::InputParameters parameters;
    const std::array<double, 3> cell = {4.0, 5.0, 6.0};
    const std::array<double, 3> angles = {90.0, 100.0, 110.0};

    gpr::io::setCellDimensionsFromLengthsAndAngles(cell, angles, parameters);

    EXPECT_DOUBLE_EQ(parameters.cell_dimensions.value[0], 4.0);
    EXPECT_DOUBLE_EQ(parameters.cell_dimensions.value[1], 0.0);
    EXPECT_DOUBLE_EQ(parameters.cell_dimensions.value[2], 0.0);

    EXPECT_NEAR(parameters.cell_dimensions.value[3],
                5.0 * std::cos(110.0 * M_PI / 180.0), 1e-12);
    EXPECT_NEAR(parameters.cell_dimensions.value[4],
                5.0 * std::sin(110.0 * M_PI / 180.0), 1e-12);
    EXPECT_DOUBLE_EQ(parameters.cell_dimensions.value[5], 0.0);

    EXPECT_NEAR(parameters.cell_dimensions.value[6],
                6.0 * std::cos(100.0 * M_PI / 180.0), 1e-12);
    EXPECT_NE(parameters.cell_dimensions.value[7], 0.0);
    EXPECT_NE(parameters.cell_dimensions.value[8], 6.0);
}

// The length-angle expansion gpridge used to evaluate itself, for the
// cells minimage accepts. A vanishing sin(gamma) is not a cell.
std::array<double, 9> historicalConBox(const std::array<double, 3>& cell,
                                       const std::array<double, 3>& angles)
{
    const double alpha = angles[0] * M_PI / 180.0;
    const double beta = angles[1] * M_PI / 180.0;
    const double gamma = angles[2] * M_PI / 180.0;
    const double cos_alpha = std::cos(alpha);
    const double cos_beta = std::cos(beta);
    const double cos_gamma = std::cos(gamma);
    const double sin_gamma = std::sin(gamma);
    std::array<double, 9> m{};
    m[0] = cell[0];
    m[3] = cell[1] * cos_gamma;
    m[4] = cell[1] * sin_gamma;
    m[6] = cell[2] * cos_beta;
    m[7] = cell[2] * (cos_alpha - cos_beta * cos_gamma) / sin_gamma;
    const double cz_sq = cell[2] * cell[2] - m[6] * m[6] - m[7] * m[7];
    m[8] = std::sqrt(std::max(0.0, cz_sq));
    return m;
}

TEST(ReadConLoaderTest, TriclinicLengthsMatchMinimageAndTheOldExpansion)
{
    gpr::InputParameters parameters;
    const std::array<double, 3> cell = {4.0, 5.0, 6.0};
    const std::array<double, 3> angles = {90.0, 100.0, 110.0};
    gpr::io::setCellDimensionsFromLengthsAndAngles(cell, angles, parameters);

    mi_cell box{};
    ASSERT_EQ(
        minimage_cell_from_con_box_exact(cell.data(), angles.data(), &box), 0);
    const double from_library[9] = {box.ax, box.ay, box.az, box.bx, box.by,
                                    box.bz, box.cx, box.cy, box.cz};
    for (int i = 0; i < 9; ++i)
        EXPECT_EQ(parameters.cell_dimensions.value[i], from_library[i]);

    const auto historical = historicalConBox(cell, angles);
    for (int i = 0; i < 9; ++i)
        EXPECT_NEAR(parameters.cell_dimensions.value[i], historical[i], 1e-14);
}

TEST(ReadConLoaderTest, LatticeVectorsReplaceTheLengthAndAngleCell)
{
    ::gpr::readcon_abi::requireCompatibleLibrary();
    const std::array<double, 9> basis = {5.0, 1.0, 0.0, 0.0, 6.0,
                                         1.0, 1.0, 0.0, 7.0};
    const std::array<double, 3> lengths = {4.0, 5.0, 6.0};
    const std::array<double, 3> angles = {90.0, 100.0, 110.0};
    const auto conventional =
        gpr::io::cellMatrixFromLengthsAndAngles(lengths, angles);
    EXPECT_NE(basis[0], conventional[0]);

    const char* stored =
        "{\"energy\": -1.5, \"lattice_vectors\": "
        "[[5.0, 1.0, 0.0], [0.0, 6.0, 1.0], [1.0, 0.0, 7.0]]}";
    const char* turned =
        "{\"lattice_vectors\": [[0.0, 10.0, 0.0], [0.0, 0.0, 10.0], "
        "[10.0, 0.0, 0.0]]}";
    const double cell[3] = {lengths[0], lengths[1], lengths[2]};
    const double ang[3] = {angles[0], angles[1], angles[2]};
    const double cube[3] = {10.0, 10.0, 10.0};
    const double right[3] = {90.0, 90.0, 90.0};

    const auto dir =
        std::filesystem::temp_directory_path() / "gpr-readcon-lattice-vectors";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    auto write_frame = [](const std::filesystem::path& path, const double* box,
                          const double* box_angles, const char* metadata) {
        readcon::RKRConFrameBuilder* builder =
            readcon::rkr_frame_new(box, box_angles, "lattice", nullptr, "", "");
        if (builder == nullptr) return false;
        if (metadata != nullptr && readcon::rkr_frame_builder_set_metadata_json(
                                       builder, metadata) != 0) {
            readcon::free_rkr_frame_builder(builder);
            return false;
        }
        if (gpr::io::addAtomWithOptionalForce(builder, "H", 0.1, 0.2, 0.3,
                                              false, 1, 1.008, nullptr) != 0) {
            readcon::free_rkr_frame_builder(builder);
            return false;
        }
        readcon::RKRConFrame* written =
            readcon::rkr_frame_builder_build(&builder);
        if (written == nullptr) return false;
        readcon::RKRConFrameWriter* writer =
            readcon::create_writer_from_path_c(path.string().c_str());
        if (writer == nullptr) {
            readcon::free_rkr_frame(written);
            return false;
        }
        const readcon::RKRConFrame* batch[] = {written};
        const bool ok = readcon::rkr_writer_extend(writer, batch, 1) == 0;
        readcon::free_rkr_writer(writer);
        readcon::free_rkr_frame(written);
        return ok;
    };

    auto loaded_cell = [](const std::filesystem::path& path,
                          const char* override_meta) {
        struct Guard {
            readcon::RKRConFrame* frame = nullptr;
            readcon::CFrame* cf = nullptr;
            ~Guard()
            {
                if (cf != nullptr) readcon::free_c_frame(cf);
                if (frame != nullptr) readcon::free_rkr_frame(frame);
            }
        } guard;
        std::array<double, 9> out{};
        guard.frame = readcon::rkr_read_first_frame(path.string().c_str());
        if (guard.frame == nullptr) return out;
        guard.cf = readcon::rkr_frame_to_c_frame(guard.frame);
        if (guard.cf == nullptr) return out;
        gpr::AtomsConfiguration config;
        gpr::Coord position;
        gpr::InputParameters parameters;
        char* raw = readcon::rkr_frame_metadata_json(guard.frame);
        std::string meta =
            override_meta != nullptr
                ? std::string(override_meta)
                : (raw == nullptr ? std::string() : std::string(raw));
        readcon::rkr_free_string(raw);
        if (!meta.empty()) parameters.conf_info.value = &meta;
        gpr::io::loadAtomsConfigurationFromFrame(*guard.cf, config, position,
                                                 parameters);
        for (int i = 0; i < 9; ++i)
            out[static_cast<std::size_t>(i)] =
                parameters.cell_dimensions.value[i];
        return out;
    };

    const auto plain = dir / "lengths.con";
    const auto oriented = dir / "oriented.con";
    const auto right_angles = dir / "right.con";
    ASSERT_TRUE(write_frame(plain, cell, ang, nullptr));
    ASSERT_TRUE(write_frame(oriented, cell, ang, stored));
    ASSERT_TRUE(write_frame(right_angles, cube, right, turned));

    EXPECT_THROW(loaded_cell(plain, "{\"lattice_vectors\": [1, 2, 3]}"),
                 std::invalid_argument);
    EXPECT_THROW(
        loaded_cell(plain,
                    "{\"lattice_vectors\": [[1,0,0],[0,1,0],[0,0,1]] extra}"),
        std::invalid_argument);
    EXPECT_THROW(
        loaded_cell(plain,
                    "{\"lattice_vectors\": [[1,0,0],[0,1,0],[0,0,NaN]]}"),
        std::invalid_argument);
    EXPECT_THROW(
        loaded_cell(plain,
                    "{\"lattice_vectors\": [[1,0,0],[0,1,0],[0,0,1e999]]}"),
        std::invalid_argument);
    const auto decoy = loaded_cell(plain, "{\"note\": \"lattice_vectors\"}");
    const auto nested_only =
        loaded_cell(plain,
                    "{\"provenance\": {\"lattice_vectors\": "
                    "[[5.0, 1.0, 0.0], [0.0, 6.0, 1.0], [1.0, 0.0, 7.0]]}}");
    const auto nested_before_top = loaded_cell(
        plain,
        "{\"audit\": {\"lattice_vectors\": [1, 2, 3]}, "
        "\"arr\": [{\"lattice_vectors\": [[9, 0, 0], [0, 9, 0], [0, 0, 9]]}], "
        "\"escaped\": \"a\\\\\", "
        "\"quoted\": \"{\\\"lattice_vectors\\\": [1]}\", "
        "\"lattice_vectors\": "
        "[[5.0, 1.0, 0.0], [0.0, 6.0, 1.0], [1.0, 0.0, 7.0]]}");
    const auto from_lengths = loaded_cell(plain, nullptr);
    const auto from_basis = loaded_cell(oriented, nullptr);
    const auto from_turned = loaded_cell(right_angles, nullptr);
    for (int i = 0; i < 9; ++i) {
        EXPECT_EQ(decoy[static_cast<std::size_t>(i)],
                  conventional[static_cast<std::size_t>(i)])
            << i;
        EXPECT_EQ(nested_only[static_cast<std::size_t>(i)],
                  conventional[static_cast<std::size_t>(i)])
            << i;
        EXPECT_EQ(nested_before_top[static_cast<std::size_t>(i)],
                  basis[static_cast<std::size_t>(i)])
            << i;
        EXPECT_EQ(from_lengths[static_cast<std::size_t>(i)],
                  conventional[static_cast<std::size_t>(i)])
            << i;
        EXPECT_EQ(from_basis[static_cast<std::size_t>(i)],
                  basis[static_cast<std::size_t>(i)])
            << i;
    }
    EXPECT_EQ(from_turned[0], 0.0);
    EXPECT_EQ(from_turned[1], 10.0);
    EXPECT_EQ(from_turned[5], 10.0);
    EXPECT_EQ(from_turned[6], 10.0);
    EXPECT_NE(from_turned[0], 10.0);
    std::filesystem::remove_all(dir);
}

TEST(ReadConLoaderTest, DegenerateConAngleIsRefused)
{
    gpr::InputParameters parameters;
    EXPECT_THROW(gpr::io::setCellDimensionsFromLengthsAndAngles(
                     {4.0, 5.0, 6.0}, {90.0, 90.0, 0.0}, parameters),
                 std::invalid_argument);
}

TEST(ReadConLoaderTest, OrthogonalAnglesStayBitExactDiagonal)
{
    gpr::InputParameters parameters;
    gpr::io::setCellDimensionsFromLengthsAndAngles(
        {25.0, 25.0, 25.0}, {90.0, 90.0, 90.0}, parameters);
    EXPECT_TRUE(
        gpr::geometry::cellIsVacuumBox(parameters.cell_dimensions.value));
    EXPECT_EQ(parameters.cell_dimensions.value[0], 25.0);
    EXPECT_EQ(parameters.cell_dimensions.value[1], 0.0);
    EXPECT_EQ(parameters.cell_dimensions.value[3], 0.0);
    EXPECT_EQ(parameters.cell_dimensions.value[4], 25.0);
    EXPECT_EQ(parameters.cell_dimensions.value[8], 25.0);
}

void seedTwoAtomConfig(gpr::AtomsConfiguration& atoms_config)
{
    atoms_config.clear();
    atoms_config.positions.resize(1, 6);
    atoms_config.positions << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    atoms_config.is_frozen.resize(1, 2);
    atoms_config.is_frozen << MOVING_ATOM, MOVING_ATOM;
    atoms_config.type.resize(1, 2);
    atoms_config.type << 0, 1;
    atoms_config.id.resize(1, 2);
    atoms_config.id << 0, 1;
    atoms_config.atomicNrs.resize(1, 2);
    atoms_config.atomicNrs << 6, 1;
}

TEST(ReadConLoaderTest, VacuumBoxCellDimensionsStayOffAtomsConfig)
{
    gpr::AtomsConfiguration atoms_config;
    seedTwoAtomConfig(atoms_config);
    gpr::InputParameters parameters;
    parameters.actdist_fro.value = -1.0;
    parameters.cell_dimensions.value[0] = 25.0;
    parameters.cell_dimensions.value[4] = 25.0;
    parameters.cell_dimensions.value[8] = 25.0;
    gpr::Coord midpoint = atoms_config.positions;
    std::unordered_map<std::string, gpr::Index_t> atomtypes = {{"Z6", 0},
                                                               {"Z1", 1}};

    gpr::io::initializeAtomsConfiguration(midpoint, parameters, atomtypes,
                                          atoms_config);

    EXPECT_TRUE(
        gpr::geometry::cellIsVacuumBox(parameters.cell_dimensions.value));
    for (int i = 0; i < 9; ++i) {
        EXPECT_EQ(atoms_config.cell[i], 0.0) << "cell[" << i << "]";
    }
}

TEST(ReadConLoaderTest, ExplicitNonperiodicGeometryIgnoresVacuumBoxLength)
{
    gpr::AtomsConfiguration atoms_config;
    seedTwoAtomConfig(atoms_config);
    gpr::InputParameters parameters;
    parameters.actdist_fro.value = -1.0;
    parameters.gp_nonperiodic.value = 1;
    for (const int i: {0, 4, 8}) {
        parameters.cell_dimensions.value[i] = 30.0;
        atoms_config.cell[i] = 30.0;
    }
    const gpr::Coord midpoint = atoms_config.positions;
    const std::unordered_map<std::string, gpr::Index_t> atomtypes = {{"Z6", 0},
                                                                     {"Z1", 1}};
    gpr::io::initializeAtomsConfiguration(midpoint, parameters, atomtypes,
                                          atoms_config);
    for (const double entry: atoms_config.cell)
        EXPECT_DOUBLE_EQ(entry, 0.0);
    EXPECT_TRUE(atoms_config.positions.isApprox(midpoint, 0.0));
    EXPECT_DOUBLE_EQ(parameters.cell_dimensions.value[0], 30.0);
}

TEST(ReadConLoaderTest, NonperiodicGpAndCovarianceShareTheCanonicalGeometry)
{
    gpr::AtomsConfiguration atoms;
    seedTwoAtomConfig(atoms);
    gpr::InputParameters parameters;
    parameters.actdist_fro.value = -1.0;
    for (const int i: {0, 4, 8})
        parameters.cell_dimensions.value[i] = 30.0;
    const std::unordered_map<std::string, gpr::Index_t> atomtypes = {{"Z6", 0},
                                                                     {"Z1", 1}};
    gpr::io::initializeAtomsConfiguration(atoms.positions, parameters,
                                          atomtypes, atoms);
    parameters.gp_nonperiodic.value = 1;
    gpr::GaussianProcessRegression gp;
    gp.initialize(parameters, atoms);
    for (const double entry: gp.getAtomsConfig().cell)
        EXPECT_DOUBLE_EQ(entry, 0.0);
    for (const double entry:
         gp.getSexpAtCovarianceFunction().getConfInfo().cell)
        EXPECT_DOUBLE_EQ(entry, 0.0);
    EXPECT_DOUBLE_EQ(atoms.cell[0], 30.0);
}

TEST(ReadConLoaderTest, CubicLatticeCellDimensionsCopyOntoAtomsConfig)
{
    gpr::AtomsConfiguration atoms_config;
    seedTwoAtomConfig(atoms_config);
    gpr::InputParameters parameters;
    parameters.actdist_fro.value = -1.0;
    parameters.cell_dimensions.value[0] = 10.0;
    parameters.cell_dimensions.value[4] = 10.0;
    parameters.cell_dimensions.value[8] = 10.0;
    gpr::Coord midpoint = atoms_config.positions;
    std::unordered_map<std::string, gpr::Index_t> atomtypes = {{"Z6", 0},
                                                               {"Z1", 1}};

    gpr::io::initializeAtomsConfiguration(midpoint, parameters, atomtypes,
                                          atoms_config);

    EXPECT_TRUE(gpr::geometry::cellIsMicLattice(atoms_config.cell));
    EXPECT_EQ(atoms_config.cell[0], 10.0);
    EXPECT_EQ(atoms_config.cell[4], 10.0);
    EXPECT_EQ(atoms_config.cell[8], 10.0);
}

TEST(ReadConLoaderTest, ElementAtomTypesNumberElementsInOrderOfFirstAppearance)
{
    const int atomic_nrs[6] = {8, 1, 1, 8, 6, 1};
    EXPECT_EQ(gpr::io::elementAtomTypes<int>(atomic_nrs, 6),
              (std::vector<int>{0, 1, 1, 0, 2, 1}));
    EXPECT_TRUE(gpr::io::elementAtomTypes<int>(atomic_nrs, 0).empty());
}

TEST(ReadConLoaderTest, TypesAFrameByElementInOrderOfFirstAppearance)
{
    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(
        "bench_data/baker/endpoints/03_h2co/reactant.con");
    ASSERT_NE(frame, nullptr);
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    ASSERT_NE(cf, nullptr);
    gpr::AtomsConfiguration config;
    gpr::Coord position;
    gpr::InputParameters parameters;
    gpr::io::loadAtomsConfigurationFromFrame(*cf, config, position, parameters);
    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);
    const std::vector<gpr::Index_t> atomic_nrs(
        config.atomicNrs.data(),
        config.atomicNrs.data() + config.atomicNrs.size());
    const std::vector<gpr::Index_t> types(
        config.type.data(), config.type.data() + config.type.size());
    EXPECT_EQ(atomic_nrs, (std::vector<gpr::Index_t>{6, 8, 1, 1}));
    EXPECT_EQ(types, (std::vector<gpr::Index_t>{0, 1, 2, 2}));
}

TEST(ReadConLoaderTest, RetainsInputIsotopeMassesThroughConfigurationCopy)
{
    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(
        "bench_data/baker/endpoints/01_hcn/reactant.con");
    ASSERT_NE(frame, nullptr);
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    ASSERT_NE(cf, nullptr);
    Eigen::VectorXd expected(cf->num_atoms);
    for (std::size_t atom = 0; atom < cf->num_atoms; ++atom) {
        expected(atom) = cf->atoms[atom].mass + 0.125 * (atom + 1);
        cf->atoms[atom].mass = expected(atom);
    }
    gpr::AtomsConfiguration config;
    gpr::Coord position;
    gpr::InputParameters parameters;
    gpr::io::loadAtomsConfigurationFromFrame(*cf, config, position, parameters);
    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);
    EXPECT_EQ(config.atomic_masses, expected);
    gpr::AtomsConfiguration copied;
    copied.copy(config);
    config.clear();
    EXPECT_EQ(config.atomic_masses.size(), 0);
    EXPECT_EQ(copied.atomic_masses, expected);
}

TEST(ReadConLoaderTest, BakerVacuumBoxStaysOffMicCell)
{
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
    EXPECT_TRUE(
        gpr::geometry::cellIsVacuumBox(parameters.cell_dimensions.value));
    for (int i = 0; i < 9; ++i) {
        EXPECT_EQ(atoms_config.cell[i], 0.0) << "cell[" << i << "]";
    }
}

}  // namespace

#include <sstream>

namespace gpr::io {
void loadEnvironmentAtomTypes(std::istream& input,
                              gpr::AtomsConfiguration& atoms_config,
                              const gpr::InputParameters& parameters);
}

namespace {

gpr::AtomsConfiguration environmentLoaderConfig()
{
    gpr::AtomsConfiguration config;
    config.positions.resize(1, 9);
    config.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    config.is_frozen.resize(1, 3);
    config.is_frozen << MOVING_ATOM, MOVING_ATOM, FROZEN_ATOM;
    config.type.resize(1, 3);
    config.type.setZero();
    config.id.resize(1, 3);
    config.id << 0, 1, 2;
    config.atomicNrs.resize(1, 3);
    config.atomicNrs.setConstant(1);
    return config;
}

TEST(ReadConLoaderTest, EnvironmentTypesReachMovingAndFrozenPairs)
{
    auto config = environmentLoaderConfig();
    gpr::InputParameters parameters;
    parameters.actdist_fro.value = 5.0;
    std::istringstream input("# atom Z environment\n0 1 4\n1 1 9\n2 1 9\n");
    gpr::io::loadEnvironmentAtomTypes(input, config, parameters);
    ASSERT_EQ(config.atoms_mov.type.size(), 2);
    ASSERT_EQ(config.atoms_froz_active.type.size(), 1);
    EXPECT_NE(config.type(0, 0), config.type(0, 1));
    EXPECT_EQ(config.type(0, 1), config.type(0, 2));
    EXPECT_EQ(config.atoms_mov.type(0, 0), config.type(0, 0));
    EXPECT_EQ(config.atoms_mov.type(0, 1), config.type(0, 1));
    EXPECT_EQ(config.atoms_froz_active.type(0, 0), config.type(0, 2));
    EXPECT_NE(config.pairtype(config.type(0, 0), config.type(0, 2)),
              config.pairtype(config.type(0, 1), config.type(0, 2)));
    EXPECT_DOUBLE_EQ(config.positions(0, 6), 2.0);
    EXPECT_EQ(config.is_frozen(0, 2), FROZEN_ATOM);
}

TEST(ReadConLoaderTest, EnvironmentTypesReplaceTheChemicalPairCount)
{
    gpr::AtomsConfiguration config;
    config.positions.resize(1, 12);
    config.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        1.0;
    config.is_frozen.resize(1, 4);
    config.is_frozen.setConstant(MOVING_ATOM);
    config.type.resize(1, 4);
    config.type << 0, 1, 2, 2;
    config.id.resize(1, 4);
    config.id << 0, 1, 2, 3;
    config.atomicNrs.resize(1, 4);
    config.atomicNrs << 6, 8, 1, 1;
    gpr::InputParameters parameters;
    const std::unordered_map<std::string, gpr::Index_t> chemical_types = {
        {"C", 0}, {"O", 1}, {"H", 2}};
    gpr::io::initializeAtomsConfiguration(config.positions, parameters,
                                          chemical_types, config);
    ASSERT_EQ(config.n_pt, 4u);

    std::istringstream input("0 6 1\n1 8 2\n2 1 0\n3 1 0\n");
    gpr::io::loadEnvironmentAtomTypes(input, config, parameters);
    EXPECT_EQ(config.n_pt, 4u);
    std::set<int> pairs;
    for (Eigen::Index i = 0; i < config.pairtype.rows(); ++i)
        for (Eigen::Index j = 0; j < config.pairtype.cols(); ++j)
            if (config.pairtype(i, j) != EMPTY)
                pairs.insert(config.pairtype(i, j));
    EXPECT_EQ(pairs, (std::set<int>{0, 1, 2, 3}));
    EXPECT_EQ(config.pairtype(config.type(0, 0), config.type(0, 0)), EMPTY);
    EXPECT_EQ(config.pairtype(config.type(0, 1), config.type(0, 1)), EMPTY);
}

TEST(ReadConLoaderTest, ReloadedEnvironmentTypesKeepOnlyPopulatedFrozenPairs)
{
    auto config = environmentLoaderConfig();
    gpr::InputParameters parameters;
    parameters.actdist_fro.value = 5.0;
    std::istringstream distinct("0 1 4\n1 1 9\n2 1 9\n");
    gpr::io::loadEnvironmentAtomTypes(distinct, config, parameters);
    ASSERT_EQ(config.n_pt, 2u);

    for (int repetition = 0; repetition < 3; ++repetition) {
        std::istringstream merged("0 1 0\n1 1 0\n2 1 0\n");
        gpr::io::loadEnvironmentAtomTypes(merged, config, parameters);
        EXPECT_EQ(config.n_pt, 1u);
        ASSERT_EQ(config.pairtype.size(), 1);
        EXPECT_EQ(config.pairtype(0, 0), 0);
        EXPECT_EQ(config.atoms_mov.type.size(), 2);
        ASSERT_EQ(config.atoms_froz_active.type.size(), 1);
        EXPECT_EQ(config.atoms_froz_inactive.type.size(), 0);
        EXPECT_EQ(config.atoms_froz_active.type(0, 0), 0u);
        EXPECT_DOUBLE_EQ(config.atoms_froz_active.positions(0, 0), 2.0);
    }
}

TEST(ReadConLoaderTest, InvalidEnvironmentTypesLeaveTheConfigurationIntact)
{
    gpr::InputParameters parameters;
    for (const char* text:
         {"0 1 0\n1 1 1\n", "0 1 0\n0 1 1\n2 1 1\n", "0 1 0\n1 8 1\n2 1 1\n",
          "0 1 -1\n1 1 1\n2 1 1\n", "0 1 0 junk\n1 1 1\n2 1 1\n"}) {
        auto config = environmentLoaderConfig();
        std::istringstream input(text);
        EXPECT_THROW(
            gpr::io::loadEnvironmentAtomTypes(input, config, parameters),
            std::invalid_argument)
            << text;
        EXPECT_EQ(config.type.sum(), 0u);
        EXPECT_DOUBLE_EQ(config.positions(0, 6), 2.0);
    }
}

TEST(ReadConLoaderTest, EnvironmentTypeCannotMixElements)
{
    auto config = environmentLoaderConfig();
    config.atomicNrs(0, 2) = 8;
    gpr::InputParameters parameters;
    std::istringstream input("0 1 0\n1 1 1\n2 8 1\n");
    EXPECT_THROW(gpr::io::loadEnvironmentAtomTypes(input, config, parameters),
                 std::invalid_argument);
    EXPECT_EQ(config.type.sum(), 0u);
}

TEST(ReadConLoaderTest,
     InProcessEnvironmentTypesSeparateReactiveAndSpectatorAtoms)
{
    gpr::geometry::EnvironmentDescriptorKind parsed =
        gpr::geometry::EnvironmentDescriptorKind::Knn;
    EXPECT_TRUE(
        gpr::geometry::tryParseEnvironmentDescriptorSpec("knn+soap", parsed));
    EXPECT_EQ(parsed, gpr::geometry::EnvironmentDescriptorKind::KnnSoap);
    EXPECT_TRUE(
        gpr::geometry::tryParseEnvironmentDescriptorSpec("rgdesc:ace", parsed));
    EXPECT_EQ(parsed, gpr::geometry::EnvironmentDescriptorKind::Ace);
    EXPECT_TRUE(gpr::geometry::hasExplicitRgdescDescriptorPrefix("rgdesc:ace"));
    EXPECT_FALSE(gpr::geometry::hasExplicitRgdescDescriptorPrefix("knn+soap"));
    EXPECT_TRUE(gpr::geometry::isInProcessEnvironmentTypesSpec("rgdesc:soap"));
    EXPECT_TRUE(gpr::geometry::isInProcessEnvironmentTypesSpec("knn+ace"));
    EXPECT_FALSE(
        gpr::geometry::isInProcessEnvironmentTypesSpec("environments.dat"));

    // 5-atom molecular transfer:
    // atom 0: C at (0,0,0), atom 1: O at (2.6,0,0),
    // atom 2: transferring H (bonded to C in reactant, to O in product),
    // atoms 3 & 4: mirror-symmetric spectator C-H hydrogens.
    gpr::geometry::EnvironmentFrame reactant;
    reactant.atomic_numbers = {6, 8, 1, 1, 1};
    reactant.positions.resize(15);
    reactant.positions << 0.0, 0.0, 0.0, 2.6, 0.0, 0.0, 1.05, 0.0, 0.0, -0.60,
        0.90, 0.0, -0.60, -0.90, 0.0;

    gpr::geometry::EnvironmentFrame product = reactant;
    product.positions.segment<3>(6) << 1.65, 0.0, 0.0;

    std::vector<std::string> specs = {"knn", "rgdesc:knn"};
#ifdef GPR_HAS_RGDESC
    specs.insert(specs.end(), {"soap", "ace", "knn+soap", "knn+ace",
                               "rgdesc:soap", "rgdesc:ace"});
#endif
    for (const std::string& spec: specs) {
        SCOPED_TRACE(spec);
        gpr::geometry::EnvironmentDescriptorKind kind =
            gpr::geometry::EnvironmentDescriptorKind::Knn;
        ASSERT_TRUE(
            gpr::geometry::tryParseEnvironmentDescriptorSpec(spec, kind));
        gpr::geometry::EnvironmentAtomTypesOptions opts;
        opts.descriptor = kind;
        const auto assigned = gpr::geometry::assignEnvironmentAtomTypes(
            {reactant, product}, opts);
        ASSERT_EQ(assigned.types.size(), 5u);
        ASSERT_EQ(assigned.base_types.size(), 5u);
        // Transferring H (index 2) is reactive; spectator hydrogens (3, 4)
        // share a distinct non-reactive type and base role.
        EXPECT_NE(assigned.types[2], assigned.types[3]);
        EXPECT_NE(assigned.base_types[2], assigned.base_types[3]);
        EXPECT_EQ(assigned.types[3], assigned.types[4]);
        EXPECT_EQ(assigned.base_types[3], assigned.base_types[4]);

        // Rigid rotation and translation leave the classification invariant.
        const double angle = 0.73;
        Eigen::Matrix3d rotation;
        rotation << std::cos(angle), -std::sin(angle), 0.0, std::sin(angle),
            std::cos(angle), 0.0, 0.0, 0.0, 1.0;
        const Eigen::Vector3d shift(3.5, -1.2, 4.1);
        auto transform = [&](const gpr::geometry::EnvironmentFrame& frame) {
            auto moved = frame;
            for (int atom = 0; atom < 5; ++atom) {
                moved.positions.segment<3>(3 * atom) =
                    rotation * frame.positions.segment<3>(3 * atom) + shift;
            }
            return moved;
        };
        const auto moved = gpr::geometry::assignEnvironmentAtomTypes(
            {transform(reactant), transform(product)}, opts);
        EXPECT_EQ(moved.types, assigned.types);
        EXPECT_EQ(moved.base_types, assigned.base_types);

        // Loader applies the in-process spec onto AtomsConfiguration and sets
        // pair_type_parent for tied base length scales.
        gpr::AtomsConfiguration cfg;
        cfg.positions = reactant.positions.transpose();
        cfg.atomicNrs.resize(1, 5);
        cfg.is_frozen.resize(1, 5);
        cfg.type.resize(1, 5);
        cfg.id.resize(1, 5);
        for (int atom = 0; atom < 5; ++atom) {
            cfg.atomicNrs(0, atom) = reactant.atomic_numbers[atom];
            cfg.is_frozen(0, atom) = MOVING_ATOM;
            cfg.type(0, atom) = 0;
            cfg.id(0, atom) = atom;
        }
        gpr::InputParameters parameters;
        gpr::io::loadEnvironmentAtomTypesOrDescriptor(spec, cfg, parameters,
                                                      &product);
        EXPECT_EQ(cfg.type(0, 3), cfg.type(0, 4));
        EXPECT_NE(cfg.type(0, 2), cfg.type(0, 3));
        EXPECT_EQ(cfg.pair_type_parent.size(),
                  static_cast<std::size_t>(cfg.n_pt));
    }

    auto intact = environmentLoaderConfig();
    gpr::InputParameters parameters;
    EXPECT_THROW(gpr::io::loadEnvironmentAtomTypesOrDescriptor(
                     "rgdesc:unknown", intact, parameters),
                 std::invalid_argument);
    EXPECT_EQ(intact.type.sum(), 0u);
}

TEST(ReadconAbiTest, LoadedLibraryMatchesTheHeaderStamp)
{
    const auto header = gpr::readcon_abi::headerStamp();
    const auto library = gpr::readcon_abi::libraryStamp();
    RecordProperty("header_stamp", gpr::readcon_abi::describe(header));
    RecordProperty("library_stamp", gpr::readcon_abi::describe(library));
    EXPECT_EQ(header.major, static_cast<std::uint32_t>(GPR_READCON_ABI_MAJOR));
    EXPECT_TRUE(gpr::readcon_abi::mismatch(header, library).empty())
        << gpr::readcon_abi::mismatch(header, library);
    EXPECT_NO_THROW(gpr::readcon_abi::requireCompatibleLibrary());
}

TEST(ReadconAbiTest, MismatchedStampsAreRefusedWithBothNamed)
{
    const gpr::readcon_abi::Stamp header{1, 2, 1};
    EXPECT_TRUE(gpr::readcon_abi::mismatch(header, {1, 2, 1}).empty());
    EXPECT_TRUE(gpr::readcon_abi::mismatch(header, {1, 5, 1}).empty());
    for (const gpr::readcon_abi::Stamp library:
         {gpr::readcon_abi::Stamp{2, 2, 1}, gpr::readcon_abi::Stamp{1, 1, 1},
          gpr::readcon_abi::Stamp{1, 2, 2}}) {
        const std::string message = gpr::readcon_abi::mismatch(header, library);
        EXPECT_NE(message.find("readcon-core.h 1.2 layout 1"),
                  std::string::npos)
            << message;
        EXPECT_NE(
            message.find("reports " + gpr::readcon_abi::describe(library)),
            std::string::npos)
            << message;
    }
}

TEST(ReadConLoaderTest, ForcesRoundTripAndTheBandIsRereadByTrajectory)
{
    const auto dir =
        std::filesystem::temp_directory_path() / "gpr-readcon-band-roundtrip";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto path = dir / "band.con";
    const double cell[3] = {12.0, 12.0, 12.0};
    const double angles[3] = {90.0, 90.0, 90.0};
    const double force[3] = {0.1, -0.2, 0.3};
    readcon::RKRConFrameBuilder* builder =
        readcon::rkr_frame_new(cell, angles, "round trip", nullptr, "", "");
    ASSERT_NE(builder, nullptr);
    ASSERT_EQ(readcon::rkr_frame_builder_set_energy(builder, -1.25), 0);
    ASSERT_EQ(readcon::rkr_frame_builder_set_neb_band(builder, 0), 0);
    ASSERT_EQ(readcon::rkr_frame_builder_set_neb_bead(builder, 1), 0);
    ASSERT_EQ(readcon::rkr_frame_builder_set_string_metadata(builder, "role",
                                                             "intermediate"),
              0);
    ASSERT_EQ(readcon::rkr_frame_builder_set_scalar_metadata(
                  builder, "fmax", gpr::io::maxAtomicForce(force, 1)),
              0);
    ASSERT_EQ(gpr::io::addAtomWithOptionalForce(builder, "H", 0.0, 0.0, 0.0,
                                                false, 0, 1.008, force),
              0);
    readcon::RKRConFrame* written = readcon::rkr_frame_builder_build(&builder);
    ASSERT_NE(written, nullptr);
    readcon::RKRConFrameWriter* writer =
        readcon::create_writer_from_path_c(path.string().c_str());
    ASSERT_NE(writer, nullptr);
    const readcon::RKRConFrame* batch[] = {written};
    ASSERT_EQ(readcon::rkr_writer_extend(writer, batch, 1), 0);
    readcon::free_rkr_writer(writer);
    readcon::free_rkr_frame(written);

    const readcon::Trajectory trajectory(path, false);
    ASSERT_EQ(trajectory.size(), 1u);
    const readcon::ConFrame frame = trajectory.at(0);
    EXPECT_NEAR(frame.energy(), -1.25, 1e-12);
    EXPECT_NEAR(frame.fmax(), gpr::io::maxAtomicForce(force, 1), 1e-12);
    EXPECT_EQ(frame.neb_bead(), 1u);
    EXPECT_EQ(frame.neb_band(), 0u);
    readcon::CFrame* parsed = readcon::rkr_frame_to_c_frame(frame.get_handle());
    ASSERT_NE(parsed, nullptr);
    const auto measured =
        gpr::io::frameEnergyForces(frame.get_handle(), *parsed);
    readcon::free_c_frame(parsed);
    ASSERT_TRUE(measured.complete);
    EXPECT_NEAR(measured.forces[0], 0.1, 1e-12);
    EXPECT_NEAR(measured.forces[1], -0.2, 1e-12);
    EXPECT_NEAR(measured.forces[2], 0.3, 1e-12);
    std::filesystem::remove_all(dir);
}

gpr::AtomsConfiguration diatomicConfiguration()
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.positions = gpr::Coord::Zero(1, 6);
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type << 0, 1;
    conf.atoms_froz_active.positions.resize(1, 3);
    conf.atoms_froz_active.positions << 0.0, 1.1, 0.2;
    conf.atoms_froz_active.type = gpr::FieldMatrixIdx::Ones(1, 1);
    conf.pairtype.resize(2, 2);
    conf.pairtype << 0, 1, 1, 2;
    conf.n_pt = 3;
    conf.cell[0] = conf.cell[4] = conf.cell[8] = 20.0;
    conf.pair_cutoff = 5.0;
    conf.pair_cutoff_width = 1.0;
    conf.atomicNrs.resize(1, 2);
    conf.atomicNrs.setConstant(1);
    return conf;
}

gpr::Coord diatomicPositions(double separation)
{
    gpr::Coord result(1, 6);
    result << 0.0, 0.0, 0.0, separation, 0.1, 0.0;
    return result;
}

struct HarmonicSample {
    double energy = 0.0;
    Eigen::VectorXd gradient;
    Eigen::VectorXd forces;
};

HarmonicSample harmonicSample(double separation)
{
    const double delta = separation - 4.4;
    HarmonicSample sample;
    sample.energy = 0.5 * delta * delta;
    sample.gradient = Eigen::VectorXd::Zero(6);
    sample.gradient(0) = -delta;
    sample.gradient(3) = delta;
    sample.forces = -sample.gradient;
    return sample;
}

Eigen::VectorXd readConForces(const std::filesystem::path& path, double energy,
                              double separation, const Eigen::VectorXd& forces)
{
    const double cell[3] = {20.0, 20.0, 20.0};
    const double angles[3] = {90.0, 90.0, 90.0};
    const double first[3] = {forces(0), forces(1), forces(2)};
    const double second[3] = {forces(3), forces(4), forces(5)};
    readcon::RKRConFrameBuilder* builder =
        readcon::rkr_frame_new(cell, angles, "force seed", nullptr, "", "");
    if (builder == nullptr) {
        ADD_FAILURE() << "frame builder";
        return {};
    }
    if (readcon::rkr_frame_builder_set_energy(builder, energy) != 0 ||
        gpr::io::addAtomWithOptionalForce(builder, "H", 0.0, 0.0, 0.0, false, 0,
                                          1.008, first) != 0 ||
        gpr::io::addAtomWithOptionalForce(builder, "H", separation, 0.1, 0.0,
                                          false, 1, 1.008, second) != 0) {
        ADD_FAILURE() << "frame atoms";
        return {};
    }
    readcon::RKRConFrame* written = readcon::rkr_frame_builder_build(&builder);
    if (written == nullptr) {
        ADD_FAILURE() << "frame build";
        return {};
    }
    readcon::RKRConFrameWriter* writer =
        readcon::create_writer_from_path_c(path.string().c_str());
    if (writer == nullptr ||
        readcon::rkr_writer_extend(
            writer, std::array<const readcon::RKRConFrame*, 1>{written}.data(),
            1) != 0) {
        if (writer != nullptr) readcon::free_rkr_writer(writer);
        readcon::free_rkr_frame(written);
        ADD_FAILURE() << "frame write";
        return {};
    }
    readcon::free_rkr_writer(writer);
    readcon::free_rkr_frame(written);

    const readcon::Trajectory trajectory(path, false);
    if (trajectory.size() != 1u) {
        ADD_FAILURE() << "frame count";
        return {};
    }
    const readcon::ConFrame frame = trajectory.at(0);
    readcon::CFrame* parsed = readcon::rkr_frame_to_c_frame(frame.get_handle());
    if (parsed == nullptr) {
        ADD_FAILURE() << "frame parse";
        return {};
    }
    const auto measured =
        gpr::io::frameEnergyForces(frame.get_handle(), *parsed);
    readcon::free_c_frame(parsed);
    if (!measured.complete || std::abs(measured.energy - energy) > 1e-12) {
        ADD_FAILURE() << "frame energy";
        return {};
    }
    return Eigen::Map<const Eigen::VectorXd>(
        measured.forces.data(),
        static_cast<Eigen::Index>(measured.forces.size()));
}

void fitDiatomic(gpr::GaussianProcessRegression& model,
                 const gpr::Observation& training,
                 const gpr::AtomsConfiguration& conf)
{
    gpr::InputParameters parameters;
    parameters.sigma2.value = 1e-6;
    parameters.jitter_sigma2.value = 0.0;
    model.initialize(parameters, conf);
    model.setHssvdBackend(false);
    model.setDisableOutputNormalization(true);
    model.setHyperparameters(training, conf);
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.2);
    ASSERT_EQ(model.getSexpAtCovarianceFunction().getLengthScaleRef().size(),
              3);
    model.getSexpAtCovarianceFunction().getLengthScaleRef() << 0.3, 0.4, 0.5;
    model.updateModelWithFullData(training);
}

struct SurfacePrediction {
    double energy = 0.0;
    Eigen::VectorXd gradient;
    double energy_variance = 0.0;
    Eigen::VectorXd gradient_variance;
};

SurfacePrediction predictSurface(gpr::GaussianProcessRegression& model,
                                 const gpr::Coord& row)
{
    gpr::Observation query;
    query.R = row;
    model.calculatePotentialDispatched(query);
    SurfacePrediction out;
    out.energy = query.E(0, 0);
    out.gradient = query.G.row(0).transpose();
    model.calculateVarianceDispatched(query);
    out.energy_variance = query.E(0, 0);
    out.gradient_variance = query.G.row(0).transpose();
    return out;
}

void expectExportedForceMatchesEnergySlope(
    gpr::GaussianProcessRegression& model, const gpr::Coord& row)
{
    gpr::Observation query;
    query.R = row;
    model.calculatePotentialDispatched(query);
    constexpr double step = 1e-5;
    gpr::Observation plus;
    gpr::Observation minus;
    plus.R = row;
    minus.R = row;
    plus.R(0, 3) += step;
    minus.R(0, 3) -= step;
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    const double derivative = (plus.E(0, 0) - minus.E(0, 0)) / (2.0 * step);

    pot::GprMeanPotential surface(model);
    std::vector<double> forces(6, 0.0);
    double energy = 0.0;
    double variance = 0.0;
    const int species[2] = {1, 1};
    std::array<double, 9> box{};
    const auto& cell = model.getAtomsConfig().cell;
    for (int i = 0; i < 9; ++i)
        box[static_cast<std::size_t>(i)] = cell[i];
    surface.force(2, row.data(), species, forces.data(), &energy, &variance,
                  box.data());
    EXPECT_NEAR(energy, query.E(0, 0), 1e-9);
    EXPECT_NEAR(forces[3], -query.G(0, 3), 1e-9);
    EXPECT_NEAR(forces[3], -derivative, 1e-5);
    // Variance is unchanged by the force sign. A negated copy would be the
    // wrong component variance whenever the component is not zero.
    gpr::Observation variance_query;
    variance_query.R = row;
    model.calculateVarianceDispatched(variance_query);
    const double gradient_variance = variance_query.G(0, 3);
    EXPECT_GT(gradient_variance, 0.0);
}

TEST(ReadConLoaderTest, ConForceSeedMatchesAnalyticGradientTraining)
{
    const auto dir =
        std::filesystem::temp_directory_path() / "gpr-con-force-seed";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const double separations[] = {3.9, 4.5, 5.2};
    gpr::Observation from_forces;
    gpr::Observation from_gradients;
    from_forces.R.resize(3, 6);
    from_gradients.R.resize(3, 6);
    from_forces.E.resize(1, 3);
    from_gradients.E.resize(1, 3);
    from_forces.G = gpr::Coord::Zero(3, 6);
    from_gradients.G = gpr::Coord::Zero(3, 6);
    for (int i = 0; i < 3; ++i) {
        const HarmonicSample sample = harmonicSample(separations[i]);
        const auto path = dir / ("frame-" + std::to_string(i) + ".con");
        const Eigen::VectorXd loaded =
            readConForces(path, sample.energy, separations[i], sample.forces);
        ASSERT_EQ(loaded.size(), sample.forces.size());
        for (Eigen::Index k = 0; k < loaded.size(); ++k)
            EXPECT_NEAR(loaded(k), sample.forces(k), 1e-12);
        const Eigen::VectorXd trained =
            gpr::io::energyGradientFromConForces(loaded);
        const gpr::Coord row = diatomicPositions(separations[i]);
        from_forces.R.row(i) = row;
        from_gradients.R.row(i) = row;
        from_forces.E(0, i) = sample.energy;
        from_gradients.E(0, i) = sample.energy;
        from_forces.G.row(i) = trained.transpose();
        from_gradients.G.row(i) = sample.gradient.transpose();
        EXPECT_LT((trained - sample.gradient).norm(), 1e-9)
            << "CON forces entered the gradient slot without a sign flip";
    }

    const gpr::AtomsConfiguration conf = diatomicConfiguration();
    gpr::GaussianProcessRegression force_model;
    gpr::GaussianProcessRegression gradient_model;
    fitDiatomic(force_model, from_forces, conf);
    fitDiatomic(gradient_model, from_gradients, conf);

    for (const double separation: {5.2, 4.9}) {
        SCOPED_TRACE(separation);
        const gpr::Coord row = diatomicPositions(separation);
        const SurfacePrediction force_pred = predictSurface(force_model, row);
        const SurfacePrediction gradient_pred =
            predictSurface(gradient_model, row);
        EXPECT_NEAR(force_pred.energy, gradient_pred.energy, 1e-8);
        EXPECT_NEAR(force_pred.energy_variance, gradient_pred.energy_variance,
                    1e-8);
        ASSERT_EQ(force_pred.gradient.size(), gradient_pred.gradient.size());
        EXPECT_LT((force_pred.gradient - gradient_pred.gradient).norm(), 1e-8);
        EXPECT_LT(
            (force_pred.gradient_variance - gradient_pred.gradient_variance)
                .norm(),
            1e-8);
    }

    expectExportedForceMatchesEnergySlope(force_model, diatomicPositions(4.9));
    std::filesystem::remove_all(dir);
}

// A second load with nn_frozen 0 rebuilds the frozen sets from the
// current positions. Atoms the first load left active, including one
// that has since moved, are not still active. The second load matches
// a fresh load of the same frame: the same active set, the same pair
// types, and the same nn_frozen.
TEST(ReadConLoaderTest,
     SecondLoadWithNnFrozenZeroMatchesFreshActiveSetPairsAndNnFrozen)
{
    const auto load = [](gpr::AtomsConfiguration& atoms,
                         const gpr::Coord& frame) {
        atoms.positions = frame;
        atoms.is_frozen.resize(1, 3);
        atoms.is_frozen << MOVING_ATOM, FROZEN_ATOM, FROZEN_ATOM;
        atoms.type.resize(1, 3);
        atoms.type << 0, 1, 2;
        gpr::InputParameters parameters;
        parameters.actdist_fro.value = 2.0;
        parameters.nn_frozen.value = 0;
        parameters.nn_auto.value = 1;
        gpr::Coord moving(1, 3);
        moving << 0.0, 0.0, 0.0;
        const std::unordered_map<std::string, gpr::Index_t> types = {
            {"M", 0}, {"A", 1}, {"B", 2}};
        gpr::io::initializeAtomsConfiguration(moving, parameters, types, atoms);
    };

    gpr::Coord first(1, 9);
    first << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 10.0, 0.0, 0.0;
    gpr::AtomsConfiguration reloaded;
    load(reloaded, first);
    ASSERT_EQ(reloaded.atoms_froz_active.type.size(), 1);
    EXPECT_DOUBLE_EQ(reloaded.atoms_froz_active.positions(0, 0), 1.0);

    gpr::Coord swapped(1, 9);
    swapped << 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 3.0, 0.0, 0.0;
    load(reloaded, swapped);

    gpr::AtomsConfiguration fresh;
    load(fresh, swapped);

    for (Eigen::Index i = 0; i < reloaded.atoms_froz_active.type.size(); ++i)
        EXPECT_NE(reloaded.atoms_froz_active.positions(0, 3 * i), 1.0)
            << "first-load atom stayed active";
    ASSERT_EQ(reloaded.atoms_froz_active.type.size(),
              fresh.atoms_froz_active.type.size());
    EXPECT_EQ(reloaded.atoms_froz_active.positions,
              fresh.atoms_froz_active.positions);
    EXPECT_EQ(reloaded.atoms_froz_active.type, fresh.atoms_froz_active.type);
    EXPECT_EQ(reloaded.n_pt, fresh.n_pt);
    EXPECT_EQ(reloaded.pairtype, fresh.pairtype);
    EXPECT_EQ(reloaded.nn_frozen, fresh.nn_frozen);
    EXPECT_EQ(reloaded.atoms_froz_active.type.size(), 0);
}

#ifdef USE_READCON_DB
TEST(ReadConLoaderTest, CorpusSelectsTheIngestedComposition)
{
    const auto dir =
        std::filesystem::temp_directory_path() / "gpr-readcon-ingest";
    std::filesystem::remove_all(dir);
    const auto tree = dir / "tree";
    std::filesystem::create_directories(tree / "h");
    std::filesystem::create_directories(tree / "he");
    const auto write = [](const std::filesystem::path& path, const char* symbol,
                          double mass) {
        const double cell[3] = {10.0, 10.0, 10.0};
        const double angles[3] = {90.0, 90.0, 90.0};
        const double force[3] = {0.0, 0.0, 0.1};
        readcon::RKRConFrameBuilder* builder =
            readcon::rkr_frame_new(cell, angles, "ingest", nullptr, "", "");
        ASSERT_NE(builder, nullptr);
        ASSERT_EQ(readcon::rkr_frame_builder_set_energy(builder, -0.5), 0);
        ASSERT_EQ(gpr::io::addAtomWithOptionalForce(builder, symbol, 0.0, 0.0,
                                                    0.0, false, 0, mass, force),
                  0);
        readcon::RKRConFrame* frame =
            readcon::rkr_frame_builder_build(&builder);
        ASSERT_NE(frame, nullptr);
        readcon::RKRConFrameWriter* writer =
            readcon::create_writer_from_path_c(path.string().c_str());
        ASSERT_NE(writer, nullptr);
        const readcon::RKRConFrame* batch[] = {frame};
        ASSERT_EQ(readcon::rkr_writer_extend(writer, batch, 1), 0);
        readcon::free_rkr_writer(writer);
        readcon::free_rkr_frame(frame);
    };
    write(tree / "h" / "a.con", "H", 1.008);
    write(tree / "he" / "a.con", "He", 4.0026);
    const auto corpus = dir / "corpus";
    ASSERT_EQ(gpr::io::ingestConDirectory(corpus.string(), tree.string()), 2u);
    readcon_db::Corpus db(corpus.string().c_str(), true);
    char formula[64];
    ASSERT_EQ(rkrdb_frame_formula(db.id(), 1, 0, formula, sizeof formula),
              RKRDB_OK);
    ASSERT_EQ(rkrdb_select_campaign(db.id(), -1, nullptr, 0,
                                    std::numeric_limits<std::uint32_t>::max(),
                                    formula, 0.0, 0.0, 0, 0.0, 0.0, 0, nullptr,
                                    0, 0, 1, 0),
              RKRDB_OK);
    EXPECT_EQ(rkrdb_result_count(db.id()), 1);
    const auto baker =
        std::filesystem::path("bench_data/baker/endpoints-irc/01_hcn");
    if (std::filesystem::is_directory(baker)) {
        const auto baker_corpus = dir / "baker";
        EXPECT_GE(
            gpr::io::ingestConDirectory(baker_corpus.string(), baker.string()),
            2u);
    }
    std::filesystem::remove_all(dir);
}
#endif

}  // namespace
