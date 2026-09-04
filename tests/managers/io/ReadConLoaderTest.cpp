// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../../gpr/Enums.h"
#include "../../../gpr/auxiliary/MinImage.h"
#include "../../../managers/io/ReadConLoader.h"

#ifdef USE_READCON
#include "readcon-core.h"
#endif

namespace {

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

#ifdef USE_READCON
TEST(ReadConLoaderTest, BakerConVacuumBoxLeavesMicCellZero)
{
    const char* path = "bench_data/baker/endpoints/01_hcn/reactant.con";
    std::ifstream probe(path);
    ASSERT_TRUE(probe.good())
        << path << " missing from meson project_source_root";

    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(path);
    ASSERT_NE(frame, nullptr);
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    ASSERT_NE(cf, nullptr);

    gpr::AtomsConfiguration atoms_config;
    gpr::Coord R_init;
    gpr::InputParameters parameters;
    gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms_config, R_init,
                                             parameters);
    EXPECT_TRUE(gpr::geometry::conCellIsOracleVacuum(cf->cell, cf->angles));
    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);

    for (int i = 0; i < 9; ++i) {
        EXPECT_EQ(atoms_config.cell[i], 0.0)
            << "atoms_config.cell[" << i << "]";
        EXPECT_EQ(parameters.cell_dimensions.value[i], 0.0)
            << "cell_dimensions[" << i << "]";
    }
    EXPECT_FALSE(gpr::geometry::cellIsMicLattice(atoms_config.cell));
}

TEST(ReadConLoaderTest, CubicTenAngstromConStaysOnMic)
{
    const std::string path =
        std::string(::testing::TempDir()) + "/mic_cubic_10.con";
    {
        std::ofstream out(path);
        out << "Generated by ASE\n"
               "preBox_header_2\n"
               "10.000000   10.000000   10.000000\n"
               "90.000000   90.000000   90.000000\n"
               "postBox_header_1\n"
               "postBox_header_2\n"
               "1\n"
               "2\n"
               "1.008\n"
               "H\n"
               "Coordinates of Component 1\n"
               "  0.00000000000000000    0.00000000000000000    "
               "0.00000000000000000 0    0\n"
               "  1.00000000000000000    0.00000000000000000    "
               "0.00000000000000000 0    1\n";
    }

    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(path.c_str());
    ASSERT_NE(frame, nullptr);
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    ASSERT_NE(cf, nullptr);

    gpr::AtomsConfiguration atoms_config;
    gpr::Coord R_init;
    gpr::InputParameters parameters;
    gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms_config, R_init,
                                             parameters);
    EXPECT_TRUE(gpr::geometry::conDeclaresMicLattice(cf->cell, cf->angles));
    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);

    EXPECT_DOUBLE_EQ(atoms_config.cell[0], 10.0);
    EXPECT_DOUBLE_EQ(atoms_config.cell[4], 10.0);
    EXPECT_DOUBLE_EQ(atoms_config.cell[8], 10.0);
    EXPECT_TRUE(gpr::geometry::cellIsMicLattice(atoms_config.cell));
}

TEST(ReadConLoaderTest, TrigExpandedVacuumBoxIsNotMicLattice)
{
    const std::array<double, 3> lengths = {25.0, 25.0, 25.0};
    const std::array<double, 3> angles = {90.0, 90.0, 90.0};
    const auto cell = gpr::io::cellMatrixFromLengthsAndAngles(lengths, angles);
    EXPECT_TRUE(gpr::geometry::cellIsVacuumBox(cell));
    EXPECT_FALSE(gpr::geometry::cellIsMicLattice(cell));
    const auto gated = gpr::geometry::micLattice(cell);
    for (double v: gated)
        EXPECT_EQ(v, 0.0);
}
#endif

}  // namespace
