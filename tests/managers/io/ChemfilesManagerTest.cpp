//
//  ChemfilesManagerTest.cpp
//  gpr_dimer
//

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>

#include "../../../gpr/Enums.h"
#include "../../../managers/io/ChemfilesManager.h"

namespace gpr {
namespace tests {

class ChemfilesManagerTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        // Create a simple XYZ file for testing
        xyz_path = "test_chemfiles_tmp.xyz";
        std::ofstream out(xyz_path);
        out << "3\n";
        out << "Lattice=\"10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0\" "
               "Properties=species:S:1:pos:R:3"
            << std::endl;
        out << "Cu 1.0 2.0 3.0\n";
        out << "Cu 4.0 5.0 6.0\n";
        out << "H 7.0 8.0 9.0\n";
        out.close();
    }

    void TearDown() override
    {
        std::remove(xyz_path.c_str());
        std::remove("test_chemfiles_out.xyz");
    }

    std::string xyz_path;
};

TEST_F(ChemfilesManagerTest, ReadConfiguration)
{
    gpr::io::ChemfilesManager manager;
    gpr::AtomsConfiguration atoms_config;
    Eigen::Vector3d cell_dimensions[3];

    manager.readConfiguration(xyz_path, atoms_config, cell_dimensions);

    // Check number of atoms
    EXPECT_EQ(atoms_config.is_frozen.size(), 3);
    EXPECT_EQ(atoms_config.positions.cols(), 9);  // 3 atoms * 3 coords

    // Check positions
    EXPECT_NEAR(*(atoms_config.positions.data() + 0), 1.0, 1e-10);
    EXPECT_NEAR(*(atoms_config.positions.data() + 1), 2.0, 1e-10);
    EXPECT_NEAR(*(atoms_config.positions.data() + 2), 3.0, 1e-10);
    EXPECT_NEAR(*(atoms_config.positions.data() + 3), 4.0, 1e-10);
    EXPECT_NEAR(*(atoms_config.positions.data() + 4), 5.0, 1e-10);
    EXPECT_NEAR(*(atoms_config.positions.data() + 5), 6.0, 1e-10);
    EXPECT_NEAR(*(atoms_config.positions.data() + 6), 7.0, 1e-10);
    EXPECT_NEAR(*(atoms_config.positions.data() + 7), 8.0, 1e-10);
    EXPECT_NEAR(*(atoms_config.positions.data() + 8), 9.0, 1e-10);

    // All atoms should be MOVING by default
    for (Eigen::Index i = 0; i < 3; ++i) {
        EXPECT_EQ(*(atoms_config.is_frozen.data() + i), MOVING_ATOM);
    }

    // Check cell dimensions
    EXPECT_NEAR(cell_dimensions[0](0), 10.0, 1e-10);
    EXPECT_NEAR(cell_dimensions[1](1), 10.0, 1e-10);
    EXPECT_NEAR(cell_dimensions[2](2), 10.0, 1e-10);
}

TEST_F(ChemfilesManagerTest, WriteAndReadBack)
{
    gpr::io::ChemfilesManager manager;
    gpr::AtomsConfiguration atoms_config;
    Eigen::Vector3d cell_dimensions[3];

    // Read the original
    manager.readConfiguration(xyz_path, atoms_config, cell_dimensions);

    // Write it out
    std::string out_path = "test_chemfiles_out.xyz";
    manager.writeConfiguration(out_path, atoms_config, atoms_config.positions,
                               cell_dimensions);

    // Read it back
    gpr::AtomsConfiguration atoms_config2;
    Eigen::Vector3d cell_dimensions2[3];
    manager.readConfiguration(out_path, atoms_config2, cell_dimensions2);

    // Compare positions
    EXPECT_EQ(atoms_config.positions.size(), atoms_config2.positions.size());
    for (Eigen::Index i = 0; i < atoms_config.positions.size(); ++i) {
        EXPECT_NEAR(*(atoms_config.positions.data() + i),
                    *(atoms_config2.positions.data() + i), 1e-6)
            << "Position mismatch at index " << i;
    }
}

} /* namespace tests */
} /* namespace gpr */
