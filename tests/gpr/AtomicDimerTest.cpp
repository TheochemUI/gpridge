/*
 * AtomicDimerTest.cpp
 *
 *  Created on: 18 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimerTest.h"
#include "../../managers/io/FileManager.h"
#include "EONPotential/Morse.h"

namespace tests {

AtomicDimerTest::AtomicDimerTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.
}

AtomicDimerTest::~AtomicDimerTest() { }

TEST_F(AtomicDimerTest, InterfaceToEONPotential)
{
    Observation middle_point;
    AtomsConfiguration atom_config;
    vector3_reg box[3];
    io::FileManager io_manager;
    Index_t num_atoms = 218;
    Morse morse;
    double E_ref;
    gpr::Coord G_ref;

    middle_point.E.resize(1);
    middle_point.R.resize(1, 2 * 3);
    G_ref.resize(1, 6);

    atom_config.positions.resize(1, num_atoms * 3);
    atom_config.is_frozen.resize(1, num_atoms);
    atom_config.id.resize(1, num_atoms);
    
    box[0].set(15.3455999999999992, 0., 0.);
    box[1].set(0., 21.7020000000000017, 0.);
    box[2].set(0., 0., 100.0000000000000000);
    
    middle_point.R(0, 0) = 8.98237316483057e+000;
    middle_point.R(0, 1) = 9.93723083577204e+000;
    middle_point.R(0, 2) = 7.89441632385049e+000;
    middle_point.R(0, 3) = 7.65248322727496e+000;
    middle_point.R(0, 4) = 9.95590549457398e+000;
    middle_point.R(0, 5) = 7.87787958998366e+000;
    
    atom_config.is_frozen.set(1);
    atom_config.is_frozen[num_atoms - 2] = 0;
    atom_config.is_frozen[num_atoms - 1] = 0;

    for (Index_t n = 0; n < num_atoms; ++n)
        atom_config.id[n] = n;

    io_manager.readFromPlainFile(
        "tests/gpr/auxiliary/ref/InputAtomsPositions.dat",
        atom_config.positions.getInternalVector());
    
    dimer.callGeneralPotentialFromEON(atom_config, box, middle_point,
                                      morse);
    
    E_ref = 90.92106097592541;
    G_ref(0, 0) = 319.9152170932962;
    G_ref(0, 1) = -4.492332302135374;
    G_ref(0, 2) = 3.978038073394867;
    G_ref(0, 3) = -319.9152170932962;
    G_ref(0, 4) = 4.492332302135374;
    G_ref(0, 5) = -3.978038073394867;
    
    EXPECT_LE(fabs(middle_point.E[0] - E_ref), threshold)
                << "Energy is not equal to the expected one.";
    for (Index_t n = 0; n < G_ref.getSize(); ++n)
        EXPECT_LE(fabs(middle_point.G[n] - G_ref[n]), threshold)
                    << "A component of the gradient is not equal to the expected one.";
}
} /* namespace tests */
