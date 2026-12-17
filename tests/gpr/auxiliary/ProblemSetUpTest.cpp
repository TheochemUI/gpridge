/*
 * ProblemSetUpTest.cpp
 *
 *  Created on: 24 Sep 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "ProblemSetUpTest.h"

#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <vector>

#include "../../../gpr/auxiliary/Distance.h"
#include "../../../gpr/auxiliary/MinImage.h"
#include "../../../gpr/potentials/PotentialWrapper.h"
#include "data_types/EigenHelpers.h"
// Same dual-generation gate as CuH2PotTest.h: legacy rgpot ships
// rgpot::CuH2Pot, the Fortran 2018 kernel ships
// rgpot::fortranpots::CuH2Pot under FortranPots.hpp.
#if __has_include("rgpot/CuH2/CuH2Pot.hpp")
#include "rgpot/CuH2/CuH2Pot.hpp"
namespace {
using TestCuH2Pot = rgpot::CuH2Pot;
}
#else
#include "rgpot/fortran/FortranPots.hpp"
namespace {
using TestCuH2Pot = rgpot::fortranpots::CuH2Pot;
}
#endif

namespace gpr {
namespace tests {

ProblemSetUpTest::ProblemSetUpTest()
{
    threshold = 1e3 * DBL_EPSILON;  // The reference values in F_rot_ref
                                    // are taken from the Matlab code.
                                    // Due to difference in the precision
                                    // between C++ and Matlab, we are
                                    // scaling the threshold by 1e3.
}

ProblemSetUpTest::~ProblemSetUpTest() { }

// Every frozen atom lies within the activation distance from the start, so
// the whole frozen set is active and the inactive set is empty. Nothing is
// left to activate: the call reports no change instead of failing.
TEST_F(ProblemSetUpTest, ActivationWithEveryFrozenAtomAlreadyActive)
{
    gpr::AtomsConfiguration atoms_conf;
    atoms_conf.positions.resize(1, 3 * 2);
    atoms_conf.positions.setZero();
    atoms_conf.atoms_mov.resize(1);
    atoms_conf.atoms_froz_active.resize(1);
    atoms_conf.atoms_froz_inactive.resize(0);
    atoms_conf.atoms_mov.type.setConstant(0);
    atoms_conf.atoms_froz_active.type.setConstant(0);
    gpr::coord::set(atoms_conf.atoms_froz_active.positions, 0, 0,
                    {3.0, 0.0, 0.0});
    atoms_conf.pairtype.resize(1, 1);
    atoms_conf.pairtype(0, 0) = 0;
    atoms_conf.n_pt = 1;
    gpr::Coord R_new(1, 3);
    R_new << 0.0, 0.0, 0.0;

    EXPECT_FALSE(setup.activateFrozenAtoms(R_new, 30, atoms_conf));
    EXPECT_EQ(atoms_conf.atoms_froz_active.type.size(), 1);
    EXPECT_EQ(atoms_conf.atoms_froz_active.positions(0, 0), 3.0);
}

TEST_F(ProblemSetUpTest,
       NearestFrozenSelectionPreservesOrderWithoutMembershipChange)
{
    gpr::AtomsConfiguration atoms_conf;
    atoms_conf.positions.resize(1, 12);
    atoms_conf.positions.setZero();
    atoms_conf.atoms_mov.resize(1);
    atoms_conf.atoms_mov.type.setZero();
    gpr::coord::set(atoms_conf.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    atoms_conf.atoms_froz_active.resize(2);
    atoms_conf.atoms_froz_active.type.setZero();
    gpr::coord::set(atoms_conf.atoms_froz_active.positions, 0, 0,
                    {1.0, 0.0, 0.0});
    gpr::coord::set(atoms_conf.atoms_froz_active.positions, 0, 1,
                    {2.0, 0.0, 0.0});
    atoms_conf.atoms_froz_inactive.resize(1);
    atoms_conf.atoms_froz_inactive.type.setZero();
    gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 0,
                    {10.0, 0.0, 0.0});
    atoms_conf.pairtype.resize(1, 1);
    atoms_conf.pairtype(0, 0) = 0;
    atoms_conf.n_pt = 1;
    atoms_conf.nn_frozen = 2;
    atoms_conf.nn_auto = false;

    gpr::Coord R(1, 3);
    R << 0.0, 0.0, 0.0;
    EXPECT_FALSE(setup.activateFrozenAtoms(R, 3.0, atoms_conf));
    const auto selected_positions = atoms_conf.atoms_froz_active.positions;

    R << 1.8, 0.0, 0.0;
    EXPECT_FALSE(setup.activateFrozenAtoms(R, 3.0, atoms_conf));
    EXPECT_EQ(atoms_conf.atoms_froz_active.positions, selected_positions);
}

// Two anchors leave the rotation of the moving atoms about their axis
// unseen by pair distances. A count of two rises to the nearest three that
// span a plane, passing over anchors on the line through the first two.
TEST_F(ProblemSetUpTest, NearestFrozenSelectionKeepsAnchorsThatSpanAPlane)
{
    gpr::AtomsConfiguration atoms_conf;
    atoms_conf.positions.resize(1, 3 * 7);
    atoms_conf.positions.setZero();
    atoms_conf.atoms_mov.resize(2);
    atoms_conf.atoms_mov.type.setZero();
    gpr::coord::set(atoms_conf.atoms_mov.positions, 0, 0, {0.0, 0.0, 1.0});
    gpr::coord::set(atoms_conf.atoms_mov.positions, 0, 1, {0.7, 0.0, 1.0});
    atoms_conf.atoms_froz_active.resize(0);
    atoms_conf.atoms_froz_inactive.resize(5);
    atoms_conf.atoms_froz_inactive.type.setConstant(1);
    // Nearest first: two on the x axis, a third on that line, then off it.
    gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 0,
                    {0.0, 0.0, 0.0});
    gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 1,
                    {1.0, 0.0, 0.0});
    gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 2,
                    {-1.5, 0.0, 0.0});
    gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 3,
                    {0.0, 2.5, 0.0});
    gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 4,
                    {0.0, 0.0, 9.0});
    atoms_conf.pairtype.resize(2, 2);
    atoms_conf.pairtype.setConstant(EMPTY);
    atoms_conf.pairtype(0, 0) = 0;
    atoms_conf.n_pt = 1;
    atoms_conf.nn_frozen = 2;
    atoms_conf.nn_auto = false;

    const gpr::Coord R = atoms_conf.atoms_mov.positions;
    EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms_conf));
    ASSERT_EQ(atoms_conf.atoms_froz_active.type.size(), 4);
    EXPECT_EQ(gpr::coord::at(atoms_conf.atoms_froz_active.positions, 3),
              Eigen::Vector3d(0.0, 2.5, 0.0));
    EXPECT_EQ(atoms_conf.atoms_froz_inactive.type.size(), 1);
    // Unchanged geometry keeps the same four anchors.
    EXPECT_FALSE(setup.activateFrozenAtoms(R, 0.0, atoms_conf));
}

TEST_F(ProblemSetUpTest,
       NearestFrozenSelectionInvalidatesWhenActiveCloneIsRemoved)
{
    gpr::AtomsConfiguration atoms_conf;
    atoms_conf.positions.resize(1, 9);
    atoms_conf.positions.setZero();
    atoms_conf.atoms_mov.resize(1);
    atoms_conf.atoms_mov.type.setZero();
    gpr::coord::set(atoms_conf.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    atoms_conf.atoms_froz_active.resize(2);
    atoms_conf.atoms_froz_active.type.setZero();
    gpr::coord::set(atoms_conf.atoms_froz_active.positions, 0, 0,
                    {0.0, 0.0, 0.0});
    gpr::coord::set(atoms_conf.atoms_froz_active.positions, 0, 1,
                    {1.0, 0.0, 0.0});
    atoms_conf.atoms_froz_inactive.resize(0);
    atoms_conf.pairtype.resize(1, 1);
    atoms_conf.pairtype(0, 0) = 0;
    atoms_conf.n_pt = 1;
    atoms_conf.nn_frozen = 2;
    atoms_conf.nn_auto = false;

    gpr::Coord R(1, 3);
    R << 0.0, 0.0, 0.0;
    EXPECT_TRUE(setup.activateFrozenAtoms(R, 3.0, atoms_conf));
    ASSERT_EQ(atoms_conf.atoms_froz_active.type.size(), 1);
    EXPECT_EQ(atoms_conf.atoms_froz_active.positions(0, 0), 1.0);
}

// One moving atom at x = 1 and two frozen atoms at x = 0 and x = 10, with an
// activation radius of 3. Only the frozen atom at x = 0 is near a moving
// atom. A row of the full frame also lists both frozen atoms; they must not
// count as moving, so it activates the same single atom as the moving row.
TEST_F(ProblemSetUpTest, ActivationFromFullFrameCountsOnlyMovingAtoms)
{
    auto make_config = [] {
        gpr::AtomsConfiguration atoms_conf;
        atoms_conf.positions.resize(1, 3 * 3);
        gpr::coord::set(atoms_conf.positions, 0, 0, {0.0, 0.0, 0.0});
        gpr::coord::set(atoms_conf.positions, 0, 1, {1.0, 0.0, 0.0});
        gpr::coord::set(atoms_conf.positions, 0, 2, {10.0, 0.0, 0.0});
        atoms_conf.is_frozen.resize(1, 3);
        atoms_conf.is_frozen(0, 0) = FROZEN_ATOM;
        atoms_conf.is_frozen(0, 1) = MOVING_ATOM;
        atoms_conf.is_frozen(0, 2) = FROZEN_ATOM;
        atoms_conf.atoms_mov.resize(1);
        gpr::coord::set(atoms_conf.atoms_mov.positions, 0, 0, {1.0, 0.0, 0.0});
        atoms_conf.atoms_mov.type.setConstant(0);
        atoms_conf.atoms_froz_active.resize(0);
        atoms_conf.atoms_froz_inactive.resize(2);
        gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 0,
                        {0.0, 0.0, 0.0});
        gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 1,
                        {10.0, 0.0, 0.0});
        atoms_conf.atoms_froz_inactive.type.setConstant(1);
        atoms_conf.pairtype.resize(2, 2);
        atoms_conf.pairtype.setConstant(EMPTY);
        atoms_conf.pairtype(0, 0) = 0;
        atoms_conf.n_pt = 1;
        return atoms_conf;
    };

    gpr::AtomsConfiguration from_full = make_config();
    const gpr::Coord full_row = from_full.positions;
    EXPECT_TRUE(setup.activateFrozenAtoms(full_row, 3.0, from_full));
    ASSERT_EQ(from_full.atoms_froz_active.type.size(), 1);
    EXPECT_EQ(from_full.atoms_froz_active.positions(0, 0), 0.0);
    ASSERT_EQ(from_full.atoms_froz_inactive.type.size(), 1);
    EXPECT_EQ(from_full.atoms_froz_inactive.positions(0, 0), 10.0);

    gpr::AtomsConfiguration from_moving = make_config();
    const gpr::Coord moving_row = from_moving.atoms_mov.positions;
    EXPECT_TRUE(setup.activateFrozenAtoms(moving_row, 3.0, from_moving));
    EXPECT_EQ(from_moving.atoms_froz_active.positions,
              from_full.atoms_froz_active.positions);
    EXPECT_EQ(from_moving.atoms_froz_inactive.positions,
              from_full.atoms_froz_inactive.positions);
}

TEST_F(ProblemSetUpTest, activateFrozenAtoms)
{
    gpr::Coord R_new;
    gpr::Index_t actdist_fro;
    bool atoms_were_changed;
    gpr::AtomsConfiguration atoms_conf;
    gpr::Coord conf_fro_ref;

    R_new.resize(1, 3 * 2);
    atoms_conf.atoms_froz_inactive.resize(216);
    atoms_conf.atoms_froz_active.resize(216);
    atoms_conf.pairtype.resize(2, 2);
    atoms_conf.atoms_mov.resize(2);
    conf_fro_ref.resize(1, 3 * 190);

    gpr::coord::set(R_new, 0, 0,
                    {8.982373164830571, 9.937230835772036, 7.894416323850492});
    gpr::coord::set(R_new, 0, 1,
                    {7.652483227274959, 9.955905494573976, 7.877879589983660});

    actdist_fro = 5;

    gpr::coord::set(atoms_conf.atoms_mov.positions, 0, 0,
                    gpr::coord::at(R_new, 0));
    gpr::coord::set(atoms_conf.atoms_mov.positions, 0, 1,
                    gpr::coord::at(R_new, 1));
    atoms_conf.atoms_mov.type.setConstant(0);
    atoms_conf.atoms_froz_inactive.type.setConstant(1);
    atoms_conf.pairtype.setConstant(EMPTY);
    atoms_conf.pairtype(0, 0) = 0;
    atoms_conf.n_pt = 1;

    io_manager.readFromPlainFile(
        "tests/reference/gpr/auxiliary/ConfigurationInactiveFrozen.dat",
        atoms_conf.atoms_froz_inactive.positions);

    io_manager.readFromPlainFile(
        "tests/reference/gpr/auxiliary/ReferenceConfigurationFrozen.dat",
        conf_fro_ref);

    atoms_were_changed =
        setup.activateFrozenAtoms(R_new, actdist_fro, atoms_conf);

    EXPECT_EQ(atoms_were_changed, true)
        << "Variable `atoms_were_changed` is not equal to 'true'.";

    EXPECT_EQ(atoms_conf.pairtype(0, 0), 0) << "Wrong value of pairtype(0, 0).";
    EXPECT_EQ(atoms_conf.pairtype(0, 1), 1) << "Wrong value of pairtype(0, 1).";
    EXPECT_EQ(atoms_conf.pairtype(1, 0), 1) << "Wrong value of pairtype(1, 0).";
    EXPECT_EQ(atoms_conf.pairtype(1, 1), EMPTY)
        << "Wrong value of pairtype(1, 1).";

    EXPECT_EQ(atoms_conf.atoms_froz_inactive.positions.rows(), 1)
        << "Wrong number of elements in i-th direction in field "
           "atoms_conf.conf_fro.";
    EXPECT_EQ(atoms_conf.atoms_froz_inactive.positions.cols(), 3 * 190)
        << "Wrong number of elements in j-th direction in field "
           "atoms_conf.conf_fro.";

    EXPECT_EQ(atoms_conf.atoms_froz_inactive.type.rows(), 1)
        << "Wrong number of elements in i-th direction in field "
           "atoms_conf.atomtype_fro.";
    EXPECT_EQ(atoms_conf.atoms_froz_inactive.type.cols(), 190)
        << "Wrong number of elements in j-th direction in field "
           "atoms_conf.atomtype_fro.";

    for (gpr::Index_t i = 0;
         i < atoms_conf.atoms_froz_inactive.positions.rows(); ++i) {
        for (gpr::Index_t j = 0;
             j < atoms_conf.atoms_froz_inactive.positions.cols(); ++j) {
            EXPECT_LE(fabs(atoms_conf.atoms_froz_inactive.positions(i, j) -
                           conf_fro_ref(i, j)),
                      DBL_EPSILON)
                << "Elements of the `atoms_conf.conf_fro` "
                   "are not equal to the expected ones.";
        }
    }

    for (gpr::Index_t n = 0; n < atoms_conf.atoms_froz_inactive.type.size();
         ++n) {
        EXPECT_EQ(*(atoms_conf.atoms_froz_inactive.type.data() + n), 1)
            << "Elements of the `atoms_conf.atomtype_fro` are not "
               "equal to the expected ones.";
    }
}

TEST_F(ProblemSetUpTest, cutOffEnergy)
{
    gpr::Observation middle_point;
    gpr::Coord G_R_ref;
    gpr::FieldMatrixd E_level;
    gpr::FieldMatrixd E_R_ref;
    Eigen::Vector3d box[3];
    gpr::AtomsConfiguration atom_config;
    TestCuH2Pot cuh2;
    auto wrapped_potential = pot::PotentialWrapper::from_rgpot(cuh2);
    gpr::Index_t num_of_potential_calls;

    middle_point.R.resize(1, 2 * 3);
    atom_config.positions.resize(1, 218 * 3);
    atom_config.is_frozen.resize(1, 218);
    atom_config.atomicNrs.resize(1, 218);
    atom_config.atomicNrs.setConstant(29);
    atom_config.atomicNrs(0, 216) = 1;
    atom_config.atomicNrs(0, 217) = 1;
    E_level.resize(1, 1);
    E_R_ref.resize(1, 1);
    G_R_ref.resize(1, 2 * 3);

    box[0] = Eigen::Vector3d(15.3455999999999992, 0., 0.);
    box[1] = Eigen::Vector3d(0., 21.7020000000000017, 0.);
    box[2] = Eigen::Vector3d(0., 0., 100.0000000000000000);

    E_level(0, 0) = -696.587191493847e+000;

    middle_point.R(0, 0) = 8.97856277303058e+000;
    middle_point.R(0, 1) = 9.93211628067229e+000;
    middle_point.R(0, 2) = 7.89882761414426e+000;
    middle_point.R(0, 3) = 7.64888749663556e+000;
    middle_point.R(0, 4) = 9.95517051512886e+000;
    middle_point.R(0, 5) = 7.87274215046670e+000;

    atom_config.is_frozen.setConstant(FROZEN_ATOM);
    atom_config.is_frozen(0, 216) = MOVING_ATOM;
    atom_config.is_frozen(0, 217) = MOVING_ATOM;

    io_manager.readFromPlainFile(
        "tests/reference/gpr/auxiliary/InputAtomsPositions.dat",
        atom_config.positions);

    E_R_ref(0, 0) = 370.498489473903e-006;

    G_R_ref(0, 0) = 21.4452456338877e-003;
    G_R_ref(0, 1) = -33.1231900862804e-003;
    G_R_ref(0, 2) = 28.3157675762483e-003;
    G_R_ref(0, 3) = -15.8030003032378e-003;
    G_R_ref(0, 4) = 20.8628464314946e-003;
    G_R_ref(0, 5) = -38.3251019392285e-003;

    // Tolerance for comparing rgpot CuH2Pot against Fortran EAM reference.
    const double rgpot_tol = 1e-4;

    setup.initializeEnergyAndGradient(E_level, atom_config, box, middle_point,
                                      wrapped_potential,
                                      num_of_potential_calls);
    setup.cutOffEnergy(E_level, middle_point.E);

    EXPECT_LE(std::fabs(middle_point.E(0, 0) - E_R_ref(0, 0)), rgpot_tol)
        << "Energy value is greater than the expected one.";

    for (gpr::Index_t n = 0; n < gpr::coord::numPoints(middle_point.G); ++n) {
        Eigen::Vector3d g_n = gpr::coord::at(middle_point.G, n);
        Eigen::Vector3d g_ref_n = gpr::coord::at(G_R_ref, n);
        EXPECT_LE(std::fabs(g_n(0) - g_ref_n(0)), rgpot_tol)
            << "X-component of the gradient is greater than the expected one."
            << n;
        EXPECT_LE(std::fabs(g_n(1) - g_ref_n(1)), rgpot_tol)
            << "Y-component of the gradient is greater than the expected one."
            << n;
        EXPECT_LE(std::fabs(g_n(2) - g_ref_n(2)), rgpot_tol)
            << "Z-component of the gradient is greater than the expected one."
            << n;
    }
}

TEST_F(ProblemSetUpTest, UpdateConf)
{
    gpr::Coord unfreezed_atoms;
    gpr::AtomsConfiguration atoms_config;
    gpr::Coord coord_atom_new;
    gpr::Coord coord_atom_ref;
    gpr::Index_t size = 10;

    unfreezed_atoms.resize(1, 3 * 2);
    atoms_config.positions.resize(1, 3 * size);
    atoms_config.is_frozen.resize(1, size);
    atoms_config.id.resize(1, size);
    coord_atom_ref.resize(1, 3 * size);

    gpr::coord::set(unfreezed_atoms, 0, 0,
                    {8.978562773030582, 9.932116280672286, 7.898827614144257});
    gpr::coord::set(unfreezed_atoms, 0, 1,
                    {7.648887496635559, 9.955170515128863, 7.872742150466696});

    gpr::coord::set(atoms_config.positions, 0, 0,
                    {5.7546000000000, 8.1385070000000, 6.9753600000000});
    gpr::coord::set(atoms_config.positions, 0, 1,
                    {8.3122000000000, 8.1385070000000, 6.9753600000000});
    gpr::coord::set(atoms_config.positions, 0, 2,
                    {10.869800000000, 8.1385070000000, 6.9753600000000});
    gpr::coord::set(atoms_config.positions, 0, 3,
                    {5.7546000000000, 11.755500000000, 6.9753590000000});
    gpr::coord::set(atoms_config.positions, 0, 4,
                    {8.3122000000000, 11.755500000000, 6.9753590000000});
    gpr::coord::set(atoms_config.positions, 0, 5,
                    {10.869800000000, 11.755500000000, 6.9753590000000});
    gpr::coord::set(atoms_config.positions, 0, 6,
                    {7.0334000000000, 9.9470030000000, 5.7487170000000});
    gpr::coord::set(atoms_config.positions, 0, 7,
                    {9.5910000000000, 9.9470030000000, 5.7487170000000});
    gpr::coord::set(atoms_config.positions, 0, 8,
                    {8.6822270000000, 9.9470040000000, 11.732978000000});
    gpr::coord::set(atoms_config.positions, 0, 9,
                    {7.9421730000000, 9.9470040000000, 11.732978000000});

    atoms_config.is_frozen(0, 0) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 1) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 2) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 3) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 4) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 5) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 6) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 7) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 8) = MOVING_ATOM;
    atoms_config.is_frozen(0, 9) = MOVING_ATOM;

    atoms_config.id(0, 0) = 208;
    atoms_config.id(0, 1) = 209;
    atoms_config.id(0, 2) = 210;
    atoms_config.id(0, 3) = 211;
    atoms_config.id(0, 4) = 212;
    atoms_config.id(0, 5) = 213;
    atoms_config.id(0, 6) = 214;
    atoms_config.id(0, 7) = 215;
    atoms_config.id(0, 8) = 216;
    atoms_config.id(0, 9) = 217;

    gpr::coord::set(coord_atom_ref, 0, 0,
                    {5.7546000000000, 8.1385070000000, 6.9753600000000});
    gpr::coord::set(coord_atom_ref, 0, 1,
                    {8.3122000000000, 8.1385070000000, 6.9753600000000});
    gpr::coord::set(coord_atom_ref, 0, 2,
                    {10.869800000000, 8.1385070000000, 6.9753600000000});
    gpr::coord::set(coord_atom_ref, 0, 3,
                    {5.7546000000000, 11.755500000000, 6.9753590000000});
    gpr::coord::set(coord_atom_ref, 0, 4,
                    {8.3122000000000, 11.755500000000, 6.9753590000000});
    gpr::coord::set(coord_atom_ref, 0, 5,
                    {10.869800000000, 11.755500000000, 6.9753590000000});
    gpr::coord::set(coord_atom_ref, 0, 6,
                    {7.0334000000000, 9.9470030000000, 5.7487170000000});
    gpr::coord::set(coord_atom_ref, 0, 7,
                    {9.5910000000000, 9.9470030000000, 5.7487170000000});
    gpr::coord::set(coord_atom_ref, 0, 8,
                    {8.978562773030582, 9.932116280672286, 7.898827614144257});
    gpr::coord::set(coord_atom_ref, 0, 9,
                    {7.648887496635559, 9.955170515128863, 7.872742150466696});

    setup.updateConf(unfreezed_atoms, atoms_config, coord_atom_new);

    for (gpr::Index_t n = 0; n < coord_atom_new.cols() / 3; ++n) {
        EXPECT_LE((gpr::coord::at(coord_atom_new, 0, n) -
                   gpr::coord::at(coord_atom_ref, 0, n))
                      .norm(),
                  DBL_EPSILON)
            << "Elements of the field are not equal to the expected ones.";
    }
}

TEST_F(ProblemSetUpTest, UpdateConfCopiesMovingAtomsForEveryImageRow)
{
    gpr::Coord moving_rows;
    gpr::AtomsConfiguration atoms_config;
    gpr::Coord coord_atom_new;

    moving_rows.resize(2, 3 * 2);
    gpr::coord::set(moving_rows, 0, 0, {1.0, 2.0, 3.0});
    gpr::coord::set(moving_rows, 0, 1, {4.0, 5.0, 6.0});
    gpr::coord::set(moving_rows, 1, 0, {7.0, 8.0, 9.0});
    gpr::coord::set(moving_rows, 1, 1, {10.0, 11.0, 12.0});

    atoms_config.positions.resize(1, 3 * 3);
    gpr::coord::set(atoms_config.positions, 0, 0, {-1.0, -2.0, -3.0});
    gpr::coord::set(atoms_config.positions, 0, 1, {-4.0, -5.0, -6.0});
    gpr::coord::set(atoms_config.positions, 0, 2, {-7.0, -8.0, -9.0});
    atoms_config.is_frozen.resize(1, 3);
    atoms_config.is_frozen(0, 0) = FROZEN_ATOM;
    atoms_config.is_frozen(0, 1) = MOVING_ATOM;
    atoms_config.is_frozen(0, 2) = MOVING_ATOM;

    setup.updateConf(moving_rows, atoms_config, coord_atom_new);

    ASSERT_EQ(coord_atom_new.rows(), 2);
    ASSERT_EQ(coord_atom_new.cols(), 9);
    EXPECT_TRUE(gpr::coord::at(coord_atom_new, 0, 0)
                    .isApprox(Eigen::Vector3d(-1.0, -2.0, -3.0)));
    EXPECT_TRUE(gpr::coord::at(coord_atom_new, 1, 0)
                    .isApprox(Eigen::Vector3d(-1.0, -2.0, -3.0)));
    EXPECT_TRUE(gpr::coord::at(coord_atom_new, 0, 1)
                    .isApprox(Eigen::Vector3d(1.0, 2.0, 3.0)));
    EXPECT_TRUE(gpr::coord::at(coord_atom_new, 0, 2)
                    .isApprox(Eigen::Vector3d(4.0, 5.0, 6.0)));
    EXPECT_TRUE(gpr::coord::at(coord_atom_new, 1, 1)
                    .isApprox(Eigen::Vector3d(7.0, 8.0, 9.0)));
    EXPECT_TRUE(gpr::coord::at(coord_atom_new, 1, 2)
                    .isApprox(Eigen::Vector3d(10.0, 11.0, 12.0)));
}

TEST_F(ProblemSetUpTest, SetPairTypeMov)
{
    gpr::FieldMatrixIdx atomtype_mov;
    gpr::Index_t n_pt;
    gpr::FieldMatrixi pairtype;

    atomtype_mov.resize(1, 2);
    pairtype.resize(2, 2);

    atomtype_mov.setConstant(0);
    pairtype.setConstant(EMPTY);
    n_pt = 0;

    setup.setPairtypeForMovingAtoms(atomtype_mov, n_pt, pairtype);

    EXPECT_EQ(n_pt, 1) << "Value of n_pt is not equal to one.";

    EXPECT_EQ(pairtype(0, 0), 0)
        << "Value of pairtype(0, 0) is not equal to one.";
    EXPECT_EQ(pairtype(0, 1), EMPTY)
        << "Value of pairtype(0, 1) is not equal to zero.";
    EXPECT_EQ(pairtype(1, 0), EMPTY)
        << "Value of pairtype(1, 0) is not equal to zero.";
    EXPECT_EQ(pairtype(1, 1), EMPTY)
        << "Value of pairtype(1, 1) is not equal to zero.";
}

// A singleton species (one atom of a type) forms no self-pair, so its self
// pairtype must NOT be allocated. Mirrors silylene insertion (C2 Si1 H...):
// expect Si-C, Si-H, C-C, C-H but never Si-Si. Allocating a phantom Si-Si
// pairtype would add an unpopulated descriptor dimension and a spurious
// length-scale hyperparameter, corrupting the kernel for the Si system.
TEST_F(ProblemSetUpTest, SetPairTypeMovSkipsSingletonSelfPair)
{
    gpr::FieldMatrixIdx atomtype_mov;
    gpr::Index_t n_pt = 0;
    gpr::FieldMatrixi pairtype;

    // types: 0,0 (two C), 1 (one Si, singleton), 2,2,2 (three H)
    atomtype_mov.resize(1, 6);
    atomtype_mov(0, 0) = 0;
    atomtype_mov(0, 1) = 0;
    atomtype_mov(0, 2) = 1;
    atomtype_mov(0, 3) = 2;
    atomtype_mov(0, 4) = 2;
    atomtype_mov(0, 5) = 2;

    pairtype.resize(3, 3);
    pairtype.setConstant(EMPTY);

    setup.setPairtypeForMovingAtoms(atomtype_mov, n_pt, pairtype);

    // Populated pairtypes: 0-0, 0-1, 0-2, 1-2, 2-2  => 5 total.
    EXPECT_EQ(n_pt, 5) << "Expected exactly the 5 pairtypes that have pairs.";
    // The singleton species (type 1 = Si) has no self-pair.
    EXPECT_EQ(pairtype(1, 1), EMPTY)
        << "Si-Si pairtype must not be allocated for a singleton Si.";
    // Every pairtype that DOES have atom pairs must be allocated.
    EXPECT_NE(pairtype(0, 0), EMPTY) << "C-C pairtype missing.";
    EXPECT_NE(pairtype(0, 1), EMPTY) << "C-Si pairtype missing.";
    EXPECT_NE(pairtype(0, 2), EMPTY) << "C-H pairtype missing.";
    EXPECT_NE(pairtype(1, 2), EMPTY) << "Si-H pairtype missing.";
    EXPECT_NE(pairtype(2, 2), EMPTY) << "H-H pairtype missing.";
    // Symmetry.
    EXPECT_EQ(pairtype(1, 0), pairtype(0, 1)) << "pairtype not symmetric.";
    EXPECT_EQ(pairtype(2, 1), pairtype(1, 2)) << "pairtype not symmetric.";
}

TEST_F(ProblemSetUpTest, generalPotential)
{
    gpr::Observation middle_point;
    Eigen::Vector3d box[3];
    double E_ref;
    Eigen::Vector3d G_ref[2];
    gpr::AtomsConfiguration atom_config;
    TestCuH2Pot cuh2;
    auto wrapped_potential = pot::PotentialWrapper::from_rgpot(cuh2);
    gpr::Index_t num_atoms = 218;
    gpr::Index_t num_of_gen_potential_calls = 0;

    middle_point.E.resize(1, 1);
    middle_point.R.resize(1, 2 * 3);

    atom_config.positions.resize(1, num_atoms * 3);
    atom_config.is_frozen.resize(1, num_atoms);
    atom_config.id.resize(1, num_atoms);
    atom_config.atomicNrs.resize(1, num_atoms);
    atom_config.atomicNrs.setConstant(29);
    atom_config.atomicNrs(0, num_atoms - 2) = 1;
    atom_config.atomicNrs(0, num_atoms - 1) = 1;

    box[0] = Eigen::Vector3d(15.3455999999999992, 0., 0.);
    box[1] = Eigen::Vector3d(0., 21.7020000000000017, 0.);
    box[2] = Eigen::Vector3d(0., 0., 100.0000000000000000);

    middle_point.R(0, 0) = 8.98237316483057e+000;
    middle_point.R(0, 1) = 9.93723083577204e+000;
    middle_point.R(0, 2) = 7.89441632385049e+000;
    middle_point.R(0, 3) = 7.65248322727496e+000;
    middle_point.R(0, 4) = 9.95590549457398e+000;
    middle_point.R(0, 5) = 7.87787958998366e+000;

    atom_config.is_frozen.setConstant(FROZEN_ATOM);
    *(atom_config.is_frozen.data() + num_atoms - 2) = MOVING_ATOM;
    *(atom_config.is_frozen.data() + num_atoms - 1) = MOVING_ATOM;

    for (gpr::Index_t n = 0; n < num_atoms; ++n)
        *(atom_config.id.data() + n) = n;

    io_manager.readFromPlainFile(
        "tests/reference/gpr/auxiliary/InputAtomsPositions.dat",
        atom_config.positions);

    E_ref = -696.58719149384660;
    G_ref[0] = Eigen::Vector3d(22.2174753484639e-003, -22.2402530044595e-003,
                               18.5353722102027e-003);
    G_ref[1] = Eigen::Vector3d(-17.3837548235882e-003, 21.9137885404279e-003,
                               -25.8161071576406e-003);

    // Tolerance for comparing rgpot CuH2Pot against Fortran EAM reference.
    const double rgpot_tol = 1e-4;

    setup.calculateGeneralPotential(atom_config, box, middle_point,
                                    wrapped_potential,
                                    num_of_gen_potential_calls);

    EXPECT_LE(std::fabs(*(middle_point.E.data()) - E_ref), rgpot_tol)
        << "Energy value is greater than the expected one.";

    for (gpr::Index_t n = 0; n < gpr::coord::numPoints(middle_point.G); ++n) {
        Eigen::Vector3d g_n = gpr::coord::at(middle_point.G, n);
        EXPECT_LE(std::fabs(g_n(0) - G_ref[n](0)), rgpot_tol)
            << "X-component of the gradient is greater than the expected one."
            << n;
        EXPECT_LE(std::fabs(g_n(1) - G_ref[n](1)), rgpot_tol)
            << "Y-component of the gradient is greater than the expected one."
            << n;
        EXPECT_LE(std::fabs(g_n(2) - G_ref[n](2)), rgpot_tol)
            << "Z-component of the gradient is greater than the expected one."
            << n;
    }
}

TEST_F(ProblemSetUpTest, RemoveDuplicatesUnsortedOrder)
{
    gpr::AtomsPositionAndType active_atoms;
    gpr::AtomsPositionAndType inactive_atoms;
    gpr::AtomsPositionAndType moving_atoms;

    // Setup: 3 frozen atoms at (0,0,0), (2,0,0), (4,0,0)
    active_atoms.positions.resize(1, 9);
    gpr::coord::set(active_atoms.positions, 0, 0, {0.0, 0.0, 0.0});  // Index 0
    gpr::coord::set(active_atoms.positions, 0, 1, {2.0, 0.0, 0.0});  // Index 1
    gpr::coord::set(active_atoms.positions, 0, 2, {4.0, 0.0, 0.0});  // Index 2
    active_atoms.type.resize(1, 3);
    active_atoms.type.setConstant(1);

    // Setup: 2 moving atoms overlapping index 2 and index 0 (Order matters!)
    moving_atoms.positions.resize(1, 6);
    gpr::coord::set(moving_atoms.positions, 0, 0,
                    {4.0, 0.0, 0.0});  // Overlaps Index 2
    gpr::coord::set(moving_atoms.positions, 0, 1,
                    {0.0, 0.0, 0.0});  // Overlaps Index 0
    moving_atoms.type.resize(1, 2);
    moving_atoms.type.setConstant(0);

    // Execution
    // This will generate clones = {2, 0} (unsorted).
    // Without the fix:
    // 1. Loop deletes index 0 (First atom removed). Index 1 becomes 0. Index 2
    // becomes 1.
    // 2. Loop tries to delete index 2. CRASH (Size is now 2).
    setup.removeDuplicatedAtoms(moving_atoms, active_atoms, inactive_atoms);

    // Assertion
    EXPECT_EQ(active_atoms.positions.cols(), 3);  // 1 atom left * 3 coords
    EXPECT_NEAR(active_atoms.positions(0, 0), 2.0,
                1e-6);  // Only middle atom remains
}

namespace {

gpr::AtomsConfiguration frozenBesideOneMoving(
    const std::array<double, 9>& cell,
    const std::vector<Eigen::Vector3d>& frozen)
{
    gpr::AtomsConfiguration atoms;
    std::copy(cell.begin(), cell.end(), atoms.cell);
    atoms.positions.resize(1, 9);
    atoms.atoms_mov.resize(1);
    gpr::coord::set(atoms.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
    atoms.atoms_mov.type.setConstant(0);
    atoms.atoms_froz_active.resize(0);
    atoms.atoms_froz_inactive.resize(static_cast<gpr::Index_t>(frozen.size()));
    atoms.atoms_froz_inactive.type.setConstant(1);
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(frozen.size()); ++i)
        gpr::coord::set(atoms.atoms_froz_inactive.positions, 0, i,
                        frozen[static_cast<std::size_t>(i)]);
    atoms.pairtype.resize(2, 2);
    atoms.pairtype.setConstant(EMPTY);
    atoms.pairtype(0, 0) = 0;
    atoms.pairtype(0, 1) = 0;
    atoms.pairtype(1, 0) = 0;
    atoms.pairtype(1, 1) = 0;
    atoms.n_pt = 1;
    atoms.nn_frozen = 0;
    return atoms;
}

gpr::AtomsConfiguration twoFrozenBesideOneMoving(
    const std::array<double, 9>& cell, const Eigen::Vector3d& first,
    const Eigen::Vector3d& second)
{
    return frozenBesideOneMoving(cell, {first, second});
}

// A flat triclinic cell turned about z and about x. The default theta is
// small enough that the 2-norm condition is above 1000, and the turns take
// the cell out of the restricted frame the minimum-image wrap
// special-cases.
std::array<double, 9> illConditionedTriclinicCell(double& condition,
                                                  double theta = 0.00135)
{
    const double length = 10.0;
    Eigen::Matrix3d rows;
    rows.row(0) << length, 0.0, 0.0;
    rows.row(1) << length * std::cos(theta), length * std::sin(theta), 0.0;
    rows.row(2) << 0.4, 0.7, 8.0;
    const double yaw = 0.4;
    const double pitch = 0.25;
    Eigen::Matrix3d about_z;
    about_z << std::cos(yaw), -std::sin(yaw), 0.0, std::sin(yaw), std::cos(yaw),
        0.0, 0.0, 0.0, 1.0;
    Eigen::Matrix3d about_x;
    about_x << 1.0, 0.0, 0.0, 0.0, std::cos(pitch), -std::sin(pitch), 0.0,
        std::sin(pitch), std::cos(pitch);
    rows *= (about_x * about_z).transpose();
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(rows);
    const auto values = svd.singularValues();
    condition = values(0) / values(2);
    std::array<double, 9> cell{};
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            cell[static_cast<std::size_t>(3 * row + col)] = rows(row, col);
    return cell;
}

double longestRow(const std::array<double, 9>& cell)
{
    double longest = 0.0;
    for (int row = 0; row < 3; ++row) {
        const double len =
            std::hypot(cell[static_cast<std::size_t>(3 * row)],
                       cell[static_cast<std::size_t>(3 * row + 1)],
                       cell[static_cast<std::size_t>(3 * row + 2)]);
        if (len > longest) longest = len;
    }
    return longest;
}

Eigen::Vector3d cellRow(const std::array<double, 9>& cell, int row)
{
    return {cell[static_cast<std::size_t>(3 * row)],
            cell[static_cast<std::size_t>(3 * row + 1)],
            cell[static_cast<std::size_t>(3 * row + 2)]};
}

void expectActiveAtom(const gpr::AtomsPositionAndType& atoms,
                      Eigen::Index index, const Eigen::Vector3d& position)
{
    const Eigen::Vector3d got = gpr::coord::at(atoms.positions, index);
    EXPECT_NEAR(got.x(), position.x(), 1e-12);
    EXPECT_NEAR(got.y(), position.y(), 1e-12);
    EXPECT_NEAR(got.z(), position.z(), 1e-12);
}

}  // namespace

// A nonpositive activation distance activates every inactive atom that is
// not a clone. Coincidence on a periodic cell is the minimum-image distance
// within rounding of the wrap. When that distance exceeds the rounding
// bound, the periodic rows rebuild the separation and a rebuild within the
// bound is the same site. An open cell stays Cartesian. A
// lattice translate of a moving atom is that atom, and an open axis has no
// image.
TEST_F(ProblemSetUpTest, PeriodicImageCloneIsRemovedBeforeActivation)
{
    gpr::Coord R(1, 3);
    R << 0.0, 0.0, 0.0;

    {
        const std::array<double, 9> open{};
        gpr::AtomsConfiguration atoms =
            twoFrozenBesideOneMoving(open, {10.0, 0.0, 0.0}, {3.0, 0.0, 0.0});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        EXPECT_EQ(atoms.atoms_froz_active.type.size(), 2);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
    }

    {
        std::array<double, 9> bulk{};
        bulk[0] = bulk[4] = bulk[8] = 10.0;
        gpr::AtomsConfiguration atoms =
            twoFrozenBesideOneMoving(bulk, {10.0, 0.0, 0.0}, {3.0, 0.0, 0.0});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
        EXPECT_NEAR(atoms.atoms_froz_active.positions(0, 0), 3.0, 1e-12);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
    }

    {
        const std::array<double, 9> slab = {10.0, 0.0, 0.0, 0.0, 8.0,
                                            0.0,  0.0, 0.0, 0.0};
        gpr::AtomsConfiguration atoms =
            twoFrozenBesideOneMoving(slab, {10.0, 0.0, 0.0}, {0.0, 0.0, 10.0});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
        EXPECT_NEAR(atoms.atoms_froz_active.positions(0, 2), 10.0, 1e-12);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
    }

    {
        std::array<double, 9> bulk{};
        bulk[0] = bulk[4] = bulk[8] = 10.0;
        gpr::AtomsConfiguration atoms =
            twoFrozenBesideOneMoving(bulk, {-10.0, 0.0, 0.0}, {3.0, 0.0, 0.0});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
        EXPECT_NEAR(atoms.atoms_froz_active.positions(0, 0), 3.0, 1e-12);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
    }
}

// The wrap of an exact lattice vector on a skewed cell leaves a residual
// above DBL_EPSILON. That residual is within rounding of the cell. A
// neighbour about 1.36 A away is not that site.
TEST_F(ProblemSetUpTest, PeriodicWrapResidualIsRemovedBeforeActivation)
{
    gpr::Coord R(1, 3);
    R << 0.0, 0.0, 0.0;

    {
        const std::array<double, 9> cell = {2.5, 0.3, 0.0, 0.1, 3.3,
                                            0.2, 0.0, 0.4, 4.1};
        const Eigen::Vector3d a(2.5, 0.3, 0.0);
        const Eigen::Vector3d b(0.1, 3.3, 0.2);
        const Eigen::Vector3d c(0.0, 0.4, 4.1);
        const Eigen::Vector3d neighbour(1.2, 0.4, 0.5);
        gpr::AtomsConfiguration atoms =
            frozenBesideOneMoving(cell, {a, b, c, a + b, neighbour});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
        EXPECT_NEAR(atoms.atoms_froz_active.positions(0, 0), 1.2, 1e-12);
        EXPECT_NEAR(atoms.atoms_froz_active.positions(0, 1), 0.4, 1e-12);
        EXPECT_NEAR(atoms.atoms_froz_active.positions(0, 2), 0.5, 1e-12);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
    }
}

// A 20 A sheared cell leaves the same kind of wrap residual, above
// DBL_EPSILON and within rounding of the longest row.
TEST_F(ProblemSetUpTest, ShearedCellImageIsRemovedBeforeActivation)
{
    gpr::Coord R(1, 3);
    R << 0.0, 0.0, 0.0;

    const std::array<double, 9> cell = {20.0, 0.3, 0.1, 0.2, 18.0,
                                        0.4,  0.1, 0.2, 22.0};
    const Eigen::Vector3d image(20.0, 0.3, 0.1);
    const Eigen::Vector3d neighbour(1.2, 0.4, 0.5);
    gpr::AtomsConfiguration atoms =
        frozenBesideOneMoving(cell, {image, neighbour});
    EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
    ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
    EXPECT_NEAR(atoms.atoms_froz_active.positions(0, 0), 1.2, 1e-12);
    EXPECT_NEAR(atoms.atoms_froz_active.positions(0, 1), 0.4, 1e-12);
    EXPECT_NEAR(atoms.atoms_froz_active.positions(0, 2), 0.5, 1e-12);
    EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
}

TEST_F(ProblemSetUpTest, ActivateAllFrozenPopulatesPairtypesAndSupportsDistAt)
{
    for (const double activation_distance: {0.0, -1.0}) {
        gpr::AtomsConfiguration atoms_conf;
        atoms_conf.atoms_mov.resize(2);
        atoms_conf.atoms_mov.type.setConstant(0);
        gpr::coord::set(atoms_conf.atoms_mov.positions, 0, 0, {0.0, 0.0, 1.0});
        gpr::coord::set(atoms_conf.atoms_mov.positions, 0, 1, {1.5, 0.0, 1.0});
        atoms_conf.atoms_froz_active.resize(0);
        atoms_conf.atoms_froz_inactive.resize(2);
        atoms_conf.atoms_froz_inactive.type.setConstant(1);
        gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 0,
                        {0.0, 0.0, 0.0});
        gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 1,
                        {1.5, 0.0, 0.0});
        atoms_conf.pairtype.resize(2, 2);
        atoms_conf.pairtype.setConstant(EMPTY);
        atoms_conf.pairtype(0, 0) = 0;
        atoms_conf.n_pt = 1;

        gpr::Coord R(2, 6);
        R << 0.0, 0.0, 1.0, 1.5, 0.0, 1.0,  //
            0.2, 0.0, 1.2, 1.6, 0.0, 1.1;

        EXPECT_TRUE(
            setup.activateFrozenAtoms(R, activation_distance, atoms_conf));
        EXPECT_EQ(atoms_conf.atoms_froz_active.type.size(), 2);
        EXPECT_EQ(atoms_conf.atoms_froz_inactive.type.size(), 0);
        EXPECT_EQ(atoms_conf.n_pt, 2);
        EXPECT_EQ(atoms_conf.pairtype(0, 1), 1);
        EXPECT_EQ(atoms_conf.pairtype(1, 0), 1);

        aux::Distance distance;
        gpr::FieldMatrixd lengthscale(1, 2);
        lengthscale << 1.0, 1.0;
        gpr::FieldMatrixd dist;
        distance.dist_at(R, R, atoms_conf, lengthscale, dist);
        ASSERT_EQ(dist.rows(), 2);
        ASSERT_EQ(dist.cols(), 2);
        EXPECT_TRUE(dist.allFinite());
        EXPECT_GT(dist(0, 1), 0.0);
    }
}

TEST_F(ProblemSetUpTest,
       ActivateAllFrozenPreservesExistingActiveAtomsAndPopulatesPairtypes)
{
    gpr::AtomsConfiguration atoms_conf;
    atoms_conf.atoms_mov.resize(1);
    atoms_conf.atoms_mov.type.setConstant(0);
    gpr::coord::set(atoms_conf.atoms_mov.positions, 0, 0, {0.0, 0.0, 1.0});

    atoms_conf.atoms_froz_active.resize(1);
    atoms_conf.atoms_froz_active.type.setConstant(1);
    gpr::coord::set(atoms_conf.atoms_froz_active.positions, 0, 0,
                    {0.0, 0.0, 0.0});

    atoms_conf.atoms_froz_inactive.resize(1);
    atoms_conf.atoms_froz_inactive.type.setConstant(2);
    gpr::coord::set(atoms_conf.atoms_froz_inactive.positions, 0, 0,
                    {2.0, 0.0, 0.0});

    atoms_conf.pairtype.resize(3, 3);
    atoms_conf.pairtype.setConstant(EMPTY);
    atoms_conf.pairtype(0, 0) = 0;
    atoms_conf.pairtype(0, 1) = 1;
    atoms_conf.pairtype(1, 0) = 1;
    atoms_conf.n_pt = 2;

    const gpr::Coord R = atoms_conf.atoms_mov.positions;
    EXPECT_TRUE(setup.activateFrozenAtoms(R, -1.0, atoms_conf));
    ASSERT_EQ(atoms_conf.atoms_froz_active.type.size(), 2);
    EXPECT_EQ(atoms_conf.atoms_froz_inactive.type.size(), 0);
    EXPECT_EQ(atoms_conf.atoms_froz_active.type(0, 0), 1);
    EXPECT_EQ(atoms_conf.atoms_froz_active.type(0, 1), 2);
    EXPECT_EQ(gpr::coord::at(atoms_conf.atoms_froz_active.positions, 0),
              Eigen::Vector3d(0.0, 0.0, 0.0));
    EXPECT_EQ(gpr::coord::at(atoms_conf.atoms_froz_active.positions, 1),
              Eigen::Vector3d(2.0, 0.0, 0.0));
    EXPECT_EQ(atoms_conf.n_pt, 3);
    EXPECT_EQ(atoms_conf.pairtype(0, 2), 2);
    EXPECT_EQ(atoms_conf.pairtype(2, 0), 2);
}

// On this cell the minimum-image wrap of an exact lattice vector exceeds
// eight times the rounding bound, 8 * DBL_EPSILON times the longest row,
// so the minimum-image test leaves the image in place. The periodic rows
// rebuild the vector and the image is removed before activation. A slab
// and a wire keep a separation on an open axis.
TEST_F(ProblemSetUpTest, IllConditionedLatticeImageIsRemovedBeforeActivation)
{
    gpr::Coord R(1, 3);
    R << 0.0, 0.0, 0.0;

    {
        double condition = 0.0;
        const std::array<double, 9> cell =
            illConditionedTriclinicCell(condition);
        EXPECT_GE(condition, 1000.0);
        EXPECT_EQ(gpr::geometry::cellPeriodicAxes(cell.data()),
                  (std::array<bool, 3>{true, true, true}));
        const Eigen::Vector3d image = cellRow(cell, 0) + cellRow(cell, 1);
        const Eigen::Vector3d neighbour(1.2, 0.4, 0.5);
        const gpr::geometry::PairBox box(cell);
        const double wrap =
            box.displacement(Eigen::Vector3d::Zero(), image).norm();
        const double bound = 8.0 * DBL_EPSILON * longestRow(cell);
        EXPECT_GT(wrap, 8.0 * bound);

        gpr::AtomsConfiguration atoms =
            frozenBesideOneMoving(cell, {image, neighbour});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
        expectActiveAtom(atoms.atoms_froz_active, 0, neighbour);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
    }

    {
        const std::array<double, 9> slab = {10.0, 0.4, 0.0, 0.25, 8.0,
                                            0.0,  0.0, 0.0, 0.0};
        EXPECT_EQ(gpr::geometry::cellPeriodicAxes(slab.data()),
                  (std::array<bool, 3>{true, true, false}));
        const Eigen::Vector3d image = cellRow(slab, 0) + cellRow(slab, 1);
        const Eigen::Vector3d open_only(0.0, 0.0, 6.0);
        const Eigen::Vector3d image_and_open = image + open_only;
        const Eigen::Vector3d neighbour(1.3, 0.5, 0.2);
        gpr::AtomsConfiguration atoms = frozenBesideOneMoving(
            slab, {image, open_only, image_and_open, neighbour});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 3);
        expectActiveAtom(atoms.atoms_froz_active, 0, open_only);
        expectActiveAtom(atoms.atoms_froz_active, 1, image_and_open);
        expectActiveAtom(atoms.atoms_froz_active, 2, neighbour);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
    }

    {
        const std::array<double, 9> wire = {0.0, 0.0, 0.0,  0.0, 0.0,
                                            0.0, 0.3, -0.2, 11.0};
        EXPECT_EQ(gpr::geometry::cellPeriodicAxes(wire.data()),
                  (std::array<bool, 3>{false, false, true}));
        const Eigen::Vector3d image = cellRow(wire, 2);
        const Eigen::Vector3d beside = image + Eigen::Vector3d(0.7, 0.1, 0.0);
        const Eigen::Vector3d open(1.0, 0.0, 0.0);
        gpr::AtomsConfiguration atoms =
            frozenBesideOneMoving(wire, {image, beside, open});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 2);
        expectActiveAtom(atoms.atoms_froz_active, 0, beside);
        expectActiveAtom(atoms.atoms_froz_active, 1, open);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
    }
}

// The minimum-image wrap of an exact lattice vector can also land above
// the rounding bound but within eight times it, on the cell above and on
// two milder ones. Those images are removed too, from the inactive and the
// active set. A site two bounds off a lattice image is not that image and
// stays. The active case uses a positive radius so a clone the cleanup
// missed would remain active.
TEST_F(ProblemSetUpTest, LatticeImageJustPastTheBoundIsRemovedBeforeActivation)
{
    gpr::Coord R(1, 3);
    R << 0.0, 0.0, 0.0;
    const Eigen::Vector3d direction =
        Eigen::Vector3d(1.0, 2.0, 3.0).normalized();
    const Eigen::Vector3d neighbour(1.2, 0.4, 0.5);

    {
        double condition = 0.0;
        const std::array<double, 9> cell =
            illConditionedTriclinicCell(condition);
        EXPECT_GE(condition, 1000.0);
        const gpr::geometry::PairBox box(cell);
        const double bound = 8.0 * DBL_EPSILON * longestRow(cell);
        const Eigen::Vector3d row_image = cellRow(cell, 2);
        const Eigen::Vector3d pair_image = cellRow(cell, 1) + cellRow(cell, 2);
        for (const Eigen::Vector3d& image: {row_image, pair_image}) {
            const double wrap =
                box.displacement(Eigen::Vector3d::Zero(), image).norm();
            EXPECT_GT(wrap, bound);
            EXPECT_LE(wrap, 8.0 * bound);
        }
        const Eigen::Vector3d near_miss =
            cellRow(cell, 0) + cellRow(cell, 1) + 2.0 * bound * direction;

        gpr::AtomsConfiguration atoms = frozenBesideOneMoving(
            cell, {row_image, pair_image, near_miss, neighbour});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 2);
        expectActiveAtom(atoms.atoms_froz_active, 0, near_miss);
        expectActiveAtom(atoms.atoms_froz_active, 1, neighbour);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);

        gpr::AtomsConfiguration active =
            frozenBesideOneMoving(cell, {neighbour});
        active.atoms_froz_active.resize(1);
        active.atoms_froz_active.type.setConstant(1);
        gpr::coord::set(active.atoms_froz_active.positions, 0, 0, row_image);
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 100.0, active));
        ASSERT_EQ(active.atoms_froz_active.type.size(), 1);
        expectActiveAtom(active.atoms_froz_active, 0, neighbour);
        EXPECT_EQ(active.atoms_froz_inactive.type.size(), 0);
    }

    {
        double condition = 0.0;
        const std::array<double, 9> cell =
            illConditionedTriclinicCell(condition, 0.03);
        EXPECT_LT(condition, 100.0);
        const gpr::geometry::PairBox box(cell);
        const double bound = 8.0 * DBL_EPSILON * longestRow(cell);
        const Eigen::Vector3d image = cellRow(cell, 0) + cellRow(cell, 1);
        const double wrap =
            box.displacement(Eigen::Vector3d::Zero(), image).norm();
        EXPECT_GT(wrap, bound);
        EXPECT_LE(wrap, 8.0 * bound);
        const Eigen::Vector3d near_miss =
            cellRow(cell, 2) + 2.0 * bound * direction;
        const double near_wrap =
            box.displacement(Eigen::Vector3d::Zero(), near_miss).norm();
        EXPECT_GT(near_wrap, bound);
        EXPECT_LE(near_wrap, 8.0 * bound);

        gpr::AtomsConfiguration atoms =
            frozenBesideOneMoving(cell, {image, near_miss, neighbour});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 2);
        expectActiveAtom(atoms.atoms_froz_active, 0, near_miss);
        expectActiveAtom(atoms.atoms_froz_active, 1, neighbour);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
    }

    {
        double condition = 0.0;
        const std::array<double, 9> cell =
            illConditionedTriclinicCell(condition, 0.08);
        EXPECT_LT(condition, 100.0);
        const gpr::geometry::PairBox box(cell);
        const double bound = 8.0 * DBL_EPSILON * longestRow(cell);
        const Eigen::Vector3d first = cellRow(cell, 0) + cellRow(cell, 1);
        const Eigen::Vector3d second = cellRow(cell, 0) + cellRow(cell, 2);
        for (const Eigen::Vector3d& image: {first, second}) {
            const double wrap =
                box.displacement(Eigen::Vector3d::Zero(), image).norm();
            EXPECT_GT(wrap, bound);
            EXPECT_LE(wrap, 2.0 * bound);
        }

        gpr::AtomsConfiguration atoms =
            frozenBesideOneMoving(cell, {first, second, neighbour});
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 0.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
        expectActiveAtom(atoms.atoms_froz_active, 0, neighbour);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
    }
}

// A nonpositive distance activates every inactive frozen atom and keeps
// atoms already active, in that order. Distance 0 and a negative distance
// do that. A positive distance activates only atoms inside the radius.
TEST_F(ProblemSetUpTest, NonpositiveDistanceKeepsAtomsAlreadyActive)
{
    auto make = [] {
        gpr::AtomsConfiguration atoms;
        atoms.positions.resize(1, 12);
        atoms.positions.setZero();
        atoms.atoms_mov.resize(1);
        atoms.atoms_mov.type.setConstant(0);
        gpr::coord::set(atoms.atoms_mov.positions, 0, 0, {0.0, 0.0, 0.0});
        atoms.atoms_froz_active.resize(1);
        atoms.atoms_froz_active.type.setConstant(1);
        gpr::coord::set(atoms.atoms_froz_active.positions, 0, 0,
                        {1.0, 0.0, 0.0});
        atoms.atoms_froz_inactive.resize(2);
        atoms.atoms_froz_inactive.type.setConstant(1);
        atoms.atoms_froz_inactive.type(0, 1) = 2;
        gpr::coord::set(atoms.atoms_froz_inactive.positions, 0, 0,
                        {4.0, 0.0, 0.0});
        gpr::coord::set(atoms.atoms_froz_inactive.positions, 0, 1,
                        {8.0, 0.0, 0.0});
        atoms.pairtype.resize(3, 3);
        atoms.pairtype.setConstant(EMPTY);
        atoms.pairtype(0, 0) = 0;
        atoms.pairtype(0, 1) = 1;
        atoms.pairtype(1, 0) = 1;
        atoms.n_pt = 2;
        atoms.nn_frozen = 0;
        atoms.evict_frozen = false;
        return atoms;
    };

    const auto at1 = Eigen::Vector3d(1.0, 0.0, 0.0);
    const auto at4 = Eigen::Vector3d(4.0, 0.0, 0.0);
    const auto at8 = Eigen::Vector3d(8.0, 0.0, 0.0);
    gpr::Coord R(1, 3);
    R << 0.0, 0.0, 0.0;

    {
        gpr::AtomsConfiguration atoms = make();
        EXPECT_FALSE(setup.activateFrozenAtoms(R, 2.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 1);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_active.positions, 0), at1);
        EXPECT_EQ(atoms.atoms_froz_active.type(0, 0), 1);
        ASSERT_EQ(atoms.atoms_froz_inactive.type.size(), 2);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_inactive.positions, 0), at4);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_inactive.positions, 1), at8);
        EXPECT_EQ(atoms.atoms_froz_inactive.type(0, 0), 1);
        EXPECT_EQ(atoms.atoms_froz_inactive.type(0, 1), 2);
        EXPECT_EQ(atoms.n_pt, 2);
        EXPECT_EQ(atoms.pairtype(0, 1), 1);
        EXPECT_EQ(atoms.pairtype(0, 2), EMPTY);
    }

    {
        gpr::AtomsConfiguration atoms = make();
        EXPECT_TRUE(setup.activateFrozenAtoms(R, 5.0, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 2);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_active.positions, 0), at1);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_active.positions, 1), at4);
        EXPECT_EQ(atoms.atoms_froz_active.type(0, 0), 1);
        EXPECT_EQ(atoms.atoms_froz_active.type(0, 1), 1);
        ASSERT_EQ(atoms.atoms_froz_inactive.type.size(), 1);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_inactive.positions, 0), at8);
        EXPECT_EQ(atoms.atoms_froz_inactive.type(0, 0), 2);
        EXPECT_EQ(atoms.n_pt, 2);
        EXPECT_EQ(atoms.pairtype(0, 1), 1);
        EXPECT_EQ(atoms.pairtype(0, 2), EMPTY);
    }

    auto expect_all = [&](double distance) {
        gpr::AtomsConfiguration atoms = make();
        EXPECT_TRUE(setup.activateFrozenAtoms(R, distance, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 3);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_active.positions, 0), at1);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_active.positions, 1), at4);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_active.positions, 2), at8);
        EXPECT_EQ(atoms.atoms_froz_active.type(0, 0), 1);
        EXPECT_EQ(atoms.atoms_froz_active.type(0, 1), 1);
        EXPECT_EQ(atoms.atoms_froz_active.type(0, 2), 2);
        EXPECT_EQ(atoms.atoms_froz_inactive.type.size(), 0);
        EXPECT_EQ(atoms.n_pt, 3);
        EXPECT_EQ(atoms.pairtype(0, 1), 1);
        EXPECT_EQ(atoms.pairtype(0, 2), 2);
        EXPECT_FALSE(setup.activateFrozenAtoms(R, distance, atoms));
        ASSERT_EQ(atoms.atoms_froz_active.type.size(), 3);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_active.positions, 0), at1);
        EXPECT_EQ(gpr::coord::at(atoms.atoms_froz_active.positions, 2), at8);
    };
    expect_all(0.0);
    expect_all(-2.5);
}

} /* namespace tests */
} /* namespace gpr */
