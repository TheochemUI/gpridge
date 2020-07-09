/*
 * SetupTest.cpp
 *
 *  Created on: 26 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */
#include <cmath>
#include <limits>
#include "SetupTest.h"

namespace tests {

SetupTest::SetupTest() {

    threshold = 1e3 * DBL_EPSILON;   // The reference values in F_rot_ref
                                     // are taken from the Matlab code.
                                     // Due to difference in the precision
                                     // between C++ and Matlab, we are
                                     // scaling the threshold by 1e3.
}

SetupTest::~SetupTest() {
}

TEST_F(SetupTest, ForceRot) {

    gpr::Field<double> G01;
    gpr::Field<double> orient;
    gpr::Field<double> F_rot;
    std::vector<double> F_rot_ref(6);
    double dimer_sep = 0.01;

    G01.resize(2, 6);
    orient.resize(1, 6);

    G01(0, 0) =  0.0222174753484639;
    G01(0, 1) =  -0.0222402530044595;
    G01(0, 2) =  0.0185353722102027;
    G01(0, 3) =  -0.0173837548235882;
    G01(0, 4) =  0.0219137885404279;
    G01(0, 5) =  -0.0258161071576406;
    G01(1, 0) = 0.0214452456338877;
    G01(1, 1) = -0.0331231900862804;
    G01(1, 2) = 0.0283157675762483;
    G01(1, 3) = -0.0158030003032378;
    G01(1, 4) = 0.0208628464314946;
    G01(1, 5) = -0.0383251019392285;

    orient(0, 0) = -0.3810391799989235;
    orient(0, 1) = -0.5114555099749947;
    orient(0, 2) = 0.4411290293765586;
    orient(0, 3) = -0.3595730639399913;
    orient(0, 4) = -0.0734979445112717;
    orient(0, 5) = -0.5137439516964519;

    F_rot_ref = {-1.0732676278061717,
                  0.5286706052417522,
                 -0.5347551668163790,
                 -1.4747003484244667,
                 -0.0266229840558352,
                  0.8465087539411261};

    setup.force_rot(G01, orient, dimer_sep, F_rot);

    for(Index_t n = 0; n < F_rot.getNj(); ++n) {
        EXPECT_LE(std::fabs(F_rot(0, n) - F_rot_ref[n]), threshold)
                << "Elements of the field are not equal to the expected ones.";
    }
}

TEST_F(SetupTest, UpdateConf) {

    gpr::Setup setup;
    gpr::Coord unfreezed_atoms;
    gpr::Coord coord_atoms_old;
    gpr::Field<Index_t> conf_atom;
    gpr::Coord coord_atom_new;
    gpr::Coord coord_atom_ref;
    Index_t size = 10;

    unfreezed_atoms.resize(1, 3 * 2);
    coord_atoms_old.resize(1, 3 * size);
    conf_atom.resize(2, size);
    coord_atom_ref.resize(1, 3 * size);

    unfreezed_atoms.set(0, 0, {8.978562773030582, 9.932116280672286, 7.898827614144257});
    unfreezed_atoms.set(0, 1, {7.648887496635559, 9.955170515128863, 7.872742150466696});

    coord_atoms_old.set(0, 0, {5.7546000000000, 8.1385070000000, 6.9753600000000});
    coord_atoms_old.set(0, 1, {8.3122000000000, 8.1385070000000, 6.9753600000000});
    coord_atoms_old.set(0, 2, {10.869800000000, 8.1385070000000, 6.9753600000000});
    coord_atoms_old.set(0, 3, {5.7546000000000, 11.755500000000, 6.9753590000000});
    coord_atoms_old.set(0, 4, {8.3122000000000, 11.755500000000, 6.9753590000000});
    coord_atoms_old.set(0, 5, {10.869800000000, 11.755500000000, 6.9753590000000});
    coord_atoms_old.set(0, 6, {7.0334000000000, 9.9470030000000, 5.7487170000000});
    coord_atoms_old.set(0, 7, {9.5910000000000, 9.9470030000000, 5.7487170000000});
    coord_atoms_old.set(0, 8, {8.6822270000000, 9.9470040000000, 11.732978000000});
    coord_atoms_old.set(0, 9, {7.9421730000000, 9.9470040000000, 11.732978000000});

    conf_atom(0, 0) = 1;
    conf_atom(0, 1) = 1;
    conf_atom(0, 2) = 1;
    conf_atom(0, 3) = 1;
    conf_atom(0, 4) = 1;
    conf_atom(0, 5) = 1;
    conf_atom(0, 6) = 1;
    conf_atom(0, 7) = 1;
    conf_atom(0, 8) = 0;
    conf_atom(0, 9) = 0;

    conf_atom(1, 0) = 208;
    conf_atom(1, 1) = 209;
    conf_atom(1, 2) = 210;
    conf_atom(1, 3) = 211;
    conf_atom(1, 4) = 212;
    conf_atom(1, 5) = 213;
    conf_atom(1, 6) = 214;
    conf_atom(1, 7) = 215;
    conf_atom(1, 8) = 216;
    conf_atom(1, 9) = 217;

    coord_atom_ref.set(0, 0, {5.7546000000000, 8.1385070000000, 6.9753600000000});
    coord_atom_ref.set(0, 1, {8.3122000000000, 8.1385070000000, 6.9753600000000});
    coord_atom_ref.set(0, 2, {10.869800000000, 8.1385070000000, 6.9753600000000});
    coord_atom_ref.set(0, 3, {5.7546000000000, 11.755500000000, 6.9753590000000});
    coord_atom_ref.set(0, 4, {8.3122000000000, 11.755500000000, 6.9753590000000});
    coord_atom_ref.set(0, 5, {10.869800000000, 11.755500000000, 6.9753590000000});
    coord_atom_ref.set(0, 6, {7.0334000000000, 9.9470030000000, 5.7487170000000});
    coord_atom_ref.set(0, 7, {9.5910000000000, 9.9470030000000, 5.7487170000000});
    coord_atom_ref.set(0, 8, {8.978562773030582, 9.932116280672286, 7.898827614144257});
    coord_atom_ref.set(0, 9, {7.648887496635559, 9.955170515128863, 7.872742150466696});

    setup.update_conf(unfreezed_atoms, coord_atoms_old,
            conf_atom, coord_atom_new);

    for(Index_t n = 0; n < coord_atom_new.getNj() / 3; ++n) {
        EXPECT_LE((coord_atom_new.at(0, n) - coord_atom_ref.at(0, n)).length(), DBL_EPSILON)
                << "Elements of the field are not equal to the expected ones.";
    }
}

TEST_F(SetupTest, SetPairTypeMov) {

    gpr::Field<Index_t> atomtype_mov;
    Index_t n_pt;
    gpr::Field<int> pairtype;

    atomtype_mov.resize(1, 2);
    pairtype.resize(2, 2);

    atomtype_mov.set(0);
    pairtype.set(EMPTY);
    n_pt = 0;

    setup.set_pairtype_mov(atomtype_mov, n_pt, pairtype);

    EXPECT_EQ(n_pt, 1)
            << "Value of n_pt is not equal to one.";

    EXPECT_EQ(pairtype(0, 0), 1)
            << "Value of pairtype(0, 0) is not equal to one.";
    EXPECT_EQ(pairtype(0, 1), EMPTY)
            << "Value of pairtype(0, 1) is not equal to zero.";
    EXPECT_EQ(pairtype(1, 0), EMPTY)
            << "Value of pairtype(1, 0) is not equal to zero.";
    EXPECT_EQ(pairtype(1, 1), EMPTY)
            << "Value of pairtype(1, 1) is not equal to zero.";
}

TEST_F(SetupTest, TransIterLbfgs) {

    gpr::Coord R;
    gpr::Coord orient;
    gpr::Coord F_R;
    double curv;
    gpr::Field<double> param_trans;
    TransInfo transinfo;
    gpr::Coord R_new;
    gpr::Coord R_obs;
    gpr::Field<double> E_obs;
    gpr::Field<double> G_obs;
    gpr::Coord R_new_ref;

    R_new_ref.resize(1, 3 * 2);
    R.resize(1, 3 * 2);
    orient.resize(1, 3 * 2);
    F_R.resize(1, 3 * 2);
    param_trans.resize(1, 2);
    transinfo.F_trans_old.resize(1, 3 * 2);
    transinfo.deltaR_mem.resize(1, 3 * 2);

    R.set(0, 0, {8.982538896311098, 9.937443825779654, 7.894092264564180});
    R.set(0, 1, {7.652281581062163, 9.955691736800297, 7.877995340784432});

    orient.set(0, 0, {0.674705565855243, -0.016101844764894, -0.241764934787344});
    orient.set(0, 1, {-0.651738746177718,  0.007998301613614, -0.247458037267712});

    F_R.set(0, 0, {-0.021182098720882, 0.021747610563288, -0.018160531471649});
    F_R.set(0, 1, {0.016361342402227, -0.021295086644017, 0.024996940898092});

    curv = -5.156535441726833;

    param_trans(0, 0) = 0.1;
    param_trans(0, 1) = 0.1;

    transinfo.F_trans_old.set(0, 0, {0.016573148052742, 0.021299000761832, -0.032405928631147});
    transinfo.F_trans_old.set(0, 1, {-0.020164621279596, -0.021375777367842, 0.011575080077217});


    transinfo.deltaR_mem.set(0, 0,
            {0.165731480527417, 0.212990007618319, -0.324059286311467});
    transinfo.deltaR_mem.set(0, 1,
            {-0.201646212795956, -0.213757773678424, 0.115750800772167});
    transinfo.deltaR_mem *= 1e-3;


    R_new_ref.set(0, 0,
            {8.984799577839603, 9.946773537381196, 7.883158760864689});
    R_new_ref.set(0, 1,
            {7.648053020353811, 9.947018098632240, 7.884341447664946});


    setup.trans_iter_lbfgs(R, orient, F_R, curv, param_trans, transinfo, R_new,
            R_obs, E_obs, G_obs);



    for(Index_t n = 0; n < R_new.getSize(); ++n) {
        EXPECT_LE(fabs(R_new[n] - R_new_ref[n]), DBL_EPSILON)
                << "Elements of the field are not equal to the expected ones.";
    }
}

} /* namespace tests */
