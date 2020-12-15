/*
 * main.cpp
 *
 *  Created on: 28 May 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include <gtest/gtest.h>

#include "gpr/Enums.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/auxiliary/Setup.h"
#include "gpr/AtomicDimer.h"
#include "gpr/covariance_functions/ConstantCF.h"
#include "gpr/covariance_functions/SexpatCF.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "managers/io/FileManager.h"

void setUpProblem()
{
    typedef gpr::Field<double> FieldDbl;

    std::map<std::string, gpr::Coord*> dict_coord;
    std::map<std::string, FieldDbl*> dict_field;
    
    io::FileManager fm;
    
    atmd::Setup setup;
    aux::ProblemSetUp problem_setup;
    
    gpr::Coord R_all_init;  // no initial data points
    FieldDbl E_all_init;    // no initial data
    gpr::Coord G_all_init;  // no initial data
    gpr::Coord R_init;
    FieldDbl E_init;
    gpr::Coord G_init;
    gpr::Coord orient_init, orient_start;
    gpr::Coord R_sp, R;
    
    Index_t D = 0;
    Index_t N_mov = 0;
    
    ConfInfo conf_info;
    ConfInfo conf_info_inactive;
    FieldDbl conf;
    
    Parameters parameters;

    fm.readInputFile("input/input.dat", parameters);
    
//    parameters.print();
    
    // Read the initial orientation from the input file
    dict_coord["orient_init"] = &orient_init;
    dict_coord["orient_start"] = &orient_start;
    fm.readDataFile("input/orients_CuH2.dat", dict_coord);
    dict_coord.clear();
    
    // Read the initial middle point from the input file
    dict_coord["R_sp"] = &R_sp;
    dict_coord["R"] = &R;
    fm.readDataFile("input/MEP_CuH2.dat", dict_coord);
    dict_coord.clear();
    
    // Read the initial configuration data from the input file
    dict_field["conf"] = &conf;
    fm.readDataFile("input/CuH2-idpp8.dat", dict_field);
    dict_field.clear();
    
    // Define the initial middle point of the dimer
    // Initial middle point not observed
    R_init.resize(1, R_sp.getNj());
    double dist_sp = parameters.dist_sp.value[parameters.i_dist.value];
    for(Index_t n = 0; n < R_sp.getNj(); ++n) {
        R_init[n] = R_sp[n] + dist_sp * orient_start(parameters.i_run.value, n);
    }
    E_init.clear();
    G_init.clear();
    
    // Define the initial orientation of the dimer (unit vector along the
    // direction of the dimer)
    orient_init.append(orient_start, parameters.i_run.value);
    
    // Misc
    D = R_init.getNj(); // number of dimensions
    N_mov = D / 3; // number of moving atoms
    
    // 'conf_info' is a structure including information about the configurations
    // necessary for the GP model
    // 'conf_info.conf_fro': coordinates of active frozen atoms (N_fro x 3)
    // In the beginning, list none of the frozen atoms as active
    conf_info.conf_fro.clear();
    // 'conf_info.atomtype_mov': atomtype indices for moving atoms (1 x N_mov)
    conf_info.atomtype_mov.resize(1, N_mov);
    conf_info.atomtype_mov.set(0); // H atoms
    // 'conf_info.atomtype_fro': atomtype indices for active frozen atoms (1 x N_fro)
    conf_info.atomtype_fro.clear();
    // The atomtypes must be indexed as 1,2,...,n_at.
    Index_t n_at = 2; // number of atomtypes (including also the types of inactive frozen atoms)
    // 'conf_info.pairtype': pairtype indices for pairs of atomtypes (n_at x n_at)
    // Active pairtypes are indexed as 1,2,...,n_pt. Inactive pairtypes are given index 0.
    conf_info.pairtype.resize(n_at, n_at);
    conf_info.pairtype.set(EMPTY);
    // 'conf_info.n_pt': number of active pairtypes
    conf_info.n_pt = 0;
    // Set pairtype indices for moving+moving atom pairs (and update number of active pairtypes):
    setup.set_pairtype_mov(conf_info.atomtype_mov, conf_info.n_pt, conf_info.pairtype);
    
    // 'conf_info_inactive' is a structure including information about inactive frozen atoms:
    // 'conf_info_inactive.conf_ifro': coordinates of inactive frozen atoms (N_ifro x 3)
    // In the beginning, list all frozen atoms as inactive:
    conf_info_inactive.conf_fro.resize(216, 3);
    for(Index_t i = 0; i < conf_info_inactive.conf_fro.getNi(); ++i) {
        for(Index_t j = 0; j < conf_info_inactive.conf_fro.getNj(); ++j) {
            conf_info_inactive.conf_fro(i, j) = conf(i, j);
        }
    }
    // 'conf_info_inactive.atomtype_ifro': atomtype indices for inactive frozen atoms (1 x N_ifro)
    conf_info_inactive.atomtype_fro.resize(1, conf_info_inactive.conf_fro.getNi());
    conf_info_inactive.atomtype_fro.set(1); // Cu atoms

    
    // Activate frozen atoms within activation distance:
    problem_setup.activateFrozenAtoms(R_init, parameters.actdist_fro.value,
                                      conf_info, conf_info_inactive);
    
    
    // Some extra parameters.
    // TODO: These steps should be moved to the initializator of the AmoticDimer class
    uint8_t method_rot;
    uint8_t method_trans;
    StopCriteriaForDimer stop_citeria_dimer;
    StopCriteriaForDimer stop_citeria_gpr;
    IterationsLimits max_iter_init_rot;
    IterationsLimits max_iter_new_pairs;
    IterationsLimits max_iter_relax_rot;
    
    if (parameters.method_rot.value == "LBFGS_alg")
        method_rot = LBFGS_alg;
    if (parameters.method_trans.value == "LBFGS_alg")
        method_trans = LBFGS_alg;
    
    stop_citeria_dimer.force = parameters.T_dimer.value;
    stop_citeria_dimer.angle_rotation = parameters.T_anglerot_init.value;
    
    stop_citeria_gpr.angle_rotation = parameters.T_anglerot_gp.value;
    
    max_iter_init_rot.outer = parameters.num_iter_initrot.value;
    max_iter_init_rot.inner = parameters.num_iter.value;
    
    max_iter_new_pairs.outer = parameters.num_bigiter.value;
    max_iter_new_pairs.inner = parameters.num_iter.value;
    
    max_iter_relax_rot.outer = 1;
    max_iter_relax_rot.inner = parameters.num_iter_rot_gp.value;
}

int main(int argc, char **argv)
{
    int error = 0;

    ::testing::InitGoogleTest(&argc, argv);
    error = RUN_ALL_TESTS();

    // Declare main objects
    atmd::AtomicDimer atomic_dimer;

    // Set up the problem
    // Define (default) properties of the internal algorithms
    // TODO: just make a separate class to initialize everything
    //    atomic_dimer.setUpDefault();
//    setUpProblem();


    // Execute the dimer method with GPR
//    atomic_dimer.execute();

    return error;
}
