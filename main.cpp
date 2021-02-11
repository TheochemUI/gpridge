/*
 * main.cpp
 *
 *  Created on: 28 May 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <unordered_map>

#include "gpr/Enums.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/AtomicDimer.h"
#include "gpr/covariance_functions/ConstantCF.h"
#include "gpr/covariance_functions/SexpatCF.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/Potentials/EAMPotential.h"
#include "managers/io/FileManager.h"

void oldInitializer(const gpr::Coord& R_init, const InputParameters& parameters,
             AtomsConfiguration& atoms_config)
{
    aux::ProblemSetUp problem_setup;
    
    Index_t H2_atomtype = 0;
    Index_t Cu_atomtype = 1;
    
    Index_t number_of_H2 = R_init.getNj() / 3; // number of moving atoms
    Index_t number_of_Cu = atoms_config.is_frozen.getSize() - number_of_H2;
    
    // 'conf_info' is a structure including information about the configurations
    // necessary for the GP model
    // 'conf_info.conf_fro': coordinates of active frozen atoms (N_fro x 3)
    // In the beginning, list none of the frozen atoms as active
    atoms_config.atoms_froz_active.clear();
    // 'conf_info.atomtype_mov': atomtype indices for moving atoms (1 x N_mov)
    atoms_config.atoms_mov.type.resize(1, number_of_H2);
    atoms_config.atoms_mov.type.set(H2_atomtype);
    // 'conf_info.atomtype_fro': atomtype indices for active frozen atoms (1 x N_fro)
    atoms_config.atoms_froz_active.type.clear();
    // The atomtypes must be indexed as 1,2,...,n_at.
    Index_t n_at = 2; // number of atomtypes (including also the types of inactive frozen atoms)
    // 'conf_info.pairtype': pairtype indices for pairs of atomtypes (n_at x n_at)
    // Active pairtypes are indexed as 1,2,...,n_pt. Inactive pairtypes are given index 0.
    atoms_config.pairtype.resize(n_at, n_at);
    atoms_config.pairtype.set(EMPTY);
    // 'conf_info.n_pt': number of active pairtypes
    atoms_config.n_pt = 0;
    // Set pairtype indices for moving+moving atom pairs (and update number of active pairtypes):
    problem_setup.setPairtypeForMovingAtoms(atoms_config.atoms_mov.type,
                                            atoms_config.n_pt,
                                            atoms_config.pairtype);
       
    // 'conf_info_inactive' is a structure including information about inactive frozen atoms:
    // 'conf_info_inactive.conf_ifro': coordinates of inactive frozen atoms (N_ifro x 3)
    // In the beginning, list all frozen atoms as inactive:
    atoms_config.atoms_froz_inactive.positions.resize(1, 3 * number_of_Cu);
    for(Index_t i = 0; i < number_of_Cu; ++i) {
        atoms_config.atoms_froz_inactive.positions.set(0, i,
                                             atoms_config.positions.at(i));
    }
    
    // 'conf_info_inactive.atomtype_ifro': atomtype indices for inactive frozen atoms (1 x N_ifro)
    atoms_config.atoms_froz_inactive.type.resize(1, atoms_config.atoms_froz_inactive.positions.getNumPoints());
    atoms_config.atoms_froz_inactive.type.set(Cu_atomtype);
    
    // Activate frozen atoms within activation distance:
    problem_setup.activateFrozenAtoms(R_init, parameters.actdist_fro.value,
                                      atoms_config);
}

// n_at - number of atomtypes (including also the types of inactive frozen atoms)
// The atomtypes must be indexed as 0,1,...,n_at-1.
void newInitializer(const gpr::Coord& R_init, const InputParameters& parameters,
             const std::unordered_map<std::string, Index_t> atomtypes,
             AtomsConfiguration& atoms_config)
{
    aux::ProblemSetUp problem_setup;
    Index_t number_of_mov_atoms = atoms_config.countMovingAtoms();
    Index_t number_of_fro_atoms = atoms_config.is_frozen.getSize() - number_of_mov_atoms;
    
    // Resize structures for moving and frozen atoms
    atoms_config.atoms_mov.resize(number_of_mov_atoms);
    atoms_config.atoms_froz_inactive.resize(number_of_fro_atoms);
    
    atoms_config.atoms_mov.type.set(atomtypes.at("H2"));
    atoms_config.atoms_froz_inactive.type.set(atomtypes.at("Cu"));
    
    // Assign moving and frozen atoms and list all frozen atoms as inactive
    Index_t counter_f = 0, counter_m = 0;
    for(Index_t n = 0; n < atoms_config.is_frozen.getSize(); ++n) {
        if (atoms_config.is_frozen[n] == MOVING_ATOM)
            atoms_config.atoms_mov.positions.set(0, counter_m++,
                                                   atoms_config.positions.at(n));
        else
            atoms_config.atoms_froz_inactive.positions.set(0, counter_f++,
                                                           atoms_config.positions.at(n));
    }
    
    // Pairtype indices for pairs of atomtypes (n_at x n_at)
    // Active pairtypes are indexed as 0,1,...,n_pt-1. Inactive pairtypes are
    // given index EMPTY.
    atoms_config.pairtype.resize((Index_t)atomtypes.size(),
                                 (Index_t)atomtypes.size());
    atoms_config.pairtype.set(EMPTY);

    // Set pairtype indices for moving+moving atom pairs (and update number of
    // active pairtypes)
    problem_setup.setPairtypeForMovingAtoms(atoms_config.atoms_mov.type,
                                            atoms_config.n_pt,
                                            atoms_config.pairtype);
    
    // Activate frozen atoms within activation distance
    problem_setup.activateFrozenAtoms(R_init, parameters.actdist_fro.value,
                                      atoms_config);
}

void setUpProblem(atmd::AtomicDimer &atomic_dimer)
{
    typedef gpr::Field<double> FieldDbl;

    std::map<std::string, gpr::Coord*> dict_coord;
    std::map<std::string, FieldDbl*> dict_field;
    
    io::FileManager fm;
    
    aux::ProblemSetUp problem_setup;
    gpr::Coord R_all_init;  // no initial data points
    FieldDbl E_all_init;    // no initial data
    gpr::Coord G_all_init;  // no initial data
    gpr::Coord R_init;
    FieldDbl E_init;
    gpr::Coord G_init;
    gpr::Coord orient_init, orient_init_tmp, orient_start;
    gpr::Coord R_sp, R;
    FieldDbl conf;
    InputParameters parameters;
    Observation init_observations;
    Observation init_middle_point;
    AtomsConfiguration atoms_config;
    
    atoms_config.clear();
    
    // Read input parameters
    fm.readInputFile("input/input.dat", parameters);
    
    // Read the initial orientation from the input file
    dict_coord["orient_init"] = &orient_init;
    dict_coord["orient_start"] = &orient_start;
    fm.readDataFile("input/orients_CuH2.dat", dict_coord);
    dict_coord.clear();
    
    // Read the initial middle point from the input file
    dict_coord["R_sp"] = &R_sp;
    fm.readDataFile("input/displacedH2.dat", dict_coord);
    dict_coord.clear();
    
    // Read the initial configuration data from the input file
    dict_field["conf"] = &conf;
    fm.readDataFile("input/CuH2-init_PES_point.dat", dict_field);
    dict_field.clear();
    
    // Set up a structure with configuration of all atoms
    atoms_config.assignFromField(conf);
    
    // Define the initial middle point of the dimer
    // Initial middle point not observed
    R_init.resize(1, R_sp.getNj());
    double dist_sp = parameters.dist_sp.value[parameters.i_dist.value];
    for(Index_t n = 0; n < R_sp.getNj(); ++n) {
        R_init[n] = R_sp[n] + dist_sp * orient_start(parameters.i_run.value, n);
    }
    E_init.clear();
    G_init.clear();
    
    /* ********************************************************* */
    /* ********************************************************* */
    /* ********************************************************* */
//    oldInitializer(R_init, parameters, atoms_config);
    /* ********************************************************* */
    /* ********************************************************* */
    /* ********************************************************* */
    std::unordered_map<std::string, Index_t> atomtypes = { {"H2", 0}, {"Cu", 1} };
    newInitializer(R_init, parameters, atomtypes, atoms_config);
    /* ********************************************************* */
    /* ********************************************************* */
    /* ********************************************************* */
    
    init_observations.clear();
    init_middle_point.clear();
    init_middle_point.R = R_init;
        
    atomic_dimer.initialize(parameters, init_observations, init_middle_point,
                            orient_init, atoms_config);
}

int main(int argc, char **argv)
{
    int error = 0;

//    ::testing::InitGoogleTest(&argc, argv);
//    error = RUN_ALL_TESTS();

    // Declare main objects
    atmd::AtomicDimer atomic_dimer;
    pot::EAMPotential *eam_potential = new pot::EAMPotential;

    // Set up the problem
    // Define (default) properties of the internal algorithms
    // TODO: just make a separate class to initialize everything
    //    atomic_dimer.setUpDefault();
    setUpProblem(atomic_dimer);

    // Execute the dimer method with GPR
    atomic_dimer.execute(*eam_potential);

    delete eam_potential;
    
    return error;
}
