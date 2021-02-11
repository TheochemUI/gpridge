/*
 * ProblemSetUpimer.cpp
 *
 *  Created on: 24 Sep 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "ProblemSetUp.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cfloat>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>

#include "../Enums.h"
#include "../Potentials/EAMPotential.h"
#include "../../managers/io/ErrorManager.h"

namespace aux {

ProblemSetUp::ProblemSetUp() { }

ProblemSetUp::~ProblemSetUp() { }

// FIXME: change arguments' names (see header)
void ProblemSetUp::cutOffEnergy(const gpr::Field<double>& E_reference, gpr::Field<double>& E_R)
{
    if (E_R.getSize() != 0)
        E_R = E_R - E_reference;
}

bool ProblemSetUp::activateFrozenAtoms(const gpr::Coord& R, const Index_t actdist_fro,
                                       AtomsConfiguration& atoms_config)
{
    std::vector<Index_t> atomtype_active_fro_new(
                                                 atoms_config.atoms_froz_inactive.positions.getNj(), 0);    // Atomtypes of new active frozen atoms
    bool new_active_atoms = false;  // Indicator of occurrence of new active frozen atoms
    std::vector<Index_t> to_be_removed(atoms_config.atoms_froz_inactive.positions.getNj(), 0);
    std::vector<int> activated_atoms(atoms_config.atoms_froz_inactive.positions.getNj() / 3, EMPTY);
    Index_t last_elt = 0;
    
    assertMsg(!atoms_config.atoms_froz_inactive.type.isEmpty(),
              "Error! The vector 'atomtype_froz_inactive' is empty!\n");
        
    if (atoms_config.atoms_froz_inactive.positions.getNj() > 0) {
        if (actdist_fro < UINT_MAX) {
            // Activate inactive frozen atoms within the radius of 'actdist_fro'
            // from some moving atom
            for (Index_t i = 0; i < R.getNi(); ++i) {
                for (Index_t n = 0; n < atoms_config.atoms_froz_inactive.positions.getNj() / 3;
                     ++n) {

                    vector3_reg atom_frozen_inactive =
                                    atoms_config.atoms_froz_inactive.positions.at(0, n);
                    std::vector<double> dist_ifro_i(R.getNumPoints());
                    int active_fro_new_i = EMPTY;

                    // Subtract all coordinates
                    for (Index_t m = 0; m < R.getNj(); m += 3) {
                        vector3_reg tmp;
                        tmp.x = atom_frozen_inactive.x - R(i, m);
                        tmp.y = atom_frozen_inactive.y - R(i, m + 1);
                        tmp.z = atom_frozen_inactive.z - R(i, m + 2);
                        dist_ifro_i[m / 3] = tmp.length();
                    }

                    for (Index_t m = 0; m < dist_ifro_i.size(); ++m) {
                        if (dist_ifro_i[m] <= actdist_fro) {
                            active_fro_new_i = n;
                            break;
                        }
                    }

                    if (active_fro_new_i != EMPTY) {
                        new_active_atoms = true;
                        
                        // Check if the atom has already been activated
                        if (activated_atoms[active_fro_new_i] == EMPTY) {
                            activated_atoms[active_fro_new_i] = active_fro_new_i;

                            atoms_config.atoms_froz_active.positions.appendVector3d(
                              atoms_config.atoms_froz_inactive.positions.at(0, active_fro_new_i));
      
                            // atoms_config.atomtype_fro = [atoms_config.atomtype_fro,atoms_config.atomtype_ifro(active_fro_new_i)];
                            Index_t old_nj = atoms_config.atoms_froz_active.type.getNj();
                            atoms_config.atoms_froz_active.type.resize(1,
                                                          old_nj + 1, 1, false);
                            atoms_config.atoms_froz_active.type[old_nj] =
                                atoms_config.atoms_froz_inactive.type[active_fro_new_i];
                            
                            atomtype_active_fro_new[last_elt] =
                                atoms_config.atoms_froz_inactive.type[active_fro_new_i];

                            to_be_removed[last_elt] = active_fro_new_i;

                            ++last_elt;

                            // TODO: check if the following is necessary
                            // To be safe:
                            if (last_elt == atomtype_active_fro_new.size())
                                atomtype_active_fro_new.resize(
                                    2 * atomtype_active_fro_new.size());
                        }
                    }
                }
            }
            
            // Remove redundant elements
            // atoms_config.conf_ifro(active_fro_new_i,:) = [];
            // atoms_config.atomtype_ifro(active_fro_new_i) = [];
            for (int n = last_elt - 1; n >= 0; --n) {
                atoms_config.atoms_froz_inactive.positions.deleteSliceVAt(to_be_removed[n]);
                atoms_config.atoms_froz_inactive.type.deleteSliceV(to_be_removed[n]);
            }

//            atomtype_active_fro_new.erase(
//                atomtype_active_fro_new.begin() + last_elt,
//                atomtype_active_fro_new.end());
//            atoms_config.atomtype_fro.appendVector(atomtype_active_fro_new);
//            // atoms_config.atomtype_fro.resize(
//            //     1, (Index_t)atomtype_active_fro_new.size());
//            // atoms_config.atomtype_fro = atomtype_active_fro_new;
        }
        else {
            // Activate all inactive frozen atoms
            new_active_atoms = true;

            atoms_config.atoms_froz_active.positions.append(atoms_config.atoms_froz_inactive.positions);
            atoms_config.atoms_froz_active.type.append(atoms_config.atoms_froz_inactive.type);

            for (Index_t n = 0; n < atomtype_active_fro_new.size(); ++n)
                atomtype_active_fro_new[n] = atoms_config.atoms_froz_inactive.type[n];

            atoms_config.atoms_froz_inactive.clear();
        }

        // Activate new pairtypes if necessary
        if (new_active_atoms) {
            // Sort and clean up the `atomtype_active_fro_new` vector from
            // duplicates.
            std::sort(atomtype_active_fro_new.begin(),
                      atomtype_active_fro_new.end());
            auto last_fro = std::unique(atomtype_active_fro_new.begin(),
                                        atomtype_active_fro_new.end());
            atomtype_active_fro_new.erase(last_fro, atomtype_active_fro_new.end());
            
            // Get unique indices from `atoms_config.atomtype_mov`.
            std::set<Index_t> unique_atomtype_mov(
                atoms_config.atoms_mov.type.getInternalVector().begin(),
                atoms_config.atoms_mov.type.getInternalVector().end());

            // TODO: check! this looks like set_pairtype_mov()
            for (auto& at_i: unique_atomtype_mov) {
                for (auto& at_j: atomtype_active_fro_new) {
                    if (atoms_config.pairtype(at_i, at_j) == EMPTY) {
                        ++atoms_config.n_pt;
                        atoms_config.pairtype(at_i, at_j) = atoms_config.n_pt + EMPTY;
                        atoms_config.pairtype(at_j, at_i) = atoms_config.n_pt + EMPTY;
                    }
                }
            }
        }
    }
    return new_active_atoms;
}

void ProblemSetUp::updateConf(const gpr::Coord& unfreezed_atoms,
                        const AtomsConfiguration& atoms_config,
                        gpr::Coord& coord_atom_new)
{
    Index_t counter = 0;
    Index_t num_atoms = atoms_config.is_frozen.getSize();
    
    // FIXME: no need to make deep copy, keeping the allocation pattern should
    // be enough.
    coord_atom_new = atoms_config.positions;
   
    // Note, in the MATLAB version `conf_atom` and `coord_atom_old` are stored
    // in a single matrix with 4 columns
    for (Index_t n = 0; n < num_atoms; ++n) {
        if (atoms_config.is_frozen[n] == MOVING_ATOM) {
            coord_atom_new[3 * n] = unfreezed_atoms[3 * counter];
            coord_atom_new[3 * n + 1] = unfreezed_atoms[3 * counter + 1];
            coord_atom_new[3 * n + 2] = unfreezed_atoms[3 * counter + 2];
            ++counter;
        }
    }
}

void ProblemSetUp::setPairtypeForMovingAtoms(const gpr::Field<Index_t>& atomtype_mov,
                                             Index_t& n_pt, gpr::Field<int>& pairtype)
{
    Index_t N_mov = atomtype_mov.getSize();
    for (Index_t i = 0; i < N_mov - 1; ++i) {
        Index_t at_i = atomtype_mov(0, i);
        for (Index_t j = i + 1; j < N_mov; ++j) {
            Index_t at_j = atomtype_mov(0, j);
            if (pairtype(at_i, at_j) == EMPTY) {
                ++n_pt;
                pairtype(at_i, at_j) = n_pt + EMPTY;
                pairtype(at_j, at_i) = n_pt + EMPTY;
            }
        }
    }
}

} /* namespace gpr */
