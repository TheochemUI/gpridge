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
                         ConfInfo& conf_info, ConfInfo& conf_info_inactive)
{
    // update_active_fro()
    std::vector<Index_t> atomtype_active_fro_new(
        conf_info_inactive.conf_fro.getNj(), 0);    // Atomtypes of new active frozen atoms
    bool new_active_atoms = false;  // Indicator of occurrence of new active frozen atoms
    std::vector<Index_t> to_be_removed(conf_info_inactive.conf_fro.getNj(), 0);
    Index_t last_elt = 0;
    
    if (conf_info_inactive.conf_fro.getNj() > 0) {
        if (actdist_fro < UINT_MAX) {
            // Activate inactive frozen atoms within the radius of 'actdist_fro'
            // from some moving atom
            for (Index_t i = 0; i < R.getNi(); ++i) {
                for (Index_t n = 0; n < conf_info_inactive.conf_fro.getNj() / 3;
                     ++n) {

                    vector3_reg conf_ifro =
                        conf_info_inactive.conf_fro.at(0, n);
                    std::vector<double> dist_ifro_i(R.getNumPoints());
                    int active_fro_new_i = EMPTY;

                    // Subtract all coordinates
                    for (Index_t m = 0; m < R.getNj(); m += 3) {
                        vector3_reg tmp;
                        tmp.x = conf_ifro.x - R(i, m);
                        tmp.y = conf_ifro.y - R(i, m + 1);
                        tmp.z = conf_ifro.z - R(i, m + 2);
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

                        conf_info.conf_fro.appendVector3d(
                          conf_info_inactive.conf_fro.at(0, active_fro_new_i));
  
                        // conf_info.atomtype_fro = [conf_info.atomtype_fro,conf_info_inactive.atomtype_ifro(active_fro_new_i)];
                        Index_t old_nj = conf_info.atomtype_fro.getNj();
                        conf_info.atomtype_fro.resize(1,
                                                      old_nj + 1, 1, false);
                        conf_info.atomtype_fro[old_nj] =
                            conf_info_inactive.atomtype_fro[active_fro_new_i];
                        
                        atomtype_active_fro_new[last_elt] =
                            conf_info_inactive.atomtype_fro[active_fro_new_i];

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
            
            // Remove redundant elements
            // conf_info_inactive.conf_ifro(active_fro_new_i,:) = [];
            // conf_info_inactive.atomtype_ifro(active_fro_new_i) = [];
            for (int n = last_elt - 1; n >= 0; --n) {
                conf_info_inactive.conf_fro.deleteSliceVAt(to_be_removed[n]);
                conf_info_inactive.atomtype_fro.deleteSliceV(to_be_removed[n]);
            }

//            atomtype_active_fro_new.erase(
//                atomtype_active_fro_new.begin() + last_elt,
//                atomtype_active_fro_new.end());
//            conf_info.atomtype_fro.appendVector(atomtype_active_fro_new);
//            // conf_info.atomtype_fro.resize(
//            //     1, (Index_t)atomtype_active_fro_new.size());
//            // conf_info.atomtype_fro = atomtype_active_fro_new;
        }
        else {
            // Activate all inactive frozen atoms
            new_active_atoms = true;

            conf_info.conf_fro.append(conf_info_inactive.conf_fro);
            conf_info.atomtype_fro.append(conf_info_inactive.atomtype_fro);

            for (Index_t n = 0; n < atomtype_active_fro_new.size(); ++n)
                atomtype_active_fro_new[n] = conf_info_inactive.atomtype_fro[n];

            conf_info_inactive.conf_fro.clear();
            conf_info_inactive.atomtype_fro.clear();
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
            
            // Get unique indices from `conf_info.atomtype_mov`.
            std::set<Index_t> unique_atomtype_mov(
                conf_info.atomtype_mov.getInternalVector().begin(),
                conf_info.atomtype_mov.getInternalVector().end());

            // TODO: check! this looks like set_pairtype_mov()
            for (auto& at_i: unique_atomtype_mov) {
                for (auto& at_j: atomtype_active_fro_new) {
                    if (conf_info.pairtype(at_i, at_j) == EMPTY) {
                        ++conf_info.n_pt;
                        conf_info.pairtype(at_i, at_j) = conf_info.n_pt + EMPTY;
                        conf_info.pairtype(at_j, at_i) = conf_info.n_pt + EMPTY;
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
   
    // Note, in the MATLAB version `conf_atom` and `gpr::Coord_atom_old` are stored
    // in a single matrix with 4 columns
    for (Index_t n = 0; n < num_atoms; ++n) {
        if (atoms_config.is_frozen[n] == 0) {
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
