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
#include "Setup.h"

namespace aux {

ProblemSetUp::ProblemSetUp() { }

ProblemSetUp::~ProblemSetUp() { }

// FIXME: change arguments' names (see header)
void ProblemSetUp::cutOffEnergy(const gpr::Coord& R, const gpr::Field<double>& E_level,
                               const gpr::Coord& conf,
                               const gpr::Field<Index_t>& conf_atom,
                               const vector3_reg& box, gpr::Field<double>& E_R,
                               gpr::Coord& G_R)
{
    // used to call "initializeEnergyAndGradient()"
    E_R = E_R - E_level;
}

void ProblemSetUp::initializeEnergyAndGradient(const gpr::Coord& R, const gpr::Field<double>& E_reference,
                      const gpr::Coord& conf, const gpr::Field<Index_t>& conf_atom,
                      const vector3_reg& system_size, gpr::Field<double>& E_R,
                      gpr::Coord& G_R)
{
    E_R.resize(E_reference.getNi(), E_reference.getNj(), E_reference.getNk());
    ECuH2(R, conf, conf_atom, system_size, E_R, G_R);
}

bool ProblemSetUp::activateFrozenAtoms(const gpr::Coord& R, const Index_t actdist_fro,
                         ConfInfo& conf_info, ConfInfo& conf_info_inactive)
{
    std::vector<Index_t> atomtype_active_fro_new(
        conf_info_inactive.conf_fro.getNi(), 0);
    std::vector<Index_t> to_be_removed(conf_info_inactive.conf_fro.getNi(), 0);
    Index_t last_elt = 0;
    bool was_executed = false;

    if (conf_info_inactive.conf_fro.getNi() > 0) {
        if (actdist_fro < UINT_MAX) {
            // Activate inactive frozen atoms within the radius of 'actdist_fro'
            // from some moving atom
            for (Index_t i = 0; i < R.getNi(); ++i) {
                for (Index_t n = 0; n < conf_info_inactive.conf_fro.getNi();
                     ++n) {
                    vector3_reg conf_ifro =
                        conf_info_inactive.conf_fro.at(n, 0);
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
                        was_executed = true;

                        conf_info.conf_fro.append(conf_info_inactive.conf_fro,
                                                  active_fro_new_i);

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
            for (int n = last_elt - 1; n >= 0; --n) {
                conf_info_inactive.conf_fro.deleteSlice(to_be_removed[n]);
                conf_info_inactive.atomtype_fro.deleteSliceV(to_be_removed[n]);
            }

            atomtype_active_fro_new.erase(
                atomtype_active_fro_new.begin() + last_elt,
                atomtype_active_fro_new.end());
            conf_info.atomtype_fro.resize(
                1, (Index_t)atomtype_active_fro_new.size());
            conf_info.atomtype_fro = atomtype_active_fro_new;
        } else {
            // Activate all inactive frozen atoms
            was_executed = true;

            conf_info.conf_fro.append(conf_info_inactive.conf_fro);
            conf_info.atomtype_fro.append(conf_info_inactive.atomtype_fro);

            for (Index_t n = 0; n < atomtype_active_fro_new.size(); ++n)
                atomtype_active_fro_new[n] = conf_info_inactive.atomtype_fro[n];

            conf_info_inactive.conf_fro.clear();
            conf_info_inactive.atomtype_fro.clear();
        }

        // Sort and clean up the `atomtype_active_fro_new` vector from
        // duplicates.
        std::sort(atomtype_active_fro_new.begin(),
                  atomtype_active_fro_new.end());
        auto last_fro = std::unique(atomtype_active_fro_new.begin(),
                                    atomtype_active_fro_new.end());
        atomtype_active_fro_new.erase(last_fro, atomtype_active_fro_new.end());

        if (was_executed) {
            // Get unique indices from `conf_info.atomtype_mov`.
            std::set<Index_t> unique_atomtype_mov(
                conf_info.atomtype_mov.getInternalVector().begin(),
                conf_info.atomtype_mov.getInternalVector().end());

            for (auto& at_i: unique_atomtype_mov) {
                for (auto& at_j: atomtype_active_fro_new) {
                    if (conf_info.pairtype(at_i, at_j) == EMPTY) {
                        ++conf_info.n_pt;
                        conf_info.pairtype(at_i, at_j) = conf_info.n_pt;
                        conf_info.pairtype(at_j, at_i) = conf_info.n_pt;
                    }
                }
            }
        }
    }
    
    return was_executed;
}

void ProblemSetUp::CuH2(const gpr::Coord& R, const vector3_reg& celldim, gpr::Coord& F,
                 double& E)
{
    std::string con_file_name = "tmp.con";
    std::string forces_file_name = "forces.out";
    std::string energy_file_name = "energy.out";
    std::string energy_xecutable_name = "./mEAMCUH2";
    std::ofstream os;
    std::ifstream is;

    /*
     * THIS BLOCK WRITES PROPER INPUT (.con) FOR THE POTENTIAL
     * note: rueit only works if two H atoms are included and placed at the end
     * of the Cu gpr::Coordinates
     */
    os.open(con_file_name.c_str(), std::ios::out);
    assert(((void)("Output file cannot be opened"), os.is_open()));

    os << "Random Number Seed"
       << "\n";
    os << "Time"
       << "\n";

    os << celldim << "\n";

    // FIXME: should not be hard-coded, or there should be a comment
    os << "90.0000000000000000 90.0000000000000000 90.0000000000000000"
       << "\n";
    os << "0 0"
       << "\n";

    os << R.getNumPoints() << " " << 0 << " " << 1 << "\n";
    os << 2 << "\n";
    assert(((void)("The number of points in vector R is too small"),
            R.getSize() >= 2));
    os << R.getNumPoints() - 2 << " " << 2 << "\n";
    os << "63.5459999999999994 1.00792999999999999"
       << "\n";

    os.setf(std::ios::fixed);
    os.precision(14);
    os << "Cu"
       << "\n";
    os << "Components of Type 1"
       << "\n";
    for (Index_t n = 0; n < R.getNumPoints() - 2; ++n) {
        os << R.at(0, n) << " " << 0 << " " << n << "\n";
    }

    os << "H"
       << "\n";
    os << "Components of Type 2"
       << "\n";
    for (Index_t n = R.getNumPoints() - 2; n < R.getNumPoints(); ++n) {
        os << R.at(0, n) << " " << 0 << " " << n << "\n";
    }

    os.close();

    // Call the executable (compiled from a fortran code)
    // Note, the executable for the energy estimation should be placed in the
    // same folder as the executable for the GPR code.
    std::system(energy_xecutable_name.c_str());

    // Get forces
    is.open(forces_file_name.c_str(), std::ios::in);
    Index_t dummy_id;
    vector3_reg dummy_vec;
    F.resize(R.getNi(), R.getNj());
    for (Index_t n = 0; n < F.getNumPoints(); ++n) {
        is >> dummy_id >> dummy_vec.x >> dummy_vec.y >> dummy_vec.z;
        F.set(0, n, dummy_vec);
    }
    is.close();

    // Get energy
    is.open(energy_file_name.c_str(), std::ios::in);
    is >> E;
    is.close();
}

void ProblemSetUp::ECuH2(const gpr::Coord& R, const gpr::Coord& atoms_coords,
                  const gpr::Field<Index_t>& freezed_atoms, const vector3_reg& box,
                  gpr::Field<double>& E, gpr::Coord& G)
{
    Index_t num_im = R.getNi();
    Index_t dim = R.getNj();
    gpr::Coord coord_atom_new;
    gpr::Coord G_local;
    double E_local = 0.;

    E.resize(num_im, 1);
    G.resize(num_im, dim);

    for (Index_t n = 0; n < num_im; ++n) {
        update_conf(R, atoms_coords, freezed_atoms, coord_atom_new);

        CuH2(coord_atom_new, box, G_local, E_local);

        E(n, 0) = E_local;

        Index_t counter = 0;
        for (Index_t m = 0; m < freezed_atoms.getSize(); ++m) {
            if (freezed_atoms[m] <= DBL_EPSILON) {
                G.set(n, counter++, G_local.at(n, m));
            }
        }
        G *= -1.;

        // FIXME: check if transposition and reshaping is actually needed
        // Gi = reshape(Gi',1,size(Gi,1)*3);
        // G(i,:) = Gi;
    }
}

void ProblemSetUp::update_conf(const gpr::Coord& unfreezed_atoms,
                        const gpr::Coord& coord_atom_old,
                        const gpr::Field<Index_t>& freezed_atoms,
                        gpr::Coord& coord_atom_new)
{
    Index_t counter = 0;

    // FIXME: no need to make deep copy, keeping the allocation pattern should
    // be enough.
    coord_atom_new = coord_atom_old;

    // Note, in the MATLAB version `conf_atom` and `gpr::Coord_atom_old` are stored
    // in a single matrix with 4 columns
    for (Index_t n = 0; n < freezed_atoms.getSize(); ++n) {
        if (freezed_atoms[n] <= DBL_EPSILON) {
            coord_atom_new[3 * n] = unfreezed_atoms[3 * counter];
            coord_atom_new[3 * n + 1] = unfreezed_atoms[3 * counter + 1];
            coord_atom_new[3 * n + 2] = unfreezed_atoms[3 * counter + 2];
            ++counter;
        }
    }
}

void ProblemSetUp::set_pairtype_mov(const gpr::Field<Index_t>& atomtype_mov, Index_t& n_pt,
                             gpr::Field<int>& pairtype)
{
    Index_t N_mov = atomtype_mov.getSize();
    for (Index_t i = 0; i < N_mov - 1; ++i) {
        Index_t at_i = atomtype_mov(0, i);
        for (Index_t j = i + 1; j < N_mov; ++j) {
            Index_t at_j = atomtype_mov(0, j);
            if (pairtype(at_i, at_j) == EMPTY) {
                ++n_pt;
                pairtype(at_i, at_j) = n_pt;
                pairtype(at_j, at_i) = n_pt;
            }
        }
    }
}

} /* namespace gpr */
