/*
 * GPDimer.cpp
 *
 *  Created on: 24 Sep 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "GPDimer.h"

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

GP_Dimer::GP_Dimer() { }

GP_Dimer::~GP_Dimer() { }

void GP_Dimer::subtract_Elevel(const gpr::Coord& R, const gpr::Field<double>& E_level,
                               const gpr::Coord& conf,
                               const gpr::Field<Index_t>& conf_atom,
                               const vector3_reg& box, gpr::Field<double>& E_R,
                               gpr::Coord& G_R)
{
    atmd::Setup setup;

    E_R.resize(E_level.getNi(), E_level.getNj(), E_level.getNk());
    setup.ECuH2(R, conf, conf_atom, box, E_R, G_R);
    E_R = E_R - E_level;
}

void GP_Dimer::update_active_fro(const gpr::Coord& R_new, const Index_t actdist_fro,
                                 ConfInfo& conf_info,
                                 ConfInfo& conf_info_inactive, uint8_t& new_act)
{
    std::vector<Index_t> atomtype_active_fro_new(
        conf_info_inactive.conf_fro.getNi(), 0);
    std::vector<Index_t> to_be_removed(conf_info_inactive.conf_fro.getNi(), 0);
    Index_t last_elt = 0;

    new_act = 0;

    if (conf_info_inactive.conf_fro.getNi() > 0) {
        if (actdist_fro < UINT_MAX) {
            // Activate inactive frozen atoms within the radius of 'actdist_fro'
            // from some moving atom
            for (Index_t i = 0; i < R_new.getNi(); ++i) {
                for (Index_t n = 0; n < conf_info_inactive.conf_fro.getNi();
                     ++n) {
                    vector3_reg conf_ifro =
                        conf_info_inactive.conf_fro.at(n, 0);
                    std::vector<double> dist_ifro_i(R_new.getNumPoints());
                    int active_fro_new_i = EMPTY;

                    // Subtract all coordinates
                    for (Index_t m = 0; m < R_new.getNj(); m += 3) {
                        vector3_reg tmp;
                        tmp.x = conf_ifro.x - R_new(i, m);
                        tmp.y = conf_ifro.y - R_new(i, m + 1);
                        tmp.z = conf_ifro.z - R_new(i, m + 2);
                        dist_ifro_i[m / 3] = tmp.length();
                    }

                    for (Index_t m = 0; m < dist_ifro_i.size(); ++m) {
                        if (dist_ifro_i[m] <= actdist_fro) {
                            active_fro_new_i = n;
                            break;
                        }
                    }

                    if (active_fro_new_i != EMPTY) {
                        new_act = 1;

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
            new_act = 1;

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

        if (new_act > 0) {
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
}
} /* namespace gpr */
