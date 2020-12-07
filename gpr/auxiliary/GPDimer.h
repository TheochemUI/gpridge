/*
 * GPDimer.h
 *
 *  Created on: 24 Sep 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_GPDIMER_H_
#define GPR_GPDIMER_H_

#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"

namespace aux {

class GP_Dimer {
public:
    GP_Dimer();
    virtual ~GP_Dimer();

    /**
     * \brief Activates inactive frozen atoms within the given radius
     *
     * Activates inactive frozen atoms within the radius \e actdist_fro from
     * some moving atom in configurations \e R_new. These frozen atoms are then
     * taken into account in the covariance function.
     *
     * When a frozen atoms is activated, its coordinates and atomtype index are
     * added to \e conf_info.conf_fro and \e conf_info.atomtype_fro,
     * respectively, and removed from  \e conf_info_inactive.conf_fro and
     * \e conf_info_inactive.atomtype_fro. If the new frozen atom activates new
     * pairtypes, also \e conf_info.pairtype and \e conf_info.n_pt are updated.
     *
     * @param R_new       Coordinates of moving atoms in the new observations
     * (N_obs x 3*N_mov)
     * @param actdist_fro Activation distance for moving+frozen atom pairs (inf
     * when all active)
     *
     * @param conf_info   Structure array including information about the
     * configurations necessary for the GP model
     *                    - conf_info.conf_fro: coordinates of active frozen
     * atoms (N_fro x 3)
     *                    - conf_info.atomtype_mov: atomtype indices for moving
     * atoms (1 x N_mov)
     *                    - conf_info.atomtype_fro: pairtype indices for active
     * frozen atoms (1 x N_fro)
     *                    - conf_info.pairtype: pairtype indices for pairs of
     * atomtypes (n_at x n_at)
     *                    - conf_info.n_pt: number of active pairtypes
     * @param conf_info_inactive Structure array including information about
     * inactive frozen atoms
     *                           - conf_info_inactive.conf_ifro: coordinates of
     * inactive frozen atoms (N_ifro x 3)
     *                           - conf_info_inactive.atomtype_ifro: atomtype
     * indices for inactive frozen atoms (1 x N_ifro)
     * @param new_act            1 if new active frozen atoms included, 0 if not
     */
    void update_active_fro(const gpr::Coord& R_new, const Index_t actdist_fro,
                           ConfInfo& conf_info, ConfInfo& conf_info_inactive,
                           uint8_t& new_act);

    /**
     * \brief Subtracts energy level.
     * @param R         Coordinates of the middle point of the dimer (1 x D).
     * @param E_level   Energy level to be subtracted.
     * @param conf      Full configuration of the system (i.e. both constrained
     *                  and unconstrained atoms).
     * @param conf_atom The configuration of the atomic system
     *                  (includes the information if atoms are freezed or not).
     * @param box       Cell dimension.
     * @param E_R       Modified energies.
     * @param G_R       Gradients.
     */
    void subtract_Elevel(const gpr::Coord& R, const gpr::Field<double>& E_level,
                         const gpr::Coord& conf, const gpr::Field<Index_t>& conf_atom,
                         const vector3_reg& box, gpr::Field<double>& E_R,
                         gpr::Coord& G_R);
};

} /* namespace gpr */

#endif /* GPR_GPDIMER_H_ */
