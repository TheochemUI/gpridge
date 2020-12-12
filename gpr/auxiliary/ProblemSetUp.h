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

// TODO: rename or move to AtomicDimer class
// used to be GP_Dimer

/**
 * \brief Set up the GP-dimer problem.
 */
class ProblemSetUp {
public:
    ProblemSetUp();
    virtual ~ProblemSetUp();

    /**
     * \brief Activates inactive frozen atoms within the given radius.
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
     * @param R Coordinates of moving atoms
     * @param actdist_fro Activation distance for moving+frozen atom pairs
     * @param conf_info   Structure array including information about the
     *                   configurations necessary for the GP model
     * @param conf_info_inactive Structure array including information about
     *                           inactive frozen atoms
     * @return True if new active frozen atoms included, False if not
     */
    // used to be update_active_fro
    bool activateFrozenAtoms(const gpr::Coord& R, const Index_t actdist_fro,
                             ConfInfo& conf_info, ConfInfo& conf_info_inactive);

    /**
     * \brief Subtracts reference energy value from \e E_R.
     *
     * @param R Coordinates
     * @param E_reference Reference energy level
     * @param conf Full configuration of the system (i.e. both constrained
     *                  and unconstrained atoms).
     * @param conf_atom The configuration of the atomic system
     *                  (includes the information if atoms are freezed or not).
     * @param system_size System box size
     * @param E_R Modified energies.
     * @param G_R Gradients.
     */
    // used to be subtract_Elevel
    void cutOffEnergy(const gpr::Coord& R,
                      const gpr::Field<double>& E_reference,
                      const gpr::Coord& conf,
                      const gpr::Field<Index_t>& conf_atom,
                      const vector3_reg& system_size, gpr::Field<double>& E_R,
                      gpr::Coord& G_R);

    /**
     * \brief Initialize energy and gradient.
     */
    void initializeEnergyAndGradient(const gpr::Coord& R,
                                     const gpr::Field<double>& E_reference,
                                     const gpr::Coord& conf,
                                     const gpr::Field<Index_t>& conf_atom,
                                     const vector3_reg& system_size,
                                     gpr::Field<double>& E_R, gpr::Coord& G_R);
};

}  // namespace aux

#endif /* GPR_GPDIMER_H_ */
