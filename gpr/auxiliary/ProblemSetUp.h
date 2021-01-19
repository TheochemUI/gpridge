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
    void cutOffEnergy(const gpr::Field<double>& E_reference, gpr::Field<double>& E_R);

    /**
     * \brief Initialize energy and gradient.
     */
    void initializeEnergyAndGradient(const gpr::Field<double>& E_reference,
                                     const AtomsConfiguration& atoms_config,
                                     const vector3_reg (&system_size)[3],
                                     Observation& middle_point);
    
    /**
     * \brief Gives the potential energy and its gradient vector as a function
     *        of the atomic configuration.
     *
     * Each row of 'R' represents one configuration including the coordinates of the moving atoms:
     * [x_1,y_1,z_1,x_2,y_2,z_2,...].
     *
     * @param atoms_config Full configuration of the system (i.e. both constrained and unconstrained atoms).
     * @param cell_dimensions Cell dimension.
     * @param mid_point Coordinates, energy and gradients of the middle point of the dimer (1 x D).
     */
    // used to be ECuH2()
    void generalPotential(const AtomsConfiguration& atoms_config,
               const vector3_reg (&cell_dimensions)[3], Observation& mid_point);

    /**
     * \brief
     * This is an auxiliary function. It's called from ECuH2.
     */
    void CuH2(const gpr::Coord& R, const vector3_reg (&cell_dimensions)[3], gpr::Coord& F,
              double& E);
    
    /**
     * \brief Update an atomic configuration with new coordinates for the unfreezed atoms.
     *
     * @param unfreezed_atoms The coordinates of the unfreezed atoms
     * @param atoms_config The initial configuration of atoms.
     * @param coord_atom_new  The new coordinates of all atoms.
     */
    void update_conf(const gpr::Coord& unfreezed_atoms,
                     const AtomsConfiguration& atoms_config,
                     gpr::Coord& coord_atom_new);
    
    /**
     * \brief Sets pairtype indices for moving+moving atom pairs and
     * gives the updated number of active pairtypes.
     *
     * The provided \e n_pt should be equal to the number of active pairtypes
     * before the update.
     *
     * @param atomtype_mov Atomtype indices for moving atoms (1 x N_mov)
     * @param pairtype     Pairtype indices for pairs of atomtypes before the
     * update (n_at x n_at)
     * @param n_pt         Number of active pairtypes before and after the
     * update
     */
    void set_pairtype_mov(const gpr::Field<Index_t>& atomtype_mov,
                          Index_t& n_pt, gpr::Field<int>& pairtype);
};

}  // namespace aux

#endif /* GPR_GPDIMER_H_ */
