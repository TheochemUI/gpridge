/*
 * Setup.h
 *
 *  Created on: 18 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_SETUP_H_
#define GPR_SETUP_H_

#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"

namespace gpr {

/**
 * \brief Sets up the problem
 */
class Setup {
public:
    Setup();
    virtual ~Setup();

    /**
     * \brief Gives the potential energy and its gradient vector as a function
     *        of the atomic configuration.
     *
     * Each row of 'R' represents one configuration including the coordinates of
     * the moving atoms: [x_1,y_1,z_1,x_2,y_2,z_2,...].
     *
     * @param R         Coordinates of the middle point of the dimer (1 x D).
     * @param conf      Full configuration of the system (i.e. both constrained
     *                  and unconstrained atoms).
     * @param conf_atom The configuration of the atomic system
     *                  (includes the information if atoms are freezed or not).
     * @param box       Cell dimension.
     * @param E         Energies.
     * @param G         Gradients.
     */
    void ECuH2(const Coord& R, const Coord& conf,
               const Field<Index_t>& conf_atom, const vector3_reg& box,
               Field<double>& E, Coord& G);

    // called from ECuH2.m
    void CuH2(const Coord& R, const vector3_reg& celldim, Coord& F, double& E);

    /**
     * \brief Updates an atomic configuration with new coordinates for the
     * unfreezed atoms.
     *
     * @param unfreezed_atoms The new coordinates of the unfreezed atoms as one
     * vector
     * @param coord_atom_old  The old coordinates of all atoms.
     * @param conf_atom       The old configuration of the atomic system
     *                        (includes the information if atoms are freezed or
     * not)
     * @param coord_atom_new  The new coordinates of all atoms.
     */
    void update_conf(const Coord& unfreezed_atoms, const Coord& coord_atom_old,
                     const Field<Index_t>& conf_atom, Coord& coord_atom_new);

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
    void set_pairtype_mov(const Field<Index_t>& atomtype_mov, Index_t& n_pt,
                          Field<int>& pairtype);
};

} /* namespace gpr */

#endif /* GPR_SETUP_H_ */
