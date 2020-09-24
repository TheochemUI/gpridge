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
#include "../structures/Structures.h"
#include "../data_types/Field.h"
#include "../data_types/Coord.h"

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
     * @param unfreezed_atoms The new coordinates of the unfreezed atoms as one vector
     * @param coord_atom_old  The old coordinates of all atoms.
     * @param conf_atom       The old configuration of the atomic system
     *                        (includes the information if atoms are freezed or not)
     * @param coord_atom_new  The new coordinates of all atoms.
     */
    void update_conf(const Coord& unfreezed_atoms,
                     const Coord& coord_atom_old,
                     const Field<Index_t>& conf_atom,
                     Coord& coord_atom_new);

    /**
     * \brief Sets pairtype indices for moving+moving atom pairs and
     * gives the updated number of active pairtypes.
     *
     * The provided \e n_pt should be equal to the number of active pairtypes
     * before the update.
     *
     * @param atomtype_mov Atomtype indices for moving atoms (1 x N_mov)
     * @param pairtype     Pairtype indices for pairs of atomtypes before the update (n_at x n_at)
     * @param n_pt         Number of active pairtypes before and after the update
     */
    void set_pairtype_mov(const Field<Index_t>& atomtype_mov, Index_t &n_pt,
            Field<int>& pairtype);

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     * The dimer is translated one step towards saddle point according to the
     * L-BFGS method.
     *
     * @param R           Coordinates of the middle point of the dimer (1 x D)
     * @param orient      Unit vector along the direction of the dimer (1 x D)
     * @param F_R         Force at the middle point of the dimer (1 x D)
     * @param Curv        Curvature of energy along the direction of the dimer
     * @param param_trans Predefined step length for convex regions, maximum
     *                    step length
     * @param transinfo   Structure array including necessary input information
     *                    for the translation method
     *                     - transinfo.F_trans_old: translational force of the
     *                       previous (this) translation iteration (1 x D)
     *                     - transinfo.deltaR_mem: change of location in m
     *                       previous translation iterations (m x D) in,
     *                       ((m + 1) x D) out
     *                     - transinfo.deltaF_mem: change of translational force
     *                       in m previous translation iterations, in: excluding the
     *                       last one ((m-1) x D), out: including the last one
     *                       (m x D)
     *                     - transinfo.num_lbfgsiter_trans: maximum number of previous translation iterations kept in memory
     *
     * @param  R_new      Coordinates of the new middle point of the dimer
     *                    (1 x D)
     * @param  R_obs      Coordinates of the new observed location (1 x D)
     * @param  E_obs      Energy at the new observed location
     * @param  G_obs      Gradient at the new observe location (1 x D)
     */
    void trans_iter_lbfgs(const Coord& R, const Coord& orient, const Coord& F_R,
            const double curv, const Field<double>& param_trans,
            TransInfo& transinfo, Coord& R_new, Coord& R_obs,
            Field<double>& E_obs, Field<double>& G_obs);
};

} /* namespace gpr */

#endif /* GPR_SETUP_H_ */
