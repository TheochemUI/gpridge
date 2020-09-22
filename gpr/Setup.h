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
#include "../backend/Vector.h"
#include "../backend/Matrix.h"
#include "../data_types/Field.h"
//#include "../data_types/Vector3_reg.h"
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
    void subtract_Elevel(const Coord& R, const Field<double>& E_level,
            const Coord& conf, const Field<Index_t>& conf_atom,
            const vector3_reg& box, Field<double>& E_R, Coord& G_R);

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     *
     * @param G01       Gradient vectors at the middle point and image 1 of the dimer (2 x D)
     * @param orient    Unit vector along the direction of the dimer (1 x D)
     * @param dimer_sep Dimer separation (distance from the middle point of the dimer to the two images)
     * @return F_rot    Rotational force acting on image 1 of the dimer (1 x D)
     */
    void force_rot(const Coord& G01, const Coord& orient,
            const double dimer_sep, Coord& F_rot);

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     *
     * The dimer is rotated one step towards its minimum energy orientation
     * according to the modified Newton method on a rotation plane chosen
     * based on the L-BFGS method.
     *
     * @param R          Coordinates of the middle point of the dimer (1 x D)
     * @param orient     Unit vector along the direction of the dimer (before
     *                   rotation) (1 x D)
     * @param G01        Gradient at the middle point and image 1 of the dimer
     *                   (before rotation) (2 x D)
     * @param potential  Potential and gradient function
     * @param dimer_sep  Dimer separation (distance from the middle point of the
     *                   dimer to the two images)
     * @param T_anglerot Convergence threshold for the rotation angle
     * @param estim_Curv If \e true, an estimate for the curvature along the
     *                   direction of the dimer after the rotation is calculated
     * @param rotinfo    Structure array including necessary input information
     *                   for the rotation method
     *                   - rotinfo.F_rot_old: rotational force of the previous rotation iteration (1 x D)
     *                   - rotinfo.deltaR_mem: change of orientation in m previous rotation iterations (m x D)
     *                   - rotinfo.deltaF_mem: change of rotational force in m previous rotation iterations excluding the last one ((m-1) x D)
     *                   - rotinfo.num_lbfgsiter_rot: maximum number of previous rotation iterations kept in memory
     * @param orient_new Unit vector along the direction of the dimer after
     *                   optimal rotation (1 x D)
     * @param Curv       Estimate for the curvature along the direction of the
     *                   dimer after the rotation (empty if estim_Curv = 0 or no
     *                   rotation)
     * @param R_obs      Coordinates of the new observed location (1 x D)
     * @param E_obs      Energy at the new observed location
     * @param G_obs      Gradient at the new observed location (1 x D)
     */
    void rot_iter_lbfgs(const Field<double>& R, const Field<double>& orient,
            const Field<double>& G01, const double potential,
            const double dimer_sep, const double T_anglerot,
            const bool estim_Curv, Rotinfo &rotinfo, Field<double>& orient_new,
            double &Curv, Field<double>& R_obs, Field<double>& E_obs,
            Field<double>& G_obs);

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     *
     * Given a rotation plane spanned by 'orient' and 'F_rot',
     * the dimer is rotated one step towards its minimum energy orientation.
     * The rotation angle is optimized according to the modified Newton method
     * based on a finite difference estimation of the scalar rotational force
     * along the direction of the rotation.
     *
     * @param R              Coordinates of the middle point of the dimer (1 x D).
     * @param orient         Unit vector along the direction of the dimer (before
     *                       rotation) (1 x D).
     * @param G01            Gradient at the middle point and image 1 of the dimer
     *                       (before rotation) (2 x D).
     * @param F_rot          Rotational force acting on image 1 of the dimer (1 x D).
     * @param potential      Potential and gradient function.
     * @param dimer_sep      Dimer separation (distance from the middle point of
     *                       the dimer to the two images).
     * @param T_anglerot     Convergence threshold for the rotation angle.
     * @param estim_Curv     If 1, an estimate for the curvature along the direction
     *                       of the dimer after the rotation is calculated.
     * @param estim_G1       If 1, an estimate for the gradient at image 1 after
     *                       the rotation is calculated.
     * @param orient_new     Unit vector along the direction of the dimer after
     *                       optimal rotation (1 x D).
     * @param orient_rot_new Unit vector perpendicular to 'orient_new' within the
     *                       rotation plane of this iteration (1 x D).
     * @param Curv           Estimate for the curvature along the direction of the
     *                       dimer after the rotation (empty if estim_Curv = 0).
     * @param G1             Estimate for the gradient at image 1 after the rotation
     *                       (empty if estim_G1 = 0).
     * @param R1_dtheta      Coordinates of image 1 of the dimer after a small
     *                       test rotation (1 x D).
     * @param E1_dtheta      Energy at image 1 of the dimer after a small test
     *                       rotation.
     * @param G1_dtheta      Gradient at image 1 of the dimer after a small test
     *                       rotation (1 x D).
     */
    void rotate_dimer(const Coord& R, const Coord& orient,
                      const Coord& G01, const Coord& F_rot, uint8_t potential,
                      const double dimer_sep, const double T_anglerot,
                      const double estim_Curv, const double estim_G1,
                      Coord& orient_new, Coord& orient_rot_new, double& Curv,
                      Coord& G1, Coord& R1_dtheta, Field<double>& E1_dtheta,
                      Coord& G1_dtheta);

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
     * @param R_new       Coordinates of moving atoms in the new observations (N_obs x 3*N_mov)
     * @param actdist_fro Activation distance for moving+frozen atom pairs (inf when all active)
     *
     * @param conf_info   Structure array including information about the configurations necessary for the GP model
     *                    - conf_info.conf_fro: coordinates of active frozen atoms (N_fro x 3)
     *                    - conf_info.atomtype_mov: atomtype indices for moving atoms (1 x N_mov)
     *                    - conf_info.atomtype_fro: pairtype indices for active frozen atoms (1 x N_fro)
     *                    - conf_info.pairtype: pairtype indices for pairs of atomtypes (n_at x n_at)
     *                    - conf_info.n_pt: number of active pairtypes
     * @param conf_info_inactive Structure array including information about inactive frozen atoms
     *                           - conf_info_inactive.conf_ifro: coordinates of inactive frozen atoms (N_ifro x 3)
     *                           - conf_info_inactive.atomtype_ifro: atomtype indices for inactive frozen atoms (1 x N_ifro)
     * @param new_act            1 if new active frozen atoms included, 0 if not
     */
    void update_active_fro(const Coord& R_new, const Index_t actdist_fro,
            ConfInfo& conf_info, ConfInfo& conf_info_inactive, uint8_t &new_act);
};

} /* namespace gpr */

#endif /* GPR_SETUP_H_ */
