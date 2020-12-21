/*
 * LBFGS.h
 *
 *  Created on: 30 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_DIMER_LBFGS_H_
#define GPR_DIMER_LBFGS_H_

#include <Eigen/Dense>
#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"
#include "../ml/GaussianProcessRegression.h"

namespace dimer {

/**
 * \brief Limited-memory Broyden-Fletcher-Goldfarb-Shanno algorithm
 */
class LBFGS {
public:
    LBFGS();
    virtual ~LBFGS();

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     * The dimer is translated one step towards saddle point according to the
     * L-BFGS method.
     *
     * @param R           gpr::Coordinates of the middle point of the dimer (1 x
     * D)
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
     *                       in m previous translation iterations, in: excluding
     * the last one ((m-1) x D), out: including the last one (m x D)
     *                     - transinfo.num_lbfgsiter_trans: maximum number of
     * previous translation iterations kept in memory
     *
     * @param  R_new      gpr::Coordinates of the new middle point of the dimer
     *                    (1 x D)
     * @param  R_obs      gpr::Coordinates of the new observed location (1 x D)
     * @param  E_obs      Energy at the new observed location
     * @param  G_obs      Gradient at the new observe location (1 x D)
     */
    void translateDimer(const gpr::Coord& R, const gpr::Coord& orient,
                        const gpr::Coord& F_R, const double curv,
                        const gpr::Field<double>& param_trans,
                        TransInfo& transinfo, gpr::Coord& R_new,
                        gpr::Coord& R_obs, gpr::Field<double>& E_obs,
                        gpr::Field<double>& G_obs);

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     *
     * The dimer is rotated one step towards its minimum energy orientation
     * according to the modified Newton method on a rotation plane chosen
     * based on the L-BFGS method.
     *
     * @param R          gpr::Coordinates of the middle point of the dimer (1 x
     * D)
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
     *                   - rotinfo.F_rot_old: rotational force of the previous
     * rotation iteration (1 x D)
     *                   - rotinfo.deltaR_mem: change of orientation in m
     * previous rotation iterations (m x D)
     *                   - rotinfo.deltaF_mem: change of rotational force in m
     * previous rotation iterations excluding the last one ((m-1) x D)
     *                   - rotinfo.num_lbfgsiter_rot: maximum number of previous
     * rotation iterations kept in memory
     * @param orient_new Unit vector along the direction of the dimer after
     *                   optimal rotation (1 x D)
     * @param Curv       Estimate for the curvature along the direction of the
     *                   dimer after the rotation (empty if estim_Curv = 0 or no
     *                   rotation)
     * @param R_obs      gpr::Coordinates of the new observed location (1 x D)
     * @param E_obs      Energy at the new observed location
     * @param G_obs      Gradient at the new observed location (1 x D)
     */
    void rotateDimer(const gpr::Coord& R, const gpr::Coord& orient,
                     const gpr::Coord& G01, const uint8_t potential,
                     const double dimer_sep, const double T_anglerot,
                     const double estim_Curv,
                     const Observation& all_obs,
                     gpr::GaussianProcessRegression* gpr_model,
                     Rotinfo& rotinfo,
                     gpr::Coord& orient_new, double& Curv,
                     Observation& observation);

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     *
     * Given a rotation plane spanned by 'orient' and 'F_rot',
     * the dimer is rotated one step towards its minimum energy orientation.
     * The rotation angle is optimized according to the modified Newton method
     * based on a finite difference estimation of the scalar rotational force
     * along the direction of the rotation.
     *
     * @param R              gpr::Coordinates of the middle point of the dimer
     * (1 x D).
     * @param orient         Unit vector along the direction of the dimer
     * (before rotation) (1 x D).
     * @param G01            Gradient at the middle point and image 1 of the
     * dimer (before rotation) (2 x D).
     * @param F_rot          Rotational force acting on image 1 of the dimer (1
     * x D).
     * @param potential      Potential and gradient function.
     * @param dimer_sep      Dimer separation (distance from the middle point of
     *                       the dimer to the two images).
     * @param T_anglerot     Convergence threshold for the rotation angle.
     * @param estim_Curv     If 1, an estimate for the curvature along the
     * direction of the dimer after the rotation is calculated.
     * @param estim_G1       If 1, an estimate for the gradient at image 1 after
     *                       the rotation is calculated.
     * @param orient_new     Unit vector along the direction of the dimer after
     *                       optimal rotation (1 x D).
     * @param orient_rot_new Unit vector perpendicular to 'orient_new' within
     * the rotation plane of this iteration (1 x D).
     * @param Curv           Estimate for the curvature along the direction of
     * the dimer after the rotation (empty if estim_Curv = 0).
     * @param G1             Estimate for the gradient at image 1 after the
     * rotation (empty if estim_G1 = 0).
     * @param R1_dtheta      gpr::Coordinates of image 1 of the dimer after a
     * small test rotation (1 x D).
     * @param E1_dtheta      Energy at image 1 of the dimer after a small test
     *                       rotation.
     * @param G1_dtheta      Gradient at image 1 of the dimer after a small test
     *                       rotation (1 x D).
     */
    void rotateDimer_low(const gpr::Coord& R, const gpr::Coord& orient,
                         const gpr::Coord& G01, const gpr::Coord& F_rot,
                         const uint8_t potential, const double dimer_sep,
                         const double T_anglerot, const double estim_Curv,
                         const double estim_G1,
                         const Observation& all_obs,
                         gpr::GaussianProcessRegression* gpr_model,
                         gpr::Coord& orient_new,
                         gpr::Coord& orient_rot_new, double& Curv,
                         gpr::Coord& G1, Observation& dtheta_obs);

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     *
     * @param G01       Gradient vectors at the middle point and image 1 of the
     * dimer (2 x D)
     * @param orient    Unit vector along the direction of the dimer (1 x D)
     * @param dimer_sep Dimer separation (distance from the middle point of the
     * dimer to the two images)
     * @return F_rot    Rotational force acting on image 1 of the dimer (1 x D)
     */
    void rotateForce(const gpr::Coord& G01, const gpr::Coord& orient,
                     const double dimer_sep, gpr::Coord& F_rot);

private:
    // FIXME: add comment
    void copyVector3dTo1d(const gpr::Coord& vector3d,
                          Eigen::VectorXd& vector1d);

    // FIXME: add comment
    void copyVector1dTo3d(const Eigen::VectorXd& vector1d,
                          gpr::Coord& vector3d);

    // FIXME: add comment
    void extractSlice(const gpr::Coord& vector3d, const Index_t row,
                      Eigen::VectorXd& vector1d);
};

}  // namespace dimer

#endif /* GPR_DIMER_LBFGS_H_ */
