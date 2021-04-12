/*
 * LBFGS.h
 *
 *  Created on: 30 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_DIMER_H_
#define GPR_DIMER_H_

#include <Eigen/Dense>
#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"
#include "../ml/GaussianProcessRegression.h"

namespace dimer {

/**
 * @brief Limited-memory Broyden-Fletcher-Goldfarb-Shanno algorithm.
 */
class Dimer {
public:
    Dimer();
    virtual ~Dimer();

    /**
     * @brief Translate dimer.
     *
     * The dimer is translated one step towards saddle point according to the
     * L-BFGS method.
     *
     * @param R Coordinates of the middle point of the dimer.
     * @param orient Unit vector along the direction of the dimer.
     * @param F Force at the middle point of the dimer.
     * @param curv Curvature of energy along the direction of the dimer.
     * @param param_trans Predefined step length for convex regions, maximum step length.
     * @param transinfo Structure array including necessary input information for the translation method.
     * @param R_new Coordinates of the new middle point of the dimer.
     */
    void translateDimer(const gpr::Coord& R, const gpr::Coord& orient,
                        const gpr::Coord& F, const double curv,
                        const gpr::TransitionParameters& param_trans,
                        gpr::LBFGSInfo& transinfo, gpr::Coord& R_new);

    /**
     * @brief Rotate dimer.
     *
     * The dimer is rotated one step towards its minimum energy orientation according to the modified
     * Newton method on a rotation plane chosen based on the L-BFGS method.
     *
     * @param R Coordinates of the middle point of the dimer.
     * @param orient Unit vector along the direction of the dimer (before rotation).
     * @param G01 Gradient at the middle point and image 1 of the dimer (before rotation),
     * @param potential Potential and gradient function.
     * @param dimer_sep Dimer separation (distance from the middle point of the dimer to the two images).
     * @param T_anglerot Convergence threshold for the rotation angle.
     * @param estim_Curv If \e true, an estimate for the curvature along the direction of the dimer after
     *                   the rotation is calculated.
     * @param all_obs Object of all observed points.
     * @param gpr_model Pointer to the GPR model.
     * @param rotinfo Structure array including necessary input information for the rotation method.
     * @param orient_new Unit vector along the direction of the dimer after optimal rotation.
     * @param Curv Estimate for the curvature along the direction of the dimer after the rotation (empty if
     *             estim_Curv = 0 or no rotation).
     * @param observation Observation of the new observed location.
     */
    void rotateDimer(const gpr::Coord& R, const gpr::Coord& orient,
                     const gpr::Coord& G01, const uint8_t potential,
                     const double dimer_sep, const double T_anglerot,
                     const double estim_Curv,
                     const gpr::Observation& all_obs,
                     gpr::GaussianProcessRegression* gpr_model,
                     gpr::LBFGSInfo& rotinfo,
                     gpr::Coord& orient_new, double& Curv,
                     gpr::Observation& observation);

    /**
     * @brief An auxiliary function for the dimer method ('dimer.m').
     *
     * Given a rotation plane spanned by 'orient' and 'F_rot',
     * the dimer is rotated one step towards its minimum energy orientation.
     * The rotation angle is optimized according to the modified Newton method
     * based on a finite difference estimation of the scalar rotational force
     * along the direction of the rotation.
     *
     * @param R Coordinates of the middle point of the dimer (1 x D)
     * @param orient Unit vector along the direction of the dimer (before rotation) (1 x D)
     * @param G01 Gradient at the middle point and image 1 of the dimer (before rotation) (2 x D)
     * @param F_rot Rotational force acting on image 1 of the dimer (1 x D)
     * @param potential Potential and gradient function
     * @param dimer_sep Dimer separation (distance from the middle point of the dimer to the two images)
     * @param T_anglerot Convergence threshold for the rotation angle
     * @param estim_Curv If 1, an estimate for the curvature along the direction of the dimer after the
     *                   rotation is calculated
     * @param estim_G1 If 1, an estimate for the gradient at image 1 after the rotation is calculated
     * @param orient_new Unit vector along the direction of the dimer after optimal rotation (1 x D)
     * @param orient_rot_new Unit vector perpendicular to 'orient_new' within
     *                       the rotation plane of this iteration (1 x D)
     * @param Curv Estimate for the curvature along the direction of the dimer after the rotation (empty if
     *             estim_Curv = 0)
     * @param G1 Estimate for the gradient at image 1 after the rotation (empty if estim_G1 = 0)
     * @param dtheta_obs Observation of image 1 of the dimer after a small test rotation (1 x D)
     */
    void rotateDimerInternal(const gpr::Coord& R, const gpr::Coord& orient,
                             const gpr::Coord& G01, const uint8_t potential,
                             const double dimer_sep, const double T_anglerot,
                             const double estim_Curv, const double estim_G1,
                             const Eigen::VectorXd& r,
                             const gpr::Coord& F_rot,
                             gpr::GaussianProcessRegression* gpr_model,
                             gpr::Coord& orient_new, double& Curv,
                             gpr::Observation& dtheta_obs);

    /**
     * @brief An auxiliary function for the dimer method.
     *
     * @param G01 Gradient vectors at the middle point and image 1 of the dimer.
     * @param orient Unit vector along the direction of the dimer.
     * @param dimer_sep Dimer separation (distance from the middle point of the dimer to the two images).
     * @param F_rot Rotational force acting on image 1 of the dimer.
     */
    void rotateForce(const gpr::Coord& G01, const gpr::Coord& orient,
                     const double dimer_sep, gpr::Coord& F_rot);
    
private:
    /**
     * @brief Translate dimer for negative curvature.
     * @param orient Unit vector along the direction of the dimer.
     * @param F Force at the middle point of the dimer.
     * @param param_trans Predefined step length for convex regions, maximum step length.
     * @param transinfo Structure array including necessary input information for the translation method.
     * @param R Coordinates of the new middle point of the dimer.
     */
    void translateDimerForNegCurv(const Eigen::VectorXd& orient,
                                  const Eigen::VectorXd& F,
                                  const gpr::TransitionParameters& param_trans,
                                  gpr::LBFGSInfo& transinfo, Eigen::VectorXd& R);
    
    /**
     * @brief Translate dimer for positive curvature.
     * @param orient Unit vector along the direction of the dimer.
     * @param F Force at the middle point of the dimer.
     * @param param_trans Predefined step length for convex regions, maximum step length.
     * @param transinfo Structure array including necessary input information for the translation method.
     * @param R Coordinates of the new middle point of the dimer.
     */
    void translateDimerForPosCurv(const Eigen::VectorXd& orient,
                                  const Eigen::VectorXd& F,
                                  const gpr::TransitionParameters& param_trans,
                                  gpr::LBFGSInfo& transinfo, Eigen::VectorXd& R);
    
    void updateRotInfoStruct(const gpr::Observation& observation,
                              const gpr::Coord& orient,
                              const gpr::Coord& orient_new,
                              gpr::Coord& F_rot,
                              gpr::LBFGSInfo& rotinfo);
    
    /**
     * @brief Calculate curvature of the energy along the dimer.
     */
    double calculateCurvature(const double dimer_sep, const gpr::Coord& G01,
                              const gpr::Coord& orient);
};

} /* namespace dimer */

#endif /* GPR_DIMER_H_ */
