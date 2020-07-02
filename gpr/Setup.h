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
#include "../backend/Field.h"
#include "../data_types/Vector3_reg.h"

namespace gpr {

/**
 * \brief Sets up the problem
 */
class Setup {
public:
    Setup();
    virtual ~Setup();

    void ECuH2(const Field<double>& R, const Field<double>& conf,
            const double box[3], Field<double>& E, Field<double>& G);

    // called from ECuH2.m
    void CuH2(const double box[3], const double x, double &Gi, double &Ei);

    void update_conf(const std::vector<double>& vec,
            const std::vector<double>& conf_old,
            std::vector<double>& conf_new) {
        conf_new = conf_old;
//        conf_new(conf_old(:,4)==0,1:3) = reshape(vec,3,size(vec,2)/3)';
    }

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     * @param G01 Gradient vectors at the middle point and image 1 of the dimer (2 x D)
     * @param orient Unit vector along the direction of the dimer (1 x D)
     * @param dimer_sep Dimer separation (distance from the middle point of the dimer to the two images)
     * @return F_rot Rotational force acting on image 1 of the dimer (1 x D)
     */
    void force_rot(const Field<double>& G01, const Field<double>& orient,
            const double dimer_sep, Field<double>& F_rot);

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     * The dimer is rotated one step towards its minimum energy orientation
     * according to the modified Newton method on a rotation plane chosen
     * based on the L-BFGS method.
     *
     * @param R Coordinates of the middle point of the dimer (1 x D)
     * @param orient Unit vector along the direction of the dimer (before rotation) (1 x D)
     * @param G01 Gradient at the middle point and image 1 of the dimer (before rotation) (2 x D)
     * @param potential Potential and gradient function
     * @param dimer_sep Dimer separation (distance from the middle point of the dimer to the two images)
     * @param T_anglerot Convergence threshold for the rotation angle
     * @param estim_Curv If \e true, an estimate for the curvature along the direction of the dimer after the rotation is calculated
     * @param rotinfo Structure array including necessary input information for the rotation method
     *                - rotinfo.F_rot_old: rotational force of the previous rotation iteration (1 x D)
     *                - rotinfo.deltaR_mem: change of orientation in m previous rotation iterations (m x D)
     *                - rotinfo.deltaF_mem: change of rotational force in m previous rotation iterations excluding the last one ((m-1) x D)
     *                - rotinfo.num_lbfgsiter_rot: maximum number of previous rotation iterations kept in memory
     * @param orient_new Unit vector along the direction of the dimer after optimal rotation (1 x D)
     * @param Curv Estimate for the curvature along the direction of the dimer after the rotation (empty if estim_Curv = 0 or no rotation)
     * @param R_obs Coordinates of the new observed location (1 x D)
     * @param E_obs Energy at the new observed location
     * @param G_obs Gradient at the new observed location (1 x D)
     */
    void rot_iter_lbfgs(const Field<double>& R, const Field<double>& orient,
            const Field<double>& G01, const double potential,
            const double dimer_sep, const double T_anglerot,
            const bool estim_Curv, Rotinfo &rotinfo, Field<double>& orient_new,
            double &Curv, Field<double>& R_obs, Field<double>& E_obs,
            Field<double>& G_obs);
};

} /* namespace gpr */

#endif /* GPR_SETUP_H_ */
