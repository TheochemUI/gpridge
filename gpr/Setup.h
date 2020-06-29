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

#include "../backend/Field.h"
#include "../backend/Vector.h"
#include "../backend/Matrix.h"
#include "../DataTypes/Vector3_reg.h"

namespace gpr {

struct Rotinfo {
    Field<double> F_rot_old;            //!< Rotational force of the
                                        //!< previous rotation iteration (= 0)
    Field<double> F_modrot_old;         //!< Modified rotational force of the
                                        //!< previous rotation iteration (= 0)
    Field<double> orient_rot_oldplane;  //!< Unit vector perpendicular to 'orient'
                                        //!< within the rotation plane of the
                                        //!< previous rotation iteration (= 0)
    Index_t cgiter_rot;                 //!< Number of conjugated rotation
                                        //!< iterations
    Index_t num_cgiter_rot;             //!< Maximum number of conjugated rotation
                                        //!< iterations before resetting the
                                        //!< conjugate directions (= D)
    Field<double> deltaR_mem;           //!< Change of orientation in m previous
                                        //!< rotation iterations (in L-BFGS) (= [])
    Field<double>deltaF_mem;            //!< Change of rotational force in m
                                        //!< previous rotation iterations excluding
                                        //!< the last one (in L-BFGS) (= [])
    Index_t num_lbfgsiter_rot;          //!< Maximum number of previous rotation
                                        //!< iterations kept in memory (in L-BFGS)
                                        //!< (= D)
};

struct ConfInfo {
    Field<vector3_reg> conf_fro;             //!< Coordinates of active frozen atoms
                                        //!< (N_fro x 3)
    std::vector<Index_t> atomtype_mov;  //!< Atomtype indices for moving atoms
                                        //!< (1 x N_mov)
    std::vector<Index_t> atomtype_fro;  //!< Pairtype indices for active frozen
                                        //!< atoms (1 x N_fro)
    Field<Index_t> pairtype;            //!< Pairtype indices for pairs of
                                        //!< atomtypes (n_at x n_at)
    Index_t n_pt;                       //!< Number of active pairtypes
};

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
     * \brief Gives the maximum difference in the logarithmic inter-atomic distances
     *        between atomic configurations C and C'.
     *
     * dist(C,C') = MAX_ij{|log(r_ij')-log(r_ij)|} = MAX_ij{|log(r_ij'/r_ij)|}, where r_ij and
     * r_ij' are the distances between atoms i and j in configurations C and C', respectively.
     *
     * The input vectors x1 and x2 are assumed to be row vectors including the
     * coordinates of the moving atoms: [x_1,y_1,z_1,x_2,y_2,z_2,...].
     *
     * @param x1 Coordinates of the moving atoms in configurations C (n1 x 3*N_mov)
     * @param x2 Coordinates of the moving atoms in configurations C' (n2 x 3*N_mov)
     * @param conf_info Structure array including information about the configurations necessary for the GP model
     *                  - conf_info.conf_fro: coordinates of active frozen atoms (N_fro x 3)
     *                  - conf_info.atomtype_mov: atomtype indices for moving atoms (1 x N_mov)
     *                  - conf_info.atomtype_fro: pairtype indices for active frozen atoms (1 x N_fro)
     *                  - conf_info.pairtype: pairtype indices for pairs of atomtypes (n_at x n_at)
     *                  - conf_info.n_pt: number of active pairtypes
     *
     * @param dist Matrix including the "distances" from configurations C to configurations C' (n1 x n2)
     */
    void dist_max1Dlog(Field<vector3_reg>& x1, Field<vector3_reg>& x2,
                       ConfInfo &conf_info, Field<double> &dist);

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
