/*
 * GPR.h
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_GPR_H_
#define GPR_GPR_H_

#include <Eigen/Dense>

#include "../data_types/Field.h"
#include "../structures/Structures.h"
#include "covariance_functions/ConstantCF.h"
#include "covariance_functions/SexpatCF.h"
#include "ml/GaussianProcessRegression.h"

namespace atmd {

class AtomicDimer {
public:
    /**
     * \brief Default constructor.
     */
    AtomicDimer();
    virtual ~AtomicDimer();

    /**
     * \brief This function uses the atomic GP-dimer method to converge to a
     * saddle point, starting from somewhere inside the convergence area.
     *
     * The relaxation of the dimer on the approximated energy surface
     * is done according to a dimer method, where a rotation step rotates
     * the dimer (a pair of images) towards its minimum energy orientation
     * to find the lowest curvature mode of the potential energy and
     * translation step moves the dimer towards the saddle point by
     * inverting the force component in the direction of the dimer.
     * After each relaxation phase, the energy and gradient are acquired at
     * the middle point of the dimer, and the GP hyperparameters are
     * reoptimized.
     *
     */
    // FIXME: This function replicates behavior of atomic_GP_dimer from MATLAB
    void execute();

    /**
     * \brief Sets up the dafault properties for all internal algorithms
     */
    void setUpDefault();
    
    /**
     * \brief Return unit vector along the direction of the final dimer.
     */
    inline gpr::Coord& getOrientation()
    {
        return orient;
    }

    /**
     * \brief Return gpr::Coordinates of the middle point of the final dimer.
     */
    inline gpr::Coord& getMidPointCoord()
    {
        return R;
    }

    /**
     * \brief Return energy at the middle point of the final dimer.
     */
    inline gpr::Field<double>& getEnergy()
    {
        return E_R;
    }

    /**
     * \brief Return gradient at the middle point of the final dimer.
     */
    inline gpr::Coord& getGradient()
    {
        return G_R;
    }

    /**
     * \brief Return gpr::Coordinates of all observation points.
     */
    inline gpr::Coord& getMidPointCoordForAllObservationPointsRef()
    {
        return R_all;
    }

    /**
     * \brief Return energies for all observation points.
     */
    inline gpr::Field<double>& getEnergyForAllObservationPointsRef()
    {
        return E_all;
    }

    /**
     * \brief Return gradients for all observation points.
     */
    inline gpr::Coord& getGradientForAllObservationPointsRef()
    {
        return G_all;
    }

    /**
     * \brief Set GPR model.
     * @param _gpr_model Pointer to the GPR model
     */
//    inline void setGPRModel(gpr::GaussianProcessRegression* _gpr_model)
//    {
//        gpr_model = _gpr_model;
//    }
    
    /**
     * \brief Get GPR model.
     */
    inline gpr::GaussianProcessRegression* getGPRModel()
    {
        return gpr_model;
    }

    /**
     * \brief This auxiliary function calculates energy and gradient predictions
     *        for given images 'R' according to a GP model specified by the
     *        remaining input variables.
     *
     * @param R gpr::Coordinates of the images
     * @param R_all2  gpr::Coordinates of training data points (includes an
     * additional index to specify derivative observations)
     * @param a Precalculated auxiliary variable
     * @param E_R01_approx Energy for the images
     * @param G_R01_approx Gradient for the images
     */
    void calculatePotential(const gpr::Coord& R, const gpr::Coord& R_all2,
                            Eigen::VectorXd& a,
                            gpr::Field<double>& E_R01_approx,
                            gpr::Coord& G_R01_approx);

private:
    /**
     * \brief Clears all internal data.
     */
    void clear();

    /**
     * \brief Evaluate accurate energy and force at middle point of the dimer.
     */
    void evaluateAccurateEnergyAndForceAtMidPoind();

    /**
     * \brief Evaluate accurate energy and force at image 1 of the dimer.
     */
    void evaluateAccurateEnergyAndForce(gpr::Coord& location,
                                        gpr::Field<double>& energy,
                                        gpr::Coord& gradient);

    void updateLocationOfImage1();

    /**
     * \brief Rotate the dimer.
     */
    void rotateDimer(const double T_anglerot, bool terminate_loop);

    /**
     * \brief Translate the dimer.
     */
    void translateDimer(const gpr::Coord& G_R01_approx,
                        const gpr::Field<double>& param_trans,
                        gpr::Coord& R_new, gpr::Coord& R_obs,
                        gpr::Field<double>& E_obs, gpr::Field<double>& G_obs);

    /**
     * \brief Update active frozen atoms.
     */
    void updateActiveFrozenAtoms(const Index_t bigiter,
                                 const gpr::Coord& R_all_loc,
                                 const gpr::Coord& R_new,
                                 const Index_t actdist_fro, ConfInfo& conf_info,
                                 ConfInfo& conf_info_inactive);

    /**
     * \brief Limit translation of the atom.
     *
     * This function limits the move if any atom-wise step length is larger than
     * 99% of 0.5*(1-'ratio_at_limit') times the minimum inter-atomic distance.
     */
    void limitTranslation(const gpr::Coord& R, const ConfInfo& conf_info,
                          const Index_t iter, gpr::Coord& R_new);

    /**
     * \brief Return \e true if final convergence is reached.
     *
     * Function find maximum absolute component of the force acting on the
     * middle point of the dimer and returns \e true if the value is less than
     * \e T_dimer.
     */
    bool isFinalConvergenceReached();

    /**
     * \brief Return \e true if rotational convergence is reached.
     */
    bool isRotationalConvergenceReached();

    /**
     * \brief Return \e true if inter atomic distance is too big.
     */
    bool isInterAtomicDistanceTooBig(const gpr::Coord& x1, const gpr::Coord& x2,
                                     const ConfInfo& conf_info,
                                     Index_t& num_es1);

    /**
     * \brief Return total number of evaluations passed.
     */
    Index_t getNumEvaluations();

    void checkIfMaxIterReachedAndPrintWarning(const Index_t iter_counter,
                                              const Index_t iter_limit);

private:
    gpr::Coord atoms_coords;
    gpr::Field<Index_t> freezed_atoms;
    vector3_reg cell_dimensions;

    /**
     * Unit vector along the direction of the final dimer
     */
    gpr::Coord orient;

    /**
     * gpr::Coordinates of the middle point of the final dimer
     */
    gpr::Coord R;

    /**
     * Energy at the middle point of the final dimer
     */
    gpr::Field<double> E_R;

    /**
     * Gradient at the middle point of the final dimer
     */
    gpr::Coord G_R;

    /**
     * gpr::Coordinates of the image 1 of the final dimer
     */
    gpr::Coord R1;

    /**
     * Energy at the image 1 of the final dimer
     */
    gpr::Field<double> E_R1;

    /**
     * Gradient at the image 1 of the final dimer
     */
    gpr::Coord G_R1;

    /**
     * gpr::Coordinates of all observation points (N_obs x D)
     */
    gpr::Coord R_all;

    /**
     * Energies for all observation points (N_obs x 1)
     */
    gpr::Field<double> E_all;

    /**
     * Gradients for all observation points (N_obs x D)
     */
    gpr::Coord G_all;

    gpr::Field<double> E_all_init;

    /**
     * Zero level of biased potential
     */
    gpr::Field<double> E_zero_level;

    //    GaussianProcessRegression gp; // the final GP model

    /**
     * Final convergence threshold for 'maxF_R', which is the maximum component
     * of the force acting on the middle point of the dimer (i.e., the algorithm
     * is stopped when all components of the accurate force are below 'T_dimer')
     */
    double T_dimer;

    /**
     * Convergence threshold for rotation angle in the initial rotations (the
     * dimer is not rotated when the estimated rotation angle is less than this)
     */
    double T_anglerot_init;

    /**
     * Convergence threshold for rotation angle during
     * a relaxation phase
     */
    double T_anglerot_gp;

    /**
     * Dimer separation (distance from the middle point of the dimer to the two
     * images)
     */
    double dimer_sep;

    IterationsLimits max_iter_init_rot;
    IterationsLimits max_iter_new_pairs;
    IterationsLimits max_iter_relax_rot;

    gpr::GaussianProcessRegression* gpr_model;

    /**
     * Limit for the ratio (< 1) of inter-atomic distances between image and its
     * "nearest" observed data point (the relaxation phase is stopped if
     * 'ratio_at_limit' is reached for any image)
     */
    double ratio_at_limit;

    Rotinfo rot_info;
    TransInfo trans_info;

    /**
     * Activation distance for moving+frozen atom pairs (inf if all active)
     */
    double actdist_fro;

    /**
     * Number of outer iterations where the hyperparameter optimization is
     * started from values initialized based on the range of the current data
     * (after that, the optimization is started from the values of the previous
     * round)
     */
    Index_t num_bigiter_initparam;

    //    %%%%%   obs_at                 total numbers of inner iterations
    //    before new observations were taken
    //    %%%%%   E_R_acc                accurate energy of the middle point of
    //    the dimer for each outer iteration
    //    %%%%%   E_R_gp                 approximated energy of the middle point
    //    of the dimer for each inner iteration
    //    %%%%%   maxF_R_acc             accurate maximum component of force
    //    acting on the middle point of the dimer for each outer iteration
    //    %%%%%   maxF_R_gp              approximated maximum component of force
    //    acting on the middle point of the dimer for each inner iteration
    //    %%%%%   param_gp_initrot       optimized GP hyperparameters for each
    //    outer iteration during initial rotations
    //    %%%%%   param_gp               optimized GP hyperparameters for each
    //    outer iteration
    //    %%%%%   obs_initrot            number of observations required for
    //    initial rotations
    //    %%%%%   obs_total              number of total observations
    //    %%%%%   num_esmax              number of outer iterations stopped by
    //    maximum inner iteration limit
    //    %%%%%   num_es1                number of outer iterations stopped by
    //    inter-atomic stopping criterion
    //    %%%%%   num_es2                number of outer iterations stopeed by
    //    raw distance stopping criterion
};

}  // namespace atmd

#include "AtomicDimer.inl"

#endif /* GPR_GPR_H_ */
