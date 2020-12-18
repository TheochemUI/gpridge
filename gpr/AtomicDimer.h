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

    void initialize(const Parameters& parameters,
                    const Observation& initial_data,
                    const Observation& middle_point,
                    const gpr::Coord& initial_orientation,
                    const ConfInfo& conf_info,
                    const AtomsConfiguration& init_atom_config);
    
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
    inline gpr::Coord& getInitialOrientation()
    {
        return orient_init;
    }

//    /**
//     * \brief Return gpr::Coordinates of the middle point of the final dimer.
//     */
//    inline gpr::Coord& getMidPointCoord()
//    {
//        return middle_point.R;
//    }
//
//    /**
//     * \brief Return energy at the middle point of the final dimer.
//     */
//    inline gpr::Field<double>& getEnergy()
//    {
//        return middle_point.E;
//    }
//
//    /**
//     * \brief Return gradient at the middle point of the final dimer.
//     */
//    inline gpr::Coord& getGradient()
//    {
//        return middle_point.G;
//    }

    /**
     * \brief Return gpr::Coordinates of all observation points.
     */
    inline gpr::Coord& getMidPointCoordForAllObservationPointsRef()
    {
        return all_obs.R;
    }

    /**
     * \brief Return energies for all observation points.
     */
    inline gpr::Field<double>& getEnergyForAllObservationPointsRef()
    {
        return all_obs.E;
    }

    /**
     * \brief Return gradients for all observation points.
     */
    inline gpr::Coord& getGradientForAllObservationPointsRef()
    {
        return all_obs.G;
    }

    /**
     * \brief Set GPR model.
     * @param _gpr_model Pointer tot he GPR model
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

private:
    /**
     * \brief Clears all internal data.
     */
    void clear();

    /**
     * \brief Evaluate accurate energy and force at middle point of the dimer.
     */
    void evaluateAccurateEnergyAndForceAtMidPoind(Observation& obs);

    /**
     * \brief Evaluate accurate energy and force at image 1 of the dimer.
     */
    void evaluateAccurateEnergyAndForce(Observation& obs);

    void updateLocation(const gpr::Coord orient,
                        const gpr::Coord& middle_point,
                        gpr::Coord& new_point);

    /**
     * \brief Rotate the dimer.
     */
    bool rotateDimer(const double stop_criteria,
                     gpr::Coord& orient,
                     Rotinfo& rot_info,
                     Observation& middle_point,
                     Observation& approx_obs);

    /**
     * \brief Translate the dimer.
     */
    void translateDimer(const gpr::Coord& G_R01_approx,
                        const gpr::Field<double>& param_trans,
                        TransInfo& transinfo,
                        gpr::Coord& R_new, Observation& observed,
                        Observation& middle_point);

    /**
     * \brief Update active frozen atoms.
     */
    void updateActiveFrozenAtoms(const Index_t bigiter,
                                 const gpr::Coord& R_all_loc,
                                 const gpr::Coord& R_new,
                                 const Index_t actdist_fro,
                                 Rotinfo& rot_info,
                                 TransInfo& trans_info,
                                 ConfInfo& conf_info,
                                 ConfInfo& conf_info_inactive);

    /**
     * \brief Limit translation of the atom.
     *
     * This function limits the move if any atom-wise step length is larger than
     * 99% of 0.5*(1-'ratio_at_limit') times the minimum inter-atomic distance.
     */
    void limitTranslation(const gpr::Coord& R, const ConfInfo& conf_info,
                          const Index_t iter, TransInfo& trans_info, gpr::Coord& R_new);

    /**
     * \brief Return \e true if final convergence is reached.
     *
     * Function find maximum absolute component of the force acting on the
     * middle point of the dimer and returns \e true if the value is less than
     * \e T_dimer.
     */
    bool isFinalConvergenceReached(Observation& middle_point);

    /**
     * \brief Return \e true if rotational convergence is reached.
     */
    bool isRotationalConvergenceReached(const gpr::Coord& orient,
                                        Observation& middle_point);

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

    bool checkRotationalConvergence(const gpr::Coord& orient,
                                    const gpr::Coord& orient_old,
                                    const double stop_criteria);
private:
    AtomsConfiguration atom_config;
    ConfInfo conf_info;
    
    /**
     * Dimensions of the computational box.
     */
    vector3_reg cell_dimensions;

    //
    // TODO: rename all gradients to forces!
    //

    /**
     * Unit vector along the initial direction
     */
    gpr::Coord orient_init;

    /**
     * Initila coordinates, energy and gradient at the middle point
     */
    Observation middle_point_init;
    
//    /**
//     * Coordinates, energy and gradient at the middle point
//     */
//    Observation middle_point;

    /**
     * Coordinates, energy and gradient at the image 1
     */
    Observation image1;

    /**
     * Coordinates, energies and gradients of all observation points (N_obs x D)
     */
    Observation all_obs;

    /**
     * \brief Reference energy level
     */
    // FIXME: the reference energy level should be a scalar, not field!
    gpr::Field<double> E_all_init;

    /**
     * Zero level of biased potential
     */
    gpr::Field<double> E_zero_level;

    StopCriteriaForDimer stop_citeria_dimer;
    StopCriteriaForDimer stop_citeria_gpr;
    // moved to structure StopCriteriaForDimer
    //    double T_dimer;
    //    double T_anglerot_init;
    //    double T_anglerot_gp;

    /**
     * Dimer separation (distance from the middle point of the dimer to the two
     * images)
     */
    double dimer_sep;

    /**
     * Maximum number of initial rotations (0 if initial rotations skipped)
     */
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

    uint8_t method_rot;
    uint8_t method_trans;
    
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
