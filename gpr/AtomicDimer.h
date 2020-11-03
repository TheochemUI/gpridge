/*
 * GPR.h
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_GPR_H_
#define GPR_GPR_H_

#include "../data_types/Field.h"
#include "../structures/Structures.h"

namespace gpr {

class AtomicDimer {
public:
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
     * the middle point of the dimer, and the GP hyperparameters are reoptimized.
     */
    void atomic_GP_dimer();

    /**
     * \brief Return unit vector along the direction of the final dimer.
     */
    inline Coord& getOrientation() {
        return orient;
    }

    /**
     * \brief Return coordinates of the middle point of the final dimer.
     */
    inline Coord& getMidPointCoord() {
        return R;
    }

    /**
     * \brief Return energy at the middle point of the final dimer.
     */
    inline Field<double>& getEnergy() {
        return E_R;
    }

    /**
     * \brief Return gradient at the middle point of the final dimer.
     */
    inline Coord& getGradient() {
        return G_R;
    }

    /**
     * \brief Return coordinates of all observation points.
     */
    inline std::vector<Coord> getMidPointCoordForAllObservationPoints() {
        return R_all;
    }

    /**
     * \brief Return energies for all observation points.
     */
    inline std::vector<Field<double> >& getEnergyForAllObservationPoints() {
        return E_all;
    }

    /**
     * \brief Return gradients for all observation points.
     */
    inline std::vector<Coord>& getGradientForAllObservationPoints() {
        return G_all;
    }

private:
    /**
     * \brief Evaluate accurate energy and force at middle point of the dimer.
     */
    void evaluateAccurateEnergyAndForceAtR0();

    /**
     * \brief Evaluate accurate energy and force at image 1 of the dimer.
     */
    void evaluateAccurateEnergyAndForceAtR1();

    /**
     * \brief Rotate the dimer.
     */
    void rotateDimer();

    /**
     * \brief Translate the dimer.
     */
    void translateDimer();

    /**
     * \brief Update active frozen atoms.
     */
    void updateActiveFrozenAtoms();

    /**
     * \brief Limit translation of the atom.
     *
     * This function limits the move if any atom-wise step length is larger than
     * 99% of 0.5*(1-'ratio_at_limit') times the minimum inter-atomic distance.
     */
    void limitTranslation();

    /**
     * \brief Return \e true if final convergence is reached.
     */
    bool isFinalConvergenceReached();

    /**
     * \brief Return \e true if rotational convergence is reached.
     */
    bool isRotationalConvergenceReached();

    /**
     * \brief Return \e true if inter atomic distance is too big.
     */
    bool isInterAtomicDistanceTooBig();

    /**
     * \brief Return total number of evaluations passed.
     */
    Index_t getNumEvaluations();

private:

    Coord orient;                       // unit vector along the direction of the final dimer (1 x D)

    Coord R;                            // coordinates of the middle point of the final dimer (1 x D)
    Field<double> E_R;                  // energy at the middle point of the final dimer
    Coord G_R;                          // gradient at the middle point of the final dimer (1 x D)

    std::vector<Coord> R_all;           // coordinates of all observation points (N_obs x D)
    std::vector<Field<double> > E_all;  // energies for all observation points (N_obs x 1)
    std::vector<Coord> G_all;           // gradients for all observation points (N_obs x D)

//    GaussianProcessRegression gp; // the final GP model

//    %%%%%   obs_at                 total numbers of inner iterations before new observations were taken
//    %%%%%   E_R_acc                accurate energy of the middle point of the dimer for each outer iteration
//    %%%%%   E_R_gp                 approximated energy of the middle point of the dimer for each inner iteration
//    %%%%%   maxF_R_acc             accurate maximum component of force acting on the middle point of the dimer for each outer iteration
//    %%%%%   maxF_R_gp              approximated maximum component of force acting on the middle point of the dimer for each inner iteration
//    %%%%%   param_gp_initrot       optimized GP hyperparameters for each outer iteration during initial rotations
//    %%%%%   param_gp               optimized GP hyperparameters for each outer iteration
//    %%%%%   obs_initrot            number of observations required for initial rotations
//    %%%%%   obs_total              number of total observations
//    %%%%%   num_esmax              number of outer iterations stopped by maximum inner iteration limit
//    %%%%%   num_es1                number of outer iterations stopped by inter-atomic stopping criterion
//    %%%%%   num_es2                number of outer iterations stopeed by raw distance stopping criterion
};

} /* namespace gpr */

#endif /* GPR_GPR_H_ */
