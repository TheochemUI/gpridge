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

    void evaluateAccurateEnergyAndForce();

    void checkFinalConvergence();

    void checkRotationalConvergence();
};

} /* namespace gpr */

#endif /* GPR_GPR_H_ */
