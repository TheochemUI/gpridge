/*
 * GPR.cpp
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "AtomicDimer.h"
#include "ml/GaussianProcessRegression.h"

namespace gpr {

AtomicDimer::AtomicDimer() {
    // TODO Auto-generated constructor stub

}

AtomicDimer::~AtomicDimer() {
    // TODO Auto-generated destructor stub
}

void AtomicDimer::evaluateAccurateEnergyAndForce() {

}

void AtomicDimer::checkFinalConvergence() {

}

void AtomicDimer::checkRotationalConvergence() {

}

void AtomicDimer::atomic_GP_dimer() {

    IterationsLimits max_iter_init_rot;
    IterationsLimits max_iter_new_pairs;
    GaussianProcessRegression gpr;

    // 1) Evaluate accurate energy E0 and force F0 at the middle point R0
    evaluateAccurateEnergyAndForce();

    // 2) Check final convergence using accurate force F0
    checkFinalConvergence();

    // 3) Evaluate accurate energy E1 and force F1 at R1 (not
    //    invoked in MATLAB)
//    evaluateAccurateEnergyAndForce();

    // 4) Check rotational convergence using accurate forces F0 and F1 (not
    //    invoked in MATLAB)
//    checkRotationalConvergence();

    // 5) Repeat initial rotations until rotational convergence
    for(Index_t outer_iter = 0; outer_iter < max_iter_init_rot.outer; ++outer_iter) {
        // 5.a) Update the GP model based on the energy and force evaluations
        gpr.updateGPModel();

        // 5.b) Rotate the dimer until rotational convergence using the GP approximation
        //      of the energy gradient.
        for(Index_t inner_iter = 0; inner_iter < max_iter_init_rot.inner; ++inner_iter) {

        }

        // 5.c) Evaluate accurate energy E1 and force F1 at R1.
        evaluateAccurateEnergyAndForce();

        // 5.d) Check rotational convergence using accurate forces F0 and F1.
        checkRotationalConvergence();
    }

    // 6) Repeat GPR iterations until final convergence
    for(Index_t outer_iter = 0; outer_iter < max_iter_new_pairs.outer; ++outer_iter) {
        // 6.a) Update the GP model based on the energy and force evaluations.
        gpr.updateGPModel();

        // 6.b) Rotate and translate the dimer until early stopping or convergence
        //      using the GP approximation of the energy gradient.
        for(Index_t outer_iter = 0; outer_iter < max_iter_new_pairs.inner; ++outer_iter) {

        }

        // 6.c) Evaluate accurate energy E0 and force F0 at R0.
        evaluateAccurateEnergyAndForce();

        // 6.d) Check final convergence using accurate force F0.
        checkFinalConvergence();
    }
}

} /* namespace gpr */
