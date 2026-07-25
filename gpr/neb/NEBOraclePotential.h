// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file NEBOraclePotential.h
 * @brief Adapter: ~NEBOracle~ lambda -> ~pot::PotentialWrapper~.
 *
 * The dimer code (~AtomicDimer~) expects a ~pot::PotentialWrapper~
 * with the legacy ~force(N, R, atomicNrs, F, U, variance, box)~
 * signature. The NEB code uses a simpler ~NEBOracle~ lambda that
 * maps flat positions to (energy, gradient). This adapter bridges
 * the two so a single ~NEBOracle~ can drive both the NEB and a
 * subsequent dimer refinement in the OCINEB controller.
 *
 * Sign convention: NEBOracle returns the gradient ~dE/dR~ while
 * ~PotentialWrapper~ writes the force ~-dE/dR~ into ~F~. The adapter
 * does the negation.
 *
 * @see OCINEBController, PotentialWrapper, NEBOracle
 */

#ifndef GPR_NEB_NEBORACLE_POTENTIAL_H_
#define GPR_NEB_NEBORACLE_POTENTIAL_H_

#include <Eigen/Dense>

#include "GPNEB.h"
#include "gpr/potentials/PotentialWrapper.h"

namespace gpr {
namespace neb {

/// Build a ~pot::PotentialWrapper~ that calls through to a
/// ~NEBOracle~ lambda. Drop the atomicNrs / box / variance arguments
/// (the NEB oracle's backing potential already owns those).
inline pot::PotentialWrapper makePotentialWrapperFromOracle(NEBOracle oracle)
{
    pot::PotentialWrapper::ForceFn fn =
        [oracle = std::move(oracle)](
            long N, const double* R, const int* /*atomicNrs*/, double* F,
            double* U, double* variance, const double* /*box*/) mutable {
            Eigen::VectorXd positions(3 * N);
            for (long i = 0; i < 3 * N; ++i)
                positions(i) = R[i];

            auto [energy, gradient] = oracle(positions);

            if (U) *U = energy;
            // Force = -gradient. Dimer reads from F.
            for (long i = 0; i < 3 * N; ++i)
                F[i] = -gradient(i);
            // The dimer's variance arm is left unfilled (the NEB oracle
            // is the true PES, no surrogate variance to report).
            if (variance) *variance = 0.0;
        };
    return pot::PotentialWrapper(std::move(fn));
}

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_NEBORACLE_POTENTIAL_H_
