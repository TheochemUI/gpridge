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

#include <stdexcept>
#include <utility>

#include "GPNEB.h"
#include "gpr/potentials/PotentialWrapper.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

namespace gpr {
namespace neb {

/// Build a ~pot::PotentialWrapper~ that calls through to a
/// ~NEBOracle~ lambda. Drop the atomicNrs / box / variance arguments
/// (the NEB oracle's backing potential already owns those).
inline pot::PotentialWrapper makePotentialWrapperFromOracle(
    NEBOracle oracle)
{
    pot::PotentialWrapper::ForceFn fn =
        [oracle = std::move(oracle)](
            long N, const double* R, const int* /*atomicNrs*/, double* F,
            double* U, double* variance, const double* /*box*/) mutable {
            const Eigen::Index dim = static_cast<Eigen::Index>(3 * N);
            Eigen::VectorXd positions(dim);
            for (Eigen::Index i = 0; i < dim; ++i) positions(i) = R[i];

            int rank = 0;
            int nprocs = 1;
            int mpi_up = 0;
#ifdef GPR_HAVE_MPI
            MPI_Initialized(&mpi_up);
            if (mpi_up) {
                MPI_Comm_rank(MPI_COMM_WORLD, &rank);
                MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
            }
#endif

            double energy = 0.0;
            Eigen::VectorXd gradient;
            if (rank == 0) {
                auto evaluated = oracle(positions);
                energy = evaluated.first;
                gradient = std::move(evaluated.second);
            }

#ifdef GPR_HAVE_MPI
            if (mpi_up && nprocs > 1) {
                MPI_Bcast(&energy, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                int gradient_size =
                    rank == 0 ? static_cast<int>(gradient.size()) : 0;
                MPI_Bcast(&gradient_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
                gradient.resize(gradient_size);
                if (gradient_size > 0) {
                    MPI_Bcast(gradient.data(), gradient_size, MPI_DOUBLE, 0,
                              MPI_COMM_WORLD);
                }
            }
#endif

            if (gradient.size() != dim) {
                throw std::runtime_error(
                    "NEB oracle gradient size mismatch in potential adapter");
            }

            if (U) *U = energy;
            // Force = -gradient. Dimer reads from F.
            for (Eigen::Index i = 0; i < dim; ++i) F[i] = -gradient(i);
            // The dimer's variance arm is left unfilled (the NEB oracle
            // is the true PES, no surrogate variance to report).
            if (variance) *variance = 0.0;
        };
    return pot::PotentialWrapper(std::move(fn));
}

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_NEBORACLE_POTENTIAL_H_
