// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * SketchedHessianH0.h -- Nystrom preconditioner for chain L-BFGS.
 *
 * Omega has k Gaussian columns. The same seed produces the same matrix
 * on each rank. For independent Hessian products, each rank owns a stripe
 * of Y = H Omega. The ranks agree on the success of all products before
 * assembling Y. Each rank then factors the symmetric part of Omega^T Y
 * with a diagonal shift. The apply needs no communication.
 *
 * If a product uses a distributed band or a collective GP solve, all
 * participants must evaluate the same column at the same time. Pass
 * MpiContext::local() on each participant to keep that ordering.
 *
 * See Frangella, Tropp and Udell, SIAM J. Matrix Anal. Appl. 44, 718
 * (2023), doi:10.1137/21M1466244, for randomised Nystrom preconditioning.
 */

#ifndef GPRIDGEIZATION_SKETCHEDHESSIANH0_H_
#define GPRIDGEIZATION_SKETCHEDHESSIANH0_H_

#include <Eigen/Dense>
#include <cstdint>
#include <functional>

#include "../linalg/MpiContext.h"

namespace gpr {
namespace optim {

class SketchedHessianH0 {
public:
    // Hessian-vector product functor: HvP(v) = H v, evaluated at the
    // band position that is current when rebuild() is called. The
    // caller is free to compute this via FD on a force functor, an
    // analytic GP Hessian, or any other source.
    using HessianVectorProductFn =
        std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

    // n_dof:        chain dimension (3 * N_atoms * N_interior_images)
    // sketch_rank:  k, Nystrom rank. Typical 10-30; must satisfy
    //               1 <= k <= n_dof.
    // seed:         splitmix64 seed for the Gaussian Omega. Reproducible
    //               across runs and ranks.
    // tikhonov_eps: regulariser added to the diagonal of Mid before
    //               factorisation. 1e-10 by default; bigger when the
    //               HvP is noisy.
    SketchedHessianH0(int n_dof, int sketch_rank, uint64_t seed,
                      double tikhonov_eps = 1e-10);

    /// @brief Partition independent Hessian actions across the active world.
    void rebuild(const HessianVectorProductFn& hvp);

    /// @brief Partition independent columns within the supplied process group.
    /// A failed action invalidates the factors on every participant.
    void rebuild(const HessianVectorProductFn& hvp,
                 const linalg::MpiContext& owners);

    /// @brief Apply gamma q + Omega Mid^-1 (Omega^T q - gamma Y^T q).
    /// With no completed sketch, apply the scalar gamma alone.
    [[nodiscard]] Eigen::VectorXd apply(const Eigen::VectorXd& q,
                                        double gamma_residual) const;

    [[nodiscard]] bool ready() const noexcept
    {
        return ready_;
    }
    [[nodiscard]] int sketch_rank() const noexcept
    {
        return sketch_rank_;
    }
    [[nodiscard]] int n_dof() const noexcept
    {
        return n_dof_;
    }

private:
    int n_dof_;
    int sketch_rank_;
    uint64_t seed_;
    double tikhonov_eps_;
    bool ready_ = false;

    Eigen::MatrixXd Omega_;  // n_dof x sketch_rank, replicated
    Eigen::MatrixXd Y_;      // n_dof x sketch_rank, replicated after assembly
    Eigen::LDLT<Eigen::MatrixXd> mid_ldlt_;  // factors (Mid + eps I)
};

}  // namespace optim
}  // namespace gpr

#endif  // GPRIDGEIZATION_SKETCHEDHESSIANH0_H_
