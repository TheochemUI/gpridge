// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/*
 * SketchedHessianH0.h -- randomised Nystrom Hessian preconditioner for
 * the chain L-BFGS H0 slot.
 *
 * Replaces the legacy scalar H0 = gamma * I in Nocedal's two-loop with
 * a low-rank Nystrom approximation built from k Hessian-vector
 * products at the current band position. Follows Frangella, Tropp, &
 * Udell, "Randomized Nystrom Preconditioning", SIAM J. Matrix Anal.
 * Appl. 44, 718 (2023), doi:10.1137/21M1466244. The same construction
 * underpins the saddle-Hessian seed in gpr/irc/IRCDriver.
 *
 * Distributed math layout for true strong scaling on the chain HvP
 * phase (no duplicated work in the rate-limiting step):
 *
 *   - The k-column Gaussian sketch Omega (n x k, splitmix64-seeded) is
 *     reproduced bit-identically on every rank from the same seed. No
 *     comm required to materialise it.
 *   - Each rank owns a disjoint slice of the k columns of Y = H Omega
 *     (= ceil(k / P) columns). It evaluates the k_local Hessian-vector
 *     products via a finite-difference probe on the chain force
 *     functor supplied to rebuild(). Per-column HvP is independent;
 *     this is the embarrassingly parallel phase.
 *   - One MPI_Allgather collects the per-rank Y_local stripes into a
 *     full Y on every rank (n * k doubles, sub-MB even for n in the
 *     thousands with k = 20).
 *   - Mid = Omega^T Y is a k x k matmul; computed locally and
 *     identically on every rank (k^3 operations, negligible vs the
 *     n*k HvP work).
 *   - LDLT factorisation of (Mid + delta I) is local. The 0.5 (Mid +
 *     Mid^T) symmetrisation absorbs the FD asymmetry.
 *
 * Apply: H_sketch^{-1} q  ~=  gamma * q + Omega * (Mid^{-1} (Omega^T q
 *     - gamma * Y^T q)). Pure local matrix-vector ops; the second-
 *     to-last step is the only n*k matmul (still local on full Omega
 *     because Omega is replicated).
 *
 * The Tikhonov shift gamma keeps the apply well-conditioned in
 * directions outside the sketch range (Eq. 2.4 of Frangella-Tropp-Udell
 * 2023); the legacy scalar L-BFGS H0 enters as the same gamma so the
 * sketched H0 strictly extends the scalar default.
 *
 * References:
 *   - Frangella, Tropp, Udell. SIMAX 44, 718 (2023).
 *     doi:10.1137/21M1466244 -- the Nystrom precond. used here.
 *   - Wilson-Decius-Cross. Molecular Vibrations. Dover 1980.
 *     ISBN 9780486639413 -- F-G matrix used by callers to mass-weight
 *     the chain Hessian before passing the HvP functor in.
 */

#ifndef GPR_OPTIMIZATION_SKETCHEDHESSIANH0_H_
#define GPR_OPTIMIZATION_SKETCHEDHESSIANH0_H_

#include <Eigen/Dense>
#include <cstdint>
#include <functional>

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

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

    // Build the Nystrom factors from a fresh batch of HvPs. Columns of
    // Y = H Omega are distributed across MPI_COMM_WORLD ranks; each
    // rank evaluates ceil(k / P) HvPs and then participates in a
    // single MPI_Allgather to assemble the full Y. If GPR_HAVE_MPI is
    // off, this is purely local.
    void rebuild(const HessianVectorProductFn& hvp);

    // Apply  (Omega (Omega^T Y)^{-1} Omega^T + gamma_residual * I)  q.
    // gamma_residual is the legacy scalar L-BFGS H0; when set to the
    // current Nocedal & Wright eq. 7.20 estimate, the sketched H0
    // strictly extends the scalar default and never produces a step
    // worse than the un-sketched chain L-BFGS.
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
    Eigen::MatrixXd Y_;      // n_dof x sketch_rank, replicated post-Allgather
    Eigen::LDLT<Eigen::MatrixXd> mid_ldlt_;  // factors (Mid + eps I)
};

}  // namespace optim
}  // namespace gpr

#endif  // GPR_OPTIMIZATION_SKETCHEDHESSIANH0_H_
