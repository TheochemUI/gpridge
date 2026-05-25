// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/*
 * IRCDriver.h -- mass-weighted Intrinsic Reaction Coordinate driver.
 *
 * Two algorithms exposed via IRCMethod:
 *
 *   Morokuma:
 *     Predictor-corrector mass-weighted steepest descent of
 *     Ishida, Morokuma, Komornicki, J. Chem. Phys. 66, 2153 (1977).
 *     doi:10.1063/1.434152. Each step:
 *       g_k        = grad(x_k)                           (gradient query)
 *       x_pred     = x_k - h * g_k / |g_k|               (predictor half-step)
 *       g_pred     = grad(x_pred)                        (gradient query)
 *       g_avg      = (g_k + g_pred) / 2
 *       x_{k+1}    = x_k - h * g_avg / |g_avg|           (corrector step)
 *     in mass-weighted Cartesians. Two gradient evaluations per IRC step.
 *
 *   MorokumaExtended:
 *     Adaptive-step Morokuma variant. After each full step the scaling
 *     h is adjusted by the ratio of predicted to actual energy drop;
 *     expand when the trust holds, shrink when it does not. A
 *     symmetric Powell-Broyden (PSB) update tracks the curvature along
 *     the path so the eigenmode following stays robust near inflection
 *     regions where conventional BFGS can flip sign; this avoids a
 *     fresh finite-difference Hessian per step.
 *
 *   Optional Nystrom-sketched saddle Hessian:
 *     For large systems the 3N finite-difference gradient probes
 *     needed to seed the IRC become the bottleneck. When
 *     IRCOptions::hessian_sketch_rank > 0 the saddle Hessian is
 *     replaced by a randomised Nystrom approximation built from k
 *     Hessian-vector products via FD on the gradient (one gradient
 *     query each), following Frangella, Tropp, Udell, SIMAX 2023
 *     doi:10.1137/21M1466244. Reduces the seed cost from 3N to k
 *     gradient queries at the price of a low-rank curvature estimate;
 *     sufficient to pick the imaginary mode when k covers the
 *     reactive subspace.
 *
 * The driver takes a saddle geometry + Hessian (the latter only used
 * to pick the imaginary eigenmode and bootstrap the curvature update),
 * a gradient functor (e.g. PET-MAD via metatomic), and atomic masses;
 * it runs forward and reverse from the saddle until either |g| falls
 * below conv_tol or max_steps fires.
 *
 * The IRC is computed in mass-weighted Cartesians (x_mw = sqrt(m) * x);
 * the trailing endpoint geometries are returned in plain Cartesians so
 * they can be fed straight back into ASE / metatomic. This matches the
 * Page-McIver "reaction path Hamiltonian" parametrization
 * (J. Chem. Phys. 88, 922 (1988), doi:10.1063/1.454172).
 *
 * Citations validated via ookcite 2026-05-25:
 *   - Ishida-Morokuma-Komornicki 1977 -- predictor-corrector IRC
 *   - Page-McIver 1988 -- reaction-path Hamiltonian, MW coordinates
 *   - Wilson-Decius-Cross 1980 (Dover reprint) -- F-G matrix used for
 *     the Hessian seed.
 */

#ifndef GPR_IRC_IRCDRIVER_H_
#define GPR_IRC_IRCDRIVER_H_

#include <Eigen/Dense>

#include <cstdint>
#include <functional>
#include <vector>

namespace gpr {
namespace irc {

enum class IRCMethod {
    Morokuma,          // predictor-corrector, fixed mass-weighted step
    MorokumaExtended,  // adaptive step + BFGS-updated Hessian
};

enum class IRCDirection {
    Forward,
    Reverse,
    Both,
};

struct IRCOptions {
    IRCMethod method = IRCMethod::MorokumaExtended;
    IRCDirection direction = IRCDirection::Both;
    // Initial mass-weighted step (sqrt(amu) * A). 0.1 = the ORCA
    // default; smaller traces the MEP more accurately at the cost of
    // gradient queries.
    double step_size = 0.1;
    // Maximum and minimum adaptive step (only honoured by Extended).
    double max_step = 0.3;
    double min_step = 0.01;
    // Convergence: stop when |g_mw| <= conv_tol along the IRC. Units
    // are eV / (A * sqrt(amu)). 0.01 matches ORCA's tol_gMax default.
    double conv_tol = 0.01;
    // Hard cap on IRC steps per direction.
    int max_steps = 200;
    // Initial displacement off the saddle along the imaginary mode
    // (mass-weighted A); ORCA uses 0.1.
    double initial_displacement = 0.1;
    // 1-indexed imaginary mode to follow. Default = the most negative
    // (lowest) eigenvalue.
    int mode_to_follow = 1;
    // Nystrom sketch rank for the saddle Hessian (Frangella-Tropp-
    // Udell SIMAX 2023, doi:10.1137/21M1466244). 0 disables the
    // sketch and assumes the caller passed a full 3N x 3N Hessian.
    // When > 0, IRCDriver will build the saddle Hessian on the fly
    // via hessian_sketch_rank Hessian-vector products (one FD
    // gradient query each, with step hv_eps), instead of consuming
    // the matrix the caller supplied. Use when 3N FD probes for the
    // analytic Hessian are too expensive.
    int hessian_sketch_rank = 0;
    double hv_eps = 1e-3;
    // RNG seed for the Nystrom sketch. Reproducible across runs.
    uint64_t sketch_seed = 1;
    // Optional energy callback (no-op default). Saves the path energy
    // alongside positions; useful when the gradient functor doesn't
    // already cache the energy.
    bool record_energy = true;
};

struct IRCStep {
    Eigen::VectorXd positions;     // plain Cartesians, length 3N
    Eigen::VectorXd gradient;      // plain Cartesians, length 3N
    double energy = 0.0;
    double g_norm = 0.0;           // |g_mw|, mass-weighted
    double cumulative_arc = 0.0;   // arc length in mass-weighted coords
};

struct IRCBranch {
    std::vector<IRCStep> path;     // includes the saddle as path[0]
    bool converged = false;
    int gradient_evals = 0;
    double final_energy = 0.0;
};

struct IRCResult {
    IRCBranch forward;
    IRCBranch reverse;
};

// Gradient functor: (positions) -> (energy, gradient).
// Both vectors are length 3N in plain Cartesian.
using GradientFn = std::function<
    std::pair<double, Eigen::VectorXd>(const Eigen::VectorXd&)>;

class IRCDriver {
public:
    IRCDriver(GradientFn gradient_fn,
              Eigen::VectorXd masses,             // length N (amu)
              IRCOptions options = {});

    // Trace the IRC from the saddle. The saddle Hessian is used only
    // to extract the imaginary mode (and seed the BFGS chain in
    // Extended mode). It is assumed to be in plain Cartesians, eV/A^2,
    // size 3N x 3N.
    IRCResult run(const Eigen::VectorXd& saddle_positions,
                  const Eigen::MatrixXd& saddle_hessian);

private:
    IRCBranch trace_branch(const Eigen::VectorXd& start_positions_mw,
                           const Eigen::VectorXd& initial_direction_mw,
                           Eigen::MatrixXd hessian_mw);

    GradientFn gradient_fn_;
    Eigen::VectorXd masses_;       // length N
    Eigen::VectorXd sqrt_masses_;  // length 3N (repeated)
    IRCOptions options_;
};

}  // namespace irc
}  // namespace gpr

#endif  // GPR_IRC_IRCDRIVER_H_
