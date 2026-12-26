// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * IRCDriver.h -- mass-weighted Intrinsic Reaction Coordinate driver.
 *
 * The step is rgsaddle's IRC session: rgsaddle_irc_create, rgsaddle_irc_step,
 * rgsaddle_irc_set_direction and rgsaddle_irc_set_lengths, through
 * gpr::neb::RgsaddleClient. Both IRCMethod values select
 * RGSADDLE_IRC_MOROKUMA. MorokumaExtended sets RGSADDLE_IRC_ADAPTIVE so the
 * library grows or halves the corrector length. The kick length is
 * initial_displacement and is not the corrector length. A library without
 * rgsaddle_irc_set_lengths throws. There is no local stepper.
 *
 * The saddle Hessian is read only to choose the imaginary mode passed as
 * rgsaddle's launch direction. hessian_sketch_rank > 0 ignores that matrix
 * and launches with rgsaddle_irc_create_from_surface (Lanczos on the
 * gradient). The path sample stored for each step is that step's first
 * surface evaluation. The kick sample is the geometry after the launch
 * displacement; a small force there is still the saddle neighborhood,
 * and the branch does not stop on it. A later step that is already
 * inside conv_tol comes back from the library without moving, and that
 * sample ends the branch. When the library then accepts a different
 * geometry whose mass-weighted force is inside conv_tol, that geometry
 * is stored too and the branch stops. A converged library status does
 * not by itself end the branch.
 *
 * Coordinates: the library mass-weights Cartesian positions. Returned
 * geometries are plain Cartesians.
 *
 * References:
 *   - Ishida-Morokuma-Komornicki 1977 -- predictor-corrector IRC
 *   - Page-McIver 1988 -- reaction-path Hamiltonian, MW coordinates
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
    Morokuma,          // rgsaddle Morokuma, fixed corrector length step_size
    MorokumaExtended,  // same step; rgsaddle adapts the length
};

enum class IRCDirection {
    Forward,
    Reverse,
    Both,
};

struct IRCOptions {
    IRCMethod method = IRCMethod::MorokumaExtended;
    IRCDirection direction = IRCDirection::Both;
    // Mass-weighted Morokuma corrector length (sqrt(amu) * A).
    double step_size = 0.1;
    // Bounds for MorokumaExtended. The library clamps the next length here.
    double max_step = 0.3;
    double min_step = 0.01;
    // Stop when ||M^{-1/2} g||_2 falls to this value. The same number is
    // rgsaddle's RGSADDLE_FORCE_MW_L2 tolerance.
    double conv_tol = 0.01;
    // Hard cap on IRC steps per direction.
    int max_steps = 200;
    // Mass-weighted kick length. Independent of step_size.
    double initial_displacement = 0.1;
    // 1-indexed imaginary mode of the supplied Hessian. The Lanczos launch
    // (hessian_sketch_rank > 0) has only the lowest mode.
    int mode_to_follow = 1;
    // Above 0, launch from rgsaddle_irc_create_from_surface instead of the
    // supplied Hessian. The seed is a splitmix64 Box-Muller draw from
    // sketch_seed (0 maps to 1), mass-weighted like the surface, then
    // projected off rigid translations. A non-periodic system of three or
    // more atoms also drops rotations. hv_eps is the library's Lanczos
    // finite-difference step. The rank is not a mode index. A returned
    // mode whose curvature is not negative is rejected.
    int hessian_sketch_rank = 0;
    double hv_eps = 1e-3;
    uint64_t sketch_seed = 1;
    // Energy and gradient of the saddle sample. Later samples always store
    // the values rgsaddle asked the surface for.
    bool record_energy = true;
};

struct IRCStep {
    Eigen::VectorXd positions;  // plain Cartesians, length 3N
    Eigen::VectorXd gradient;   // plain Cartesians, length 3N
    double energy = 0.0;
    double g_norm = 0.0;          // |g_mw|, mass-weighted
    double cumulative_arc = 0.0;  // arc length in mass-weighted coords
};

struct IRCBranch {
    std::vector<IRCStep> path;  // includes the saddle as path[0]
    bool converged = false;
    // Includes the shared surface launch on the first requested branch.
    // The sum over branches is the total number of gradient calls.
    int gradient_evals = 0;
    double final_energy = 0.0;
};

struct IRCResult {
    IRCBranch forward;
    IRCBranch reverse;
};

// Gradient functor: (positions) -> (energy, gradient).
// Both vectors are length 3N in plain Cartesian.
using GradientFn =
    std::function<std::pair<double, Eigen::VectorXd>(const Eigen::VectorXd&)>;

class IRCDriver {
public:
    IRCDriver(GradientFn gradient_fn,
              Eigen::VectorXd masses,  // length N (amu)
              IRCOptions options = {});

    // Trace the IRC from the saddle. The Hessian is plain Cartesians,
    // eV/A^2, size 3N x 3N. It is used only when hessian_sketch_rank is 0.
    IRCResult run(const Eigen::VectorXd& saddle_positions,
                  const Eigen::MatrixXd& saddle_hessian);

private:
    GradientFn gradient_fn_;
    Eigen::VectorXd masses_;       // length N
    Eigen::VectorXd sqrt_masses_;  // length 3N (repeated)
    IRCOptions options_;
};

}  // namespace irc
}  // namespace gpr

#endif  // GPR_IRC_IRCDRIVER_H_
