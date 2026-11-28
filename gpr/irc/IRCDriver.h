// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * IRCDriver.h -- mass-weighted Intrinsic Reaction Coordinate driver.
 *
 * The step is rgsaddle's IRC session: rgsaddle_irc_create, rgsaddle_irc_step
 * and rgsaddle_irc_set_direction, through gpr::neb::RgsaddleClient. Both
 * IRCMethod values select RGSADDLE_IRC_MOROKUMA. The pinned library has one
 * Morokuma length, so MorokumaExtended does not adapt the step and does not
 * update a Hessian. A missing runtime throws. There is no local stepper.
 *
 * The saddle Hessian is read only to choose the imaginary mode passed as
 * rgsaddle's launch direction. hessian_sketch_rank > 0 ignores that matrix
 * and launches with rgsaddle_irc_create_from_surface (Lanczos on the
 * gradient). The path sample stored for each step is the geometry of that
 * step's first surface evaluation, which is the kicked or corrected point
 * the host loop used to record.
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
    Morokuma,          // rgsaddle Morokuma, length step_size
    MorokumaExtended,  // same step; the library has no adaptive length
};

enum class IRCDirection {
    Forward,
    Reverse,
    Both,
};

struct IRCOptions {
    IRCMethod method = IRCMethod::MorokumaExtended;
    IRCDirection direction = IRCDirection::Both;
    // Mass-weighted Morokuma length and launch length (sqrt(amu) * A).
    // rgsaddle uses this one number for both. initial_displacement is not
    // a second length.
    double step_size = 0.1;
    // Retained for callers. The pinned rgsaddle IRC does not read them.
    double max_step = 0.3;
    double min_step = 0.01;
    // Stop when the mass-weighted gradient norm falls to this value.
    // rgsaddle's own gate is the Cartesian L2 norm, with the same number.
    double conv_tol = 0.01;
    // Hard cap on IRC steps per direction.
    int max_steps = 200;
    // Retained for callers. The launch length is step_size.
    double initial_displacement = 0.1;
    // 1-indexed imaginary mode of the supplied Hessian. The Lanczos launch
    // (hessian_sketch_rank > 0) has only the lowest mode.
    int mode_to_follow = 1;
    // Above 0, launch from rgsaddle_irc_create_from_surface instead of the
    // supplied Hessian. The rank, hv_eps and sketch_seed are not a Nystrom
    // sketch; the library's Lanczos defaults apply.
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
