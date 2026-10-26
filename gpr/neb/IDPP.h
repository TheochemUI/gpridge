// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file IDPP.h
 * @brief Image-Dependent Pair Potential for NEB path interpolation.
 *
 * IDPP generates better initial NEB paths than linear interpolation by
 * minimizing the deviation of pairwise distances from linearly interpolated
 * target distances.
 *
 * Two modes:
 * - Per-image IDPP: each image independently minimized (fast)
 * - Collective IDPP (S-IDPP): all images with NEB spring forces (better
 * spacing)
 *
 * Ported from eOn IDPPObjectiveFunction.cpp.
 *
 * @see NEBPath
 */

#ifndef GPR_NEB_IDPP_H_
#define GPR_NEB_IDPP_H_

#include <Eigen/Dense>
#include <array>
#include <vector>

namespace gpr {
namespace neb {

/**
 * @brief Compute pairwise distance matrix for a flat coordinate vector.
 *
 * @param x Flat positions [x1,y1,z1,x2,y2,z2,...], size 3*n_atoms
 * @param n_atoms Number of atoms
 * @param cell Optional periodic cell in row-major order; nullptr uses
 *             non-periodic distances
 * @return n_atoms x n_atoms symmetric distance matrix
 */
Eigen::MatrixXd pairwiseDistances(const Eigen::VectorXd& x, int n_atoms,
                                  const std::array<double, 9>* cell = nullptr);

/**
 * @brief IDPP energy for a single image.
 *
 * E = 0.5 * sum_{i<j} (r_ij - d_target_ij)^2 / r_ij^4
 *
 * @param x Flat positions
 * @param d_target Target distance matrix
 * @param n_atoms Number of atoms
 * @param cell Optional periodic cell in row-major order; nullptr uses
 *             non-periodic distances
 * @return IDPP energy
 */
double idppEnergy(const Eigen::VectorXd& x, const Eigen::MatrixXd& d_target,
                  int n_atoms, const std::array<double, 9>* cell = nullptr);

/**
 * @brief IDPP gradient (dE/dR) for a single image.
 *
 * @param x Flat positions
 * @param d_target Target distance matrix
 * @param n_atoms Number of atoms
 * @param weighted Whether to apply the inverse-fourth-power distance weight
 * @param cell Optional periodic cell in row-major order; nullptr uses
 *             non-periodic distances
 * @return IDPP gradient, same size as x
 */
Eigen::VectorXd idppGradient(const Eigen::VectorXd& x,
                             const Eigen::MatrixXd& d_target, int n_atoms,
                             bool weighted = true,
                             const std::array<double, 9>* cell = nullptr);

/**
 * @brief Initialize NEB path via per-image IDPP optimization.
 *
 * For each intermediate image:
 * 1. Compute target distances via linear interpolation of endpoint distances
 * 2. Start from linear interpolation of positions
 * 3. Steepest descent on IDPP energy
 *
 * @param initial Initial state positions (flat)
 * @param final_state Final state positions (flat)
 * @param n_images Number of intermediate images
 * @param n_atoms Number of atoms
 * @param max_iter Maximum IDPP optimization iterations per image
 * @param force_tol Convergence tolerance (max gradient norm)
 * @param step_size Steepest descent step size
 * @return Vector of intermediate image positions
 */
std::vector<Eigen::VectorXd> idppInterpolation(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    int n_images, int n_atoms, int max_iter = 200, double force_tol = 0.01,
    double step_size = 0.1);

std::vector<Eigen::VectorXd> idppInterpolation(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    int n_images, int n_atoms, const std::vector<char>& moving_atoms,
    int max_iter = 200, double force_tol = 0.01, double step_size = 0.1,
    const std::array<double, 9>* cell = nullptr);

/**
 * @brief Initialize NEB path via collective IDPP with spring forces (S-IDPP).
 *
 * All intermediate images optimized collectively with:
 * - Perpendicular IDPP forces (towards target distances)
 * - Parallel spring forces (even image spacing)
 *
 * @param initial Initial state positions (flat)
 * @param final_state Final state positions (flat)
 * @param n_images Number of intermediate images
 * @param n_atoms Number of atoms
 * @param spring_constant NEB spring constant
 * @param max_iter Maximum collective optimization iterations
 * @param force_tol Convergence tolerance
 * @param step_size Step size
 * @return Vector of intermediate image positions
 */
std::vector<Eigen::VectorXd> collectiveIdppInterpolation(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    int n_images, int n_atoms, double spring_constant = 0.1, int max_iter = 500,
    double force_tol = 0.01, double step_size = 0.05);

std::vector<Eigen::VectorXd> collectiveIdppInterpolation(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    int n_images, int n_atoms, const std::vector<char>& moving_atoms,
    double spring_constant = 0.1, int max_iter = 500, double force_tol = 0.01,
    double step_size = 0.05, const std::array<double, 9>* cell = nullptr);

/**
 * @brief Sequential IDPP (SIDPP): images placed one by one.
 *
 * Ported from eOn helpers::neb_paths::sidppPath. Grows the chain from
 * the endpoints by alternately inserting a new image at fraction
 * ~alpha~ (default 0.33) between the left/right frontier and its
 * neighbour, running a collective IDPP relaxation between each
 * insertion. After all images are placed, reparameterizes them
 * evenly along arc length and runs a final collective relax.
 *
 * The growth-with-relaxation pattern resolves atom-swap clash
 * regions that linear-interp IDPP cannot escape (HCN -> HNC etc.):
 * each new image is inserted into an already-relaxed neighbourhood
 * rather than at a pre-computed linear midpoint, so the clash never
 * forms in the first place.
 *
 * @param initial           Initial state positions (flat)
 * @param final_state       Final state positions (flat)
 * @param n_images          Target number of intermediate images
 * @param n_atoms           Number of atoms
 * @param spring_constant   NEB spring constant for the collective relax
 * @param alpha             Insertion fraction (eOn default 0.33)
 * @param relax_steps       Steps between insertions
 * @param max_iter          Final-relax iteration cap
 * @param force_tol         Collective relax convergence tol
 * @param step_size         Steepest-descent step cap
 * @return Vector of intermediate image positions
 */
std::vector<Eigen::VectorXd> sidppInterpolation(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    int n_images, int n_atoms, double spring_constant = 0.1,
    double alpha = 0.33, int relax_steps = 100, int max_iter = 500,
    double force_tol = 0.01, double step_size = 0.05);

std::vector<Eigen::VectorXd> sidppInterpolation(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    int n_images, int n_atoms, const std::vector<char>& moving_atoms,
    double spring_constant = 0.1, double alpha = 0.33, int relax_steps = 100,
    int max_iter = 500, double force_tol = 0.01, double step_size = 0.05,
    const std::array<double, 9>* cell = nullptr);

/**
 * @brief Geodesic-SIDPP variant: interpolate target distances in
 *        inverse-distance space (Zhu, Thompson, Martinez 2019).
 *
 * Identical machinery to ~sidppInterpolation~ except the per-image
 * target distance matrix is computed as
 *
 *     q_target(i,j) = (1-t) / d_init(i,j) + t / d_final(i,j)
 *     d_target(i,j) = 1 / q_target(i,j)
 *
 * (linear interpolation in inverse-distance space, then inverted)
 * instead of
 *
 *     d_target(i,j) = (1-t) * d_init(i,j) + t * d_final(i,j)
 *
 * (linear interpolation in distance space). Close pairs hold their
 * proximity for a larger fraction of the chain index, biasing the
 * intermediate images toward physically reasonable bond states for
 * bond-breaking/forming reactions where the linear-distance target
 * would overshoot to non-bonded geometries mid-chain.
 *
 * @param initial           Initial state positions (flat)
 * @param final_state       Final state positions (flat)
 * @param n_images          Target number of intermediate images
 * @param n_atoms           Number of atoms
 * @param spring_constant   NEB spring constant for the collective relax
 * @param alpha             Insertion fraction (default matches SIDPP)
 * @param relax_steps       Steps between insertions
 * @param max_iter          Final-relax iteration cap
 * @param force_tol         Collective relax convergence tol
 * @param step_size         Steepest-descent step cap
 * @return Vector of intermediate image positions
 */
std::vector<Eigen::VectorXd> geodesicSidppInterpolation(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    int n_images, int n_atoms, double spring_constant = 0.1,
    double alpha = 0.33, int relax_steps = 100, int max_iter = 500,
    double force_tol = 0.01, double step_size = 0.05);

std::vector<Eigen::VectorXd> geodesicSidppInterpolation(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    int n_images, int n_atoms, const std::vector<char>& moving_atoms,
    double spring_constant = 0.1, double alpha = 0.33, int relax_steps = 100,
    int max_iter = 500, double force_tol = 0.01, double step_size = 0.05,
    const std::array<double, 9>* cell = nullptr);

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_IDPP_H_
