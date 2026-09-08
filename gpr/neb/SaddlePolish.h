// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <limits>
#include <string>
#include <vector>

#include "GPNEB.h"
#include "Session.h"

namespace gpr {
namespace neb {

/// Outcome of a saddle polish (see polishSaddleOnSurrogate).
struct SaddlePolishResult {
    Eigen::VectorXd positions;  ///< final geometry (equals the input if no step
                                ///< was accepted)
    double energy = 0.0;        ///< true energy at positions
    Eigen::VectorXd gradient;   ///< true gradient at positions
    int steps = 0;              ///< accepted Newton steps
    int oracle_calls = 0;       ///< true-PES evaluations spent
    double initial_force_inf = 0.0;
    double final_force_inf = 0.0;
    /// Quadratic-model energy correction 1/2 g^T H^{-1} g at the final
    /// point (eV): the energy the remaining force still hides.
    double quadratic_correction = 0.0;
    bool converged = false;  ///< final_force_inf <= force_tol
};

/// Newton polish of a first-order saddle on the surrogate.
///
/// The climbing-image criterion stops at ||g||_inf < eps, which leaves an
/// energy uncertainty of order eps^2 / (2 lambda) for a mode of curvature
/// lambda: at eps = 0.05 eV/A that is 0.1 to 1.3 meV, the width of the
/// reference barrier intervals. Each polish step takes the TRUE gradient g
/// at the current point, the surrogate Hessian H there (central differences
/// of the GP mean gradient, no oracle cost), solves the stationary-point
/// condition of the quadratic model, d = -H^+ g, on the complement of the
/// numerically null (rigid-body) space, caps the step at @p max_move per
/// component, and spends ONE oracle call at x + d. The step is accepted when
/// the true force decreased; otherwise it is halved once. The new row joins
/// the session so the surrogate sharpens with every call. Stops when
/// ||g||_inf <= @p force_tol, when a halved step still fails, or after
/// @p max_steps accepted steps. Returns the last accepted point.
/// First-order-saddle certificate for a converged climbing image.
///
/// A climbing image is a fixed point of the CI-NEB force at ANY stationary
/// point of the true PES; the band certificate bounds the perpendicular force
/// but not the index, so a second-order saddle passes as converged (Baker
/// 24_h2cnh: index 2, 97 meV above the index-1 saddle 0.14 A away). The
/// certificate tridiagonalises the true-PES Hessian on the rigid-body
/// complement by Lanczos over oracle Hessian-vector products (central
/// differences, two calls each), started from the surrogate's lowest mode.
/// A curvature measured along a wrong direction proves nothing (the
/// surrogate's second eigenvector on 24_h2cnh had c2 = +2.6 while the true
/// second eigenvalue is -4.3), and no Krylov space short of the whole
/// subspace can bound lambda_2 from below, so the tridiagonalisation runs
/// to exhaustion: 3N minus the rigid modes products, after which the two
/// lowest Ritz values are the eigenvalues of the projected Hessian up to
/// the difference error. Index 1 then means c1 < 0 <= c2. The probes join
/// the training set. When the index test fails,
/// ~displaced_positions~ holds the climbing image moved along the offending
/// mode by ~max_move~ toward the lower surrogate energy, so a warm-started
/// band leaves the higher-index stationary point.
struct ClimbingImageIndexCertificate {
    bool evaluated = false;  ///< the surrogate Hessian was available
    std::string reason;      ///< why it could not be evaluated
    bool certified = false;  ///< c1 < 0 and c2 >= 0 on the oracle
    double surrogate_lambda1 = 0.0;
    double surrogate_lambda2 = 0.0;
    double oracle_curvature1 = 0.0;
    double oracle_curvature2 = 0.0;
    /// Lanczos residuals of the two lowest Ritz pairs (last off-diagonal
    /// element times the eigenvector's last component), times the probe
    /// step: zero once the subspace is exhausted.
    double residual1 = 0.0;
    double residual2 = 0.0;
    int rounds = 0;         ///< Hessian-vector products taken
    bool verified = false;  ///< the non-rigid subspace was exhausted
    int oracle_calls = 0;
    Eigen::VectorXd mode1;
    Eigen::VectorXd mode2;
    Eigen::VectorXd displaced_positions;  ///< non-empty when not certified
};

[[nodiscard]] ClimbingImageIndexCertificate certifyClimbingImageIndex(
    const NEBOracle& oracle, ActiveLearningSession& session,
    const Eigen::VectorXd& x_ci, double e_ci, const Eigen::VectorXd& g_ci,
    double hessian_fd_step, double max_move, double force_tol);

/// Whole-band resolution check on the surrogate: the climbing image must
/// be at least as high as each segment midpoint's energy mean plus two
/// posterior standard deviations above the likelihood noise floor.
/// The measured certificate samples gaps whose upper bound exceeds the CI.
/// A band whose polyline crosses a higher
/// ridge between two images (02_hcch: images 2.2 eV apart straddling the
/// 0.21 eV ridge while the climbing image sat on a 0.107 eV plateau
/// saddle) fails here although its climbing-image neighbours pass the
/// chord-leak certificate. Costs one surrogate evaluation per segment.
struct BandMidpointCertificate {
    bool evaluated = false;
    bool holds = false;
    int worst_segment = -1;   ///< segment with the highest energy upper bound
    double excess = 0.0;      ///< mean E_mid - E_ci for that segment (eV)
    double raw_excess = 0.0;  ///< the same segment's chord midpoint, unrelaxed
    Eigen::VectorXd worst_position;  ///< the relaxed midpoint of worst_segment
    double worst_variance =
        std::numeric_limits<double>::quiet_NaN();  ///< posterior variance there
    int measurements = 0;  ///< oracle rows bought by the measured variant
    bool true_ridge =
        false;  ///< refused after a measured midpoint above the CI
    /// Per segment: relaxed excess, raw chord excess, relaxed position and
    /// its posterior variance (NaN / empty where the segment was skipped).
    std::vector<double> segment_excess;
    std::vector<double> segment_raw_excess;
    std::vector<double> segment_variance;
    std::vector<Eigen::VectorXd> segment_position;
};

/// The chord midpoint of every segment is relaxed on the surrogate in the
/// hyperplane perpendicular to the chord (no oracle call) until its in-plane
/// force is below force_tol, and that valley-floor energy upper bound must
/// not exceed the climbing image. force_tol <= 0 checks raw chord midpoints.
[[nodiscard]] BandMidpointCertificate certifyBandMidpoints(
    ActiveLearningSession& session, const NEBPath& path, double force_tol);

/// The surrogate certificate, with a refused midpoint measured before it
/// is believed: a refusal rests on the surrogate at a point no row has
/// sampled (16_h2po4_anion: chord midpoints of a proton-transfer band
/// sit where the ZBL prior mean rises 0.13 to 0.56 eV above the climbing
/// image, and each refusal bought a refinement pass of 100+ rows). One
/// oracle row at the relaxed midpoint either corrects the surrogate, and
/// the certificate is re-run, or confirms a ridge above the climbing image
/// (true_ridge), which is the refusal the refinement is for. A hump the
/// relaxation slid off into an unsampled valley is verified the same way
/// (17_claisen: the chord between two images crossed 1.16 eV, the relaxed
/// midpoint sat in a surrogate valley no row had seen, and the band kept a
/// 0.28 eV conformational saddle for the 1.3 eV rearrangement). At most
/// max_measurements rows; oracle_calls counts them when non-null.
[[nodiscard]] BandMidpointCertificate certifyBandMidpointsMeasured(
    ActiveLearningSession& session, const NEBPath& path, double force_tol,
    NEBOracle& oracle, int max_measurements, int* oracle_calls);

[[nodiscard]] SaddlePolishResult polishSaddleOnSurrogate(
    const NEBOracle& oracle, ActiveLearningSession& session,
    const Eigen::VectorXd& x0, double e0, const Eigen::VectorXd& g0,
    double force_tol, int max_steps, double max_move, double hessian_fd_step);

}  // namespace neb
}  // namespace gpr
