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

namespace detail {

/// Cartesian directions available to a saddle-polish Newton step.
/// Isolated, fully free molecules omit rigid translation and rotation;
/// periodic systems retain rotations, and fixed atoms contribute no step
/// coordinates. An uninitialized session leaves all supplied coordinates
/// available.
[[nodiscard]] Eigen::MatrixXd saddlePolishBasis(
    const Eigen::VectorXd& positions,
    const gpr::AtomsConfiguration& configuration);
/// Maximum per-atom norm of the true gradient in the allowed step space.
[[nodiscard]] double saddlePolishForceMagnitude(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& gradient,
    const gpr::AtomsConfiguration& configuration);

}  // namespace detail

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
    double initial_max_atom_force = 0.0;
    double final_max_atom_force = 0.0;
    /// Quadratic-model energy correction 1/2 g^T H^{-1} g at the final
    /// point (eV): the energy the remaining force still hides.
    double quadratic_correction = 0.0;
    bool converged = false;  ///< final_max_atom_force <= force_tol
};

/// First-order-saddle certificate for a converged climbing image.
///
/// Verify the true-PES Hessian index in the complete Cartesian complement
/// of rigid translations and rotations. Each basis direction requires two
/// oracle force evaluations; MPI assigns each evaluation to one rank and
/// shares the observations with every training set. The reduced symmetric
/// Hessian spans all non-rigid directions, including complements of invariant
/// Krylov subspaces. Its spectrum includes the finite-difference error.
/// The measured columns and the surrogate Hessian form the smoothed
/// spectrum of the dimer's index certificate (SmoothedCurvatureSpectrum.h):
/// the lowest curvature must be resolved negative and the second resolved
/// positive, each at its posterior spread. A coarse column whose refinement
/// can decide a sign is refined with two calls at half the step. A sign
/// within the irreducible resolution remains uncertified. A resolved
/// incorrect index supplies an escape mode.
struct ClimbingImageIndexCertificate {
    bool evaluated = false;  ///< the surrogate Hessian was available
    std::string reason;      ///< why evaluation or sign resolution failed
    bool certified = false;  ///< both required curvature signs are resolved
    double surrogate_lambda1 = 0.0;
    double surrogate_lambda2 = 0.0;
    double oracle_curvature1 = 0.0;
    double oracle_curvature2 = 0.0;
    /// The posterior spread of each curvature multiplied by the probe step,
    /// in force units; residual / step is the resolution in curvature units.
    double residual1 = 0.0;
    double residual2 = 0.0;
    /// The second curvature less its resolution when it is resolved positive.
    double positive_complement_lower_bound =
        -std::numeric_limits<double>::infinity();
    int rounds = 0;         ///< Hessian-vector products taken
    bool verified = false;  ///< the complete non-rigid subspace was evaluated
    int oracle_calls = 0;
    /// Samples owned by this process in the reported spectrum calculation.
    Eigen::Index local_spectrum_samples = 0;
    Eigen::VectorXd mode1;
    Eigen::VectorXd mode2;
    Eigen::VectorXd displaced_positions;  ///< non-empty for a resolved escape
    /// The force to converge the image to before the second curvature's
    /// sign at the stationary point is decidable (the cubic model along
    /// the mode); infinity when no polish is asked for.
    double polish_force_target = std::numeric_limits<double>::infinity();

    /// A downhill recovery bound applies only to a verified higher-index
    /// point. Escape from a minimum requires an uphill search.
    [[nodiscard]] double escapeEnergyCeiling(
        double refused_energy) const noexcept;
};

/// The stencil and the refinement pairs are oracle steps whose points are
/// shared out over the ranks; a rank's points go through @p batch_oracle
/// in one call when one is given (GPNEBConfig::batch_oracle and
/// GPNEBConfig::oracle_batch_chunk).
[[nodiscard]] ClimbingImageIndexCertificate certifyClimbingImageIndex(
    const NEBOracle& oracle, ActiveLearningSession& session,
    const Eigen::VectorXd& x_ci, double e_ci, const Eigen::VectorXd& g_ci,
    double hessian_fd_step, double max_move, double force_tol,
    const NEBBatchOracle* batch_oracle = nullptr, Eigen::Index batch_chunk = 0);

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
    /// The measured midpoint that lay above the climbing image, when one
    /// did: a true-surface point the band's discretisation missed.
    Eigen::VectorXd measured_position;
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

/// Newton polish driven by measured gradients and the surrogate Hessian.
/// Each step solves d = -H^+ g on the allowed coordinate subspace, keeping
/// fixed atoms immobile and removing only rigid motions that are symmetries of
/// the system. Cartesian components are capped at max_move. Acceptance and
/// convergence use the maximum per-atom norm of the true gradient projected
/// into the allowed step space.
/// A rejected trial is halved once; every measured row joins the session.
/// The result retains component infinity norms as additional diagnostics.
/// Termination occurs at force_tol, a failed halving, or max_steps accepted
/// steps. The returned gradient is measured at the returned positions.
[[nodiscard]] SaddlePolishResult polishSaddleOnSurrogate(
    const NEBOracle& oracle, ActiveLearningSession& session,
    const Eigen::VectorXd& x0, double e0, const Eigen::VectorXd& g0,
    double force_tol, int max_steps, double max_move, double hessian_fd_step);

}  // namespace neb
}  // namespace gpr
