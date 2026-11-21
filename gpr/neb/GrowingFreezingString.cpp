// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file GrowingFreezingString.cpp
 * @brief GP growing and freezing string.
 *
 * The endpoints are measured and the GP is fit, then each linearly
 * interpolated image is purchased only when it lies inside the trust ball
 * and inside the element-pair contact domain GP-OIE already uses. A later
 * node step that leaves that domain, or whose true energy rises past the
 * posterior upper confidence bound, is not stored. A search that stores no
 * interior image, or that ends unconverged after such a decline, stops
 * with GPNEBStopReason::Refused and a diagnostic. It does not fall back to
 * the fixed band. A node is frozen only when its
 * true perpendicular force is under the search tolerance and it has left
 * the straight chord. The highest node that is also a local maximum climbs,
 * and is then handed to the surrogate-Hessian polish. No second GP, trust
 * radius, or contact floor is constructed.
 */

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

#include "GPNEB.h"
#include "SaddlePolish.h"
#include "gpr/auxiliary/MinImage.h"
#include "gpr/ml/TrustRadius.h"
#include "gpr/optimization/LBFGS.h"

namespace gpr {
namespace neb {
namespace {

struct StringNode {
    Eigen::VectorXd positions;
    /// The straight-chord interpolant this node was seeded on.
    Eigen::VectorXd chord;
    /// The previous accepted point, for a Barzilai-Borwein step length.
    Eigen::VectorXd previous_positions;
    Eigen::VectorXd previous_gradient;
    double energy = 0.0;
    Eigen::VectorXd gradient;
    double variance = std::numeric_limits<double>::infinity();
    double gp_energy = std::numeric_limits<double>::quiet_NaN();
    double perp_force = std::numeric_limits<double>::infinity();
    bool evaluated = false;
};

struct SurrogateView {
    double energy = 0.0;
    Eigen::VectorXd gradient;
    ObservationVariance variance;
};

struct StringRun {
    NEBOracle& oracle;
    const GPNEBConfig& config;
    ActiveLearningSession& session;
    GPNEBResult& result;
    bool cold_start = true;
    bool hit_wall = false;
    std::vector<StringNode> nodes;
    int left = 0;
    int right = 1;
    bool left_waiting = false;
    bool right_waiting = false;
    int interior_budget = 0;
    double spacing = 0.0;
    /// The contact domain GP-OIE builds for an acquisition.
    gpr::geometry::ElementPairContactFloor contact;
    bool refused = false;
    int contact_declines = 0;
    int energy_declines = 0;
};

[[noreturn]] void stringError(const std::string& message)
{
    throw std::runtime_error("GP growing/freezing string: " + message);
}

void requireSetup(const GPNEBConfig& config, ActiveLearningSession* session)
{
    const bool have_setup =
        static_cast<bool>(config.gp_setup) ||
        (session != nullptr && static_cast<bool>(session->gp_setup));
    if (!have_setup) {
        throw std::invalid_argument(
            "GP growing/freezing string requires gp_setup");
    }
    if (config.string_opt_steps < 1) {
        throw std::invalid_argument(
            "GP growing/freezing string requires string_opt_steps >= 1");
    }
    if (!(config.string_coordinate_bound > 0.0) ||
        !std::isfinite(config.string_coordinate_bound)) {
        throw std::invalid_argument(
            "GP growing/freezing string requires a positive "
            "string_coordinate_bound");
    }
    if (config.string_refine_steps < 0) {
        throw std::invalid_argument(
            "GP growing/freezing string requires string_refine_steps >= 0");
    }
    if (!(config.conv_tol > 0.0) || !std::isfinite(config.conv_tol)) {
        throw std::invalid_argument(
            "GP growing/freezing string requires a positive conv_tol");
    }
    if (!(config.inner_conv_tol > 0.0) ||
        !std::isfinite(config.inner_conv_tol)) {
        throw std::invalid_argument(
            "GP growing/freezing string requires a positive inner_conv_tol");
    }
    if (config.max_outer_iter < 0) {
        throw std::invalid_argument(
            "GP growing/freezing string requires max_outer_iter >= 0");
    }
    if (!std::isfinite(config.ucb_kappa) || config.ucb_kappa < 0.0) {
        throw std::invalid_argument(
            "GP growing/freezing string requires a non-negative ucb_kappa");
    }
    if (!(config.lbfgs_inverse_curvature > 0.0) ||
        !std::isfinite(config.lbfgs_inverse_curvature)) {
        throw std::invalid_argument(
            "GP growing/freezing string requires a positive "
            "lbfgs_inverse_curvature");
    }
}

void bootstrap(ActiveLearningSession& session, const GPNEBConfig& config)
{
    if (!session.gp_setup) session.gp_setup = config.gp_setup;
    session.setLikelihoodNoiseFloorRms(detail::oracleEnergyNoiseRmsPtr(config));
    session.setResolutionDedup(config.use_resolution_dedup);
    session.setEvidenceRefitTrigger(config.evidence_refit_trigger);
    if (config.refit_training_revisions > 0) {
        session.setRefitTrainingRevisions(
            static_cast<std::uint64_t>(config.refit_training_revisions));
    }
    session.initialise();
    session.refreshLikelihoodNoiseFloor();
    applyConfigToGP(config, session.gp);
    session.atoms_config.pair_cutoff = session.gp.getAtomsConfig().pair_cutoff;
    session.atoms_config.pair_cutoff_width =
        session.gp.getAtomsConfig().pair_cutoff_width;
    if (gpr::geometry::copyMicLattice(session.atoms_config.cell,
                                      config.cell.data())) {
        session.gp.updateConfiguration(session.atoms_config);
    }
}

void configurePath(NEBPath& path, const GPNEBConfig& config)
{
    path.setMolecularRigidMotion(config.remove_molecular_rigid_motion);
    path.setPeriodicCell(config.cell);
    if (!config.moving_atoms.empty()) path.setMovingAtoms(config.moving_atoms);
    path.setConvergenceForceNorm(config.convergence_force_norm);
}

int atomCount(const GPNEBConfig& config, Eigen::Index dof)
{
    if (config.n_atoms > 0) return config.n_atoms;
    return static_cast<int>(std::max<Eigen::Index>(dof / 3, 1));
}

SurrogateView predictAt(ActiveLearningSession& session,
                        const Eigen::VectorXd& x)
{
    gpr::Observation mean;
    mean.R.resize(1, x.size());
    mean.R.row(0) = x.transpose();
    session.gp.calculatePotentialDispatched(mean);
    if (mean.E.size() == 0 || mean.G.cols() != x.size() ||
        !std::isfinite(mean.E(0, 0)) || !mean.G.row(0).allFinite()) {
        stringError("the surrogate returned no finite gradient");
    }
    gpr::Observation variance;
    variance.R = mean.R;
    session.gp.calculateVarianceDispatched(variance);
    SurrogateView view;
    view.energy = mean.E(0, 0);
    view.gradient = mean.G.row(0);
    view.variance = detail::jointObservationVariance(variance);
    if (view.variance.gradient.size() != x.size() ||
        !view.variance.gradient.allFinite() ||
        !std::isfinite(view.variance.energy)) {
        stringError("the surrogate returned no finite gradient variance");
    }
    return view;
}

void rememberFit(StringRun& run)
{
    if (!run.session.refitGPIfTrainingChanged(run.cold_start)) return;
    ++run.result.hyperparameter_refits;
    run.cold_start = false;
}

std::pair<double, Eigen::VectorXd> evaluateOracle(StringRun& run,
                                                  const Eigen::VectorXd& x,
                                                  int image_index)
{
    if (gpr::collectiveWallClockLimitReached(run.config.wall_clock_limit)) {
        throw gpr::WallClockLimitReached{};
    }
    if (run.config.oracle_evaluation_context) {
        NEBOracleEvaluationContext context;
        context.image_index = image_index;
        run.config.oracle_evaluation_context(context);
    }
    std::pair<double, Eigen::VectorXd> sample;
    if (run.config.batch_oracle) {
        const std::vector<std::pair<double, Eigen::VectorXd>> batch =
            run.config.batch_oracle(std::vector<Eigen::VectorXd>{x});
        if (batch.size() != 1) {
            stringError(
                "the batch oracle did not return the one requested row");
        }
        sample = batch.front();
    } else {
        sample = run.oracle(x);
    }
    if (!std::isfinite(sample.first) || sample.second.size() != x.size() ||
        !sample.second.allFinite()) {
        stringError("the oracle returned a non-finite energy or gradient");
    }
    return sample;
}

void storeObservation(StringRun& run, const Eigen::VectorXd& x, double energy,
                      const Eigen::VectorXd& gradient)
{
    const long rejected = run.session.resolutionDedupRejected();
    run.session.appendObservation(x, energy, gradient);
    if (run.session.resolutionDedupRejected() != rejected) {
        stringError(
            "the measured node is inside the observation resolution floor "
            "and was not stored");
    }
}

NEBPath tangentPath(const StringRun& run, const Eigen::VectorXd& left,
                    double left_energy, const Eigen::VectorXd& mid,
                    double mid_energy, const Eigen::VectorXd& right,
                    double right_energy)
{
    Eigen::MatrixXd rows(3, mid.size());
    rows.row(0) = left.transpose();
    rows.row(1) = mid.transpose();
    rows.row(2) = right.transpose();
    NEBPath path(rows, run.config.spring_constant);
    configurePath(path, run.config);
    path.image(0).energy = left_energy;
    path.image(1).energy = mid_energy;
    path.image(2).energy = right_energy;
    path.image(0).evaluated = true;
    path.image(1).evaluated = true;
    path.image(2).evaluated = true;
    return path;
}

Eigen::VectorXd unitTangent(const NEBPath& path)
{
    const Eigen::VectorXd tau = path.tangentAt(1);
    if (!(tau.norm() > 1e-12) || !tau.allFinite()) {
        stringError("the path tangent is degenerate");
    }
    return tau.normalized();
}

Eigen::VectorXd perpendicular(const NEBPath& path, const Eigen::VectorXd& tau,
                              const Eigen::VectorXd& gradient)
{
    Eigen::VectorXd perp = gradient - gradient.dot(tau) * tau;
    path.projectPhysicalVector(path.image(1).positions, perp);
    path.maskFixedForce(perp);
    return perp;
}

double perpendicularForce(const StringRun& run, const StringNode& left,
                          const StringNode& mid, const StringNode& right,
                          const Eigen::VectorXd& gradient)
{
    const NEBPath path =
        tangentPath(run, left.positions, left.energy, mid.positions, mid.energy,
                    right.positions, right.energy);
    return path.forceMagnitude(
        perpendicular(path, unitTangent(path), gradient));
}

void refreshTrust(const StringRun& run, gpr::TrustRadius& trust)
{
    trust.setAtomsConfiguration(run.session.atoms_config);
    trust.setDistanceMetric(run.config.trust_metric);
    if (run.session.training_obs.R.rows() > 0) {
        trust.setTrainingData(run.session.training_obs.R);
    }
}

double trustRadius(const StringRun& run)
{
    return gpOieTrustThreshold(
        run.config, static_cast<int>(run.session.training_obs.R.rows()),
        atomCount(run.config, run.nodes.front().positions.size()));
}

bool admitsObservation(const StringRun& run, const Eigen::VectorXd& x)
{
    return x.allFinite() && !run.session.withinTrainingResolution(x);
}

// d = l/2 * sqrt(noise/magn). A two-point fit of two equal energies
// collapses magn and drives d above the length scale. That blow-up is
// not a duplicate test. A floor inside the length scale still declines
// a repeat. The chord length is not part of the comparison: GP-NEB's
// own floor is unchanged.
bool resolutionFloorSeparates(const StringRun& run)
{
    const double floor = run.session.observationResolutionFloor();
    if (!(floor > 0.0)) return false;
    const auto& length =
        run.session.gp.getSexpAtCovarianceFunction().getLengthScaleRef();
    if (length.size() == 0) return false;
    const double l_min = length.minCoeff();
    if (!std::isfinite(l_min) || !(l_min > 0.0)) return false;
    return floor <= l_min;
}

/// Distance off the straight line through the two endpoints. A node that
/// has only slid along the interpolant is still on that chord.
bool onEndpointChord(const StringRun& run, const Eigen::VectorXd& x)
{
    if (run.nodes.size() < 2 ||
        x.size() != run.nodes.front().positions.size()) {
        return false;
    }
    const Eigen::VectorXd chord =
        run.nodes.back().positions - run.nodes.front().positions;
    const double denom = chord.squaredNorm();
    if (!(denom > 0.0) || !x.allFinite()) return false;
    const Eigen::VectorXd offset = x - run.nodes.front().positions;
    const Eigen::VectorXd residual =
        offset - (chord.dot(offset) / denom) * chord;
    // A numerical slide along the interpolant is still the chord. A
    // perpendicular step at the coordinate bound is not.
    return residual.norm() <= 1e-4;
}

/// Frozen only after a true perpendicular force under the tolerance, and
/// only once the node has left the straight chord. A quiet chord is not a
/// converged node: the force test on a collapsed mean used to accept the
/// interpolant.
bool mayFreeze(const StringRun& run, const StringNode& node)
{
    if (!node.evaluated || !std::isfinite(node.perp_force) ||
        !(node.perp_force <= run.config.conv_tol) ||
        onEndpointChord(run, node.positions)) {
        return false;
    }
    const auto* base = run.nodes.data();
    const int index = static_cast<int>(&node - base);
    if (index <= 0 || index + 1 >= static_cast<int>(run.nodes.size())) {
        return true;
    }
    bool highest = true;
    for (int i = 1; i + 1 < static_cast<int>(run.nodes.size()); ++i) {
        const StringNode& other = run.nodes[static_cast<std::size_t>(i)];
        if (other.evaluated && other.energy > node.energy) highest = false;
    }
    if (!highest) return true;
    if (node.gradient.size() != node.positions.size()) return false;
    // The climbing image is not frozen on the perpendicular force alone.
    // Certification uses the full true force at that node.
    double max_atom = 0.0;
    for (Eigen::Index atom = 0; atom + 2 < node.gradient.size(); atom += 3) {
        max_atom = std::max(max_atom, node.gradient.segment<3>(atom).norm());
    }
    if (node.gradient.size() % 3 != 0) max_atom = node.gradient.norm();
    return max_atom <= run.config.conv_tol;
}

bool storedRow(const StringRun& run, const Eigen::VectorXd& x)
{
    if (!x.allFinite()) return true;
    if (detail::findPositionRow(run.session.training_obs, x) >= 0) return true;
    if (!resolutionFloorSeparates(run)) return false;
    return !admitsObservation(run, x);
}

bool insideTrust(const StringRun& run, const Eigen::VectorXd& x)
{
    gpr::TrustRadius trust;
    refreshTrust(run, trust);
    return trust.isWithinTrust(x, trustRadius(run));
}

std::vector<int> domainAtomicNumbers(const StringRun& run)
{
    const int n = atomCount(run.config, run.nodes.front().positions.size());
    if (static_cast<int>(run.config.atomic_numbers.size()) == n) {
        return run.config.atomic_numbers;
    }
    const auto& numbers = run.session.atoms_config.atomicNrs;
    if (numbers.size() != n) return {};
    std::vector<int> z(static_cast<std::size_t>(n));
    for (int atom = 0; atom < n; ++atom) {
        z[static_cast<std::size_t>(atom)] = static_cast<int>(numbers(0, atom));
    }
    return z;
}

/// The floor gpNEB builds before it will evaluate an acquisition: the
/// trust-ratio times the shortest endpoint pair, raised to the ZBL
/// repulsion onset, and lowered only for a pair the endpoints themselves
/// already sit inside.
void armContactFloor(StringRun& run)
{
    const std::vector<int> z = domainAtomicNumbers(run);
    const double ratio = run.config.trust_ratio_at_limit;
    if (z.size() < 2 || !(ratio > 0.0) || !(ratio < 1.0)) return;
    const double shortest =
        std::min(gpr::geometry::minimumPairDistance(run.nodes.front().positions,
                                                    run.config.cell),
                 gpr::geometry::minimumPairDistance(run.nodes.back().positions,
                                                    run.config.cell));
    if (!(shortest > 0.0) || !std::isfinite(shortest)) return;
    gpr::geometry::ElementPairContactFloor floor(ratio * shortest, z);
    floor.calibrateToGeometries(
        {run.nodes.front().positions, run.nodes.back().positions},
        run.config.cell);
    run.contact = std::move(floor);
}

/// Pull a proposal onto the trust ball and the contact domain. The anchor
/// is returned when no admissible point lies on the segment.
Eigen::VectorXd boundStep(const StringRun& run, const Eigen::VectorXd& anchor,
                          Eigen::VectorXd trial)
{
    if (!trial.allFinite() || trial.size() != anchor.size()) return anchor;
    if (!insideTrust(run, trial)) {
        gpr::TrustRadius trust;
        refreshTrust(run, trust);
        Eigen::VectorXd projected(trial.size());
        if (!trust.projectLineToTrustBoundary(anchor, trial, trustRadius(run),
                                              projected) ||
            !projected.allFinite()) {
            return anchor;
        }
        trial = projected;
    }
    if (run.contact.active() && run.contact.violated(trial, run.config.cell)) {
        trial = run.contact.limitStep(anchor, trial, run.config.cell);
    }
    if (!trial.allFinite() ||
        (run.contact.active() &&
         run.contact.violated(trial, run.config.cell)) ||
        !insideTrust(run, trial)) {
        return anchor;
    }
    return trial;
}

/// True when the measured energy lies above the posterior upper confidence
/// bound. The band is ucb_kappa times the larger of the predictive standard
/// deviation and the square root of the signal variance, plus the range of
/// energies already stored, and it sits on the higher of the prediction and
/// those energies. A fit whose amplitude has collapsed cannot state the
/// band: the resolution floor already says so, and the contact domain is
/// the bound until a later fit can.
bool energyRisesPastBound(StringRun& run, const Eigen::VectorXd& trial,
                          double true_energy)
{
    if (!std::isfinite(true_energy)) return true;
    if (run.cold_start || !resolutionFloorSeparates(run)) return false;
    SurrogateView view;
    try {
        view = predictAt(run.session, trial);
    } catch (const std::runtime_error&) {
        return false;
    }
    const double sigma = std::sqrt(std::max(0.0, view.variance.energy));
    const double magn =
        run.session.gp.getSexpAtCovarianceFunction().getMagnSigma2();
    const double scale =
        std::sqrt(std::max(0.0, std::isfinite(magn) ? magn : 0.0));
    double lowest = std::numeric_limits<double>::infinity();
    double highest = -std::numeric_limits<double>::infinity();
    for (const StringNode& node: run.nodes) {
        if (!node.evaluated || !std::isfinite(node.energy)) continue;
        lowest = std::min(lowest, node.energy);
        highest = std::max(highest, node.energy);
    }
    // The stored range is the energy scale the data already support. The
    // posterior band sits on top of it, so a step inside that scale is
    // kept and a step far above every observation is not.
    const double span = std::isfinite(highest) && std::isfinite(lowest)
                            ? highest - lowest
                            : 0.0;
    const double band =
        run.config.ucb_kappa * std::max(sigma, scale) + std::max(span, 0.0);
    const double reference = std::max(view.energy, highest);
    if (!std::isfinite(reference) || !std::isfinite(band)) return false;
    return true_energy > reference + band;
}

void clipStep(const GPNEBConfig& config, Eigen::VectorXd& step)
{
    const double bound = config.string_coordinate_bound;
    for (Eigen::Index i = 0; i < step.size(); ++i) {
        step(i) = std::clamp(step(i), -bound, bound);
    }
    if (!(config.lbfgs_max_move > 0.0)) return;
    double largest = 0.0;
    for (Eigen::Index atom = 0; atom + 2 < step.size(); atom += 3) {
        largest = std::max(largest, step.segment(atom, 3).norm());
    }
    if (largest > config.lbfgs_max_move) {
        step *= config.lbfgs_max_move / largest;
    }
}

Eigen::VectorXd relaxOnMean(StringRun& run, const Eigen::VectorXd& start,
                            int left, int right)
{
    gpr::TrustRadius trust;
    refreshTrust(run, trust);
    const double radius = trustRadius(run);
    Eigen::VectorXd x = start;
    if (trust.isWithinTrust(start, radius)) {
        // The anchor is a measured row. A proposal that leaves the ball
        // is pulled back to its boundary below.
    } else if (!start.allFinite()) {
        stringError("the frontier guess is not finite");
    }
    std::deque<Eigen::VectorXd> s_hist;
    std::deque<Eigen::VectorXd> y_hist;
    std::deque<double> rho_hist;
    double h0 = run.config.lbfgs_inverse_curvature;
    const int memory = std::max(1, run.config.lbfgs_memory);
    for (int step = 0; step < run.config.string_opt_steps; ++step) {
        const SurrogateView view = predictAt(run.session, x);
        const NEBPath path = tangentPath(
            run, run.nodes[static_cast<std::size_t>(left)].positions,
            run.nodes[static_cast<std::size_t>(left)].energy, x, view.energy,
            run.nodes[static_cast<std::size_t>(right)].positions,
            run.nodes[static_cast<std::size_t>(right)].energy);
        const Eigen::VectorXd tau = unitTangent(path);
        const Eigen::VectorXd g_perp = perpendicular(path, tau, view.gradient);
        const double force = path.forceMagnitude(g_perp);
        const double sigma = perpendicularSigma(view.variance.gradient, tau);
        if (force + run.config.ucb_kappa * sigma < run.config.inner_conv_tol) {
            break;
        }
        const Eigen::VectorXd downhill = -g_perp;
        const Eigen::VectorXd z = gpr::optim::twoLoopRecursion(
            s_hist, y_hist, rho_hist, downhill, h0);
        Eigen::VectorXd displacement = -z;
        displacement -= displacement.dot(tau) * tau;
        path.projectPhysicalVector(x, displacement);
        path.maskFixedForce(displacement);
        clipStep(run.config, displacement);
        if (!displacement.allFinite() || !(displacement.norm() > 0.0)) break;
        Eigen::VectorXd trial = x + displacement;
        if (!trust.isWithinTrust(trial, radius)) {
            Eigen::VectorXd projected(trial.size());
            if (!trust.projectLineToTrustBoundary(x, trial, radius,
                                                  projected) ||
                !projected.allFinite() || !((projected - x).norm() > 0.0)) {
                break;
            }
            trial = projected;
        }
        // The session drops a row inside its resolution floor. Accepting
        // that trial would purchase a geometry that never enters the GP.
        if (!admitsObservation(run, trial)) break;
        const Eigen::VectorXd accepted = trial - x;
        const SurrogateView next = predictAt(run.session, trial);
        const NEBPath next_path = tangentPath(
            run, run.nodes[static_cast<std::size_t>(left)].positions,
            run.nodes[static_cast<std::size_t>(left)].energy, trial,
            next.energy, run.nodes[static_cast<std::size_t>(right)].positions,
            run.nodes[static_cast<std::size_t>(right)].energy);
        const Eigen::VectorXd next_tau = unitTangent(next_path);
        const Eigen::VectorXd next_force =
            -perpendicular(next_path, next_tau, next.gradient);
        const Eigen::VectorXd y = downhill - next_force;
        const double ys = accepted.dot(y);
        if (ys > 0.0 && std::isfinite(ys)) {
            s_hist.push_back(accepted);
            y_hist.push_back(y);
            rho_hist.push_back(1.0 / ys);
            if (static_cast<int>(s_hist.size()) > memory) {
                s_hist.pop_front();
                y_hist.pop_front();
                rho_hist.pop_front();
            }
            h0 = gpr::optim::barzilaiBorweinInverseScale(
                s_hist.back(), y_hist.back(),
                run.config.lbfgs_inverse_curvature);
        }
        x = trial;
    }
    return x;
}

void measureNode(StringRun& run, StringNode& node, int image_index, int left,
                 int right,
                 const std::pair<double, Eigen::VectorXd>* known = nullptr)
{
    const bool separate = resolutionFloorSeparates(run);
    struct RestoreDedup {
        ActiveLearningSession& session;
        bool enabled = false;
        bool active = false;
        ~RestoreDedup()
        {
            if (active) session.setResolutionDedup(enabled);
        }
    } restore{run.session, run.config.use_resolution_dedup, false};
    if (!separate) {
        run.session.setResolutionDedup(false);
        restore.active = true;
    }
    const auto measured =
        known != nullptr ? *known
                         : evaluateOracle(run, node.positions, image_index);
    const auto& sample = measured;
    storeObservation(run, node.positions, sample.first, sample.second);
    if (!separate)
        run.session.setResolutionDedup(run.config.use_resolution_dedup);
    restore.active = false;
    rememberFit(run);
    const SurrogateView view = predictAt(run.session, node.positions);
    node.energy = sample.first;
    node.gradient = sample.second;
    node.variance = view.variance.energy;
    node.gp_energy = view.energy;
    node.evaluated = true;
    node.perp_force = perpendicularForce(
        run, run.nodes[static_cast<std::size_t>(left)], node,
        run.nodes[static_cast<std::size_t>(right)], node.gradient);
    run.result.max_force_history.push_back(node.perp_force);
}

void refreshPerp(StringRun& run, int index)
{
    if (index <= 0 || index + 1 >= static_cast<int>(run.nodes.size())) return;
    StringNode& node = run.nodes[static_cast<std::size_t>(index)];
    if (!node.evaluated || node.gradient.size() != node.positions.size())
        return;
    node.perp_force = perpendicularForce(
        run, run.nodes[static_cast<std::size_t>(index - 1)], node,
        run.nodes[static_cast<std::size_t>(index + 1)], node.gradient);
}

/// True downhill direction perpendicular to the tangent. Empty when the
/// node has no finite gradient to follow.
Eigen::VectorXd downhillPerpendicular(StringRun& run, int index)
{
    const StringNode& node = run.nodes[static_cast<std::size_t>(index)];
    const StringNode& left = run.nodes[static_cast<std::size_t>(index - 1)];
    const StringNode& right = run.nodes[static_cast<std::size_t>(index + 1)];
    Eigen::VectorXd gradient = node.gradient;
    if (!node.evaluated || gradient.size() != node.positions.size()) {
        gradient = predictAt(run.session, node.positions).gradient;
    }
    const double mid_energy = node.evaluated ? node.energy : 0.0;
    const NEBPath path =
        tangentPath(run, left.positions, left.energy, node.positions,
                    mid_energy, right.positions, right.energy);
    const Eigen::VectorXd tau = unitTangent(path);
    const Eigen::VectorXd g_perp = perpendicular(path, tau, gradient);
    bool highest = node.evaluated && std::isfinite(node.energy);
    if (highest) {
        for (int i = 1; i + 1 < static_cast<int>(run.nodes.size()); ++i) {
            if (i == index) continue;
            const StringNode& other = run.nodes[static_cast<std::size_t>(i)];
            if (other.evaluated && other.energy > node.energy) {
                highest = false;
                break;
            }
        }
    }
    // Climb only at an interior local maximum. The highest image on a
    // chord that falls away from an endpoint is not a saddle, and the
    // climbing force would pin it against that endpoint.
    bool above_neighbors = highest;
    if (above_neighbors && left.evaluated && !(node.energy > left.energy)) {
        above_neighbors = false;
    }
    if (above_neighbors && right.evaluated && !(node.energy > right.energy)) {
        above_neighbors = false;
    }
    // The highest image on a falling chord is not a saddle. The
    // perpendicular part of the force can be small while the path still
    // slopes, and the certificate uses the full true force, so that node
    // descends along the true force instead of being held on the slope.
    if (highest && !above_neighbors) {
        Eigen::VectorXd descent = -gradient;
        path.projectPhysicalVector(node.positions, descent);
        path.maskFixedForce(descent);
        if (descent.norm() > 1e-8 && descent.allFinite()) return descent;
    }
    if (!above_neighbors) return -g_perp;
    return -g_perp + gradient.dot(tau) * tau;
}

/// A step off the straight chord. A loud node takes the coordinate
/// bound along the downhill direction. A node whose perpendicular force is
/// already under the tolerance takes a short step, enough to leave the
/// interpolant and short enough that a unit restoring force stays under
/// the tolerance.
Eigen::VectorXd perturbPerpendicular(StringRun& run, int index)
{
    StringNode& node = run.nodes[static_cast<std::size_t>(index)];
    const StringNode& left = run.nodes[static_cast<std::size_t>(index - 1)];
    const StringNode& right = run.nodes[static_cast<std::size_t>(index + 1)];
    const double mid_energy = node.evaluated ? node.energy : 0.0;
    const NEBPath path =
        tangentPath(run, left.positions, left.energy, node.positions,
                    mid_energy, right.positions, right.energy);
    const Eigen::VectorXd tau = unitTangent(path);
    Eigen::VectorXd step = downhillPerpendicular(run, index);
    if (!(step.norm() > 1e-8) || !step.allFinite()) {
        step = Eigen::VectorXd::Zero(tau.size());
        Eigen::Index axis = 0;
        tau.cwiseAbs().minCoeff(&axis);
        step(axis) = 1.0;
        step -= step.dot(tau) * tau;
    }
    if (!(step.norm() > 0.0) || !step.allFinite()) return node.positions;
    const double force = step.norm();
    step.normalize();
    double length = std::min(run.config.string_coordinate_bound, 0.05);
    if (node.evaluated && std::isfinite(node.perp_force) &&
        node.perp_force <= run.config.conv_tol) {
        length = std::min(run.config.string_coordinate_bound, 1e-3);
    } else if (node.previous_positions.size() == node.positions.size() &&
               node.previous_gradient.size() == node.gradient.size()) {
        Eigen::VectorXd disp = node.positions - node.previous_positions;
        Eigen::VectorXd gy = node.gradient - node.previous_gradient;
        disp -= disp.dot(tau) * tau;
        gy -= gy.dot(tau) * tau;
        const double ys = disp.dot(gy);
        if (ys > 1e-8 && disp.squaredNorm() > 0.0 && std::isfinite(ys)) {
            const double alpha = disp.squaredNorm() / ys;
            if (std::isfinite(alpha) && alpha > 0.0) {
                length = std::clamp(alpha * force, 1e-4,
                                    run.config.string_coordinate_bound);
            }
        }
    }
    step *= length;
    clipStep(run.config, step);
    Eigen::VectorXd trial = node.positions + step;
    if (!trial.allFinite()) return node.positions;
    if (!insideTrust(run, trial)) {
        gpr::TrustRadius trust;
        refreshTrust(run, trust);
        Eigen::VectorXd projected(trial.size());
        if (!trust.projectLineToTrustBoundary(node.positions, trial,
                                              trustRadius(run), projected) ||
            !projected.allFinite()) {
            return node.positions;
        }
        trial = projected;
    }
    return trial;
}

/// One true row at a point that is not already stored. A GP step that
/// repeats a stored row is replaced by the perpendicular step. Neither
/// attempt increments the iteration when both are already stored.
bool advanceNode(StringRun& run, int index)
{
    if (index <= 0 || index + 1 >= static_cast<int>(run.nodes.size())) {
        return false;
    }
    if (mayFreeze(run, run.nodes[static_cast<std::size_t>(index)])) {
        return false;
    }
    if (run.result.outer_iterations >= run.config.max_outer_iter) return false;
    StringNode& node = run.nodes[static_cast<std::size_t>(index)];
    // Past the freeze test, so the perpendicular force is still large,
    // the node is still on the chord, or this is the climbing image and
    // its full force is still above the tolerance.
    const bool loud = true;
    const Eigen::VectorXd downhill = downhillPerpendicular(run, index);
    const auto follows_force = [&](const Eigen::VectorXd& candidate) {
        if (!(downhill.norm() > 1e-8) || !candidate.allFinite()) return true;
        return (candidate - node.positions).dot(downhill) >
               1e-4 * downhill.norm();
    };
    Eigen::VectorXd moved =
        relaxOnMean(run, node.positions, index - 1, index + 1);
    if (loud) {
        const Eigen::VectorXd perp = perturbPerpendicular(run, index);
        const double gain_relax = (moved - node.positions).dot(downhill);
        const double gain_perp = (perp - node.positions).dot(downhill);
        // Keep the step that moves further along the true perpendicular
        // force. A short L-BFGS step was spending the budget without
        // leaving the chord.
        if (gain_perp > gain_relax) moved = perp;
    }
    const Eigen::VectorXd proposed = std::move(moved);
    moved = boundStep(run, node.positions, proposed);
    if ((moved - node.positions).squaredNorm() <= 1e-12) {
        if ((proposed - node.positions).squaredNorm() > 1e-12) {
            ++run.contact_declines;
        }
        return false;
    }
    if (storedRow(run, moved) ||
        (loud && (onEndpointChord(run, moved) || !follows_force(moved)))) {
        return false;
    }
    const auto sample = evaluateOracle(run, moved, index);
    if (energyRisesPastBound(run, moved, sample.first)) {
        ++run.energy_declines;
        ++run.result.oracle_calls_outer;
        return false;
    }
    node.previous_positions = node.positions;
    node.previous_gradient = node.gradient;
    node.positions = moved;
    measureNode(run, node, index, index - 1, index + 1, &sample);
    ++run.result.outer_iterations;
    ++run.result.oracle_calls_outer;
    return true;
}

void noteRefusal(StringRun& run)
{
    run.refused = true;
    run.result.converged = false;
    if (!run.result.stop_diagnostic.empty()) return;
    if (run.energy_declines > 0) {
        run.result.stop_diagnostic =
            "the true energy rose past the posterior bound";
        return;
    }
    if (run.contact_declines > 0) {
        run.result.stop_diagnostic =
            "no step stayed inside the trust ball and the contact domain";
        return;
    }
    run.result.stop_diagnostic = "the string made no admissible step";
}

void seedInterpolatedImages(StringRun& run)
{
    // The endpoint posterior is what judges the chord. A collapsed
    // amplitude does not separate and does not set that bound; the
    // contact domain still does.
    rememberFit(run);
    armContactFloor(run);
    NEBPath band(run.nodes.front().positions, run.nodes.back().positions,
                 run.interior_budget, run.config.spring_constant);
    configurePath(band, run.config);
    if (band.numImages() != run.interior_budget + 2) {
        stringError("the initial band does not have the requested images");
    }
    std::vector<StringNode> seeded;
    seeded.reserve(static_cast<std::size_t>(band.numImages()));
    run.nodes.front().chord = run.nodes.front().positions;
    seeded.push_back(run.nodes.front());
    bool stored_interior = false;
    for (int i = 1; i + 1 < band.numImages(); ++i) {
        const Eigen::VectorXd chord = band.image(i).positions;
        const Eigen::VectorXd trial =
            boundStep(run, seeded.back().positions, chord);
        if (storedRow(run, trial) ||
            (trial - seeded.back().positions).squaredNorm() <= 1e-12) {
            if ((chord - trial).squaredNorm() > 1e-12 ||
                (run.contact.active() &&
                 run.contact.violated(chord, run.config.cell))) {
                ++run.contact_declines;
            }
            continue;
        }
        const auto sample = evaluateOracle(run, trial, i);
        ++run.result.oracle_calls_initial;
        if (energyRisesPastBound(run, trial, sample.first)) {
            ++run.energy_declines;
            continue;
        }
        StringNode node;
        node.positions = trial;
        node.chord = chord;
        // A collapsed amplitude makes the floor wider than the length
        // scale. That is not a duplicate test, so the row is stored with
        // the screen off, as a later node step already does.
        const bool separate = resolutionFloorSeparates(run);
        if (!separate) run.session.setResolutionDedup(false);
        storeObservation(run, node.positions, sample.first, sample.second);
        if (!separate) {
            run.session.setResolutionDedup(run.config.use_resolution_dedup);
        }
        node.energy = sample.first;
        node.gradient = sample.second;
        node.evaluated = true;
        seeded.push_back(std::move(node));
        stored_interior = true;
    }
    run.nodes.back().chord = run.nodes.back().positions;
    seeded.push_back(run.nodes.back());
    run.nodes = std::move(seeded);
    if (!stored_interior && run.contact_declines == 0 &&
        run.energy_declines == 0) {
        stringError(
            "the interpolated images lie inside the observation resolution "
            "floor");
    }
    if (!stored_interior) noteRefusal(run);
    for (int i = 1; i + 1 < static_cast<int>(run.nodes.size()); ++i) {
        refreshPerp(run, i);
    }
    rememberFit(run);
}

int pickNextNode(StringRun& run, const std::vector<bool>& skip)
{
    const int n_int = static_cast<int>(run.nodes.size()) - 2;
    if (n_int < 1 || static_cast<int>(skip.size()) != n_int) return -1;
    std::mt19937 rng(run.config.seed);
    std::vector<Eigen::VectorXd> forces;
    std::vector<ObservationVariance> variances;
    std::vector<Eigen::VectorXd> tangents;
    std::vector<bool> evaluated;
    forces.reserve(static_cast<std::size_t>(n_int));
    variances.reserve(static_cast<std::size_t>(n_int));
    tangents.reserve(static_cast<std::size_t>(n_int));
    evaluated.reserve(static_cast<std::size_t>(n_int));
    for (int i = 1; i + 1 < static_cast<int>(run.nodes.size()); ++i) {
        const StringNode& node = run.nodes[static_cast<std::size_t>(i)];
        const StringNode& left = run.nodes[static_cast<std::size_t>(i - 1)];
        const StringNode& right = run.nodes[static_cast<std::size_t>(i + 1)];
        const double mid_energy = node.evaluated ? node.energy : 0.0;
        const NEBPath path =
            tangentPath(run, left.positions, left.energy, node.positions,
                        mid_energy, right.positions, right.energy);
        const Eigen::VectorXd tau = unitTangent(path);
        Eigen::VectorXd gradient = node.gradient;
        if (!node.evaluated || gradient.size() != node.positions.size()) {
            gradient = path.image(1).gradient.size() == node.positions.size()
                           ? path.image(1).gradient
                           : Eigen::VectorXd::Zero(node.positions.size());
        }
        forces.push_back(-perpendicular(path, tau, gradient));
        ObservationVariance variance;
        variance.energy = node.evaluated
                              ? node.variance
                              : std::numeric_limits<double>::infinity();
        variance.gradient = Eigen::VectorXd::Zero(node.positions.size());
        variances.push_back(std::move(variance));
        tangents.push_back(tau);
        evaluated.push_back(skip[static_cast<std::size_t>(i - 1)] ||
                            mayFreeze(run, node));
    }
    const int selected =
        selectNextImage(forces, variances, tangents, evaluated,
                        run.config.acquisition, run.config.ucb_kappa, &rng);
    if (selected < 0) return -1;
    return selected + 1;
}

/// Ask the per-image acquisition score for a node other than one whose
/// proposal was already stored, and purchase that node if it is new.
bool highestIsQuiet(const StringRun& run);

bool redirectNode(StringRun& run, int stuck)
{
    const int n_int = static_cast<int>(run.nodes.size()) - 2;
    std::vector<bool> skip(static_cast<std::size_t>(n_int), false);
    if (stuck > 0 && stuck <= n_int) {
        skip[static_cast<std::size_t>(stuck - 1)] = true;
    }
    for (int attempt = 0; attempt < n_int; ++attempt) {
        const int index = pickNextNode(run, skip);
        if (index < 0) return false;
        if (advanceNode(run, index)) return true;
        if (index > 0 && index <= n_int) {
            skip[static_cast<std::size_t>(index - 1)] = true;
        }
    }
    return false;
}

bool driveSeededString(StringRun& run)
{
    const int n = static_cast<int>(run.nodes.size());
    const bool growing = run.config.string_style == StringStyle::Growing;
    if (!growing) {
        // Each loud node takes a turn. Optimising the first node until it
        // is quiet would spend the whole budget before the highest node
        // had left the chord.
        bool moved = true;
        while (moved &&
               run.result.outer_iterations < run.config.max_outer_iter) {
            moved = false;
            for (int i = 1; i + 1 < n && run.result.outer_iterations <
                                             run.config.max_outer_iter;
                 ++i) {
                if (mayFreeze(run, run.nodes[static_cast<std::size_t>(i)])) {
                    continue;
                }
                if (advanceNode(run, i)) moved = true;
            }
        }
        return !run.refused;
    }
    int left = 1;
    int right = n - 2;
    while (run.result.outer_iterations < run.config.max_outer_iter &&
           left <= right) {
        const bool quiet_left =
            mayFreeze(run, run.nodes[static_cast<std::size_t>(left)]);
        const bool quiet_right =
            mayFreeze(run, run.nodes[static_cast<std::size_t>(right)]);
        if (quiet_left && quiet_right) {
            if (left + 1 < right) {
                ++left;
                --right;
                continue;
            }
            break;
        }
        bool moved = false;
        bool stuck_left = quiet_left;
        bool stuck_right = quiet_right || left == right;
        if (!quiet_left) {
            if (advanceNode(run, left))
                moved = true;
            else if (redirectNode(run, left))
                moved = true;
            else
                stuck_left = true;
        }
        if (!quiet_right && left != right &&
            run.result.outer_iterations < run.config.max_outer_iter) {
            if (advanceNode(run, right))
                moved = true;
            else if (redirectNode(run, right))
                moved = true;
            else
                stuck_right = true;
        }
        if (mayFreeze(run, run.nodes[static_cast<std::size_t>(left)]) &&
            left < right) {
            ++left;
        }
        if (mayFreeze(run, run.nodes[static_cast<std::size_t>(right)]) &&
            right > left) {
            --right;
        }
        if (!moved && stuck_left && stuck_right) break;
    }
    while (run.result.outer_iterations < run.config.max_outer_iter &&
           !highestIsQuiet(run) && !run.refused) {
        if (!redirectNode(run, -1)) break;
    }
    return !run.refused;
}

std::unique_ptr<NEBPath> publish(const StringRun& run)
{
    const Eigen::Index dof = run.nodes.front().positions.size();
    Eigen::MatrixXd rows(static_cast<Eigen::Index>(run.nodes.size()), dof);
    for (std::size_t i = 0; i < run.nodes.size(); ++i) {
        rows.row(static_cast<Eigen::Index>(i)) =
            run.nodes[i].positions.transpose();
    }
    auto path = std::make_unique<NEBPath>(rows, run.config.spring_constant);
    configurePath(*path, run.config);
    for (int i = 0; i < path->numImages(); ++i) {
        const StringNode& node = run.nodes[static_cast<std::size_t>(i)];
        path->image(i).energy = node.energy;
        path->image(i).gradient = node.gradient;
        path->image(i).evaluated = node.evaluated;
        path->image(i).posterior_variance = node.variance;
        path->image(i).is_endpoint = i == 0 || i + 1 == path->numImages();
    }
    const int highest = path->highestEnergyImageIndex();
    if (highest > 0 && highest + 1 < path->numImages()) {
        path->enableClimbingImage();
    }
    return path;
}

bool highestIsQuiet(const StringRun& run)
{
    int best = -1;
    double best_energy = -std::numeric_limits<double>::infinity();
    for (int i = 1; i + 1 < static_cast<int>(run.nodes.size()); ++i) {
        const StringNode& node = run.nodes[static_cast<std::size_t>(i)];
        const double energy = node.evaluated ? node.energy : node.gp_energy;
        if (!std::isfinite(energy) || !(energy > best_energy)) continue;
        best_energy = energy;
        best = i;
    }
    if (best < 0) return false;
    return mayFreeze(run, run.nodes[static_cast<std::size_t>(best)]);
}

bool polishHighest(StringRun& run)
{
    auto path = publish(run);
    const int highest = path->highestEnergyImageIndex();
    if (highest <= 0 || highest + 1 >= path->numImages()) return false;
    StringNode& node = run.nodes[static_cast<std::size_t>(highest)];
    if (!node.evaluated) return false;
    const SaddlePolishResult polish = polishSaddleOnSurrogate(
        run.oracle, run.session, node.positions, node.energy, node.gradient,
        run.config.conv_tol, run.config.string_refine_steps,
        run.config.lbfgs_max_move,
        gpr::optim::stencilStepOrDefault(run.config.ci_stencil_step));
    run.result.oracle_calls_outer += polish.oracle_calls;
    node.positions = polish.positions;
    node.energy = polish.energy;
    node.gradient = polish.gradient;
    node.evaluated = true;
    node.perp_force = perpendicularForce(
        run, run.nodes[static_cast<std::size_t>(highest - 1)], node,
        run.nodes[static_cast<std::size_t>(highest + 1)], node.gradient);
    return polish.converged;
}

void writeBarriers(StringRun& run)
{
    run.result.path = publish(run);
    const NEBPath& path = *run.result.path;
    const int highest = path.highestEnergyImageIndex();
    run.result.max_energy_image = std::max(highest, 0);
    if (highest <= 0 || highest + 1 >= path.numImages()) return;
    const double saddle = path.image(highest).energy;
    const double reactant = path.image(0).energy;
    const double product = path.image(path.numImages() - 1).energy;
    if (!std::isfinite(saddle) || !std::isfinite(reactant) ||
        !std::isfinite(product)) {
        return;
    }
    run.result.barrier_energy = saddle - reactant;
    run.result.reverse_barrier_energy = saddle - product;
    run.result.ci_barrier_energy = run.result.barrier_energy;
    run.result.ci_reverse_barrier_energy = run.result.reverse_barrier_energy;
    if (path.image(highest).evaluated &&
        path.image(highest).gradient.size() ==
            path.image(highest).positions.size()) {
        run.result.returned_true_force = path.saddleForce(highest);
    }
}

void finish(StringRun& run, bool joined, bool polished_quiet)
{
    run.result.oracle_calls = run.result.oracle_calls_endpoints +
                              run.result.oracle_calls_initial +
                              run.result.oracle_calls_outer;
    writeBarriers(run);
    const bool reported_force =
        std::isfinite(run.result.returned_true_force) &&
        run.result.returned_true_force <= run.config.conv_tol;
    const bool quiet = polished_quiet || (run.config.string_refine_steps == 0 &&
                                          highestIsQuiet(run));
    run.result.converged = joined && quiet && reported_force && !run.refused;
    if (run.hit_wall) {
        run.result.stop_reason = GPNEBStopReason::WallClockLimit;
        run.result.converged = false;
    } else if (run.result.converged) {
        run.result.stop_reason = GPNEBStopReason::Converged;
        run.result.convergence_status = GPNEBConvergenceStatus::ForceTolerance;
    } else if (run.refused || run.energy_declines > 0 ||
               run.contact_declines > 0) {
        // A stalled chain whose steps left the contact domain or the
        // posterior bound is a refusal. Polish already had its turn.
        if (!run.refused) noteRefusal(run);
        run.result.stop_reason = GPNEBStopReason::Refused;
        run.result.convergence_status = GPNEBConvergenceStatus::NotConverged;
        run.result.converged = false;
    } else {
        run.result.stop_reason = GPNEBStopReason::IterationBudget;
        run.result.convergence_status = GPNEBConvergenceStatus::NotConverged;
    }
}

}  // namespace

GPNEBResult gpGrowingFreezingString(NEBOracle& oracle,
                                    const Eigen::VectorXd& initial,
                                    const Eigen::VectorXd& final_state,
                                    int n_images, const GPNEBConfig& config,
                                    ActiveLearningSession* session)
{
    requireSetup(config, session);
    if (n_images < 1) {
        throw std::invalid_argument(
            "GP growing/freezing string requires at least one interior node");
    }
    if (initial.size() == 0 || initial.size() != final_state.size() ||
        !initial.allFinite() || !final_state.allFinite()) {
        throw std::invalid_argument(
            "GP growing/freezing string requires finite endpoints of one "
            "length");
    }
    const double end_to_end = (final_state - initial).norm();
    if (!(end_to_end > 0.0)) {
        throw std::invalid_argument(
            "GP growing/freezing string requires distinct endpoints");
    }

    std::unique_ptr<ActiveLearningSession> owned;
    if (session == nullptr) {
        owned = std::make_unique<ActiveLearningSession>();
        session = owned.get();
    }
    bootstrap(*session, config);

    GPNEBResult result;
    StringRun run{oracle,
                  config,
                  *session,
                  result,
                  true,
                  false,
                  {},
                  0,
                  1,
                  false,
                  false,
                  n_images,
                  end_to_end / static_cast<double>(n_images + 1)};
    run.nodes.resize(2);
    run.nodes[0].positions = initial;
    run.nodes[1].positions = final_state;

    try {
        const auto reactant = evaluateOracle(run, initial, 0);
        storeObservation(run, initial, reactant.first, reactant.second);
        const auto product =
            evaluateOracle(run, final_state, /*image_index=*/1);
        storeObservation(run, final_state, product.first, product.second);
        result.oracle_calls_endpoints = 2;
        run.nodes[0].energy = reactant.first;
        run.nodes[0].gradient = reactant.second;
        run.nodes[0].evaluated = true;
        run.nodes[1].energy = product.first;
        run.nodes[1].gradient = product.second;
        run.nodes[1].evaluated = true;

        seedInterpolatedImages(run);
        const SurrogateView left_view = predictAt(*session, initial);
        const SurrogateView right_view = predictAt(*session, final_state);
        run.nodes[0].variance = left_view.variance.energy;
        run.nodes.back().variance = right_view.variance.energy;

        const bool joined = driveSeededString(run);
        bool polished_quiet = false;
        if (joined && config.string_refine_steps > 0) {
            polished_quiet = polishHighest(run);
        }
        finish(run, joined, polished_quiet);
    } catch (const gpr::WallClockLimitReached&) {
        run.hit_wall = true;
        finish(run, false, false);
    }
    return result;
}

}  // namespace neb
}  // namespace gpr
