// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file GrowingFreezingString.cpp
 * @brief GP growing and freezing string.
 *
 * The endpoints are measured and the GP is fit, then each linearly
 * interpolated image is purchased only when it lies inside the trust ball
 * and inside the element-pair contact domain GP-OIE already uses. A step
 * outside that domain is declined before it is stored. A step whose true
 * energy rises past the posterior upper confidence bound is stored as a
 * training row and does not become a node. A search that stores no
 * interior image, or that ends unconverged after such a decline, stops
 * with GPNEBStopReason::Refused and a diagnostic. It does not fall back to
 * the fixed band. A node is frozen only when its measured true perpendicular
 * force is under the search tolerance. The highest node that is also a local
 * maximum climbs, and is then handed to the surrogate-Hessian polish. No
 * second GP, trust radius, or contact floor is constructed.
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
    /// The previous accepted point, for a Barzilai-Borwein step length.
    Eigen::VectorXd previous_positions;
    Eigen::VectorXd previous_gradient;
    double energy = 0.0;
    Eigen::VectorXd gradient;
    double variance = std::numeric_limits<double>::infinity();
    Eigen::VectorXd gradient_variance;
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
    int interior_budget = 0;
    /// The contact domain GP-OIE builds for an acquisition.
    gpr::geometry::ElementPairContactFloor contact{};
    bool refused = false;
    int contact_declines = 0;
    int energy_declines = 0;
    std::mt19937 rng{};
    /// Moving atoms in the contact frame. Negative when the frame is only
    /// the moving coordinates.
    Eigen::Index contact_moving_count = -1;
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
    configureBandFrame(path, config);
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

void publishLiveOracleCount(StringRun& run)
{
    if (run.config.training_policy == nullptr) return;
    run.session.publishPolicyProgress(
        run.result.outer_iterations, run.result.oracle_calls_to_convergence(),
        run.result.hyperparameter_refits,
        static_cast<int>(run.session.training_obs.R.rows()));
}

enum class OracleBucket { Endpoint, Initial, Outer };

void noteOracleCall(StringRun& run, OracleBucket bucket)
{
    switch (bucket) {
        case OracleBucket::Endpoint:
            ++run.result.oracle_calls_endpoints;
            break;
        case OracleBucket::Initial:
            ++run.result.oracle_calls_initial;
            break;
        case OracleBucket::Outer:
            ++run.result.oracle_calls_outer;
            break;
    }
    publishLiveOracleCount(run);
}

/// Energy posterior at @p x, or NaN when the model has no posterior yet.
double energyPosteriorVariance(ActiveLearningSession& session,
                               const Eigen::VectorXd& x)
{
    if (session.training_obs.R.rows() == 0 || !session.gp.hasBeenOptimized()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    try {
        gpr::Observation probe;
        probe.R.resize(1, x.size());
        probe.R.row(0) = x.transpose();
        session.gp.calculateVarianceDispatched(probe);
        if (probe.E.size() == 0 || !std::isfinite(probe.E(0, 0))) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return std::abs(probe.E(0, 0));
    } catch (const std::exception&) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

std::pair<double, Eigen::VectorXd> evaluateOracle(StringRun& run,
                                                  const Eigen::VectorXd& x,
                                                  int image_index)
{
    if (gpr::collectiveWallClockLimitReached(run.config.wall_clock_limit)) {
        throw gpr::WallClockLimitReached{};
    }
    if (run.config.training_policy != nullptr) {
        const double variance = energyPosteriorVariance(run.session, x);
        if (run.session.gp.hasBeenOptimized() &&
            run.session.training_obs.R.rows() > 0 && !std::isfinite(variance)) {
            stringError("the surrogate returned no finite posterior variance");
        }
        policy::SearchState state;
        state.kind = run.config.training_search_kind;
        state.role = policy::OracleRole::Acquisition;
        state.engine_would_call_oracle = true;
        state.iteration = run.result.outer_iterations;
        state.oracle_calls = run.result.oracle_calls_to_convergence();
        state.posterior_variance = variance;
        state.training_size =
            static_cast<int>(run.session.training_obs.R.rows());
        state.hyperparameter_refits = run.result.hyperparameter_refits;
        state.image_index = image_index;
        state.n_coords = static_cast<int>(x.size());
        state.positions = x.data();
        state.gp = &run.session.gp;
        run.session.publishPolicyProgress(state.iteration, state.oracle_calls,
                                          state.hyperparameter_refits,
                                          state.training_size);
        if (!policy::consensusShouldCallOracle(*run.config.training_policy,
                                               state)) {
            stringError("the training policy declined the oracle call");
        }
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
    if (run.config.training_policy != nullptr &&
        !policyAdmitsRow(*run.config.training_policy, x, energy, gradient,
                         run.session.training_obs)) {
        return;
    }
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

/// Frozen only after a measured true force under the tolerance.
bool mayFreeze(const StringRun& run, const StringNode& node)
{
    if (!node.evaluated || !std::isfinite(node.perp_force) ||
        !(node.perp_force <= run.config.conv_tol)) {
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
    const NEBPath path = tangentPath(
        run, run.nodes[static_cast<std::size_t>(index - 1)].positions,
        run.nodes[static_cast<std::size_t>(index - 1)].energy, node.positions,
        node.energy, run.nodes[static_cast<std::size_t>(index + 1)].positions,
        run.nodes[static_cast<std::size_t>(index + 1)].energy);
    Eigen::VectorXd force = node.gradient;
    path.projectPhysicalVector(node.positions, force);
    path.maskFixedForce(force);
    return path.forceMagnitude(force) <= run.config.conv_tol;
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

bool frozenContactsWellFormed(const GPNEBConfig& config)
{
    const int n_frozen = static_cast<int>(config.frozen_atomic_numbers.size());
    return n_frozen > 0 &&
           config.frozen_positions.size() ==
               static_cast<Eigen::Index>(3 * n_frozen) &&
           config.frozen_positions.allFinite();
}

/// Atomic numbers of the moving atoms, or empty when none resolve. An
/// empty list is the scalar endpoint bound, the same fallback GP-OIE uses.
std::vector<int> movingAtomicNumbers(const StringRun& run)
{
    const int n = run.config.n_atoms;
    if (n <= 0) return {};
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

Eigen::VectorXd contactPositions(const StringRun& run,
                                 const Eigen::VectorXd& moving)
{
    if (run.contact_moving_count < 0 || run.config.frozen_positions.size() == 0)
        return moving;
    Eigen::VectorXd frame(moving.size() + run.config.frozen_positions.size());
    frame.head(moving.size()) = moving;
    frame.tail(run.config.frozen_positions.size()) =
        run.config.frozen_positions;
    return frame;
}

bool contactViolated(const StringRun& run, const Eigen::VectorXd& moving)
{
    if (!run.contact.active()) return false;
    return run.contact.violated(contactPositions(run, moving), run.config.cell,
                                run.contact_moving_count);
}

/// The floor gpNEB builds before it will evaluate an acquisition: the
/// trust-ratio times the shortest endpoint pair, raised to the ZBL
/// repulsion onset, and lowered only for a pair the endpoints themselves
/// already sit inside. n_atoms must be set above 1, as in GP-OIE. Empty
/// atomic numbers keep the scalar bound. Frozen atoms extend the frame
/// and do not constrain one another.
void armContactFloor(StringRun& run)
{
    run.contact_moving_count = -1;
    const double ratio = run.config.trust_ratio_at_limit;
    if (!(run.config.n_atoms > 1) || !(ratio > 0.0) || !(ratio < 1.0)) return;
    const bool moving_block = run.nodes.front().positions.size() ==
                              static_cast<Eigen::Index>(3 * run.config.n_atoms);
    const bool frozen = moving_block && frozenContactsWellFormed(run.config);
    std::vector<int> z = movingAtomicNumbers(run);
    if (frozen && static_cast<int>(z.size()) == run.config.n_atoms) {
        z.insert(z.end(), run.config.frozen_atomic_numbers.begin(),
                 run.config.frozen_atomic_numbers.end());
    } else if (frozen) {
        z.clear();
    }
    const auto frame = [&](const Eigen::VectorXd& moving) -> Eigen::VectorXd {
        if (!frozen) return moving;
        Eigen::VectorXd full(moving.size() +
                             run.config.frozen_positions.size());
        full.head(moving.size()) = moving;
        full.tail(run.config.frozen_positions.size()) =
            run.config.frozen_positions;
        return full;
    };
    const Eigen::Index moving_count =
        frozen ? static_cast<Eigen::Index>(run.config.n_atoms)
               : Eigen::Index{-1};
    const double shortest = std::min(
        gpr::geometry::minimumPairDistance(frame(run.nodes.front().positions),
                                           run.config.cell, moving_count),
        gpr::geometry::minimumPairDistance(frame(run.nodes.back().positions),
                                           run.config.cell, moving_count));
    if (!(shortest > 0.0) || !std::isfinite(shortest)) return;
    gpr::geometry::ElementPairContactFloor floor(ratio * shortest, z);
    floor.calibrateToGeometries(
        {frame(run.nodes.front().positions), frame(run.nodes.back().positions)},
        run.config.cell, moving_count);
    run.contact = std::move(floor);
    run.contact_moving_count = moving_count;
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
    if (contactViolated(run, trial)) {
        const Eigen::VectorXd limited = run.contact.limitStep(
            contactPositions(run, anchor), contactPositions(run, trial),
            run.config.cell, run.contact_moving_count);
        if (limited.size() < trial.size() || !limited.allFinite())
            return anchor;
        trial = limited.head(trial.size());
    }
    if (!trial.allFinite() || contactViolated(run, trial) ||
        !insideTrust(run, trial)) {
        return anchor;
    }
    return trial;
}

/// True when the measured energy lies above the posterior upper confidence
/// bound. The band is ucb_kappa times the larger of the predictive standard
/// deviation and the square root of the signal variance, plus the range of
/// energies already stored, and it sits on the higher of the prediction and
/// those energies. A two-endpoint fit of equal energies collapses the
/// fitted amplitude, and the resolution floor then no longer separates.
/// The configured amplitude states the band until a later fit can.
/// `admitted` holds interiors purchased earlier on this chord that are not
/// yet in `run.nodes`. Their energies widen the same range.
bool energyRisesPastBound(StringRun& run, const Eigen::VectorXd& trial,
                          double true_energy,
                          const std::vector<StringNode>* admitted = nullptr)
{
    if (!std::isfinite(true_energy)) return true;
    if (run.cold_start) return false;
    const double fitted =
        run.session.gp.getSexpAtCovarianceFunction().getMagnSigma2();
    const double prior = run.session.input_parameters.magnSigma2.value;
    const bool fitted_states = resolutionFloorSeparates(run);
    // A collapsed fit and a configured amplitude of 0, the library
    // default, still have a posterior. Skipping the prediction here
    // stored the spike and published a zero force as converged.
    const SurrogateView view = predictAt(run.session, trial);
    const double sigma = std::sqrt(std::max(0.0, view.variance.energy));
    const double magn = fitted_states ? fitted : prior;
    const double scale = std::sqrt(std::max(0.0, magn));
    double lowest = std::numeric_limits<double>::infinity();
    double highest = -std::numeric_limits<double>::infinity();
    const auto widen = [&](const StringNode& node) {
        if (!node.evaluated || !std::isfinite(node.energy)) return;
        lowest = std::min(lowest, node.energy);
        highest = std::max(highest, node.energy);
    };
    for (const StringNode& node: run.nodes)
        widen(node);
    if (admitted != nullptr) {
        for (const StringNode& node: *admitted)
            widen(node);
    }
    // The stored range is the energy scale the data already support,
    // including interiors admitted earlier on this chord. The posterior
    // band sits on top of it, so a step inside that scale is kept and a
    // step far above every observation is not.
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

void refreshPosteriorVariances(StringRun& run)
{
    for (StringNode& node: run.nodes) {
        if (!node.evaluated) continue;
        const SurrogateView view = predictAt(run.session, node.positions);
        node.variance = view.variance.energy;
        node.gradient_variance = view.variance.gradient;
    }
}

struct RestoreDedup {
    ActiveLearningSession& session;
    bool enabled = false;
    bool active = false;
    ~RestoreDedup()
    {
        if (active) session.setResolutionDedup(enabled);
    }
};

/// One screen for every store. A floor that does not separate is not a
/// duplicate test, so the purchase runs with the screen off and the flag
/// is restored on the way out, including when the body throws.
template <typename Fn>
void suspendDedupUnlessFloorSeparates(StringRun& run, Fn&& body)
{
    RestoreDedup restore{run.session, run.config.use_resolution_dedup, false};
    if (!resolutionFloorSeparates(run)) {
        run.session.setResolutionDedup(false);
        restore.active = true;
    }
    std::forward<Fn>(body)();
}

bool copyStoredSample(const StringRun& run, int stored,
                      std::pair<double, Eigen::VectorXd>& sample)
{
    const auto& obs = run.session.training_obs;
    if (stored < 0 || obs.E.rows() <= stored || obs.E.cols() <= 0 ||
        obs.G.rows() <= stored || obs.G.cols() != obs.R.cols()) {
        return false;
    }
    sample.first = obs.E(stored, 0);
    sample.second = obs.G.row(stored).transpose();
    return std::isfinite(sample.first) && sample.second.allFinite();
}

void measureNode(StringRun& run, StringNode& node, int image_index, int left,
                 int right,
                 const std::pair<double, Eigen::VectorXd>* known = nullptr)
{
    std::pair<double, Eigen::VectorXd> sample;
    suspendDedupUnlessFloorSeparates(run, [&] {
        sample = known != nullptr
                     ? *known
                     : evaluateOracle(run, node.positions, image_index);
        if (!storedRow(run, node.positions)) {
            storeObservation(run, node.positions, sample.first, sample.second);
        }
    });
    rememberFit(run);
    node.energy = sample.first;
    node.gradient = sample.second;
    node.evaluated = true;
    refreshPosteriorVariances(run);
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
    const Eigen::VectorXd& gradient = node.gradient;
    const double mid_energy = node.energy;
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

/// A perpendicular step along the true downhill direction. The length is
/// the smaller of the coordinate bound and 0.05, or the Barzilai-Borwein
/// scale of the previous accepted move when that scale is finite. The step
/// shrinks to at most 0.001 only when that downhill force is already under
/// the tolerance.
Eigen::VectorXd perturbPerpendicular(StringRun& run, int index)
{
    StringNode& node = run.nodes[static_cast<std::size_t>(index)];
    const StringNode& left = run.nodes[static_cast<std::size_t>(index - 1)];
    const StringNode& right = run.nodes[static_cast<std::size_t>(index + 1)];
    const double mid_energy = node.energy;
    const NEBPath path =
        tangentPath(run, left.positions, left.energy, node.positions,
                    mid_energy, right.positions, right.energy);
    const Eigen::VectorXd tau = unitTangent(path);
    Eigen::VectorXd step = downhillPerpendicular(run, index);
    if (!(step.norm() > 1e-8) || !step.allFinite()) {
        double largest = 0.0;
        for (Eigen::Index axis = 0; axis < tau.size(); ++axis) {
            Eigen::VectorXd candidate = Eigen::VectorXd::Zero(tau.size());
            candidate(axis) = 1.0;
            candidate -= candidate.dot(tau) * tau;
            path.projectPhysicalVector(node.positions, candidate);
            path.maskFixedForce(candidate);
            if (candidate.squaredNorm() > largest) {
                largest = candidate.squaredNorm();
                step = std::move(candidate);
            }
        }
    }
    path.projectPhysicalVector(node.positions, step);
    path.maskFixedForce(step);
    if (!(step.norm() > 0.0) || !step.allFinite()) return node.positions;
    const double force = step.norm();
    step.normalize();
    double length = std::min(run.config.string_coordinate_bound, 0.05);
    // Shorten only when the force being followed is already under the
    // tolerance. A quiet perpendicular part can still leave a climbing
    // force along the path, and that force has to be allowed to move.
    if (node.evaluated && std::isfinite(force) &&
        force <= run.config.conv_tol) {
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
                const double step_floor =
                    std::min(1e-4, run.config.string_coordinate_bound);
                length = std::clamp(alpha * force, step_floor,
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
    path.pinFixedAtoms(trial);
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
    const Eigen::VectorXd downhill = downhillPerpendicular(run, index);
    const bool have_force = downhill.allFinite() && downhill.norm() > 1e-8;
    const auto along = [&](const Eigen::VectorXd& candidate) {
        return (candidate - node.positions).dot(downhill);
    };
    Eigen::VectorXd proposed =
        relaxOnMean(run, node.positions, index - 1, index + 1);
    const Eigen::VectorXd perp = perturbPerpendicular(run, index);
    // Keep the step that gains more along the true downhill force. A GP
    // step that loses ground is not progress.
    if (have_force && along(perp) > along(proposed)) proposed = perp;
    Eigen::VectorXd moved = boundStep(run, node.positions, proposed);
    const bool pulled_back = (moved - proposed).squaredNorm() > 1e-12;
    // The proposal is replaced by the perpendicular step when the domain
    // pulled it back, it repeats a stored row, or (moved - x) · downhill
    // <= 0.
    if (pulled_back || storedRow(run, moved) ||
        (have_force && !(along(moved) > 0.0))) {
        proposed = perp;
        moved = boundStep(run, node.positions, proposed);
    }
    if ((moved - node.positions).squaredNorm() <= 1e-12) {
        if ((proposed - node.positions).squaredNorm() > 1e-12) {
            ++run.contact_declines;
        }
        return false;
    }
    // A real step still has to advance along the true force. A pull-back
    // that leaves an uphill point is not stored as the node.
    if (storedRow(run, moved) || (have_force && !(along(moved) > 0.0))) {
        return false;
    }
    const auto sample = evaluateOracle(run, moved, index);
    noteOracleCall(run, OracleBucket::Outer);
    if (energyRisesPastBound(run, moved, sample.first)) {
        // A collapsed amplitude does not separate. Storing this declined
        // row with the resolution screen on throws, and the search never
        // reaches the refusal.
        suspendDedupUnlessFloorSeparates(run, [&] {
            storeObservation(run, moved, sample.first, sample.second);
        });
        rememberFit(run);
        refreshPosteriorVariances(run);
        ++run.energy_declines;
        ++run.result.outer_iterations;
        return false;
    }
    node.previous_positions = node.positions;
    node.previous_gradient = node.gradient;
    node.positions = moved;
    measureNode(run, node, index, index - 1, index + 1, &sample);
    // A move rotates the tangents at the neighbours, so their stored
    // perpendicular forces no longer match the chain mayFreeze reads.
    refreshPerp(run, index - 1);
    refreshPerp(run, index + 1);
    ++run.result.outer_iterations;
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
    // amplitude does not separate; the configured amplitude states the
    // energy bound, and the contact domain still declines a clash.
    rememberFit(run);
    armContactFloor(run);
    NEBPath band(run.nodes.front().positions, run.nodes.back().positions,
                 run.interior_budget, run.config.spring_constant);
    configurePath(band, run.config);
    band.alignMolecularFrames();
    band.interpolateFromEndpoints();
    if (band.numImages() != run.interior_budget + 2) {
        stringError("the initial band does not have the requested images");
    }
    std::vector<StringNode> seeded;
    seeded.reserve(static_cast<std::size_t>(band.numImages()));
    seeded.push_back(run.nodes.front());
    bool stored_interior = false;
    for (int i = 1; i + 1 < band.numImages(); ++i) {
        const Eigen::VectorXd chord = band.image(i).positions;
        const Eigen::VectorXd trial =
            boundStep(run, seeded.back().positions, chord);
        if (storedRow(run, trial) ||
            (trial - seeded.back().positions).squaredNorm() <= 1e-12) {
            if ((chord - trial).squaredNorm() > 1e-12 ||
                contactViolated(run, chord)) {
                ++run.contact_declines;
            }
            continue;
        }
        // A collapsed amplitude makes the floor wider than the length
        // scale. That is not a duplicate test, so the purchase runs with
        // the screen off, as a later node step already does. The guard
        // restores the flag on the way out, including when the oracle
        // throws. A declined row is stored inside the same guard. With
        // the screen still on, that store throws instead of refusing.
        std::pair<double, Eigen::VectorXd> sample;
        bool declined = false;
        suspendDedupUnlessFloorSeparates(run, [&] {
            sample = evaluateOracle(run, trial, i);
            noteOracleCall(run, OracleBucket::Initial);
            if (energyRisesPastBound(run, trial, sample.first, &seeded)) {
                storeObservation(run, trial, sample.first, sample.second);
                declined = true;
            } else {
                StringNode node;
                node.positions = trial;
                storeObservation(run, node.positions, sample.first,
                                 sample.second);
                node.energy = sample.first;
                node.gradient = sample.second;
                node.evaluated = true;
                seeded.push_back(std::move(node));
                stored_interior = true;
            }
        });
        if (declined) {
            rememberFit(run);
            ++run.energy_declines;
            continue;
        }
    }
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
    refreshPosteriorVariances(run);
}

int pickNextNode(StringRun& run, const std::vector<bool>& skip)
{
    const int n_int = static_cast<int>(run.nodes.size()) - 2;
    if (n_int < 1 || static_cast<int>(skip.size()) != n_int) return -1;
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
        const double mid_energy = node.energy;
        const NEBPath path =
            tangentPath(run, left.positions, left.energy, node.positions,
                        mid_energy, right.positions, right.energy);
        const Eigen::VectorXd tau = unitTangent(path);
        forces.push_back(-perpendicular(path, tau, node.gradient));
        ObservationVariance variance;
        variance.energy = node.variance;
        variance.gradient = node.gradient_variance;
        variances.push_back(std::move(variance));
        tangents.push_back(tau);
        evaluated.push_back(skip[static_cast<std::size_t>(i - 1)] ||
                            mayFreeze(run, node));
    }
    const int selected =
        selectNextImage(forces, variances, tangents, evaluated,
                        run.config.acquisition, run.config.ucb_kappa, &run.rng);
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
        if (path->image(i).gradient.size() == dof) {
            path->projectPhysicalVector(path->image(i).positions,
                                        path->image(i).gradient);
            path->maskFixedForce(path->image(i).gradient);
        }
        path->image(i).evaluated = node.evaluated;
        path->image(i).posterior_variance =
            node.evaluated && std::isfinite(node.variance) ? node.variance
                                                           : 0.0;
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
        const double energy = node.energy;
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
    NEBOracle counting_oracle = [&run](const Eigen::VectorXd& x) {
        auto sample = run.oracle(x);
        noteOracleCall(run, OracleBucket::Outer);
        return sample;
    };
    const SaddlePolishResult polish = polishSaddleOnSurrogate(
        counting_oracle, run.session, node.positions, node.energy,
        node.gradient, run.config.conv_tol, run.config.string_refine_steps,
        run.config.lbfgs_max_move,
        gpr::optim::stencilStepOrDefault(run.config.ci_stencil_step));
    node.positions = polish.positions;
    node.energy = polish.energy;
    node.gradient = polish.gradient;
    node.evaluated = true;
    // The polish appends its trial rows and refits before this write.
    // The variance cached at the last measurement is the pre-polish
    // posterior, so publish would report that stale value.
    refreshPosteriorVariances(run);
    node.perp_force = perpendicularForce(
        run, run.nodes[static_cast<std::size_t>(highest - 1)], node,
        run.nodes[static_cast<std::size_t>(highest + 1)], node.gradient);
    return polish.converged;
}

void writeBarriers(StringRun& run)
{
    run.result.path = publish(run);
    NEBPath& path = *run.result.path;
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
        Eigen::VectorXd force = path.image(highest).gradient;
        path.projectPhysicalVector(path.image(highest).positions, force);
        path.maskFixedForce(force);
        path.image(highest).gradient = std::move(force);
        run.result.returned_true_force = path.saddleForce(highest);
    }
}

void finish(StringRun& run, bool joined, bool polished_quiet)
{
    run.result.oracle_calls = run.result.oracle_calls_to_convergence();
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
        // stop_diagnostic stays empty unless the stop is Refused. A chain
        // that stalls before the iteration budget is still IterationBudget.
        run.result.stop_reason = GPNEBStopReason::IterationBudget;
        run.result.convergence_status = GPNEBConvergenceStatus::NotConverged;
    }
}

/// A vibrational-index continue hands back the chain with the climbing
/// image already stepped. The next pass starts from those positions
/// instead of interpolating the endpoints again. Rows the session
/// already stores are not purchased a second time.
void loadSteppedChain(StringRun& run)
{
    const Eigen::MatrixXd& rows = run.config.initial_path;
    const Eigen::Index images = rows.rows();
    const Eigen::Index dof = rows.cols();
    if (images < 3 || dof <= 0 || !rows.allFinite()) {
        stringError(
            "the resumed chain is not a finite path of at least three "
            "images");
    }
    run.nodes.clear();
    run.nodes.reserve(static_cast<std::size_t>(images));
    for (Eigen::Index image = 0; image < images; ++image) {
        StringNode node;
        node.positions = rows.row(image).transpose();
        run.nodes.push_back(std::move(node));
    }
    for (int image = 0; image < static_cast<int>(run.nodes.size()); ++image) {
        StringNode& node = run.nodes[static_cast<std::size_t>(image)];
        std::pair<double, Eigen::VectorXd> sample;
        const int exact =
            detail::findPositionRow(run.session.training_obs, node.positions);
        if (exact >= 0 && copyStoredSample(run, exact, sample) &&
            sample.second.size() == dof) {
            // Only an exact stored row is this geometry. A neighbour
            // inside the resolution floor carries a different force.
        } else {
            const bool endpoint =
                image == 0 || image + 1 == static_cast<int>(run.nodes.size());
            sample = evaluateOracle(run, node.positions, image);
            noteOracleCall(
                run, endpoint ? OracleBucket::Endpoint : OracleBucket::Outer);
            // A separating floor declines the row. Keep the measured
            // force on the node instead of copying the neighbour.
            if (!resolutionFloorSeparates(run) ||
                admitsObservation(run, node.positions)) {
                suspendDedupUnlessFloorSeparates(run, [&] {
                    storeObservation(run, node.positions, sample.first,
                                     sample.second);
                });
            }
        }
        node.energy = sample.first;
        node.gradient = std::move(sample.second);
        node.evaluated = true;
    }
    for (int image = 1; image + 1 < static_cast<int>(run.nodes.size());
         ++image) {
        refreshPerp(run, image);
    }
    rememberFit(run);
    armContactFloor(run);
    refreshPosteriorVariances(run);
}

}  // namespace

GPNEBResult gpGrowingFreezingString(NEBOracle& oracle,
                                    const Eigen::VectorXd& initial,
                                    const Eigen::VectorXd& final_state,
                                    int n_images, const GPNEBConfig& config,
                                    ActiveLearningSession* session)
{
    requireSetup(config, session);
    if (!config.symmetry_permutation.empty()) {
        throw std::invalid_argument(
            "GPNEBConfig: symmetry_permutation trains the session GP and "
            "needs a session and mode GP_OIE or GP_AIE");
    }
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
    if (config.has_initial_path) {
        const Eigen::MatrixXd& rows = config.initial_path;
        if (rows.rows() < 3 || rows.cols() != initial.size() ||
            !rows.allFinite()) {
            throw std::invalid_argument(
                "GP growing/freezing string requires a finite initial path "
                "of at least three images");
        }
    }

    std::unique_ptr<ActiveLearningSession> owned;
    if (session == nullptr) {
        owned = std::make_unique<ActiveLearningSession>();
        session = owned.get();
    }
    bootstrap(*session, config);

    GPNEBResult result;
    // A fitted session is a warm start. cold_start would re-derive the
    // seeds and skip the posterior bound when the resumed chain adds no row.
    const bool cold_start = !session->gp.hasBeenOptimized();
    StringRun run{oracle,     config, *session, result,
                  cold_start, false,  {},       n_images};
    ActiveLearningSession::PolicyScope policy_scope(
        session, config.training_policy, config.training_search_kind);
    run.rng.seed(config.seed);
    const bool resume = config.has_initial_path;
    if (!resume) {
        run.nodes.resize(2);
        run.nodes[0].positions = initial;
        run.nodes[1].positions = final_state;
        // Interiors are interpolated after the product is Kabsch-aligned
        // to the reactant. Measuring the raw product would train the GP
        // and publish an endpoint in a different frame from those interiors.
        NEBPath endpoints(initial, final_state, n_images,
                          config.spring_constant);
        configurePath(endpoints, config);
        run.nodes[1].positions =
            endpoints.alignMolecularGeometry(initial, final_state);
    }

    try {
        if (resume) {
            loadSteppedChain(run);
        } else {
            std::pair<double, Eigen::VectorXd> reactant;
            suspendDedupUnlessFloorSeparates(run, [&] {
                reactant = evaluateOracle(run, initial, 0);
                noteOracleCall(run, OracleBucket::Endpoint);
                if (!storedRow(run, initial)) {
                    storeObservation(run, initial, reactant.first,
                                     reactant.second);
                }
            });
            const Eigen::VectorXd& product_positions = run.nodes[1].positions;
            std::pair<double, Eigen::VectorXd> product;
            // The published product is the last image. Index 1 is the
            // first interior slot.
            const int product_index = n_images + 1;
            suspendDedupUnlessFloorSeparates(run, [&] {
                product = evaluateOracle(run, product_positions, product_index);
                noteOracleCall(run, OracleBucket::Endpoint);
                if (!storedRow(run, product_positions)) {
                    storeObservation(run, product_positions, product.first,
                                     product.second);
                }
            });
            run.nodes[0].energy = reactant.first;
            run.nodes[0].gradient = reactant.second;
            run.nodes[0].evaluated = true;
            run.nodes[1].energy = product.first;
            run.nodes[1].gradient = product.second;
            run.nodes[1].evaluated = true;

            seedInterpolatedImages(run);
        }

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
