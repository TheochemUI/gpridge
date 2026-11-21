// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file GrowingFreezingString.cpp
 * @brief GP growing and freezing string.
 *
 * Frontier nodes move on the GP mean, perpendicular to the NEB tangent,
 * and one oracle row is taken at the trusted point. A trial the session's
 * resolution gate would refuse is not purchased and does not move the
 * node. Freezing stores the accepted row. Growing inserts another node
 * only when the measured perpendicular force is under the search
 * tolerance. After a growing string joins, the chain is re-spaced and the
 * existing per-image acquisition score picks the next node. The highest
 * node is then handed to the surrogate-Hessian polish. No second GP,
 * trust radius, or optimizer is constructed.
 */

#include "GPNEB.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <utility>

#include "SaddlePolish.h"
#include "gpr/auxiliary/MinImage.h"
#include "gpr/ml/TrustRadius.h"
#include "gpr/optimization/LBFGS.h"

namespace gpr {
namespace neb {
namespace {

struct StringNode {
    Eigen::VectorXd positions;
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
};

[[noreturn]] void stringError(const std::string& message)
{
    throw std::runtime_error("GP growing/freezing string: " + message);
}

void requireSetup(const GPNEBConfig& config, ActiveLearningSession* session)
{
    const bool have_setup = static_cast<bool>(config.gp_setup) ||
                            (session != nullptr &&
                             static_cast<bool>(session->gp_setup));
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
    if (!(config.inner_conv_tol > 0.0) || !std::isfinite(config.inner_conv_tol)) {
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

SurrogateView predictAt(ActiveLearningSession& session, const Eigen::VectorXd& x)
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
            stringError("the batch oracle did not return the one requested row");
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
    const NEBPath path = tangentPath(run, left.positions, left.energy,
                                     mid.positions, mid.energy, right.positions,
                                     right.energy);
    return path.forceMagnitude(perpendicular(path, unitTangent(path), gradient));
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

// A floor wider than the trust ball covers every point the inner step is
// allowed to reach, which is what the two-endpoint fit does when both
// minima share an energy and the amplitude collapses. That fit is not a
// duplicate test. A floor inside the ball still declines a repeat.
bool resolutionFloorSeparates(const StringRun& run)
{
    const double floor = run.session.observationResolutionFloor();
    return floor > 0.0 && floor < trustRadius(run);
}

bool insideTrust(const StringRun& run, const Eigen::VectorXd& x)
{
    gpr::TrustRadius trust;
    refreshTrust(run, trust);
    return trust.isWithinTrust(x, trustRadius(run));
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
        const NEBPath path =
            tangentPath(run, run.nodes[static_cast<std::size_t>(left)].positions,
                        run.nodes[static_cast<std::size_t>(left)].energy, x,
                        view.energy,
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
            if (!trust.projectLineToTrustBoundary(x, trial, radius, projected) ||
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
            run.nodes[static_cast<std::size_t>(left)].energy, trial, next.energy,
            run.nodes[static_cast<std::size_t>(right)].positions,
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

Eigen::VectorXd growthGuess(StringRun& run, int anchor, int toward)
{
    const Eigen::VectorXd& from =
        run.nodes[static_cast<std::size_t>(anchor)].positions;
    const Eigen::VectorXd& to =
        run.nodes[static_cast<std::size_t>(toward)].positions;
    const Eigen::VectorXd delta = to - from;
    const double length = delta.norm();
    if (!(length > 0.0) || !delta.allFinite()) {
        stringError("the frontier gap is degenerate");
    }
    const double travel = std::min(run.spacing, 0.5 * length);
    const auto at = [&](double distance) {
        return from + (distance / length) * delta;
    };
    auto clipToTrust = [&](Eigen::VectorXd guess) {
        if (insideTrust(run, guess)) return guess;
        gpr::TrustRadius trust;
        refreshTrust(run, trust);
        Eigen::VectorXd projected(guess.size());
        if (!trust.projectLineToTrustBoundary(from, guess, trustRadius(run),
                                              projected) ||
            !projected.allFinite() || !((projected - from).norm() > 0.0)) {
            stringError(
                "the frontier admits no growth step inside the trust radius");
        }
        return projected;
    };
    Eigen::VectorXd nominal = clipToTrust(at(travel));
    if (!resolutionFloorSeparates(run) ||
        (admitsObservation(run, nominal) && insideTrust(run, nominal))) {
        return nominal;
    }
    // The spacing step sits inside a stored row. Walk the chord, up to
    // the midpoint, for the nearest point the session will keep.
    const double far_distance = 0.5 * length;
    Eigen::VectorXd far = clipToTrust(at(far_distance));
    if (!admitsObservation(run, far) || !insideTrust(run, far)) {
        stringError(
            "the frontier admits no growth step outside the observation "
            "resolution floor");
    }
    double lo = 0.0;
    double hi = (far - from).norm();
    Eigen::VectorXd best = far;
    for (int i = 0; i < 40; ++i) {
        const double mid = 0.5 * (lo + hi);
        Eigen::VectorXd cand = clipToTrust(at(std::min(mid, far_distance)));
        if (admitsObservation(run, cand) && insideTrust(run, cand)) {
            best = std::move(cand);
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return best;
}

void measureNode(StringRun& run, StringNode& node, int image_index, int left,
                 int right)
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
    const auto sample = evaluateOracle(run, node.positions, image_index);
    storeObservation(run, node.positions, sample.first, sample.second);
    if (!separate) run.session.setResolutionDedup(run.config.use_resolution_dedup);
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

StringNode makeMeasured(StringRun& run, const Eigen::VectorXd& positions,
                        int image_index, int left, int right)
{
    StringNode node;
    node.positions = relaxOnMean(run, positions, left, right);
    measureNode(run, node, image_index, left, right);
    return node;
}

void insertLeft(StringRun& run)
{
    const Eigen::VectorXd guess = growthGuess(run, run.left, run.right);
    StringNode node =
        makeMeasured(run, guess, run.left + 1, run.left, run.right);
    run.nodes.insert(run.nodes.begin() + run.left + 1, std::move(node));
    ++run.left;
    ++run.right;
    run.left_waiting =
        run.nodes[static_cast<std::size_t>(run.left)].perp_force >=
        run.config.conv_tol;
    ++run.result.outer_iterations;
    ++run.result.oracle_calls_outer;
}

void insertRight(StringRun& run)
{
    const Eigen::VectorXd guess = growthGuess(run, run.right, run.left);
    StringNode node =
        makeMeasured(run, guess, run.right, run.left, run.right);
    run.nodes.insert(run.nodes.begin() + run.right, std::move(node));
    run.right_waiting =
        run.nodes[static_cast<std::size_t>(run.right)].perp_force >=
        run.config.conv_tol;
    ++run.result.outer_iterations;
    ++run.result.oracle_calls_outer;
}

void reoptimizeFrontier(StringRun& run, int index, bool& waiting)
{
    StringNode& node = run.nodes[static_cast<std::size_t>(index)];
    const Eigen::VectorXd previous = node.positions;
    const Eigen::VectorXd moved =
        relaxOnMean(run, node.positions, index - 1, index + 1);
    ++run.result.outer_iterations;
    if (!admitsObservation(run, moved)) {
        node.positions = previous;
        return;
    }
    node.positions = moved;
    measureNode(run, node, index, index - 1, index + 1);
    waiting = node.perp_force >= run.config.conv_tol;
    ++run.result.oracle_calls_outer;
}

double gap(const StringRun& run)
{
    return (run.nodes[static_cast<std::size_t>(run.right)].positions -
            run.nodes[static_cast<std::size_t>(run.left)].positions)
        .norm();
}

int interiorCount(const StringRun& run)
{
    return static_cast<int>(run.nodes.size()) - 2;
}

bool growUntilJoined(StringRun& run)
{
    const bool growing = run.config.string_style == StringStyle::Growing;
    while (run.result.outer_iterations < run.config.max_outer_iter) {
        const double separation = gap(run);
        if (!(separation > 0.0) || !std::isfinite(separation)) {
            stringError("the frontier gap is degenerate");
        }
        if (separation <= run.spacing) return true;
        const bool closing = separation <= 2.0 * run.spacing;
        const bool hold_for_force =
            growing && (run.left_waiting || run.right_waiting);
        if (closing && !hold_for_force) {
            if (interiorCount(run) >= run.interior_budget) return false;
            const Eigen::VectorXd guess = growthGuess(run, run.left, run.right);
            StringNode node = makeMeasured(run, guess, run.left + 1, run.left,
                                           run.right);
            run.nodes.insert(run.nodes.begin() + run.left + 1, std::move(node));
            ++run.result.outer_iterations;
            ++run.result.oracle_calls_outer;
            return true;
        }
        bool moved = false;
        if (run.result.outer_iterations < run.config.max_outer_iter &&
            (run.left > 0 || !run.left_waiting)) {
            if (growing && run.left_waiting) {
                reoptimizeFrontier(run, run.left, run.left_waiting);
                moved = true;
            } else if (interiorCount(run) < run.interior_budget) {
                insertLeft(run);
                moved = true;
            }
        }
        if (run.result.outer_iterations < run.config.max_outer_iter &&
            (run.right + 1 < static_cast<int>(run.nodes.size()) ||
             !run.right_waiting)) {
            if (growing && run.right_waiting) {
                reoptimizeFrontier(run, run.right, run.right_waiting);
                moved = true;
            } else if (interiorCount(run) < run.interior_budget) {
                insertRight(run);
                moved = true;
            }
        }
        if (!moved) return gap(run) <= run.spacing;
    }
    return gap(run) <= run.spacing;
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

void pullPositions(StringRun& run, const NEBPath& path)
{
    for (int i = 0; i < path.numImages(); ++i) {
        StringNode& node = run.nodes[static_cast<std::size_t>(i)];
        node.positions = path.image(i).positions;
        if (i > 0 && i + 1 < path.numImages()) {
            node.evaluated = false;
            node.energy = std::numeric_limits<double>::quiet_NaN();
            node.gp_energy = std::numeric_limits<double>::quiet_NaN();
            node.perp_force = std::numeric_limits<double>::infinity();
            node.gradient.resize(0);
        }
    }
}

void predictInterior(StringRun& run, NEBPath& path)
{
    for (int i = 1; i + 1 < path.numImages(); ++i) {
        StringNode& node = run.nodes[static_cast<std::size_t>(i)];
        if (node.evaluated) continue;
        const SurrogateView view = predictAt(run.session, node.positions);
        node.gp_energy = view.energy;
        node.variance = view.variance.energy;
        path.image(i).energy = view.energy;
        path.image(i).gradient = view.gradient;
        path.image(i).posterior_variance = view.variance.energy;
    }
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
    const StringNode& node = run.nodes[static_cast<std::size_t>(best)];
    return node.evaluated && node.perp_force <= run.config.conv_tol;
}

void refineGlobally(StringRun& run)
{
    // selectNextImage scores images one at a time. The chain-level TPE,
    // PS-BAX, and IMSPE selectors stay with the fixed-band loop.
    std::mt19937 rng(run.config.seed);
    while (run.result.outer_iterations < run.config.max_outer_iter &&
           !highestIsQuiet(run)) {
        auto path = publish(run);
        predictInterior(run, *path);
        const int n_int = path->numIntermediate();
        std::vector<Eigen::VectorXd> forces;
        std::vector<ObservationVariance> variances;
        std::vector<Eigen::VectorXd> tangents;
        std::vector<bool> evaluated;
        forces.reserve(static_cast<std::size_t>(n_int));
        variances.reserve(static_cast<std::size_t>(n_int));
        tangents.reserve(static_cast<std::size_t>(n_int));
        evaluated.reserve(static_cast<std::size_t>(n_int));
        for (int i = 1; i + 1 < path->numImages(); ++i) {
            const StringNode& node = run.nodes[static_cast<std::size_t>(i)];
            const Eigen::VectorXd tau = path->tangentAt(i);
            if (!(tau.norm() > 1e-12)) {
                stringError("the path tangent is degenerate");
            }
            const Eigen::VectorXd unit = tau.normalized();
            const Eigen::VectorXd gradient =
                node.evaluated ? node.gradient : path->image(i).gradient;
            forces.push_back(-perpendicular(*path, unit, gradient));
            ObservationVariance variance;
            if (node.evaluated) {
                variance.energy = node.variance;
                variance.gradient = Eigen::VectorXd::Zero(gradient.size());
            } else {
                variance = predictAt(run.session, node.positions).variance;
            }
            variances.push_back(std::move(variance));
            tangents.push_back(unit);
            evaluated.push_back(node.evaluated);
        }
        const int selected = selectNextImage(
            forces, variances, tangents, evaluated, run.config.acquisition,
            run.config.ucb_kappa, &rng);
        if (selected < 0) return;
        const int index = selected + 1;
        StringNode& node = run.nodes[static_cast<std::size_t>(index)];
        const Eigen::VectorXd previous = node.positions;
        const Eigen::VectorXd moved =
            relaxOnMean(run, node.positions, index - 1, index + 1);
        ++run.result.outer_iterations;
        if (!admitsObservation(run, moved)) {
            node.positions = previous;
            return;
        }
        node.positions = moved;
        measureNode(run, node, index, index - 1, index + 1);
        ++run.result.oracle_calls_outer;
    }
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
        run.result.returned_true_force =
            path.saddleForce(highest);
    }
}

void finish(StringRun& run, bool joined, bool polished_quiet)
{
    run.result.oracle_calls =
        run.result.oracle_calls_endpoints + run.result.oracle_calls_outer;
    const bool quiet = highestIsQuiet(run) || polished_quiet;
    run.result.converged = joined && quiet;
    if (run.hit_wall) {
        run.result.stop_reason = GPNEBStopReason::WallClockLimit;
        run.result.converged = false;
    } else if (run.result.converged) {
        run.result.stop_reason = GPNEBStopReason::Converged;
        run.result.convergence_status = GPNEBConvergenceStatus::ForceTolerance;
    } else {
        run.result.stop_reason = GPNEBStopReason::IterationBudget;
        run.result.convergence_status = GPNEBConvergenceStatus::NotConverged;
    }
    writeBarriers(run);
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
            "GP growing/freezing string requires finite endpoints of one length");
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
        rememberFit(run);
        run.nodes[0].energy = reactant.first;
        run.nodes[0].gradient = reactant.second;
        run.nodes[0].evaluated = true;
        run.nodes[1].energy = product.first;
        run.nodes[1].gradient = product.second;
        run.nodes[1].evaluated = true;
        const SurrogateView left_view = predictAt(*session, initial);
        const SurrogateView right_view = predictAt(*session, final_state);
        run.nodes[0].variance = left_view.variance.energy;
        run.nodes[1].variance = right_view.variance.energy;

        const bool joined = growUntilJoined(run);
        if (joined && config.string_style == StringStyle::Growing &&
            !highestIsQuiet(run)) {
            auto spaced = publish(run);
            spaced->reparametrizeByArcLength();
            pullPositions(run, *spaced);
            refineGlobally(run);
        }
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
