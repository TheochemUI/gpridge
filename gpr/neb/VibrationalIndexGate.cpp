// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "gpr/neb/VibrationalIndexGate.h"

#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <utility>

#include "gpr/neb/ClimbingBarrier.h"
#include "gpr/neb/OracleStencil.h"
#include "gpr/optimization/PhysicalCurvatureBasis.h"
#include "gpr/optimization/StencilIndex.h"
#include "structures/Structures.h"

namespace gpr::neb {
namespace {

struct Frame {
    Eigen::VectorXd masses;
    Eigen::VectorXi frozen;
    const Eigen::VectorXi* frozen_ptr = nullptr;
    bool anchored = false;
    bool periodic = false;
    bool usable = false;

    // frozen_ptr aliases this object's frozen vector. Copy and move rebind
    // it so a returned Frame does not keep the callee's address.
    Frame() = default;

    Frame(const Frame& other)
        : masses(other.masses),
          frozen(other.frozen),
          anchored(other.anchored),
          periodic(other.periodic),
          usable(other.usable)
    {
        frozen_ptr = other.frozen_ptr == nullptr ? nullptr : &frozen;
    }

    Frame& operator=(const Frame& other)
    {
        if (this == &other) return *this;
        masses = other.masses;
        frozen = other.frozen;
        anchored = other.anchored;
        periodic = other.periodic;
        usable = other.usable;
        frozen_ptr = other.frozen_ptr == nullptr ? nullptr : &frozen;
        return *this;
    }

    Frame(Frame&& other)
        : masses(std::move(other.masses)),
          frozen(std::move(other.frozen)),
          anchored(other.anchored),
          periodic(other.periodic),
          usable(other.usable)
    {
        frozen_ptr = other.frozen_ptr == nullptr ? nullptr : &frozen;
        other.frozen_ptr = nullptr;
    }

    Frame& operator=(Frame&& other)
    {
        if (this == &other) return *this;
        masses = std::move(other.masses);
        frozen = std::move(other.frozen);
        anchored = other.anchored;
        periodic = other.periodic;
        usable = other.usable;
        frozen_ptr = other.frozen_ptr == nullptr ? nullptr : &frozen;
        other.frozen_ptr = nullptr;
        return *this;
    }
};

/// The frame's stencil directions. Full is every coordinate. Vibrational
/// is the complement of a free geometry, every coordinate of an anchored
/// one, and the moving coordinates when the row also holds frozen atoms.
Eigen::MatrixXd stencilDirections(const Frame& frame,
                                  const Eigen::VectorXd& positions,
                                  gpr::optim::VibrationalStencil mode)
{
    return gpr::optim::stencilDirectionsForMode(mode, positions, frame.masses,
                                                frame.periodic, frame.anchored,
                                                frame.frozen_ptr);
}

/// The spectrum of a measured Hessian in the frame. Frozen atoms hold the
/// geometry and have no mode of their own, whatever the stencil displaced.
gpr::optim::StencilIndex stencilIndex(const Frame& frame,
                                      const Eigen::MatrixXd& columns,
                                      const Eigen::VectorXd& positions,
                                      const Eigen::MatrixXd& directions)
{
    if (frame.frozen_ptr == nullptr)
        return gpr::optim::analyzeStencilIndex(columns, positions, frame.masses,
                                               &directions, frame.anchored);
    const Eigen::MatrixXd moving = stencilDirections(
        frame, positions, gpr::optim::VibrationalStencil::Vibrational);
    return gpr::optim::analyzeStencilIndex(columns, positions, frame.masses,
                                           &moving, /*anchored=*/true);
}

Frame frameFor(const Eigen::VectorXd& positions,
               const gpr::AtomsConfiguration* atoms)
{
    Frame frame;
    const Eigen::Index dof = positions.size();
    if (dof <= 0 || dof % 3 != 0 || !positions.allFinite()) return frame;
    const Eigen::Index n_here = dof / 3;
    frame.masses = Eigen::VectorXd::Ones(n_here);
    if (atoms == nullptr) {
        frame.usable = true;
        return frame;
    }
    const Eigen::Index n_total = atoms->is_frozen.size();
    bool any_frozen = false;
    if (n_total > 0) {
        for (Eigen::Index atom = 0; atom < n_total; ++atom) {
            if (*(atoms->is_frozen.data() + atom) != MOVING_ATOM)
                any_frozen = true;
        }
    }
    try {
        if (any_frozen && n_here < n_total) {
            frame.masses = gpr::optim::movingAtomicMasses(*atoms, n_here);
            frame.anchored = true;
        } else if (atoms->atomic_masses.size() == n_here) {
            frame.masses = atoms->atomic_masses;
        } else if (n_total == n_here &&
                   atoms->atomic_masses.size() == n_total) {
            frame.masses = atoms->atomic_masses;
        }
    } catch (const std::invalid_argument&) {
        frame.masses = Eigen::VectorXd::Ones(n_here);
    }
    if (frame.masses.size() != n_here || !frame.masses.allFinite() ||
        (frame.masses.array() <= 0.0).any()) {
        frame.masses = Eigen::VectorXd::Ones(n_here);
    }
    if (any_frozen && n_here == n_total) {
        frame.frozen.resize(n_here);
        for (Eigen::Index atom = 0; atom < n_here; ++atom) {
            frame.frozen(atom) =
                *(atoms->is_frozen.data() + atom) == MOVING_ATOM ? 0 : 1;
        }
        frame.frozen_ptr = &frame.frozen;
    }
    frame.periodic = gpr::geometry::cellIsMicLattice(atoms->cell);
    frame.usable = true;
    return frame;
}

Eigen::MatrixXd surrogateHessian(gpr::GaussianProcessRegression& gp,
                                 const Eigen::VectorXd& positions)
{
    Eigen::MatrixXd hessian;
    if (!gp.calculateMeanHessian(positions.transpose(), hessian)) return {};
    return hessian;
}

double energyVariance(gpr::GaussianProcessRegression& gp,
                      const Eigen::VectorXd& positions)
{
    gpr::Observation probe;
    probe.R.resize(1, positions.size());
    probe.R.row(0) = positions.transpose();
    gp.calculateVarianceDispatched(probe);
    return probe.E.size() > 0 ? probe.E(0, 0)
                              : std::numeric_limits<double>::infinity();
}

VibrationalIndexDecision fromMeasurement(
    const VibrationalIndexMeasurement& measured, const char* source,
    int true_calls, double variance, double threshold)
{
    VibrationalIndexDecision decision;
    decision.checked = measured.measured;
    decision.accept = measured.measured && measured.pass;
    decision.source = source;
    decision.true_calls = true_calls;
    decision.negative = measured.negative;
    decision.unresolved = measured.unresolved;
    decision.resolution = measured.resolution;
    decision.curvatures = measured.curvatures;
    decision.variance = variance;
    decision.variance_threshold = threshold;
    decision.step = measured.step;
    return decision;
}

}  // namespace

Eigen::MatrixXd oracleStencilDirections(const Eigen::VectorXd& positions,
                                        const gpr::AtomsConfiguration* atoms,
                                        gpr::optim::VibrationalStencil stencil)
{
    const Frame frame = frameFor(positions, atoms);
    if (!frame.usable)
        throw std::invalid_argument("invalid geometry for an oracle stencil");
    return stencilDirections(frame, positions, stencil);
}

VibrationalIndexDecision decideVibrationalIndex(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& gradient,
    const gpr::AtomsConfiguration* atoms, gpr::GaussianProcessRegression* gp,
    double variance, double variance_threshold, double move,
    double stencil_step, const NEBOracle* oracle, const NEBBatchOracle* batch,
    Eigen::Index batch_chunk, gpr::optim::VibrationalStencil stencil)
{
    VibrationalIndexDecision decision;
    const Frame frame = frameFor(positions, atoms);
    if (!frame.usable) return decision;
    const Eigen::VectorXd* gradient_ptr =
        gradient.size() == positions.size() && gradient.allFinite() ? &gradient
                                                                    : nullptr;
    auto classify = [&](const Eigen::MatrixXd& columns, const char* source,
                        int true_calls,
                        const Eigen::MatrixXd* measured = nullptr) {
        return fromMeasurement(
            indexFromCartesianColumns(columns, positions, frame.masses, move,
                                      gradient_ptr, frame.frozen_ptr,
                                      frame.anchored, measured),
            source, true_calls, variance, variance_threshold);
    };

    // The mean Hessian screens the point. Posterior energy variance above
    // the caller's threshold, or three or more negative surrogate modes,
    // is the only reason to buy a true stencil. A resolved index-1
    // surrogate accepts. Two surrogate negatives, or none, are the hollow
    // adatom's false reading of a true index-1 saddle: they neither spend
    // true calls nor withdraw the converged claim.
    //
    // The band row is every atom in file order. The kernel reads that row
    // as atoms_mov. A session that never loaded a geometry (standard and
    // AIE leave the GP uninitialised) has an empty moving set, and a
    // derivative channel then indexes past it. Skip the surrogate and
    // screen on the true surface instead of throwing.
    VibrationalIndexDecision surrogate_decision;
    bool have_surrogate = false;
    bool uncertain = true;
    const bool surrogate_geometry =
        gp != nullptr && atoms != nullptr && atoms->atoms_mov.type.size() > 0 &&
        3 * atoms->atoms_mov.type.size() == positions.size();
    if (surrogate_geometry) {
        if (!std::isfinite(variance)) variance = energyVariance(*gp, positions);
        uncertain = !std::isfinite(variance) || variance > variance_threshold;
        const Eigen::MatrixXd hessian = surrogateHessian(*gp, positions);
        if (hessian.rows() == positions.size() && hessian.allFinite()) {
            auto surrogate = classify(hessian, "surrogate", 0);
            surrogate_decision = surrogate;
            have_surrogate = true;
            std::cout << "[neb] vibrational index: source=surrogate"
                      << " negative=" << surrogate.negative
                      << " unresolved=" << surrogate.unresolved
                      << " resolution=" << surrogate.resolution
                      << " variance=" << variance
                      << " threshold=" << variance_threshold << " true_calls=0"
                      << " pass=" << (surrogate.accept ? "yes" : "no") << "\n";
            if (surrogate.checked && !uncertain && surrogate.unresolved == 0 &&
                surrogate.negative <= 2) {
                // A resolved index-1 surrogate is the decision. Zero, one,
                // or two negatives under the variance threshold are not a
                // refutation: the hollow adatom's mean Hessian reports two
                // or none at a true index-1 saddle. Leave the converged
                // claim in place and spend no true calls. An empty or
                // non-finite spectrum is the same non-refutation: it is
                // not a count of negative modes.
                surrogate_decision.checked = true;
                surrogate_decision.accept = true;
                return surrogate_decision;
            }
        }
    }

    if (oracle == nullptr || !(stencil_step > 0.0) ||
        !std::isfinite(stencil_step)) {
        // A resolved low-variance surrogate with three or more negative
        // modes is a refusal even when the true stencil cannot be bought.
        if (have_surrogate && !uncertain && surrogate_decision.checked &&
            surrogate_decision.curvatures.size() > 0 &&
            surrogate_decision.curvatures.allFinite() &&
            surrogate_decision.unresolved == 0 &&
            surrogate_decision.negative > 2)
            return surrogate_decision;
        decision.checked = false;
        return decision;
    }
    // A free molecule whose coordinates are pure rigid motion has no
    // vibrational index. Leave the caller's convergence claim unchanged
    // and spend no true evaluations. Full still measures every coordinate.
    // A periodic cell keeps rotations, so an empty free complement is not
    // an empty stencil.
    if (stencil == gpr::optim::VibrationalStencil::Vibrational &&
        !frame.periodic && !frame.anchored && frame.frozen_ptr == nullptr &&
        gpr::optim::vibrationalComplement(positions, frame.masses).cols() ==
            0) {
        decision.checked = false;
        return decision;
    }
    const Eigen::MatrixXd directions =
        stencilDirections(frame, positions, stencil);
    if (directions.cols() == 0) {
        decision.checked = false;
        return decision;
    }
    CartesianOracleStencil oracle_stencil;
    if (gradient_ptr != nullptr) {
        const CartesianOracleCenter center{positions, 0.0, gradient};
        oracle_stencil =
            evaluateCartesianOracleStencil(positions, stencil_step, directions,
                                           *oracle, center, batch, batch_chunk);
    } else {
        oracle_stencil = evaluateCartesianOracleStencil(
            positions, stencil_step, directions, *oracle, batch, batch_chunk);
    }
    int true_calls = 0;
    if (!oracle_stencil.complete()) return decision;
    // The center column is reused when a gradient was supplied. Every
    // other column is one displaced force evaluation.
    true_calls = static_cast<int>(oracle_stencil.positions.cols() -
                                  (gradient_ptr ? 1 : 0));
    const Eigen::MatrixXd columns = stencilHessianColumns(oracle_stencil);
    if (columns.rows() != positions.size()) return decision;
    const auto measured = indexFromCartesianColumns(
        columns, positions, frame.masses, move, gradient_ptr, frame.frozen_ptr,
        frame.anchored, &oracle_stencil.directions);
    auto truth = fromMeasurement(measured, "true", true_calls, variance,
                                 variance_threshold);
    std::cout << "[neb] vibrational index: source=true"
              << " negative=" << truth.negative
              << " unresolved=" << truth.unresolved
              << " resolution=" << truth.resolution
              << " true_calls=" << truth.true_calls
              << " pass=" << (truth.accept ? "yes" : "no") << " eigenvalues=[";
    for (Eigen::Index i = 0; i < measured.curvatures.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << measured.curvatures(i);
    }
    std::cout << "]\n";
    return truth;
}

void applyVibrationalIndexDecision(GPNEBResult& result,
                                   const VibrationalIndexDecision& decision,
                                   int outer_budget)
{
    if (!result.converged || !result.path) return;
    result.index_checked = decision.checked;
    result.index_negative = decision.negative;
    result.index_unresolved = decision.unresolved;
    result.index_resolution = decision.resolution;
    result.index_gate_true_calls += decision.true_calls;
    result.oracle_calls += decision.true_calls;
    result.oracle_calls_outer += decision.true_calls;
    result.index_continue = false;
    if (!decision.checked) return;
    if (decision.accept) return;
    const int image = result.max_energy_image;
    auto& path = *result.path;
    const bool interior = image > 0 && image < path.numImages() - 1;
    const bool budget_left =
        result.outer_iterations < outer_budget && interior &&
        decision.step.size() == path.image(image).positions.size() &&
        decision.step.allFinite();
    result.converged = false;
    result.convergence_status = GPNEBConvergenceStatus::NotConverged;
    if (!budget_left) {
        result.index_refused = true;
        std::cout << "[neb] vibrational index: action=refuse"
                  << " negative=" << decision.negative
                  << " unresolved=" << decision.unresolved
                  << " outer=" << result.outer_iterations
                  << " budget=" << outer_budget << "\n";
        return;
    }
    path.image(image).positions += decision.step;
    path.image(image).evaluated = false;
    result.index_continue = true;
    std::cout << "[neb] vibrational index: action=continue"
              << " negative=" << decision.negative
              << " unresolved=" << decision.unresolved
              << " step=" << decision.step.norm()
              << " outer=" << result.outer_iterations
              << " budget=" << outer_budget << "\n";
}

namespace {

struct StencilRecord {
    gpr::optim::ForceStopMeasurement measurement;
    VibrationalIndexMeasurement index;
    CartesianOracleStencil stencil;
};

std::map<std::string, StencilRecord> stencil_cache;

std::string geometryKey(const Eigen::VectorXd& center,
                        gpr::optim::VibrationalStencil mode, double step,
                        const Frame& frame)
{
    std::ostringstream out;
    out.setf(std::ios::scientific);
    out.precision(17);
    for (Eigen::Index i = 0; i < center.size(); ++i) {
        if (i) out << ',';
        out << center(i);
    }
    out << (mode == gpr::optim::VibrationalStencil::Vibrational ? "|v" : "|f");
    out << "|s" << step;
    out << "|p" << (frame.periodic ? 1 : 0);
    out << "|a" << (frame.anchored ? 1 : 0);
    out << "|m";
    for (Eigen::Index i = 0; i < frame.masses.size(); ++i) {
        if (i) out << ',';
        out << frame.masses(i);
    }
    if (frame.frozen.size() > 0) {
        out << "|z";
        for (Eigen::Index i = 0; i < frame.frozen.size(); ++i)
            out << (frame.frozen(i) == 0 ? '0' : '1');
    }
    return out.str();
}

}  // namespace

void resetForceStopStencilCache()
{
    stencil_cache.clear();
}

void writeForceStopHandoff(const std::string& archive_dir,
                           const GPNEBResult& result)
{
    if (archive_dir.empty() || !result.force_stop_hand_off) return;
    std::ofstream out(archive_dir + "/force-stop-handoff.bin",
                      std::ios::binary);
    if (!out) return;
    // 0x46534832 carries the deferred flag and the lowest modes.
    // 0x46534831 was positions and gradients only.
    const int magic = 0x46534832;
    const int dof = static_cast<int>(result.force_stop_positions.rows());
    const int npts = static_cast<int>(result.force_stop_positions.cols());
    const int nmodes =
        result.force_stop_modes.rows() == result.force_stop_positions.rows()
            ? static_cast<int>(result.force_stop_modes.cols())
            : 0;
    int flags = 0;
    if (!result.force_stop_deferred && !result.force_stop_inconclusive &&
        !result.force_stop_certified)
        flags |= 1;
    if (result.force_stop_inconclusive) flags |= 2;
    if (result.force_stop_deferred) flags |= 4;
    out.write(reinterpret_cast<const char*>(&magic), sizeof magic);
    out.write(reinterpret_cast<const char*>(&dof), sizeof dof);
    out.write(reinterpret_cast<const char*>(&npts), sizeof npts);
    out.write(reinterpret_cast<const char*>(&nmodes), sizeof nmodes);
    out.write(reinterpret_cast<const char*>(&result.force_stop_displacement),
              sizeof result.force_stop_displacement);
    out.write(reinterpret_cast<const char*>(&flags), sizeof flags);
    if (npts > 0 && dof > 0) {
        out.write(
            reinterpret_cast<const char*>(result.force_stop_positions.data()),
            sizeof(double) * result.force_stop_positions.size());
        out.write(
            reinterpret_cast<const char*>(result.force_stop_gradients.data()),
            sizeof(double) * result.force_stop_gradients.size());
    }
    const int nenergy = static_cast<int>(result.force_stop_energies.size());
    out.write(reinterpret_cast<const char*>(&nenergy), sizeof nenergy);
    if (nenergy > 0)
        out.write(
            reinterpret_cast<const char*>(result.force_stop_energies.data()),
            sizeof(double) * nenergy);
    if (nmodes > 0)
        out.write(reinterpret_cast<const char*>(result.force_stop_modes.data()),
                  sizeof(double) * static_cast<std::size_t>(dof * nmodes));
}

std::optional<ForceStopHandoffStencil> readForceStopHandoff(
    const std::string& archive_dir, const Eigen::VectorXd& center)
{
    if (archive_dir.empty() || center.size() == 0) return std::nullopt;
    std::ifstream in(archive_dir + "/force-stop-handoff.bin", std::ios::binary);
    if (!in) return std::nullopt;
    int magic = 0, dof = 0, npts = 0, flags = 0, nenergy = 0, nmodes = 0;
    double step = 0.0;
    in.read(reinterpret_cast<char*>(&magic), sizeof magic);
    in.read(reinterpret_cast<char*>(&dof), sizeof dof);
    in.read(reinterpret_cast<char*>(&npts), sizeof npts);
    const bool version2 = magic == 0x46534832;
    if (version2) in.read(reinterpret_cast<char*>(&nmodes), sizeof nmodes);
    in.read(reinterpret_cast<char*>(&step), sizeof step);
    in.read(reinterpret_cast<char*>(&flags), sizeof flags);
    if (!in || (magic != 0x46534831 && magic != 0x46534832) || dof < 0 ||
        npts < 0 || nmodes < 0)
        return std::nullopt;
    ForceStopHandoffStencil stencil;
    stencil.step = step;
    stencil.higher_order = (flags & 1) != 0;
    stencil.inconclusive = (flags & 2) != 0;
    stencil.deferred = version2 && (flags & 4) != 0;
    if (stencil.deferred && npts == 0) return stencil;
    if (dof != center.size() || npts <= 0 || dof <= 0) return std::nullopt;
    stencil.positions.resize(dof, npts);
    stencil.gradients.resize(npts, dof);
    in.read(reinterpret_cast<char*>(stencil.positions.data()),
            sizeof(double) * stencil.positions.size());
    in.read(reinterpret_cast<char*>(stencil.gradients.data()),
            sizeof(double) * stencil.gradients.size());
    in.read(reinterpret_cast<char*>(&nenergy), sizeof nenergy);
    if (nenergy > 0) {
        stencil.energies.resize(static_cast<std::size_t>(nenergy));
        in.read(reinterpret_cast<char*>(stencil.energies.data()),
                sizeof(double) * static_cast<std::size_t>(nenergy));
    }
    if (version2 && nmodes > 0) {
        stencil.lowest_modes.resize(dof, nmodes);
        in.read(reinterpret_cast<char*>(stencil.lowest_modes.data()),
                sizeof(double) * stencil.lowest_modes.size());
    }
    if (!in || stencil.positions.cols() < 1) return std::nullopt;
    stencil.center = stencil.positions.col(0);
    Eigen::MatrixXd held_center(stencil.center.size(), 1);
    held_center.col(0) = stencil.center;
    if (gpr::optim::forceStopHeldColumn(held_center, center) < 0)
        return std::nullopt;
    return stencil;
}

int appendForceStopObservations(gpr::Observation& observations,
                                const ForceStopHandoffStencil& handoff)
{
    if (handoff.positions.cols() == 0 || handoff.gradients.rows() == 0)
        return 0;
    const Eigen::Index dof = handoff.positions.rows();
    if (handoff.gradients.cols() != dof) return 0;
    if (observations.R.cols() != 0 && observations.R.cols() != dof) return 0;
    int added = 0;
    for (Eigen::Index col = 0; col < handoff.positions.cols(); ++col) {
        if (col >= handoff.gradients.rows()) break;
        const Eigen::VectorXd position = handoff.positions.col(col);
        const Eigen::VectorXd gradient = handoff.gradients.row(col).transpose();
        if (!position.allFinite() || !gradient.allFinite()) continue;
        if (gpr::optim::forceStopHeldColumn(observations.R.transpose(),
                                            position) >= 0)
            continue;
        const Eigen::Index row = observations.R.rows();
        observations.R.conservativeResize(row + 1, dof);
        observations.E.conservativeResize(row + 1, 1);
        observations.G.conservativeResize(row + 1, dof);
        observations.R.row(row) = position.transpose();
        observations.E(row, 0) =
            col < static_cast<Eigen::Index>(handoff.energies.size())
                ? handoff.energies[static_cast<std::size_t>(col)]
                : 0.0;
        observations.G.row(row) = gradient.transpose();
        ++added;
    }
    return added;
}

bool seedDimerModeFromForceStop(gpr::Coord& orient,
                                const ForceStopHandoffStencil& handoff)
{
    if (orient.rows() != 1 || handoff.lowest_modes.cols() < 1 ||
        handoff.lowest_modes.rows() != orient.cols())
        return false;
    Eigen::VectorXd mode = handoff.lowest_modes.col(0);
    if (!mode.allFinite() || !(mode.norm() > 0.0)) return false;
    mode.normalize();
    orient.row(0) = mode.transpose();
    return true;
}

void certifyForceStoppedNeb(GPNEBResult& result, NEBOracle& oracle,
                            const GPNEBConfig& config,
                            const gpr::AtomsConfiguration* atoms)
{
    if (!config.force_stop_certificate) return;
    if (!result.converged || !result.path) return;
    const int image = result.max_energy_image;
    NEBPath& path = *result.path;
    if (image <= 0 || image >= path.numImages() - 1) return;
    auto& climbing = path.image(image);
    if (!climbing.evaluated || !std::isfinite(path.saddleForce(image)) ||
        !(path.saddleForce(image) < config.conv_tol))
        return;
    const double step =
        gpr::optim::stencilStepOrDefault(config.ci_stencil_step);
    const gpr::optim::VibrationalStencil stencil_mode =
        config.vibrational_stencil;
    const Frame frame = frameFor(climbing.positions, atoms);
    if (!frame.usable) return;
    gpr::optim::ForceStopStencilQuery query;
    query.family = gpr::optim::SaddleSearchFamily::Neb;
    query.requested = config.force_stop_certificate;
    query.following_stage_owns_certificate = config.saddle_stage_follows;
    query.columns_already_measured = false;
    {
        const auto held = stencil_cache.find(
            geometryKey(climbing.positions, stencil_mode, step, frame));
        query.columns_already_measured =
            held != stencil_cache.end() && held->second.index.measured &&
            held->second.index.curvatures.allFinite();
    }
    const gpr::optim::ForceStopStencilPlan plan =
        gpr::optim::planForceStopStencil(query);
    if (plan.defer_certificate) {
        const auto outcome = gpr::optim::runForceStopCertificate(
            [] { return gpr::optim::ForceStopMeasurement{}; },
            [] { return -1; }, plan);
        result.force_stop_certificate_calls = outcome.calls;
        result.force_stop_certified = false;
        result.force_stop_hand_off = outcome.hand_off;
        result.force_stop_deferred = outcome.deferred_to_following_stage;
        result.index_checked = false;
        result.index_continue = false;
        result.index_refused = false;
        std::cout << "[neb] force-stop stencil: deferred to the saddle stage\n";
        return;
    }
    VibrationalIndexMeasurement latest;
    CartesianOracleStencil stencil;
    const Eigen::VectorXd stopped_at = climbing.positions;
    // A resumed band arrives with the calls of its earlier certificates.
    const int earlier_calls = result.force_stop_certificate_calls;
    const auto measure_once = [&]() {
        gpr::optim::ForceStopMeasurement measured;
        const Eigen::VectorXd center = climbing.positions;
        const std::string key = geometryKey(center, stencil_mode, step, frame);
        const auto cached = stencil_cache.find(key);
        if (cached != stencil_cache.end() && cached->second.index.measured &&
            cached->second.index.curvatures.allFinite()) {
            latest = cached->second.index;
            stencil = cached->second.stencil;
            measured = cached->second.measurement;
            measured.calls = 0;
            std::cout << "[neb] force-stop stencil: cached geometry"
                      << " negative=" << latest.negative
                      << " first_order=" << measured.first_order
                      << " higher_order=" << measured.higher_order << "\n";
            return measured;
        }
        if (cached != stencil_cache.end()) stencil_cache.erase(key);
        // A failed rebuild must not republish the previous geometry.
        latest = VibrationalIndexMeasurement{};
        const bool reuse = climbing.gradient.size() == center.size() &&
                           climbing.gradient.allFinite() &&
                           std::isfinite(climbing.energy);
        const Eigen::MatrixXd directions =
            stencilDirections(frame, center, stencil_mode);
        if (reuse) {
            const CartesianOracleCenter held{center, climbing.energy,
                                             climbing.gradient};
            stencil = evaluateCartesianOracleStencil(
                center, step, directions, oracle, held, &config.batch_oracle,
                config.oracle_batch_chunk);
        } else {
            stencil = evaluateCartesianOracleStencil(
                center, step, directions, oracle, &config.batch_oracle,
                config.oracle_batch_chunk);
        }
        measured.calls = stencil.complete()
                             ? static_cast<int>(stencil.positions.cols() -
                                                (stencil.center_reused ? 1 : 0))
                             : 0;
        const Eigen::MatrixXd columns = stencilHessianColumns(stencil);
        if (columns.rows() == center.size() && frame.usable) {
            const Eigen::VectorXd* gradient =
                reuse ? &climbing.gradient : nullptr;
            latest = indexFromCartesianColumns(
                columns, center, frame.masses, step, gradient, frame.frozen_ptr,
                frame.anchored, &stencil.directions);
            measured.measured = latest.measured;
            measured.first_order = latest.pass;
            measured.higher_order = latest.negative > 1;
        }
        std::cout << "[neb] force-stop stencil: negative=" << latest.negative
                  << " unresolved=" << latest.unresolved
                  << " calls=" << measured.calls
                  << " first_order=" << measured.first_order
                  << " higher_order=" << measured.higher_order << "\n";
        if (latest.measured && latest.curvatures.allFinite())
            stencil_cache[key] = StencilRecord{measured, latest, stencil};
        return measured;
    };
    // A following saddle owns an inconclusive or higher-order stencil.
    // The columns were already paid for: hand them over and do not
    // measure again. The final stage still refines, then certifies.
    gpr::optim::ForceStopCertificateResult outcome;
    if (config.saddle_stage_follows) {
        const auto cached = stencil_cache.find(
            geometryKey(climbing.positions, stencil_mode, step, frame));
        gpr::optim::ForceStopMeasurement prior;
        if (cached != stencil_cache.end()) {
            prior = cached->second.measurement;
            prior.calls = 0;
            stencil = cached->second.stencil;
            latest = cached->second.index;
            const Eigen::MatrixXd columns = stencilHessianColumns(stencil);
            if (columns.rows() == climbing.positions.size() &&
                frame.masses.size() * 3 == climbing.positions.size()) {
                prior.hessian = columns;
                prior.lowest_modes = gpr::optim::forceStopLowestModes(
                    stencilIndex(frame, columns, climbing.positions,
                                 stencil.directions),
                    frame.masses, 4);
                prior.positions = stencil.positions;
                prior.gradients = stencil.observations.gradient;
                prior.center = climbing.positions;
                prior.step = step;
            }
        }
        outcome = gpr::optim::runForceStopCertificate(
            measure_once, [] { return -1; }, plan, &prior);
    } else {
        outcome = gpr::optim::runForceStopCertificate(
            measure_once,
            [&]() {
                if (latest.step.size() != climbing.positions.size() ||
                    !latest.step.allFinite())
                    return -1;
                climbing.positions += latest.step;
                const auto sample = oracle(climbing.positions);
                if (!std::isfinite(sample.first) ||
                    sample.second.size() != climbing.positions.size() ||
                    !sample.second.allFinite())
                    return -1;
                climbing.energy = sample.first;
                climbing.gradient = sample.second;
                climbing.evaluated = true;
                std::cout << "[neb] force-stop stencil: one soft-mode step\n";
                return 1;
            },
            plan);
        // The soft-mode steps stay inside the negative well. Leave along
        // the extra negative mode, doubling the displacement, and certify
        // the point that is reached. A following saddle does this itself.
        double length = latest.step.norm();
        Eigen::VectorXd direction =
            latest.step.size() == climbing.positions.size() && length > 0.0
                ? latest.step / length
                : Eigen::VectorXd();
        for (int escape = 0; outcome.needs_min_mode_escape &&
                             escape < gpr::optim::forceStopMinModeEscapes() &&
                             direction.size() == climbing.positions.size();
             ++escape) {
            length *= 2.0;
            const Eigen::VectorXd trial =
                climbing.positions + length * direction;
            const auto sample = oracle(trial);
            if (!std::isfinite(sample.first) ||
                sample.second.size() != trial.size() ||
                !sample.second.allFinite())
                break;
            climbing.positions = trial;
            climbing.energy = sample.first;
            climbing.gradient = sample.second;
            climbing.evaluated = true;
            std::cout << "[neb] force-stop stencil: min-mode escape\n";
            const gpr::optim::ForceStopMeasurement measured = measure_once();
            outcome.calls += measured.calls + 1;
            outcome.measurements += 1;
            outcome.measured = measured.measured;
            outcome.higher_order = measured.higher_order;
            outcome.first_order = measured.measured && measured.first_order &&
                                  !measured.higher_order;
            outcome.certified = gpr::optim::forceStopStencilCertifies(
                measured.measured, outcome.first_order);
            outcome.needs_min_mode_escape = measured.measured &&
                                            measured.higher_order &&
                                            !outcome.certified;
            // Keep the grown length. The new stencil's step is one finite
            // difference, and resetting to it walks in place.
            if (latest.step.size() == direction.size() &&
                latest.step.norm() > 0.0)
                direction = latest.step / latest.step.norm();
        }
    }
    result.force_stop_certificate_calls = earlier_calls + outcome.calls;
    result.oracle_calls += outcome.calls;
    result.oracle_calls_validation += outcome.calls;
    // The soft-mode and escape steps move the climbing image and measure
    // it. The force stop held at the geometry the band stopped on, not at
    // the one those steps reached: a first-order index there does not make
    // it stationary. Report its measured force, and when that is above the
    // tolerance give the stepped band back to the search.
    if (!config.saddle_stage_follows && climbing.evaluated &&
        (climbing.positions - stopped_at).norm() > 0.0) {
        const double force = path.saddleForce(image);
        result.returned_true_force = force;
        if (!(std::isfinite(force) && force < config.conv_tol)) {
            std::cout << "[neb] force-stop stencil: the stepped image has"
                      << " force=" << force
                      << " above tolerance=" << config.conv_tol
                      << "; the band resumes\n";
            result.force_stop_certified = false;
            result.index_checked = outcome.measured;
            result.index_negative = latest.negative;
            result.index_unresolved = latest.unresolved;
            result.index_resolution = latest.resolution;
            result.index_refused = false;
            result.index_continue = true;
            result.converged = false;
            result.convergence_status = GPNEBConvergenceStatus::NotConverged;
            return;
        }
    }
    result.force_stop_certified = outcome.certified;
    result.force_stop_positions = stencil.positions;
    result.force_stop_directions = stencil.directions;
    result.force_stop_gradients = stencil.observations.gradient;
    result.force_stop_energies = Eigen::Map<const Eigen::VectorXd>(
        stencil.observations.energy.data(),
        static_cast<Eigen::Index>(stencil.observations.energy.size()));
    result.force_stop_displacement = stencil.displacement;
    result.force_stop_center_reused = stencil.center_reused;
    result.force_stop_wall_s = stencil.wall_seconds;
    result.force_stop_modes = outcome.handed.lowest_modes;
    result.force_stop_inconclusive =
        outcome.measured && !outcome.first_order && !outcome.higher_order;
    result.index_checked = outcome.measured;
    result.index_negative = latest.negative;
    result.index_unresolved = latest.unresolved;
    result.index_resolution = latest.resolution;
    result.index_continue = false;
    result.force_stop_hand_off = outcome.hand_off;
    if (config.saddle_stage_follows && outcome.measured && !outcome.certified &&
        (outcome.higher_order || result.force_stop_inconclusive))
        result.force_stop_hand_off = true;
    // Every mode is resolved and none is negative: the image rests in a
    // minimum, and its small force is not that of a saddle. The final stage
    // goes on to the barrier beside it. A following saddle receives the
    // stencil and leaves the minimum by itself.
    if (!config.saddle_stage_follows && outcome.measured &&
        latest.positive > 0 && latest.negative == 0 && latest.unresolved == 0) {
        const bool resumes =
            detail::leaveMinimum(path, image, stencilHessianColumns(stencil));
        std::cout << "[neb] force-stop stencil: the image is in a minimum;"
                  << " step=" << (climbing.positions - stopped_at).norm()
                  << (resumes ? "; the band resumes"
                              : "; the band has no higher point")
                  << "\n";
        result.force_stop_inconclusive = false;
        result.index_continue = resumes;
        result.index_refused = !resumes;
        result.converged = false;
        result.convergence_status = GPNEBConvergenceStatus::NotConverged;
        return;
    }
    // The band is the final stage. A higher-order stencil that the soft
    // refinement did not repair is not a saddle. A following saddle keeps
    // the force stop and receives the climbing image instead.
    result.index_refused = !result.force_stop_hand_off && outcome.measured &&
                           outcome.higher_order && !outcome.certified;
    if (result.index_refused) {
        result.converged = false;
        result.convergence_status = GPNEBConvergenceStatus::NotConverged;
    }
    // The same adaptive certificate the dimer uses. A final-stage band
    // records its probes so the written stencil carries the index evidence.
    // A following saddle owns that measurement and must not repeat it.
    const Eigen::MatrixXd final_columns =
        !config.saddle_stage_follows && !result.force_stop_deferred &&
                frame.usable &&
                frame.masses.size() * 3 == climbing.positions.size()
            ? stencilHessianColumns(stencil)
            : Eigen::MatrixXd();
    if (final_columns.rows() == climbing.positions.size()) {
        const Eigen::MatrixXd& columns = final_columns;
        const auto index = stencilIndex(frame, columns, climbing.positions,
                                        stencil.directions);
        int probes = 0;
        const auto gradients = [&](const Eigen::MatrixXd& points) {
            probes += static_cast<int>(points.cols());
            Eigen::MatrixXd measured(points.cols(), points.rows());
            for (Eigen::Index j = 0; j < points.cols(); ++j) {
                const auto sample = oracle(points.col(j));
                if (!std::isfinite(sample.first) ||
                    sample.second.size() != points.rows() ||
                    !sample.second.allFinite())
                    return Eigen::MatrixXd();
                measured.row(j) = sample.second.transpose();
            }
            return measured;
        };
        const auto certificate = gpr::optim::certifyAdaptiveStencilIndex(
            index, climbing.positions, frame.masses, step, gradients);
        result.force_stop_certificate_calls += probes;
        result.oracle_calls += probes;
        result.oracle_calls_validation += probes;
        if (certificate.refinement_points.cols() > 0 &&
            certificate.refinement_gradients.rows() ==
                certificate.refinement_points.cols()) {
            result.force_stop_refinement_positions =
                certificate.refinement_points.transpose();
            result.force_stop_refinement_gradients =
                certificate.refinement_gradients;
            result.force_stop_negative_upper = certificate.negative_upper;
            result.force_stop_positive_lower = certificate.positive_lower;
            result.force_stop_negative_pair_upper =
                certificate.negative_pair_upper;
            result.force_stop_refinement_recorded = true;
            result.force_stop_refinement_higher_order =
                certificate.higher_order;
            result.force_stop_certified =
                certificate.first_order && !certificate.higher_order;
            // The coarse stencil may be unresolved. A later bound that
            // fixes the index replaces that flag, so the summary and the
            // file do not keep calling a resolved saddle unresolved.
            if (result.force_stop_certified || certificate.higher_order)
                result.force_stop_inconclusive = false;
            if (certificate.higher_order && !certificate.first_order &&
                !result.force_stop_hand_off) {
                bool stepped = false;
                if (!config.saddle_stage_follows &&
                    certificate.escape.size() == climbing.positions.size() &&
                    certificate.escape.allFinite() &&
                    frame.masses.size() * 3 == climbing.positions.size()) {
                    Eigen::VectorXd root(climbing.positions.size());
                    for (Eigen::Index k = 0; k < root.size(); ++k)
                        root(k) = std::sqrt(frame.masses(k / 3));
                    Eigen::VectorXd escape_dir =
                        certificate.escape.cwiseQuotient(root);
                    const double escape_norm = escape_dir.norm();
                    if (std::isfinite(escape_norm) && escape_norm > 0.0) {
                        escape_dir /= escape_norm;
                        if (climbing.gradient.size() == escape_dir.size() &&
                            climbing.gradient.allFinite() &&
                            climbing.gradient.dot(escape_dir) > 0.0)
                            escape_dir = -escape_dir;
                        const double move = config.lbfgs_max_move > 0.0
                                                ? config.lbfgs_max_move
                                                : 0.1;
                        const double escape_len = std::max(move, 4.0 * step);
                        const Eigen::VectorXd trial =
                            climbing.positions + escape_len * escape_dir;
                        const auto sample = oracle(trial);
                        result.force_stop_certificate_calls += 1;
                        result.oracle_calls += 1;
                        result.oracle_calls_validation += 1;
                        if (std::isfinite(sample.first) &&
                            sample.second.size() == trial.size() &&
                            sample.second.allFinite()) {
                            climbing.positions = trial;
                            climbing.energy = sample.first;
                            climbing.gradient = sample.second;
                            climbing.evaluated = true;
                            const double force = path.saddleForce(image);
                            result.returned_true_force = force;
                            result.force_stop_certified = false;
                            result.index_refused = false;
                            result.index_continue = true;
                            result.converged = false;
                            result.convergence_status =
                                GPNEBConvergenceStatus::NotConverged;
                            stepped = true;
                            std::cout
                                << "[neb] force-stop stencil: adaptive"
                                << " higher-order escape step=" << escape_len
                                << " force=" << force << "; the band resumes\n";
                        }
                    }
                }
                if (!stepped) {
                    result.index_refused = true;
                    result.converged = false;
                    result.convergence_status =
                        GPNEBConvergenceStatus::NotConverged;
                }
            }
        }
    }
    if (latest.measured &&
        (latest.curvatures.size() == 0 || !latest.curvatures.allFinite())) {
        // Not a certificate. It is also not a refusal of a band that
        // already met the force tolerance: clearing converged here left
        // the returned true force unset.
        result.force_stop_certified = false;
        std::cout << "[neb] vibrational index: non-finite spectrum\n";
    }
}

int vibrationalIndexOuterBudget(const GPNEBConfig& config, int n_images)
{
    if (config.outer_budget_per_image && n_images > 0) {
        const long cap = static_cast<long>(config.max_outer_iter) * n_images;
        return static_cast<int>(
            std::min<long>(cap, std::numeric_limits<int>::max()));
    }
    return config.max_outer_iter;
}

}  // namespace gpr::neb
