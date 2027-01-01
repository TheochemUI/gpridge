// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_VIBRATIONAL_INDEX_GATE_H_
#define GPR_NEB_VIBRATIONAL_INDEX_GATE_H_

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/optimization/CartesianMasses.h"
#include "gpr/optimization/PhysicalCurvatureBasis.h"
#include "gpr/optimization/StencilIndex.h"

namespace gpr::neb {

/// What a force-quiet climbing image may do. Accept only an index-1
/// point. Continue steps along the soft mode while the search caps remain.
/// Exhausted means those caps are spent and the point must not be reported
/// as a saddle.
enum class IndexGateAction { Accept, Continue, Exhausted };

inline IndexGateAction decideIndexGate(bool pass, bool cap_remains)
{
    if (pass) return IndexGateAction::Accept;
    return cap_remains ? IndexGateAction::Continue : IndexGateAction::Exhausted;
}

/// Counts of vibrational eigenvalues against a stencil resolution.
/// A mode is negative when its curvature is strictly below -resolution,
/// positive when strictly above +resolution, and unresolved otherwise.
/// The gate passes only for exactly one negative mode and no unresolved mode.
struct VibrationalIndexClass {
    bool pass = false;
    int negative = 0;
    int unresolved = 0;
    int positive = 0;
    /// Column to leave along when the gate fails. -1 when there is no mode.
    int soft_mode = -1;
};

inline VibrationalIndexClass classifyVibrationalIndex(
    const Eigen::VectorXd& curvatures, double resolution)
{
    VibrationalIndexClass out;
    // A non-finite spectrum is not a resolved index. Counting its finite
    // entries, or marking every entry unresolved, makes the surrogate
    // screen refute a force-converged band. Leave negative and unresolved
    // at zero so that screen keeps the claim.
    if (curvatures.size() == 0 || !curvatures.allFinite() ||
        !std::isfinite(resolution) || resolution < 0.0) {
        if (curvatures.size() > 0 && curvatures.allFinite()) {
            out.unresolved = static_cast<int>(curvatures.size());
            out.soft_mode = 0;
        }
        return out;
    }
    int soft = -1;
    double soft_abs = std::numeric_limits<double>::infinity();
    bool kept_primary = false;
    for (Eigen::Index i = 0; i < curvatures.size(); ++i) {
        const double curvature = curvatures(i);
        if (curvature < -resolution) {
            ++out.negative;
            // The most negative mode is the one a first-order saddle is
            // allowed to keep. Eigenvalues arrive ascending, so the first
            // negative is that mode. Any further negative mode is an escape.
            if (!kept_primary) {
                kept_primary = true;
                continue;
            }
        } else if (curvature > resolution) {
            ++out.positive;
            continue;
        } else {
            ++out.unresolved;
        }
        const double magnitude = std::abs(curvature);
        if (magnitude < soft_abs) {
            soft_abs = magnitude;
            soft = static_cast<int>(i);
        }
    }
    out.pass = out.negative == 1 && out.unresolved == 0;
    if (!out.pass) {
        if (soft < 0) soft = 0;
        out.soft_mode = soft;
    }
    return out;
}

/// Float64 central-difference index of one geometry.
struct VibrationalIndexMeasurement {
    bool measured = false;
    bool pass = false;
    int negative = 0;
    int unresolved = 0;
    int positive = 0;
    int soft_mode = -1;
    /// Stencil resolution in the same units as curvatures, eV/(A^2 amu)
    /// for a free molecule and for the mass-weighted moving block otherwise.
    double resolution = 0.0;
    Eigen::VectorXd curvatures;
    /// Cartesian displacement along the soft mode. Empty when the gate
    /// passes or no direction could be formed.
    Eigen::VectorXd step;
    /// Displaced force evaluations used to build the Hessian. The center
    /// gradient is not counted again when the caller already holds it.
    int force_calls = 0;
    std::string reason;
};

namespace detail {

// Frozen coordinates constrain the span of the measured directions. A
// projection of an arbitrary displacement onto the moving rows could add
// a direction for which the oracle never supplied an action.
inline gpr::optim::StencilIndex frameIndex(const Eigen::MatrixXd& columns,
                                           const Eigen::VectorXd& positions,
                                           const Eigen::VectorXd& masses,
                                           const Eigen::VectorXi* frozen,
                                           bool anchored,
                                           const Eigen::MatrixXd* measured,
                                           bool periodic = false)
{
    using gpr::optim::analyzeStencilIndex;
    if (anchored || !frozen || (frozen->array() == 0).all())
        return analyzeStencilIndex(columns, positions, masses, measured,
                                   anchored, periodic);

    const Eigen::Index dof = positions.size();
    if (frozen->size() != masses.size() || masses.size() * 3 != dof ||
        columns.rows() != dof || columns.cols() != dof ||
        !columns.allFinite() || !positions.allFinite() || !masses.allFinite() ||
        (masses.array() <= 0.0).any())
        return {};
    std::vector<Eigen::Index> mobile, held, atoms;
    for (Eigen::Index i = 0; i < masses.size(); ++i) {
        const bool fixed = (*frozen)(i) != 0;
        if (!fixed) atoms.push_back(i);
        auto& coords = fixed ? held : mobile;
        for (int k = 0; k < 3; ++k)
            coords.push_back(3 * i + k);
    }
    if (mobile.empty()) return {};
    Eigen::MatrixXd directions;
    if (measured) {
        if (measured->rows() != dof || measured->cols() == 0 ||
            !measured->allFinite())
            return {};
        if (measured->cols() != dof || !measured->isIdentity(0.0)) {
            const Eigen::MatrixXd constraints = (*measured)(held, Eigen::all);
            directions = (*measured)(mobile, Eigen::all);
            if (!constraints.isZero(0.0)) {
                Eigen::FullPivLU<Eigen::MatrixXd> lu(constraints);
                lu.setThreshold(1e-8);
                if (lu.dimensionOfKernel() == 0) return {};
                directions = (directions * lu.kernel()).eval();
            }
        }
    }
    auto index = analyzeStencilIndex(
        columns(mobile, mobile), positions(mobile), masses(atoms),
        directions.size() ? &directions : nullptr, /*anchored=*/true);
    if (!index.valid) return {};
    // Lift only the moving block. A frozen atom has zero displacement
    // even when the input is a full Cartesian stencil.
    Eigen::MatrixXd modes = Eigen::MatrixXd::Zero(dof, index.modes.cols());
    modes(mobile, Eigen::all) = index.modes;
    index.modes.swap(modes);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(dof, dof);
    hessian(mobile, mobile) = index.hessian;
    index.hessian.swap(hessian);
    return index;
}

inline void classifyMeasurement(VibrationalIndexMeasurement& out)
{
    const auto verdict =
        classifyVibrationalIndex(out.curvatures, out.resolution);
    out.measured = true;
    out.pass = verdict.pass;
    out.negative = verdict.negative;
    out.unresolved = verdict.unresolved;
    out.positive = verdict.positive;
    out.soft_mode = verdict.soft_mode;
}

inline void setEscapeStep(VibrationalIndexMeasurement& out,
                          Eigen::VectorXd direction, double move,
                          const Eigen::VectorXd* center_gradient)
{
    const double norm = direction.norm();
    if (!(norm > 0.0) || !std::isfinite(norm) || !direction.allFinite()) {
        out.reason = "soft mode has no Cartesian direction";
        return;
    }
    direction /= norm;
    if (center_gradient != nullptr &&
        center_gradient->size() == direction.size() &&
        center_gradient->allFinite() && center_gradient->dot(direction) > 0.0)
        direction = -direction;
    if (!(move > 0.0) || !std::isfinite(move)) {
        out.reason = "no step length";
        return;
    }
    out.step = move * direction;
}

inline VibrationalIndexMeasurement measurementFromIndex(
    const gpr::optim::StencilIndex& index, const Eigen::VectorXd& masses,
    double move, const Eigen::VectorXd* center_gradient)
{
    VibrationalIndexMeasurement out;
    if (!index.valid) {
        out.reason = "stencil index is not valid";
        return out;
    }
    out.resolution = index.resolution;
    out.curvatures = index.curvatures;
    classifyMeasurement(out);
    if (out.pass) return out;
    if (out.soft_mode < 0 || out.soft_mode >= index.modes.cols()) {
        out.reason = "soft mode is not available";
        return out;
    }
    setEscapeStep(out,
                  index.modes.col(out.soft_mode)
                      .cwiseQuotient(gpr::optim::cartesianMassRoots(masses)),
                  move, center_gradient);
    return out;
}

/// Result of a block-Lanczos saddle-index certification via rgsaddle.
struct LanczosIndexResult {
    VibrationalIndexMeasurement measurement;
    /// Lowest unit Cartesian Ritz eigenvectors, ordered by ascending curvature.
    Eigen::MatrixXd modes;
};

/// @brief Batched force callback for block-Lanczos certification: maps a
/// `dof x k` matrix of Cartesian geometries (one geometry per column) to a
/// `k x dof` matrix of Cartesian gradients (one gradient per row).
using LanczosForceBatchFn =
    std::function<Eigen::MatrixXd(const Eigen::MatrixXd& points)>;

/// @brief Certify one geometry with rgsaddle's batched block-Lanczos solver
/// on the mass-weighted vibrational complement.
///
/// `force` maps a Cartesian geometry to its Cartesian gradient; when
/// `force_batch` is non-null and callable, every multi-vector finite-difference
/// probe block goes through `force_batch` in one batched call. When `hvp_gp`
/// is non-null, evaluates analytic GP mean-Hessian vector products with zero
/// true surface calls. When `hvp_gp` is null and `hvp_batch_oracle` (or
/// `hvp_oracle`) is non-null and callable, evaluates analytic oracle
/// Hessian-vector products instead of finite-difference force pairs.
LanczosIndexResult measureLanczosIndex(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    double step, double move,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& force,
    const Eigen::VectorXd* center_gradient = nullptr,
    const Eigen::VectorXi* frozen = nullptr,
    const Eigen::VectorXd* mode_hint = nullptr,
    gpr::GaussianProcessRegression* hvp_gp = nullptr, bool periodic = false,
    bool anchored = false, const NEBHvpOracle* hvp_oracle = nullptr,
    const LanczosForceBatchFn* force_batch = nullptr,
    const NEBHvpBatchOracle* hvp_batch_oracle = nullptr);

}  // namespace detail

/// Classify a float64 Cartesian central-difference Hessian.
/// Column j of `columns` is (g(x + h e_j) - g(x - h e_j)) / (2h).
/// With no frozen atoms the spectrum is the mass-weighted vibrational
/// complement from analyzeStencilIndex, and the resolution is that
/// stencil's resolution. A fixed periodic cell removes only translations.
/// Frozen atoms fix the frame: the spectrum is the
/// mass-weighted moving block, and rigid motion is not removed again.
/// `frozen` is one flag per atom, nonzero when that atom is frozen.
/// `measured` names the stencil directions when the other columns were
/// rebuilt (gpr::optim::analyzeStencilIndex).
inline VibrationalIndexMeasurement indexFromCartesianColumns(
    const Eigen::MatrixXd& columns, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& masses, double move,
    const Eigen::VectorXd* center_gradient = nullptr,
    const Eigen::VectorXi* frozen = nullptr, bool anchored = false,
    const Eigen::MatrixXd* measured = nullptr, bool periodic = false)
{
    VibrationalIndexMeasurement out;
    const Eigen::Index dof = positions.size();
    if (dof == 0 || dof % 3 != 0 || columns.rows() != dof ||
        columns.cols() != dof || masses.size() * 3 != dof ||
        !columns.allFinite() || !positions.allFinite() || !masses.allFinite() ||
        (masses.array() <= 0.0).any()) {
        out.reason = "invalid Hessian";
        return out;
    }
    if (frozen && !anchored) {
        if (frozen->size() != masses.size()) {
            out.reason = "frozen flags do not match the atoms";
            return out;
        }
        if ((frozen->array() != 0).all()) {
            out.reason = "no moving coordinates";
            return out;
        }
    }
    if (dof == 3 && !anchored) {
        out.reason = "no vibrational coordinates";
        return out;
    }
    return detail::measurementFromIndex(
        detail::frameIndex(columns, positions, masses, frozen, anchored,
                           measured, periodic),
        masses, move, center_gradient);
}

/// Float64 central differences of `force` at `positions`. `force` maps a
/// Cartesian geometry to its Cartesian gradient. Two evaluations per
/// stencil direction, and one at the center when the directions are not
/// the coordinate axes and `center_gradient` is not supplied: the removed
/// rigid columns are rebuilt about it. Full measures all 3 coordinates
/// for N=1, and measureVibrationalIndex(frozen, Full) probes all 3N.
/// Vibrational uses gpr::optim::vibrationalStencilDirections: frozen
/// atoms, when flagged, are not displaced. `periodic` keeps the
/// rotations, which are not symmetries of a cell: a free molecule measures
/// 3N-6 directions (3N-5 when linear) and a periodic cell measures 3N-3.
template <typename Force>
VibrationalIndexMeasurement measureVibrationalIndex(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    double step, double move, const Force& force,
    const Eigen::VectorXd* center_gradient = nullptr,
    const Eigen::VectorXi* frozen = nullptr,
    gpr::optim::VibrationalStencil stencil =
        gpr::optim::VibrationalStencil::Full,
    bool periodic = false)
{
    VibrationalIndexMeasurement out;
    const Eigen::Index dof = positions.size();
    if (dof == 0 || dof % 3 != 0 || masses.size() * 3 != dof || !(step > 0.0) ||
        !std::isfinite(step) || !positions.allFinite() || !masses.allFinite() ||
        (masses.array() <= 0.0).any()) {
        out.reason = "invalid geometry";
        return out;
    }
    if (frozen != nullptr && frozen->size() != masses.size()) {
        out.reason = "frozen flags do not match the atoms";
        return out;
    }
    if (stencil == gpr::optim::VibrationalStencil::Lanczos) {
        return detail::measureLanczosIndex(
                   positions, masses, step, move,
                   [&force](const Eigen::VectorXd& point) {
                       return force(point);
                   },
                   center_gradient, frozen, nullptr, nullptr, periodic,
                   /*anchored=*/false)
            .measurement;
    }
    const Eigen::MatrixXd directions = gpr::optim::stencilDirectionsForMode(
        stencil, positions, masses, periodic, /*anchored=*/false, frozen);
    if (directions.cols() == 0) {
        out.reason = "no vibrational coordinates";
        return out;
    }
    const Eigen::MatrixXd points =
        gpr::optim::centralDifferencePoints(positions, step, directions);
    Eigen::MatrixXd actions(dof, directions.cols());
    for (Eigen::Index k = 0; k < directions.cols(); ++k) {
        const Eigen::VectorXd g_plus =
            force(Eigen::VectorXd(points.col(2 * k)));
        const Eigen::VectorXd g_minus =
            force(Eigen::VectorXd(points.col(2 * k + 1)));
        out.force_calls += 2;
        if (g_plus.size() != dof || g_minus.size() != dof ||
            !g_plus.allFinite() || !g_minus.allFinite()) {
            out.reason = "force evaluation failed";
            out.measured = false;
            return out;
        }
        actions.col(k) = (g_plus - g_minus) / (2.0 * step);
    }
    Eigen::VectorXd center;
    if (directions.cols() < dof &&
        !gpr::optim::directionsAreCoordinateAxes(directions)) {
        if (center_gradient != nullptr && center_gradient->size() == dof &&
            center_gradient->allFinite()) {
            center = *center_gradient;
        } else {
            center = force(positions);
            out.force_calls += 1;
        }
    }
    const Eigen::MatrixXd columns = gpr::optim::hessianColumnsFromDirections(
        positions, center, directions, actions);
    if (columns.rows() != dof) {
        out.reason = "Hessian columns cannot be formed";
        return out;
    }
    const Eigen::VectorXd* orient = center_gradient;
    if (orient == nullptr || orient->size() != dof || !orient->allFinite()) {
        if (center.size() == dof && center.allFinite()) orient = &center;
    }
    auto measured = indexFromCartesianColumns(
        columns, positions, masses, move, orient, frozen, false, &directions,
        periodic);
    measured.force_calls = out.force_calls;
    return measured;
}

struct VibrationalIndexDecision {
    bool checked = false;
    bool accept = false;
    /// "surrogate" when the mean Hessian decides the point, "true" when
    /// the float64 stencil does.
    const char* source = "none";
    int true_calls = 0;
    int negative = 0;
    int unresolved = 0;
    double resolution = 0.0;
    /// Mass-weighted vibrational curvatures of the deciding Hessian.
    Eigen::VectorXd curvatures;
    double variance = 0.0;
    double variance_threshold = 0.0;
    Eigen::VectorXd step;
};

/// Ratio of posterior energy variance to fitted noise variance above which
/// the surrogate index of a climbing image is not trusted.
inline constexpr double indexGateVarianceToNoise() noexcept
{
    return 10.0;
}

/// Noise variance a noise-free fit is credited with in that comparison.
inline constexpr double indexGateNoiseFloor() noexcept
{
    return 1e-12;
}

/// Posterior energy variance above which decideVibrationalIndex measures
/// the true stencil: an order of magnitude over the fitted noise.
[[nodiscard]] inline double indexGateVarianceThreshold(
    double noise_variance) noexcept
{
    return indexGateVarianceToNoise() *
           std::max(noise_variance, indexGateNoiseFloor());
}

/// One index decision for a climbing image.
/// The GP mean Hessian is read first and costs no true call. Posterior
/// energy variance is compared with `variance_threshold`
/// (indexGateVarianceThreshold of the fitted noise). A resolved index-1
/// surrogate accepts.
/// The true stencil runs only when that variance is above the threshold
/// or the surrogate reports three or more negative modes. Full, the
/// default, is two force evaluations per Cartesian coordinate and a
/// resolution that includes the rigid columns. Vibrational displaces only
/// the complement; its resolution is the measured block and can call a
/// borderline mode resolved where full leaves it unresolved. A resolved
/// surrogate with fewer
/// negatives than that does not spend true calls and does not refuse:
/// the mean Hessian on the hollow adatom reports two negatives, or none,
/// at a true index-1 saddle.
[[nodiscard]] VibrationalIndexDecision decideVibrationalIndex(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& gradient,
    const gpr::AtomsConfiguration* atoms, gpr::GaussianProcessRegression* gp,
    double variance, double variance_threshold, double move,
    double stencil_step, const NEBOracle* oracle,
    const NEBBatchOracle* batch = nullptr, Eigen::Index batch_chunk = 0,
    gpr::optim::VibrationalStencil stencil =
        gpr::optim::VibrationalStencil::Full,
    const NEBHvpOracle* hvp_oracle = nullptr,
    const NEBHvpBatchOracle* hvp_batch_oracle = nullptr);

/// Directions of a true-oracle Hessian stencil of a band geometry in the
/// frame of `atoms` (masses, frozen atoms, cell), the same frame
/// decideVibrationalIndex and certifyForceStoppedNeb measure in. Null
/// `atoms` is a free molecule with unit masses. Full is every coordinate.
[[nodiscard]] Eigen::MatrixXd oracleStencilDirections(
    const Eigen::VectorXd& positions, const gpr::AtomsConfiguration* atoms,
    gpr::optim::VibrationalStencil stencil =
        gpr::optim::VibrationalStencil::Full);

/// Apply `decision` to a force-converged result. A refusal with outer
/// iterations still below `outer_budget` steps the climbing image and
/// asks the caller to resume. A refusal with the budget spent clears
/// convergence and sets `index_refused`.
void applyVibrationalIndexDecision(GPNEBResult& result,
                                   const VibrationalIndexDecision& decision,
                                   int outer_budget);

/// Outer-iteration cap, including the per-image reading.
[[nodiscard]] int vibrationalIndexOuterBudget(const GPNEBConfig& config,
                                              int n_images);

/// @brief Certify a force-stopped climbing image with an oracle Hessian stencil.
///
/// The force loop has already stopped. Measure one Cartesian stencil (or
/// matrix-free block-Lanczos when configured) and certify a first-order
/// saddle. With more than one negative mode the image leaves along the extra
/// one. With none it rests in a minimum and moves to the barrier beside it
/// (detail::leaveMinimum). ~index_continue~ then asks the caller to resume
/// the band. When `gp` is non-null, its surrogate Hessian mode may refine
/// the Lanczos starting direction alongside the climbing-image band tangent.
void certifyForceStoppedNeb(GPNEBResult& result, NEBOracle& oracle,
                            const GPNEBConfig& config,
                            const gpr::AtomsConfiguration* atoms,
                            gpr::GaussianProcessRegression* gp = nullptr);

/// Give result the session's stencil cache, creating one when the
/// session has none. A null session leaves the result to allocate its
/// own cache inside the certificate.
void shareForceStopStencilCache(ActiveLearningSession* session,
                                GPNEBResult& result);

/// Write the handed stencil where a following saddle reads it: the
/// observation archive the saddle opens as its seed archive.
void writeForceStopHandoff(const std::string& archive_dir,
                           const GPNEBResult& result);

/// A cached stencil for `center`. Empty when the archive has no handoff
/// or the geometry differs. A deferred handoff carries no columns: the
/// saddle measures at the geometry it reaches.
struct ForceStopHandoffStencil {
    Eigen::VectorXd center;
    double step = 0.0;
    bool higher_order = false;
    bool inconclusive = false;
    bool deferred = false;
    Eigen::MatrixXd positions;
    Eigen::MatrixXd gradients;
    std::vector<double> energies;
    /// Lowest Cartesian modes, lowest curvature first.
    Eigen::MatrixXd lowest_modes;
};

[[nodiscard]] std::optional<ForceStopHandoffStencil> readForceStopHandoff(
    const std::string& archive_dir, const Eigen::VectorXd& center);

/// Append stencil rows the saddle has not already stored. Returns the
/// number of rows added. An empty observation takes its width from the
/// handoff.
int appendForceStopObservations(gpr::Observation& observations,
                                const ForceStopHandoffStencil& handoff);

/// Replace `orient`'s single row with the lowest handed mode when that
/// mode matches the row length. Returns false when there is no mode.
bool seedDimerModeFromForceStop(gpr::Coord& orient,
                                const ForceStopHandoffStencil& handoff);

}  // namespace gpr::neb

#endif
