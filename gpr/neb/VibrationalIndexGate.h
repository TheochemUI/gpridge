// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_VIBRATIONAL_INDEX_GATE_H_
#define GPR_NEB_VIBRATIONAL_INDEX_GATE_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/neb/GPNEB.h"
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
            // allowed to keep. Any further negative mode is an escape.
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

inline VibrationalIndexMeasurement measurementFromSpectrum(
    const VibrationalIndexClass& verdict, const Eigen::VectorXd& curvatures,
    double resolution, const Eigen::MatrixXd& cartesian_modes, double move,
    const Eigen::VectorXd* center_gradient)
{
    VibrationalIndexMeasurement out;
    out.measured = true;
    out.pass = verdict.pass;
    out.negative = verdict.negative;
    out.unresolved = verdict.unresolved;
    out.positive = verdict.positive;
    out.soft_mode = verdict.soft_mode;
    out.resolution = resolution;
    out.curvatures = curvatures;
    if (verdict.pass) return out;
    if (verdict.soft_mode < 0 ||
        verdict.soft_mode >= cartesian_modes.cols()) {
        out.reason = "soft mode is not available";
        return out;
    }
    Eigen::VectorXd direction = cartesian_modes.col(verdict.soft_mode);
    const double norm = direction.norm();
    if (!(norm > 0.0) || !direction.allFinite()) {
        out.reason = "soft mode has no Cartesian direction";
        return out;
    }
    direction /= norm;
    if (center_gradient != nullptr &&
        center_gradient->size() == direction.size() &&
        center_gradient->allFinite() && center_gradient->dot(direction) > 0.0)
        direction = -direction;
    if (!(move > 0.0) || !std::isfinite(move)) {
        out.reason = "no step length";
        return out;
    }
    out.step = move * direction;
    return out;
}

inline double stencilResolutionFloor(double antisymmetry, double scale,
                                     Eigen::Index count)
{
    const double floor =
        std::numeric_limits<double>::epsilon() *
        static_cast<double>(std::max<Eigen::Index>(1, count)) *
        std::max(scale, 0.0);
    if (!std::isfinite(antisymmetry) || antisymmetry < 0.0) return floor;
    return std::max(antisymmetry, floor);
}

}  // namespace detail

/// Classify a float64 Cartesian central-difference Hessian.
/// Column j of `columns` is (g(x + h e_j) - g(x - h e_j)) / (2h).
/// With no frozen atoms the spectrum is the mass-weighted vibrational
/// complement from analyzeStencilIndex, and the resolution is that
/// stencil's resolution. Frozen atoms fix the frame: the spectrum is the
/// mass-weighted moving block, and rigid motion is not removed again.
/// `frozen` is one flag per atom, nonzero when that atom is frozen.
inline VibrationalIndexMeasurement indexFromCartesianColumns(
    const Eigen::MatrixXd& columns, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& masses, double move,
    const Eigen::VectorXd* center_gradient = nullptr,
    const Eigen::VectorXi* frozen = nullptr, bool anchored = false)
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
    std::vector<Eigen::Index> moving;
    moving.reserve(static_cast<std::size_t>(dof));
    bool any_frozen = anchored;
    if (anchored) {
        for (Eigen::Index j = 0; j < dof; ++j) moving.push_back(j);
    }
    if (frozen != nullptr && !anchored) {
        if (frozen->size() != masses.size()) {
            out.reason = "frozen flags do not match the atoms";
            return out;
        }
        for (Eigen::Index atom = 0; atom < masses.size(); ++atom) {
            if ((*frozen)(atom) != 0) {
                any_frozen = true;
                continue;
            }
            for (int axis = 0; axis < 3; ++axis)
                moving.push_back(3 * atom + axis);
        }
    }
    if (!any_frozen) {
        if (gpr::optim::vibrationalComplement(positions, masses).cols() == 0) {
            out.reason = "no vibrational coordinates";
            return out;
        }
        const auto index =
            gpr::optim::analyzeStencilIndex(columns, positions, masses);
        if (!index.valid) {
            out.reason = "stencil index is not valid";
            return out;
        }
        Eigen::VectorXd root(dof);
        for (Eigen::Index k = 0; k < dof; ++k)
            root(k) = std::sqrt(masses(k / 3));
        Eigen::MatrixXd cartesian = index.modes;
        for (Eigen::Index j = 0; j < cartesian.cols(); ++j)
            cartesian.col(j) = index.modes.col(j).cwiseQuotient(root);
        return detail::measurementFromSpectrum(
            classifyVibrationalIndex(index.curvatures, index.resolution),
            index.curvatures, index.resolution, cartesian, move,
            center_gradient);
    }
    if (moving.empty()) {
        out.reason = "no moving coordinates";
        return out;
    }
    const Eigen::Index n = static_cast<Eigen::Index>(moving.size());
    Eigen::MatrixXd block(n, n);
    Eigen::VectorXd inv_root(n);
    for (Eigen::Index a = 0; a < n; ++a) {
        inv_root(a) = 1.0 / std::sqrt(masses(moving[static_cast<std::size_t>(a)] / 3));
        for (Eigen::Index b = 0; b < n; ++b)
            block(a, b) = columns(moving[static_cast<std::size_t>(a)],
                                  moving[static_cast<std::size_t>(b)]);
    }
    const Eigen::MatrixXd weight = inv_root * inv_root.transpose();
    const Eigen::MatrixXd antisym =
        (0.5 * (block - block.transpose())).cwiseProduct(weight);
    const Eigen::MatrixXd sym =
        (0.5 * (block + block.transpose())).cwiseProduct(weight);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(sym);
    if (spectrum.info() != Eigen::Success) {
        out.reason = "moving-block eigensolver failed";
        return out;
    }
    const double antisymmetry = antisym.size() == 0
                                    ? 0.0
                                    : Eigen::JacobiSVD<Eigen::MatrixXd>(antisym)
                                          .singularValues()(0);
    const double scale = spectrum.eigenvalues().cwiseAbs().maxCoeff();
    const double resolution =
        detail::stencilResolutionFloor(antisymmetry, scale, n);
    Eigen::MatrixXd cartesian = Eigen::MatrixXd::Zero(dof, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index a = 0; a < n; ++a) {
            const Eigen::Index coord = moving[static_cast<std::size_t>(a)];
            cartesian(coord, j) =
                spectrum.eigenvectors()(a, j) * inv_root(a);
        }
    }
    return detail::measurementFromSpectrum(
        classifyVibrationalIndex(spectrum.eigenvalues(), resolution),
        spectrum.eigenvalues(), resolution, cartesian, move, center_gradient);
}

/// Float64 central differences of `force` at `positions`. `force` maps a
/// Cartesian geometry to its Cartesian gradient. Two evaluations per
/// coordinate. Frozen atoms, when flagged, are not displaced.
template <typename Force>
VibrationalIndexMeasurement measureVibrationalIndex(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& masses,
    double step, double move, const Force& force,
    const Eigen::VectorXd* center_gradient = nullptr,
    const Eigen::VectorXi* frozen = nullptr)
{
    VibrationalIndexMeasurement out;
    const Eigen::Index dof = positions.size();
    if (dof == 0 || dof % 3 != 0 || masses.size() * 3 != dof ||
        !(step > 0.0) || !std::isfinite(step) || !positions.allFinite() ||
        !masses.allFinite() || (masses.array() <= 0.0).any()) {
        out.reason = "invalid geometry";
        return out;
    }
    Eigen::MatrixXd columns = Eigen::MatrixXd::Zero(dof, dof);
    std::vector<Eigen::Index> probe;
    if (frozen == nullptr) {
        probe.resize(static_cast<std::size_t>(dof));
        for (Eigen::Index j = 0; j < dof; ++j) probe[static_cast<std::size_t>(j)] = j;
    } else {
        if (frozen->size() != masses.size()) {
            out.reason = "frozen flags do not match the atoms";
            return out;
        }
        for (Eigen::Index atom = 0; atom < masses.size(); ++atom) {
            if ((*frozen)(atom) != 0) continue;
            for (int axis = 0; axis < 3; ++axis)
                probe.push_back(3 * atom + axis);
        }
    }
    for (const Eigen::Index j: probe) {
        Eigen::VectorXd plus = positions;
        Eigen::VectorXd minus = positions;
        plus(j) += step;
        minus(j) -= step;
        const Eigen::VectorXd g_plus = force(plus);
        const Eigen::VectorXd g_minus = force(minus);
        out.force_calls += 2;
        if (g_plus.size() != dof || g_minus.size() != dof ||
            !g_plus.allFinite() || !g_minus.allFinite()) {
            out.reason = "force evaluation failed";
            out.measured = false;
            return out;
        }
        columns.col(j) = (g_plus - g_minus) / (2.0 * step);
    }
    auto measured = indexFromCartesianColumns(columns, positions, masses, move,
                                              center_gradient, frozen);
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
    double variance = 0.0;
    double variance_threshold = 0.0;
    Eigen::VectorXd step;
};

/// Ratio of posterior energy variance to fitted noise variance above which
/// the surrogate index of a climbing image is not trusted.
inline constexpr double indexGateVarianceToNoise() noexcept { return 10.0; }

/// Noise variance a noise-free fit is credited with in that comparison.
inline constexpr double indexGateNoiseFloor() noexcept { return 1e-12; }

/// Posterior energy variance above which decideVibrationalIndex measures
/// the true stencil: an order of magnitude over the fitted noise.
[[nodiscard]] inline double indexGateVarianceThreshold(
    double noise_variance) noexcept
{
    return indexGateVarianceToNoise() *
           std::max(noise_variance, indexGateNoiseFloor());
}

/// Sign of one directional curvature against a resolution already in hand.
/// Positive and negative are strict, the same rule as classifyVibrationalIndex.
enum class DirectionalCurvatureSign { Unresolved, Positive, Negative };

[[nodiscard]] inline DirectionalCurvatureSign classifyDirectionalCurvature(
    double force_curvature, double resolution) noexcept
{
    if (!std::isfinite(force_curvature) || !std::isfinite(resolution) ||
        resolution < 0.0)
        return DirectionalCurvatureSign::Unresolved;
    if (force_curvature > resolution) return DirectionalCurvatureSign::Positive;
    if (force_curvature < -resolution)
        return DirectionalCurvatureSign::Negative;
    return DirectionalCurvatureSign::Unresolved;
}

/// Resolution of a two-force directional curvature (Liu, Wang and Shen,
/// arXiv:2611.21489). The two displacements already give the force estimate
/// k_F and, with the centre energy, the energy estimate k_E. Their
/// disagreement is the measurement's own noise. The epsilon floor is the
/// stencil's. A reported force-noise RMS is carried to a curvature by the
/// stencil step and the length of the Cartesian displacement. No separate
/// threshold is introduced.
[[nodiscard]] inline double directionalCurvatureResolution(
    double force_curvature, double energy_curvature, double step,
    double displacement_norm, double force_noise_rms) noexcept
{
    double disagreement = 0.0;
    if (std::isfinite(force_curvature) && std::isfinite(energy_curvature))
        disagreement = std::abs(force_curvature - energy_curvature);
    const double energy_scale =
        std::isfinite(energy_curvature) ? std::abs(energy_curvature) : 0.0;
    const double scale = std::max(std::abs(force_curvature), energy_scale);
    const double floor =
        std::numeric_limits<double>::epsilon() * std::max(scale, 0.0);
    double noise = 0.0;
    if (std::isfinite(force_noise_rms) && force_noise_rms > 0.0 &&
        step > 0.0 && std::isfinite(displacement_norm) &&
        displacement_norm > 0.0)
        noise = force_noise_rms * displacement_norm / step;
    return std::max(disagreement, std::max(floor, noise));
}

/// Early reject from two-force directional curvatures. `reject` is set only
/// when the probes prove the geometry is not index-1: the dimer mode's
/// mass-weighted curvature is clearly positive, or the larger Ritz curvature
/// of the dimer mode and a second direction is below minus the pair's
/// asymmetry (Courant--Fischer, the same test as probePairRitz). The screen
/// never accepts a saddle. An unresolved sign leaves `reject` false and the
/// caller measures the Hessian.
struct DirectionalCurvatureScreen {
    bool measured = false;
    bool reject = false;
    int calls = 0;
    int negative = 0;
    double curvature = std::numeric_limits<double>::quiet_NaN();
    double second = std::numeric_limits<double>::quiet_NaN();
    double resolution = std::numeric_limits<double>::quiet_NaN();
    double asymmetry = 0.0;
    /// Cartesian step along the offending direction, signed downhill.
    Eigen::VectorXd step;
    const char* reason = "";
};

namespace detail {

inline bool massWeightedProbeDirection(const Eigen::VectorXd& cartesian,
                                       const Eigen::VectorXd& root,
                                       Eigen::VectorXd& y, Eigen::VectorXd& x)
{
    if (cartesian.size() != root.size() || !cartesian.allFinite()) return false;
    y = root.cwiseProduct(cartesian);
    if (!(y.norm() > 0.0) || !y.allFinite()) return false;
    y.normalize();
    x = y.cwiseQuotient(root);
    return x.allFinite() && x.norm() > 0.0;
}

inline Eigen::VectorXd downhillStep(const Eigen::VectorXd& direction,
                                    const Eigen::VectorXd* gradient,
                                    double move)
{
    if (!(move > 0.0) || !std::isfinite(move)) return {};
    Eigen::VectorXd unit = direction;
    const double norm = unit.norm();
    if (!(norm > 0.0) || !unit.allFinite()) return {};
    unit /= norm;
    if (gradient != nullptr && gradient->size() == unit.size() &&
        gradient->allFinite() && gradient->dot(unit) > 0.0)
        unit = -unit;
    return move * unit;
}

}  // namespace detail

/// Two oracle evaluations along `dimer_mode`, and two more along
/// `second_mode` when the dimer mode is clearly negative and a second
/// direction was supplied. Curvatures are mass-weighted Rayleigh quotients,
/// the units of the vibrational index. `oracle` maps a geometry to
/// (energy, gradient).
template <typename Oracle>
DirectionalCurvatureScreen screenDirectionalCurvature(
    const Eigen::VectorXd& center, const Eigen::VectorXd& masses,
    const Eigen::VectorXd& dimer_mode, const Eigen::VectorXd* second_mode,
    const Eigen::VectorXd* center_gradient, double center_energy, double step,
    double move, double force_noise_rms, const Oracle& oracle)
{
    DirectionalCurvatureScreen out;
    const Eigen::Index dof = center.size();
    if (dof == 0 || dof % 3 != 0 || masses.size() * 3 != dof ||
        dimer_mode.size() != dof || !(step > 0.0) || !std::isfinite(step) ||
        !center.allFinite() || !masses.allFinite() ||
        (masses.array() <= 0.0).any() || !dimer_mode.allFinite()) {
        out.reason = "invalid directional probe";
        return out;
    }
    Eigen::VectorXd root(dof);
    for (Eigen::Index k = 0; k < dof; ++k)
        root(k) = std::sqrt(masses(k / 3));
    Eigen::VectorXd yu;
    Eigen::VectorXd xu;
    if (!detail::massWeightedProbeDirection(dimer_mode, root, yu, xu)) {
        out.reason = "dimer mode has no direction";
        return out;
    }
    const auto sample_at = [&](const Eigen::VectorXd& point, double& energy,
                               Eigen::VectorXd& gradient) {
        const auto sample = oracle(point);
        ++out.calls;
        if (!std::isfinite(sample.first) || sample.second.size() != dof ||
            !sample.second.allFinite())
            return false;
        energy = sample.first;
        gradient = sample.second;
        return true;
    };
    double energy_plus = 0.0;
    double energy_minus = 0.0;
    Eigen::VectorXd gradient_plus;
    Eigen::VectorXd gradient_minus;
    if (!sample_at(center + step * xu, energy_plus, gradient_plus) ||
        !sample_at(center - step * xu, energy_minus, gradient_minus)) {
        out.reason = "force evaluation failed";
        return out;
    }
    out.measured = true;
    const Eigen::VectorXd hu =
        ((gradient_plus - gradient_minus) / (2.0 * step)).cwiseQuotient(root);
    out.curvature = yu.dot(hu);
    const double energy_curvature =
        std::isfinite(center_energy)
            ? (energy_plus + energy_minus - 2.0 * center_energy) / (step * step)
            : std::numeric_limits<double>::quiet_NaN();
    out.resolution = directionalCurvatureResolution(
        out.curvature, energy_curvature, step, xu.norm(), force_noise_rms);
    const auto sign =
        classifyDirectionalCurvature(out.curvature, out.resolution);
    if (sign == DirectionalCurvatureSign::Positive) {
        // The dimer mode is the search's lowest-curvature direction. A
        // clearly positive curvature there is not an index-1 saddle.
        out.reject = true;
        out.negative = 0;
        out.reason = "dimer mode curvature is positive";
        out.step = detail::downhillStep(xu, center_gradient, move);
        return out;
    }
    if (sign != DirectionalCurvatureSign::Negative || second_mode == nullptr ||
        second_mode->size() != dof || !second_mode->allFinite())
        return out;
    Eigen::VectorXd yv = root.cwiseProduct(*second_mode);
    if (!(yv.norm() > 0.0) || !yv.allFinite()) return out;
    yv.normalize();
    yv -= yu.dot(yv) * yu;
    // Same dependence cutoff probePairRitz uses when a direction already
    // lies in the span of the previous one.
    if (!(yv.norm() > 1e-8)) return out;
    yv.normalize();
    const Eigen::VectorXd xv = yv.cwiseQuotient(root);
    double energy_second_plus = 0.0;
    double energy_second_minus = 0.0;
    Eigen::VectorXd gradient_second_plus;
    Eigen::VectorXd gradient_second_minus;
    if (!sample_at(center + step * xv, energy_second_plus,
                   gradient_second_plus) ||
        !sample_at(center - step * xv, energy_second_minus,
                   gradient_second_minus)) {
        out.reason = "force evaluation failed";
        out.measured = false;
        return out;
    }
    const Eigen::VectorXd hv =
        ((gradient_second_plus - gradient_second_minus) / (2.0 * step))
            .cwiseQuotient(root);
    const double diagonal = yv.dot(hv);
    const double coupling_uv = yu.dot(hv);
    const double coupling_vu = yv.dot(hu);
    const double coupling = 0.5 * (coupling_uv + coupling_vu);
    const double radius = std::hypot(0.5 * (out.curvature - diagonal), coupling);
    const double lower = 0.5 * (out.curvature + diagonal) - radius;
    const double upper = 0.5 * (out.curvature + diagonal) + radius;
    out.second = upper;
    out.asymmetry = 0.5 * std::abs(coupling_uv - coupling_vu);
    if (!std::isfinite(lower) || !std::isfinite(upper)) return out;
    // The larger Ritz value below minus the asymmetry proves a second
    // negative mode. That is index 2 or higher, not index-1.
    if (!(upper < -out.asymmetry)) return out;
    out.reject = true;
    out.negative = 2;
    out.resolution = out.asymmetry;
    out.reason = "two negative directions";
    Eigen::Vector2d soft(coupling, upper - out.curvature);
    if (!(soft.norm() > 0.0)) soft = Eigen::Vector2d(upper - diagonal, coupling);
    if (!(soft.norm() > 0.0)) soft = Eigen::Vector2d(0.0, 1.0);
    soft.normalize();
    out.step = detail::downhillStep(soft(0) * xu + soft(1) * xv, center_gradient,
                                    move);
    return out;
}

/// One index decision for a climbing image.
/// The GP mean Hessian is read first and costs no true call. Posterior
/// energy variance is compared with `variance_threshold`
/// (indexGateVarianceThreshold of the fitted noise). A resolved index-1
/// surrogate accepts.
/// The true stencil, two force evaluations per Cartesian coordinate,
/// runs only when that variance is above the threshold or the surrogate
/// reports three or more negative modes. A resolved surrogate with fewer
/// negatives than that does not spend true calls and does not refuse:
/// the mean Hessian on the hollow adatom reports two negatives, or none,
/// at a true index-1 saddle.
/// `curvature_prescreen` buys the two-force screen before the true stencil
/// and only when that stencil would otherwise be measured. A rejection
/// skips the stencil. The screen does not accept: an index-1 claim still
/// comes from the measured Hessian. `reaction_mode` is the dimer direction
/// (the band tangent when the dimer has not stored one). `center_energy`
/// is the energy already known at `positions`, used for k_E. `force_noise_rms`
/// is the oracle force-noise RMS when the run has one, else 0.
[[nodiscard]] VibrationalIndexDecision decideVibrationalIndex(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& gradient,
    const gpr::AtomsConfiguration* atoms, gpr::GaussianProcessRegression* gp,
    double variance, double variance_threshold, double move,
    double stencil_step, const NEBOracle* oracle,
    const NEBBatchOracle* batch = nullptr, Eigen::Index batch_chunk = 0,
    bool curvature_prescreen = false,
    const Eigen::VectorXd* reaction_mode = nullptr,
    double center_energy = std::numeric_limits<double>::quiet_NaN(),
    double force_noise_rms = 0.0);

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

/// The force loop has already stopped. Measure one Cartesian stencil,
/// certify a first-order saddle, and refine only along a soft mode when
/// the stencil has more than one negative mode. Does not resume the band.
void certifyForceStoppedNeb(GPNEBResult& result, NEBOracle& oracle,
                            const GPNEBConfig& config,
                            const gpr::AtomsConfiguration* atoms);

/// Drop the in-process stencil cache. Tests use this so a previous
/// geometry cannot satisfy a later count.
void resetForceStopStencilCache();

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
