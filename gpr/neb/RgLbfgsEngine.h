// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_RG_LBFGS_ENGINE_H_
#define GPR_NEB_RG_LBFGS_ENGINE_H_

#if defined(__has_include)
#if !__has_include(<rgmin.h>)
#error "gpridge requires rgmin include/rgmin.h"
#endif
#endif
#include <rgmin.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <numeric>
#include <optional>
#include <vector>

#include "../ml/RgminAbi.h"
#ifdef GPR_RG_LBFGS_ENGINE_TEST
#include <limits>
#endif

#include "../optimization/LBFGS.h"
#include "GPNEB.h"

namespace gpr {
namespace neb {
namespace detail {

#ifdef GPR_RG_LBFGS_ENGINE_TEST
/// Test injects dest search_direction fail after push_pair and
/// observes the last rg-admitted (s, y).
struct RgLbfgsEngineTestAccess {
    static void poisonNextSearchGrad()
    {
        poison() = true;
    }
    static bool takePoisonSearchGrad()
    {
        const bool set = poison();
        poison() = false;
        return set;
    }
    static void recordPushedPair(const Eigen::VectorXd& s,
                                 const Eigen::VectorXd& y)
    {
        lastS() = s;
        lastY() = y;
        havePair() = true;
    }
    static void clearPushedPair()
    {
        lastS().resize(0);
        lastY().resize(0);
        havePair() = false;
    }
    static bool havePushedPair()
    {
        return havePair();
    }
    static const Eigen::VectorXd& lastPushedS()
    {
        return lastS();
    }
    static const Eigen::VectorXd& lastPushedY()
    {
        return lastY();
    }

private:
    static bool& poison()
    {
        static bool flag = false;
        return flag;
    }
    static bool& havePair()
    {
        static bool flag = false;
        return flag;
    }
    static Eigen::VectorXd& lastS()
    {
        static Eigen::VectorXd v;
        return v;
    }
    static Eigen::VectorXd& lastY()
    {
        static Eigen::VectorXd v;
        return v;
    }
};
#endif

/// BandRelaxationEngine over dest RGMIN_LBFGS two-loop.
/// dest search_direction produces d = -H g. Host stepPositions
/// applies the rg-atom-clipped displacement so geodesic /
/// inactive-image / min-distance retraction stay on the host.
/// The next outer pushes s = x+ - x and y = g+ - g at that
/// host-retracted geometry; dest never records a rg-trial s
/// against a retracted y. Production gpNEB constructs this
/// engine and passes GlobalLBFGSOptions so
/// lbfgs_angle_reset and lbfgs_distance_reset clear dest
/// history the same way InternalLbfgsEngine does. A
/// non-positive host s.y forgets dest pairs and takes the
/// same limitMotion(1000.0 * force, max_move) force step.
/// A host pair with non-finite or abs(s.y) < 1e-30 is not pushed
/// to dest, matching GlobalLBFGSOptimizer::update so dest rho
/// is never 1/0.
/// setCurvatureExclusion removes a nonpositive contribution from that
/// segment in dest (s, y), matching GlobalLBFGSOptimizer::update. Positive
/// climbing-image curvature remains in the history. Negative offset disables.
/// A finite positive third argument to step() is the host
/// measured first-step inverse curvature
/// (adjacent_mep_recovery.takeMeasuredInverseCurvature). dest
/// search_direction stays dest istep=1.0; the host applies that
/// H0 on iteration 0 the same way InternalLbfgsEngine does.
/// options_.auto_scale and options_.finite_difference are the
/// same knobs InternalLbfgsEngine reads: iteration 0 without a
/// measured H0 probes a host H0 along the force, and a rg-
/// admissible pair updates host H0 via
/// barzilaiBorweinInverseScale for hostProposed and resets.
/// options_.sketch_history / options_.sketch_seed are the same
/// pair-sketch knobs GlobalLBFGSOptimizer::getStep reads: when
/// 0 < sketch_history < dest/host pair count, dest
/// search_direction and hostProposed two-loop a uniform
/// chronological subset of that many pairs (splitmix64,
/// seeded once). 0 or k >= pair count keeps every dest pair.
/// step() emits the shared one-shot max_move > 0.2 A warning.
/// Dest reject after a planted retract restores through
/// stepPositions, not a raw setPositions of the pre-step snapshot.
class RgLbfgsEngine final : public BandRelaxationEngine {
public:
    explicit RgLbfgsEngine(std::size_t memory = 20)
        : memory_(memory == 0 ? 20 : memory)
    {
        options_.memory = static_cast<int>(memory_);
    }
    explicit RgLbfgsEngine(GlobalLBFGSOptions options)
        : options_(options),
          memory_(options.memory > 0 ? static_cast<std::size_t>(options.memory)
                                     : 20)
    {
    }
    ~RgLbfgsEngine() override
    {
        release();
    }

    RgLbfgsEngine(const RgLbfgsEngine&) = delete;
    RgLbfgsEngine& operator=(const RgLbfgsEngine&) = delete;

    void reset() override
    {
        ++reset_generation_;
        iteration_ = 0;
        clearHostPair();
        clearHostHistory();
        curvature_cap_.reset();
        if (solver_ != nullptr) rgmin_solver_forget(solver_);
    }

    bool step(
        GlobalLBFGSObjective& objective, double max_move,
        std::optional<double> initial_inverse_curvature = std::nullopt) override
    {
        emitMaxMoveTrustRegionWarning(max_move, max_move_warned_);
        const double configured_move = max_move;
        // The host's refresh re-enters reset() when the climbing marker
        // moves; the step commits its bookkeeping only if no reset
        // happened meanwhile.
        const std::uint64_t generation = reset_generation_;
        if (!objective.refresh(false)) return false;
        const Eigen::VectorXd pos = objective.positions();
        if (pos.size() <= 0) return false;
        const Eigen::VectorXd force = objective.force();
        if (force.size() != pos.size() || !pos.allFinite() ||
            !force.allFinite()) {
            return false;
        }
        ensure(static_cast<std::size_t>(pos.size()));
        if (solver_ == nullptr) return false;

        const bool use_measured_curvature =
            iteration_ == 0 && initial_inverse_curvature.has_value() &&
            std::isfinite(*initial_inverse_curvature) &&
            *initial_inverse_curvature > 0.0;
        double host_h0 = use_measured_curvature ? *initial_inverse_curvature
                                                : fallbackInverseCurvature();

        const Eigen::VectorXd grad = -force;
        const std::size_t n = static_cast<std::size_t>(pos.size());
        bool pushed_pair = false;
        bool curvature_rejected = false;
        Eigen::VectorXd dir(pos.size());
        if (have_previous_ && previous_x_.size() == pos.size() &&
            previous_g_.size() == grad.size()) {
            Eigen::VectorXd s = objective.difference(pos, previous_x_);
            Eigen::VectorXd y = grad - previous_g_;
            if (s.size() == pos.size() && y.size() == pos.size()) {
                applyCurvatureExclusion(s, y);
                double step_kappa = 0.0;
                const double pair_ss = s.squaredNorm();
                const double pair_sy = s.dot(y);
                if (pair_ss > 0.0 && pair_sy > 0.0 && std::isfinite(pair_sy)) {
                    step_kappa = pair_sy / pair_ss;
                }
                max_move = curvature_cap_.resolve(configured_move, step_kappa,
                                                  objective.maxMotion(force),
                                                  options_.newton_agreement);
                // Host Internal L-BFGS (GPNEB.cpp getStep) drops a
                // non-positive force secant, clears history, and takes
                // a bounded force step. rgmin refuses sy <= 0 and
                // would otherwise two-loop on leftover dest pairs.
                // The shared CI block policy preserves admissible reflected
                // curvature before the full-pair check.
                if (hostCurvatureRejected(s, y)) {
                    if (solver_ != nullptr) rgmin_solver_forget(solver_);
                    clearHostHistory();
                    dir = objective.limitMotion(1000.0 * force, max_move);
                    curvature_rejected = true;
                } else if (s.allFinite() && y.allFinite()) {
                    const double sy = s.dot(y);
                    // Host GlobalLBFGSOptimizer::update skips a pair
                    // when rho is undefined. dest two-loop must not
                    // ingest that pair either.
                    if (rgRhoDefined(sy)) {
                        (void)rgmin_solver_push_pair(solver_, s.data(),
                                                     y.data(), n);
                        recordHostPair(s, y);
#ifdef GPR_RG_LBFGS_ENGINE_TEST
                        RgLbfgsEngineTestAccess::recordPushedPair(s, y);
#endif
                        pushed_pair = true;
                        if (options_.auto_scale) {
                            host_h0 = gpr::optim::barzilaiBorweinInverseScale(
                                s, y, host_h0);
                        }
                    }
                }
            }
        }

        if (!curvature_rejected) {
            bool host_fallback = false;
            if (iteration_ == 0 && !use_measured_curvature &&
                options_.auto_scale && options_.finite_difference > 0.0) {
                host_fallback = !probeFiniteDifferenceH0(
                    objective, max_move, pos, force, dir, host_h0);
            }
            if (!host_fallback) {
                const std::vector<std::size_t> sketch_idx = fillSketchIndices();
                const bool sketched = !sketch_idx.empty();
                if (sketched) {
                    if (solver_ != nullptr) rgmin_solver_forget(solver_);
                    loadRgPairs(sketch_idx);
                }
#ifdef GPR_RG_LBFGS_ENGINE_TEST
                const double* rg_grad = grad.data();
                Eigen::VectorXd poisoned_grad;
                if (RgLbfgsEngineTestAccess::takePoisonSearchGrad()) {
                    poisoned_grad = Eigen::VectorXd::Constant(
                        pos.size(), std::numeric_limits<double>::quiet_NaN());
                    rg_grad = poisoned_grad.data();
                }
                const rgmin_status_t st = rgmin_solver_search_direction(
                    solver_, rg_grad, dir.data(), n);
#else
                const rgmin_status_t st = rgmin_solver_search_direction(
                    solver_, grad.data(), dir.data(), n);
#endif
                if (sketched) {
                    if (solver_ != nullptr) rgmin_solver_forget(solver_);
                    loadRgPairs({});
                }
                if (st != RGMIN_SUCCESS || !dir.allFinite()) {
                    rejectPushedRgPair(pushed_pair);
                    return false;
                }
                // dest empty-history search_direction is d = -g = force
                // (ctrl.istep=1.0). InternalLbfgsEngine first step is
                // H0 * force. Scale dest dir by the host measured H0 or
                // the auto-scale FD probe so dest production takes the
                // same first-step scale. dest istep stays 1.0.
                if (use_measured_curvature ||
                    (iteration_ == 0 && options_.auto_scale &&
                     options_.finite_difference > 0.0)) {
                    dir *= host_h0;
                }
                const Eigen::VectorXd host_proposed =
                    hostProposed(force, host_h0, sketch_idx);
                if (!applyHostResets(objective, max_move, force, dir,
                                     host_proposed, host_h0)) {
                    dir = clipAtomMaxmove(dir, max_move);
                }
            }
        }
        if (!dir.allFinite()) {
            rejectPushedRgPair(pushed_pair);
            return false;
        }

        const Eigen::VectorXd next = objective.stepPositions(pos, dir);
        if (!next.allFinite() || next.size() != pos.size()) {
            rejectPushedRgPair(pushed_pair);
            return false;
        }
        objective.setPositions(next);
        if (!objective.refresh(false)) {
            restoreThroughStepPositions(objective, pos);
            (void)objective.refresh(false);
            rejectPushedRgPair(pushed_pair);
            return false;
        }
        // Commit the pair and the counter only after the post-step refresh:
        // a reset landing there has cleared both books, and a rejected step
        // must not leave a half-committed previous point behind.
        if (reset_generation_ != generation) return true;
        curvature_cap_.observe(objective.maxMotion(dir), configured_move,
                               objective.maxMotion(force));
        previous_x_ = pos;
        previous_g_ = grad;
        have_previous_ = true;
        ++iteration_;
        return true;
    }

    void rebuildSketchedH0(
        const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>&,
        int) override
    {
    }
    void setCurvatureExclusion(Eigen::Index offset,
                               Eigen::Index len) noexcept override
    {
        curvature_exclude_offset_ = offset;
        curvature_exclude_len_ = len;
    }
    [[nodiscard]] int iteration() const override
    {
        return iteration_;
    }
    [[nodiscard]] int historySize() const override
    {
        return static_cast<int>(s_hist_.size());
    }
    [[nodiscard]] double lastCurvatureDot() const override
    {
        return s_hist_.empty() ? 0.0 : s_hist_.back().dot(y_hist_.back());
    }
    [[nodiscard]] double lastCurvatureScale() const override
    {
        if (s_hist_.empty()) return 0.0;
        const double ss = s_hist_.back().squaredNorm();
        if (!(ss > 0.0) || !std::isfinite(ss)) return 0.0;
        const double scale = lastCurvatureDot() / ss;
        return std::isfinite(scale) && scale > 0.0 ? scale : 0.0;
    }

private:
    /// dest scale_step_atom: scale the whole step so the largest
    /// per-atom (or leftover) displacement is at most cap.
    /// Unweighted Cartesian Angstrom; the step is not divided by mass.
    static Eigen::VectorXd clipAtomMaxmove(const Eigen::VectorXd& step,
                                           double cap)
    {
        if (!(cap > 0.0) || !std::isfinite(cap) || step.size() == 0 ||
            !step.allFinite())
            return step;
        // norm() is sqrt of a sum of squares. Entries near 1e200 are finite,
        // but the sum overflows, so norm() is +Inf, cap/Inf is 0, and
        // step * 0 is a finite zero step that the caller then accepts.
        // Divide by the largest absolute entry first. The scaled atom
        // norms are then O(1) and cannot overflow.
        const double max_abs = step.cwiseAbs().maxCoeff();
        if (!(max_abs > 0.0) || !std::isfinite(max_abs)) return step;
        const Eigen::VectorXd unit = step / max_abs;
        const Eigen::Index n = unit.size();
        double max_atom = 0.0;
        Eigen::Index i = 0;
        while (i + 3 <= n) {
            max_atom = std::max(max_atom, unit.segment<3>(i).norm());
            i += 3;
        }
        if (i < n) max_atom = std::max(max_atom, unit.tail(n - i).norm());
        if (!(max_atom > 0.0) || !std::isfinite(max_atom)) return step;
        if (max_abs * max_atom <= cap) return step;
        return unit * (cap / max_atom);
    }

    [[nodiscard]] double fallbackInverseCurvature() const
    {
        const double H0 = options_.inverse_curvature;
        return (H0 > 0.0 && std::isfinite(H0)) ? H0 : 0.01;
    }

    /// Iteration-0 auto-scale FD probe. Matches
    /// GlobalLBFGSOptimizer::getStep: restore the host geometry after
    /// the probe, set host_h0 = 1/C, and return true so dest empty
    /// search_direction is scaled by that H0. A failed or non-positive
    /// probe writes the host fallback into dir and returns false.
    bool probeFiniteDifferenceH0(GlobalLBFGSObjective& objective,
                                 double max_move,
                                 const Eigen::VectorXd& positions,
                                 const Eigen::VectorXd& force,
                                 Eigen::VectorXd& dir, double& host_h0)
    {
        const double force_norm = force.norm();
        if (!(force_norm > 0.0) || !std::isfinite(force_norm)) return true;
        const Eigen::VectorXd unit = force / force_norm;
        const Eigen::VectorXd probed = objective.stepPositions(
            positions, options_.finite_difference * unit);
        if (!probed.allFinite() || probed.size() != positions.size()) {
            dir = objective.limitMotion(host_h0 * force, max_move);
            return false;
        }
        objective.setPositions(probed);
        if (!objective.refresh(true)) {
            objective.setPositions(positions);
            (void)objective.refresh(false);
            dir = objective.limitMotion(host_h0 * force, max_move);
            return false;
        }
        const Eigen::VectorXd gradient_delta = -objective.force() + force;
        const double C = gradient_delta.dot(unit) / options_.finite_difference;
        objective.setPositions(positions);
        if (!objective.refresh(false)) {
            dir = objective.limitMotion(host_h0 * force, max_move);
            return false;
        }
        host_h0 = (std::abs(C) < 1e-300) ? -1.0 : 1.0 / C;
        if (!(host_h0 > 0.0) || !std::isfinite(host_h0)) {
            if (solver_ != nullptr) rgmin_solver_forget(solver_);
            clearHostHistory();
            dir = objective.limitMotion(1000.0 * force, max_move);
            return false;
        }
        return true;
    }

    static bool obtuseToForce(const Eigen::VectorXd& proposed,
                              const Eigen::VectorXd& force)
    {
        const double proposed_norm = proposed.norm();
        const double force_norm = force.norm();
        if (!(proposed_norm > 0.0) || !(force_norm > 0.0)) return false;
        // Exact algebraic sign test: angle > 90 deg iff proposed . force < 0.
        return proposed.dot(force) < 0.0;
    }

    static bool hostCurvatureRejected(const Eigen::VectorXd& s,
                                      const Eigen::VectorXd& y)
    {
        const double sy = s.dot(y);
        const double y_norm2 = y.squaredNorm();
        return !(sy > 0.0) || !std::isfinite(sy) || !(y_norm2 > 0.0) ||
               !std::isfinite(y_norm2);
    }

    /// Host update skips a pair when rho = 1/(s.y) is undefined.
    static bool rgRhoDefined(double sy)
    {
        return std::isfinite(sy) && std::abs(sy) >= 1e-30;
    }

    /// Apply the same CI secant policy used by the internal band engine.
    void applyCurvatureExclusion(Eigen::VectorXd& s, Eigen::VectorXd& y) const
    {
        gpr::optim::excludeNonPositiveCurvatureBlock(
            s, y, curvature_exclude_offset_, curvature_exclude_len_);
    }

    void recordHostPair(const Eigen::VectorXd& s, const Eigen::VectorXd& y)
    {
        const double sy = s.dot(y);
        // eOn / InternalLbfgsEngine admit every non-degenerate pair so
        // a climbing or non-conservative y can make the host two-loop
        // ascent; rgmin drops sy <= 0, so the host book is what
        // angle_reset inspects.
        if (!rgRhoDefined(sy)) return;
        s_hist_.push_back(s);
        y_hist_.push_back(y);
        rho_hist_.push_back(1.0 / sy);
        const int memory = std::max(
            1, std::min(options_.memory,
                        static_cast<int>(std::max<Eigen::Index>(1, s.size()))));
        while (static_cast<int>(s_hist_.size()) > memory) {
            s_hist_.pop_front();
            y_hist_.pop_front();
            rho_hist_.pop_front();
        }
    }

    /// Empty idx uses the full dest/host book. Non-empty idx is the
    /// chronological sketch GlobalLBFGSOptimizer::getStep two-loops.
    [[nodiscard]] Eigen::VectorXd hostProposed(
        const Eigen::VectorXd& force, double H0,
        const std::vector<std::size_t>& sketch_idx) const
    {
        if (sketch_idx.empty()) {
            const Eigen::VectorXd z = gpr::optim::twoLoopRecursion(
                s_hist_, y_hist_, rho_hist_, force, H0);
            return -z;
        }
        std::deque<Eigen::VectorXd> s_sk, y_sk;
        std::deque<double> rho_sk;
        for (const std::size_t i: sketch_idx) {
            s_sk.push_back(s_hist_[i]);
            y_sk.push_back(y_hist_[i]);
            rho_sk.push_back(rho_hist_[i]);
        }
        const Eigen::VectorXd z =
            gpr::optim::twoLoopRecursion(s_sk, y_sk, rho_sk, force, H0);
        return -z;
    }

    /// Same Fisher-Yates / splitmix64 subset as
    /// GlobalLBFGSOptimizer::getStep. Empty when sketching is off or
    /// k >= dest/host pair count.
    [[nodiscard]] std::vector<std::size_t> fillSketchIndices()
    {
        const int k_sketch = options_.sketch_history;
        const std::size_t m = s_hist_.size();
        if (k_sketch <= 0 || k_sketch >= static_cast<int>(m)) return {};
        if (sketch_rng_state_ == 0) {
            sketch_rng_state_ =
                options_.sketch_seed != 0 ? options_.sketch_seed : 1ULL;
        }
        std::vector<std::size_t> idx(m);
        std::iota(idx.begin(), idx.end(), std::size_t{0});
        for (std::size_t i = 0; i < static_cast<std::size_t>(k_sketch); ++i) {
            sketch_rng_state_ += 0x9E3779B97F4A7C15ULL;
            uint64_t z64 = sketch_rng_state_;
            z64 = (z64 ^ (z64 >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z64 = (z64 ^ (z64 >> 27)) * 0x94D049BB133111EBULL;
            z64 = z64 ^ (z64 >> 31);
            const std::size_t pick = i + (z64 % (m - i));
            std::swap(idx[i], idx[pick]);
        }
        std::sort(idx.begin(), idx.begin() + k_sketch);
        idx.resize(static_cast<std::size_t>(k_sketch));
        return idx;
    }

    /// Empty idx reloads dest from the full host book. dest
    /// search_direction then two-loops only the sketched pairs.
    void loadRgPairs(const std::vector<std::size_t>& idx)
    {
        if (solver_ == nullptr) return;
        const std::size_t n = dim_;
        if (idx.empty()) {
            for (std::size_t i = 0; i < s_hist_.size(); ++i) {
                (void)rgmin_solver_push_pair(solver_, s_hist_[i].data(),
                                             y_hist_[i].data(), n);
            }
            return;
        }
        for (const std::size_t i: idx) {
            (void)rgmin_solver_push_pair(solver_, s_hist_[i].data(),
                                         y_hist_[i].data(), n);
        }
    }

    /// Host distance reset (dest proposal hits max_move) and angle
    /// reset (>90 deg dest dir or host two-loop) drop dest history
    /// and take the scalar-H0 force step InternalLbfgsEngine uses.
    /// Returns true when a reset replaced dir.
    bool applyHostResets(GlobalLBFGSObjective& objective, double max_move,
                         const Eigen::VectorXd& force, Eigen::VectorXd& dir,
                         const Eigen::VectorXd& host_proposed, double H0)
    {
        const double proposed_motion = objective.maxMotion(dir);
        bool reset = false;
        if (options_.distance_reset && max_move > 0.0 &&
            std::isfinite(max_move) && std::isfinite(proposed_motion) &&
            proposed_motion >= max_move) {
            reset = true;
        }
        if (!reset && options_.angle_reset &&
            (obtuseToForce(dir, force) ||
             obtuseToForce(host_proposed, force))) {
            reset = true;
        }
        if (!reset) return false;
        if (solver_ != nullptr) rgmin_solver_forget(solver_);
        clearHostHistory();
        dir = objective.limitMotion(H0 * force, max_move);
        return true;
    }

    void clearHostPair()
    {
        have_previous_ = false;
        previous_x_.resize(0);
        previous_g_.resize(0);
    }

    /// Retract from the planted rgmin trial back toward origin through
    /// host stepPositions (geodesic / inactive-image / min-distance).
    /// A non-finite or size-mismatched retract leaves the last
    /// successful host plant.
    static void restoreThroughStepPositions(GlobalLBFGSObjective& objective,
                                            const Eigen::VectorXd& origin)
    {
        const Eigen::VectorXd current = objective.positions();
        if (current.size() != origin.size() || !current.allFinite() ||
            !origin.allFinite()) {
            return;
        }
        const Eigen::VectorXd back = objective.difference(origin, current);
        const Eigen::VectorXd restored = objective.stepPositions(current, back);
        if (!restored.allFinite() || restored.size() != origin.size()) {
            return;
        }
        objective.setPositions(restored);
    }

    /// dest already recorded the pair and this step will not apply
    /// (dest search_direction / clip fail, or host rejected the
    /// apply). Drop rgmin L-BFGS memory so a retry cannot push the
    /// same (s, y) and cannot reuse that curvature.
    void rejectPushedRgPair(bool pushed_pair)
    {
        if (pushed_pair) {
            if (solver_ != nullptr) rgmin_solver_forget(solver_);
            clearHostHistory();
        }
        clearHostPair();
    }

    void clearHostHistory()
    {
        s_hist_.clear();
        y_hist_.clear();
        rho_hist_.clear();
    }

    void release()
    {
        if (solver_ != nullptr) {
            rgmin_solver_free(solver_);
            solver_ = nullptr;
            dim_ = 0;
        }
        clearHostPair();
        clearHostHistory();
    }

    void ensure(std::size_t dim)
    {
        if (solver_ != nullptr && dim_ == dim) return;
        release();
        rgmin_control_t ctrl{};
        ctrl.maxiter = 1;
        ctrl.gtol = 0.0;
        ctrl.istep = 1.0;
        ctrl.memory = memory_ == 0 ? 20 : memory_;
        ctrl.maxmove = 0.0;
        ::gpr::rgmin_abi::requireCompatibleLibrary();
        solver_ = rgmin_solver_create(RGMIN_LBFGS, &ctrl, dim);
        // The band engine applies its own per-atom cap from its options;
        // clear the one rgmin installs on a Cartesian session by default
        // so the stepper keeps its two-loop path and the host cap governs.
        rgmin_solver_set_atom_maxmove(solver_, 0.0);
        dim_ = dim;
    }

    rgmin_solver_t* solver_ = nullptr;
    std::size_t dim_ = 0;
    GlobalLBFGSOptions options_{};
    std::size_t memory_ = 20;
    int iteration_ = 0;
    std::uint64_t reset_generation_ = 0;
    Eigen::VectorXd previous_x_;
    Eigen::VectorXd previous_g_;
    bool have_previous_ = false;
    bool max_move_warned_ = false;
    CurvatureStepCap curvature_cap_;
    std::deque<Eigen::VectorXd> s_hist_;
    std::deque<Eigen::VectorXd> y_hist_;
    std::deque<double> rho_hist_;
    uint64_t sketch_rng_state_ = 0;
    Eigen::Index curvature_exclude_offset_ = -1;
    Eigen::Index curvature_exclude_len_ = 0;
};

}  // namespace detail
}  // namespace neb
}  // namespace gpr

#endif /* GPR_NEB_RG_LBFGS_ENGINE_H_ */
