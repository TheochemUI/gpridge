// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_DEST_FIRE_ENGINE_H_
#define GPR_NEB_DEST_FIRE_ENGINE_H_

#ifdef USE_RGMIN

#if defined(__has_include)
#if !__has_include(<rgmin.h>)
#error "USE_RGMIN requires dest rgmin include/rgmin.h"
#endif
#endif
#include <rgmin.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>

#include "../ml/RgminAbi.h"
#include "GPNEB.h"

namespace gpr {
namespace neb {
namespace detail {

/// BandRelaxationEngine over dest rgmin FIRE 2.0.
///
/// dest FIRE search produces the dest FIRE2 displacement (Guénolé
/// 2020: mix, adapt, then semi-implicit Euler). Host stepPositions
/// applies that dest-atom-clipped displacement so geodesic /
/// inactive-image / min-distance retraction stay on the host. dest
/// FIRE velocity is then the host-retracted plant / dest dt, so dest
/// FIRE velocity and host x live on the same geometry. dest never
/// records dest_trial - origin against a retracted host plant.
/// Production gpNEB constructs DestLbfgsEngine when USE_RGMIN;
/// select this engine at the BandRelaxationEngine seam.
class DestFireEngine final : public BandRelaxationEngine {
public:
    DestFireEngine() = default;
    ~DestFireEngine() override = default;

    DestFireEngine(const DestFireEngine&) = delete;
    DestFireEngine& operator=(const DestFireEngine&) = delete;

    void reset() override
    {
        iteration_ = 0;
        // The band resets the stepper when the objective changes: a refit
        // surrogate is a new surface, so the opening step returns with the
        // velocity and mixing. Keeping dt (dest FireState::reset) ratchets it
        // down here: the first step after a reset has zero velocity, so zero
        // power, and FIRE 2.0 halves dt on it; with the band resetting every
        // outer, dt would halve without bound until every step fell below
        // the coordinate resolution.
        if (vel_.size() > 0) vel_.setZero();
        dt_ = kIstep;
        alpha_ = kAlphaStart;
        n_pos_ = 0;
    }

    bool step(GlobalLBFGSObjective& objective, double max_move,
              std::optional<double> = std::nullopt) override
    {
        if (!objective.refresh(false)) return false;
        const Eigen::VectorXd pos = objective.positions();
        if (pos.size() <= 0) return false;
        const Eigen::VectorXd force = objective.force();
        if (force.size() != pos.size() || !pos.allFinite() ||
            !force.allFinite()) {
            return false;
        }
        ensure(static_cast<std::size_t>(pos.size()));

        const FireSnap snap = snapshot();
        Eigen::VectorXd dir;
        if (!(max_move > 0.0) || !std::isfinite(max_move)) {
            // Host Internal L-BFGS limitBandMotion returns Zero
            // (GPNEB.cpp). dest FIRE has no dest-maxmove no-clip
            // sentinel: a non-positive or non-finite cap must not
            // take the unclipped dest FIRE2 displacement.
            dir = Eigen::VectorXd::Zero(pos.size());
        } else {
            dir = fireDisplacement(force);
            if (!dir.allFinite()) {
                restore(snap);
                return false;
            }
            dir = clipAtomMaxmove(dir, max_move);
            if (!dir.allFinite()) {
                restore(snap);
                return false;
            }
        }

        const Eigen::VectorXd next = objective.stepPositions(pos, dir);
        if (!next.allFinite() || next.size() != pos.size()) {
            restore(snap);
            return false;
        }
        objective.setPositions(next);
        if (!objective.refresh(false)) {
            objective.setPositions(pos);
            (void)objective.refresh(false);
            restore(snap);
            return false;
        }
        // dest FIRE velocity lives on the host-retracted plant.
        const Eigen::VectorXd host_dx = objective.difference(next, pos);
        if (host_dx.size() != pos.size() || !host_dx.allFinite() ||
            !(dt_ > 0.0) || !std::isfinite(dt_)) {
            objective.setPositions(pos);
            (void)objective.refresh(false);
            restore(snap);
            return false;
        }
        vel_ = host_dx / dt_;
        ++iteration_;
        return true;
    }

    void rebuildSketchedH0(
        const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>&,
        int) override
    {
    }
    void setCurvatureExclusion(Eigen::Index, Eigen::Index) noexcept override { }
    [[nodiscard]] int iteration() const override
    {
        return iteration_;
    }
    [[nodiscard]] int historySize() const override
    {
        return 0;
    }
    [[nodiscard]] double lastCurvatureDot() const override
    {
        return 0.0;
    }
    [[nodiscard]] double lastCurvatureScale() const override
    {
        return 0.0;
    }

private:
    static constexpr double kIstep = 1.0;
    static constexpr double kAlphaStart = 0.1;
    static constexpr int kNMin = 5;
    static constexpr double kFInc = 1.1;
    static constexpr double kFDec = 0.5;
    static constexpr double kFAlpha = 0.99;
    static constexpr double kDtFloor = 1e-12;

    struct FireSnap {
        Eigen::VectorXd vel;
        double dt = kIstep;
        double alpha = kAlphaStart;
        int n_pos = 0;
    };

    /// dest scale_step_atom: scale the whole step so the largest
    /// per-atom (or leftover) displacement is at most cap.
    /// Unweighted Cartesian Angstrom; the step is not divided by mass.
    /// Non-positive or non-finite cap is host-zero, matching
    /// limitBandMotion.
    static Eigen::VectorXd clipAtomMaxmove(const Eigen::VectorXd& step,
                                           double cap)
    {
        if (!(cap > 0.0) || !std::isfinite(cap)) {
            return Eigen::VectorXd::Zero(step.size());
        }
        const Eigen::Index n = step.size();
        double max_atom = 0.0;
        Eigen::Index i = 0;
        while (i + 3 <= n) {
            max_atom = std::max(max_atom, step.segment<3>(i).norm());
            i += 3;
        }
        if (i < n) max_atom = std::max(max_atom, step.tail(n - i).norm());
        if (max_atom > cap && max_atom > 0.0) return step * (cap / max_atom);
        return step;
    }

    void ensure(std::size_t dim)
    {
        if (vel_.size() == static_cast<Eigen::Index>(dim)) return;
        vel_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(dim));
        dt_ = kIstep;
        dt_max_ = std::max(kIstep * 2.5, kIstep);
        alpha_ = kAlphaStart;
        n_pos_ = 0;
    }

    [[nodiscard]] FireSnap snapshot() const
    {
        return FireSnap{vel_, dt_, alpha_, n_pos_};
    }

    void restore(const FireSnap& snap)
    {
        vel_ = snap.vel;
        dt_ = snap.dt;
        alpha_ = snap.alpha;
        n_pos_ = snap.n_pos;
    }

    /// dest src/fire.rs fire_displacement FireKind::V2.
    Eigen::VectorXd fireDisplacement(const Eigen::VectorXd& force)
    {
        const double power = force.dot(vel_);
        if (power > 0.0) {
            const double fnorm = force.norm();
            const double vnorm = vel_.norm();
            if (fnorm > 0.0) {
                const double scale = alpha_ * vnorm / fnorm;
                vel_ = (1.0 - alpha_) * vel_ + scale * force;
            }
        }
        if (power > 0.0) {
            ++n_pos_;
            if (n_pos_ > kNMin) {
                dt_ = std::min(dt_ * kFInc, dt_max_);
                alpha_ *= kFAlpha;
            }
        } else {
            dt_ *= kFDec;
            if (dt_ < kDtFloor) dt_ = kDtFloor;
            vel_.setZero();
            alpha_ = kAlphaStart;
            n_pos_ = 0;
        }
        vel_ += force * dt_;
        return vel_ * dt_;
    }

    Eigen::VectorXd vel_;
    double dt_ = kIstep;
    double dt_max_ = kIstep * 2.5;
    double alpha_ = kAlphaStart;
    int n_pos_ = 0;
    int iteration_ = 0;
};

}  // namespace detail
}  // namespace neb
}  // namespace gpr

#endif /* USE_RGMIN */
#endif /* GPR_NEB_DEST_FIRE_ENGINE_H_ */
