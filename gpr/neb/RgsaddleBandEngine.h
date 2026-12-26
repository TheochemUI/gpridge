// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_RGSADDLE_BAND_ENGINE_H_
#define GPR_NEB_RGSADDLE_BAND_ENGINE_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <rgsaddle/session.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

#include "GPNEB.h"
#include "RgsaddleClient.h"

namespace gpr {
namespace neb {
namespace detail {

/// @brief Advance a band with rgsaddle, retract each trial on the host,
/// and refresh the surrogate only at positions accepted by the host.
class RgsaddleBandEngine final : public BandRelaxationEngine {
public:
    /// rgsaddle band stepper. Ode12r is the adaptive Euler integrator of
    /// Makri, Ortner and Kermode (2019) on the projected force, one
    /// band evaluation per trial; Ode12rExp adds the per-image
    /// exponential metric of Packwood et al. (2016) through
    /// rgsaddle_band_set_exp_precon (ABI minor 22).
    enum class Method {
        Fire = RGSADDLE_METHOD_FIRE,
        Lbfgs = RGSADDLE_METHOD_LBFGS,
        Rtr = RGSADDLE_METHOD_RTR,
        Ode12r = RGSADDLE_METHOD_ODE12R,
        Ode12rExp
    };

    /// @brief Start a GP relaxation pass with the host's spring, constraints
    /// and climbing phase.
    bool bind(RgsaddleClient& client, const NEBPath& path,
              const GPNEBConfig& config, bool climbing);

    /// @brief Bind a complete Cartesian band including both endpoints.
    bool bind(RgsaddleClient& client, int64_t n_images, int64_t n_atoms,
              const double* positions, Method method = Method::Fire,
              rgsaddle_force_gate_t gate = RGSADDLE_FORCE_MAX_ATOM)
    {
        const auto count = bandSize(n_images, n_atoms);
        if (!count || !positions) return false;
        return bind(client, n_images, n_atoms,
                    std::vector<double>(positions, positions + count), method,
                    gate);
    }

    /// @brief Transfer packed positions and copy the host's atom mask.
    bool bind(RgsaddleClient& client, int64_t n_images, int64_t n_atoms,
              std::vector<double> positions, Method method,
              rgsaddle_force_gate_t gate = RGSADDLE_FORCE_MAX_ATOM,
              rgsaddle_band_config_t cfg = rgsaddle::band_config(),
              const std::vector<char>& moving = {})
    {
        if (!client.loaded() || positions.empty() ||
            positions.size() != bandSize(n_images, n_atoms) ||
            (!moving.empty() &&
             moving.size() != static_cast<std::size_t>(n_atoms)))
            return false;
        switch (method) {
            case Method::Fire:
            case Method::Lbfgs:
            case Method::Rtr:
            case Method::Ode12r:
                cfg.method = static_cast<int32_t>(method);
                break;
            case Method::Ode12rExp:
                cfg.method = RGSADDLE_METHOD_ODE12R;
                break;
            default:
                return false;
        }
        // The outer search owns mode refinement and the index test on
        // the measured potential. A GP pass supplies a band trial only.
        cfg.flags |= RGSADDLE_BAND_NO_MIN_MODE;
        try {
            rgsaddle::Band candidate(cfg, n_images, n_atoms, positions.data());
            candidate.set_saddle_check(nullptr);
            candidate.set_force_gate(gate);
            if (std::ranges::find(moving, 0) != moving.end()) {
                std::vector<std::uint8_t> fixed(moving.size());
                std::ranges::transform(moving, fixed.begin(),
                                       [](char free) { return free == 0; });
                candidate.set_fixed_atoms(fixed);
            }
            // Use the default metric with its energy scale estimated at the
            // first step. A single atom has no neighbour distance.
            if (method == Method::Ode12rExp &&
                client.bandSetExpPrecon(candidate.native(), 0.0, 0.0, 0.0,
                                        0.0) != RGSADDLE_OK)
                return false;
            band_.emplace(std::move(candidate));
        } catch (const std::runtime_error&) {
            return false;
        }
        full_ = std::move(positions);
        method_ = method;
        stride_ = 3 * n_atoms;
        interior_dof_ = (n_images - 2) * stride_;
        report_at_positions_ = false;
        iteration_ = 0;
        last_max_force_ = 0.0;
        return true;
    }

    void setSurface(rgsaddle_surface_fn surface, void* user)
    {
        surface_ = surface;
        user_ = user;
    }

    void reset() override
    {
        iteration_ = 0;
        report_at_positions_ = false;
        if (band_) rgsaddle_band_reset(band_->native());
    }

    bool step(GlobalLBFGSObjective& objective, double max_move,
              std::optional<double> = std::nullopt) override
    {
        report_at_positions_ = false;
        if (!band_ || !surface_) return false;
        const Eigen::VectorXd before = objective.positions();
        if (before.size() != interior_dof_ || !before.allFinite()) return false;
        auto interior =
            Eigen::Map<Eigen::VectorXd>(full_.data() + stride_, interior_dof_);
        const auto reject = [&] {
            interior = before;
            rgsaddle_band_reset(band_->native());
            rgsaddle_band_set_positions(band_->native(), full_.data());
            return false;
        };

        interior = before;
        rgsaddle::Report report;
        try {
            band_->set_positions(full_.data());
            report = band_->step(surface_, user_);
            band_->positions(full_.data());
        } catch (const std::runtime_error&) {
            return reject();
        }
        Eigen::VectorXd trial = interior - before;
        if (!trial.allFinite()) return reject();
        const bool clipped = clipAtomicMoves(trial, max_move);
        const Eigen::VectorXd next = objective.stepPositions(before, trial);
        if (next.size() != before.size() || !next.allFinite() ||
            !objective.stepAdmissible(before, next))
            return reject();
        const bool retracted =
            clipped || (next - interior).cwiseAbs().maxCoeff() > 0.0;
        interior = next;
        try {
            // Retraction leaves the GP and the endpoint energies intact.
            if (retracted) band_->restart();
            band_->set_positions(full_.data());
        } catch (const std::runtime_error&) {
            return reject();
        }
        objective.setPositions(next);
        if (!objective.refresh(false)) {
            objective.setPositions(before);
            return reject();
        }
        ++iteration_;
        last_max_force_ = report.max_force;
        report_at_positions_ = !retracted;
        return true;
    }

    /// Under the exponential metric the band relaxes to the minimum
    /// energy path of the metric's geometry, where the gradient lies
    /// along P t_P and the Euclidean perpendicular force does not
    /// vanish; the band force the library reports is then the residual
    /// of Makri, Ortner and Kermode, Eq. (11), -(g - P t_P (t_P . g)),
    /// zero on that path. This is that residual at the positions the
    /// last step left, or nullopt without the metric, before the first
    /// step, and when the host moved the band since.
    [[nodiscard]] std::optional<double> metricResidual() const noexcept
    {
        if (method_ != Method::Ode12rExp || !report_at_positions_ ||
            !std::isfinite(last_max_force_)) {
            return std::nullopt;
        }
        return last_max_force_;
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
    [[nodiscard]] double lastMaxForce() const noexcept
    {
        return last_max_force_;
    }

private:
    static std::size_t bandSize(int64_t images, int64_t atoms)
    {
        if (images < 3 || atoms < 1) return 0;
        try {
            const auto n = rgsaddle::checked_count(images, 3, atoms);
            return n <= std::vector<double>().max_size() ? n : 0;
        } catch (const std::invalid_argument&) {
            return 0;
        }
    }

    std::optional<rgsaddle::Band> band_;
    rgsaddle_surface_fn surface_ = nullptr;
    void* user_ = nullptr;
    Eigen::Index stride_ = 0;
    Eigen::Index interior_dof_ = 0;
    std::vector<double> full_;
    int iteration_ = 0;
    double last_max_force_ = 0.0;
    Method method_ = Method::Fire;
    bool report_at_positions_ = false;
};

}  // namespace detail
}  // namespace neb
}  // namespace gpr

#endif
