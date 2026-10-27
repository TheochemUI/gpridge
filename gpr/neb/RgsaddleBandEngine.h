// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_RGSADDLE_BAND_ENGINE_H_
#define GPR_NEB_RGSADDLE_BAND_ENGINE_H_

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "GPNEB.h"
#include "RgsaddleClient.h"

namespace gpr {
namespace neb {
namespace detail {

/// BandRelaxationEngine over rgsaddle BandSession.
/// Dest owns NEB force assembly and FIRE or L-BFGS. The host owns
/// the band buffers and the surface (ActiveGP via
/// activeGpRgsaddleSurface). rgmin trial interiors go through
/// GlobalLBFGSObjective::stepPositions so geodesic / inactive-image
/// / min-distance retraction stay on the host. Production gpNEB is
/// RgLbfgsEngine when USE_RGMIN; this engine is opt-in and does
/// not need rgmin.
class RgsaddleBandEngine final : public BandRelaxationEngine {
public:
    /// rgsaddle band stepper. Ode12r is the adaptive Euler integrator of
    /// Makri, Ortner and Kermode (2019) on the projected force, one
    /// band evaluation per trial; Ode12rExp adds the per-image
    /// exponential metric of Packwood et al. (2016) through
    /// rgsaddle_band_set_exp_precon (ABI minor 22).
    enum class Method {
        Fire = 0,
        Lbfgs = 1,
        Rtr = 2,
        Ode12r = 4,
        Ode12rExp = 5
    };

    RgsaddleBandEngine() = default;
    ~RgsaddleBandEngine() override
    {
        release();
    }

    RgsaddleBandEngine(const RgsaddleBandEngine&) = delete;
    RgsaddleBandEngine& operator=(const RgsaddleBandEngine&) = delete;

    /// Bind a loaded rgsaddle client and a full band (endpoints included).
    /// n_images >= 3. method is rgmin FIRE (0), L-BFGS (1) or the band
    /// Riemannian trust region RTR-tCG (2).
    bool bind(RgsaddleClient& client, int64_t n_images, int64_t n_atoms,
              const double* positions, Method method = Method::Fire)
    {
        if (!client.loaded() || n_images < 3 || n_atoms < 1 ||
            positions == nullptr) {
            return false;
        }
        release();
        rgsaddle_band_config_t cfg{};
        cfg.version.major = RGSADDLE_ABI_MAJOR;
        cfg.version.minor = 0;
        cfg.tangent = 1;
        cfg.spring = 0;
        cfg.projection = 1;
        switch (method) {
            case Method::Lbfgs:
                cfg.method = 1;
                break;
            case Method::Rtr:
                cfg.method = 2;
                break;
            case Method::Ode12r:
            case Method::Ode12rExp:
                cfg.method = 4;
                break;
            case Method::Fire:
                cfg.method = 0;
                break;
        }
        cfg.spring_k = 0.1;
        cfg.ci_trigger_factor = 0.0;
        cfg.force_tol = 1e-3;
        cfg.max_move = 0.1;
        cfg.memory = 20;
        band_ = client.bandCreate(&cfg, n_images, n_atoms, positions);
        if (band_ == nullptr) return false;
        if (client.bandSetForceGate(band_, RGSADDLE_FORCE_MAX_ATOM) !=
            RGSADDLE_OK) {
            client.bandFree(band_);
            band_ = nullptr;
            return false;
        }
        // ODE12r-Exp: dest defaults (A = 3, C_stab = 0.1, r_cut = 2 r_nn)
        // and the energy scale estimated from the band force on the
        // first step. Refused on single-atom images and by a library
        // older than ABI minor 22.
        if (method == Method::Ode12rExp &&
            client.bandSetExpPrecon(band_, 0.0, 0.0, 0.0, 0.0) != RGSADDLE_OK) {
            client.bandFree(band_);
            band_ = nullptr;
            return false;
        }
        client_ = &client;
        method_ = method;
        report_at_positions_ = false;
        n_images_ = n_images;
        n_atoms_ = n_atoms;
        interior_dof_ = (n_images - 2) * 3 * n_atoms;
        full_.assign(static_cast<std::size_t>(n_images * 3 * n_atoms), 0.0);
        for (std::size_t i = 0; i < full_.size(); ++i)
            full_[i] = positions[i];
        iteration_ = 0;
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
        if (client_ != nullptr && band_ != nullptr) client_->bandReset(band_);
    }

    bool step(GlobalLBFGSObjective& objective, double max_move,
              std::optional<double> = std::nullopt) override
    {
        if (client_ == nullptr || band_ == nullptr || surface_ == nullptr)
            return false;
        const Eigen::VectorXd before = objective.positions();
        if (before.size() != interior_dof_) return false;
        report_at_positions_ = false;
        packInteriors(before);
        if (client_->bandSetPositions(band_, full_.data()) != 0) return false;
        rgsaddle_report_t report{};
        const int rc = client_->bandStep(band_, surface_, user_, &report);
        if (rc != 0) return false;
        if (client_->bandPositions(band_, full_.data()) != 0) return false;
        Eigen::VectorXd after = unpackInteriors();
        if (!after.allFinite() || after.size() != before.size()) {
            packInteriors(before);
            client_->bandReset(band_);
            return false;
        }
        bool clipped = false;
        if (max_move > 0.0) {
            for (Eigen::Index a = 0; a < after.size(); a += 3) {
                const Eigen::Index n =
                    std::min<Eigen::Index>(3, after.size() - a);
                Eigen::VectorXd d = after.segment(a, n) - before.segment(a, n);
                const double nn = d.norm();
                if (nn > max_move) {
                    after.segment(a, n) =
                        before.segment(a, n) + d * (max_move / nn);
                    clipped = true;
                }
            }
        }
        const Eigen::VectorXd next =
            objective.stepPositions(before, after - before);
        if (!next.allFinite() || next.size() != before.size()) {
            packInteriors(before);
            client_->bandReset(band_);
            return false;
        }
        packInteriors(next);
        if (clipped || (next - after).cwiseAbs().maxCoeff() > 0.0) {
            client_->bandReset(band_);
        }
        if (client_->bandSetPositions(band_, full_.data()) != 0) {
            packInteriors(before);
            client_->bandReset(band_);
            return false;
        }
        objective.setPositions(next);
        if (!objective.refresh(false)) {
            packInteriors(before);
            objective.setPositions(before);
            client_->bandReset(band_);
            return false;
        }
        ++iteration_;
        last_max_force_ = report.max_force;
        // The report measures the band where the library left it; a
        // clipped or retracted move holds other positions.
        report_at_positions_ =
            !clipped && (next - after).cwiseAbs().maxCoeff() == 0.0;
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
    void release()
    {
        if (client_ != nullptr && band_ != nullptr) client_->bandFree(band_);
        band_ = nullptr;
        client_ = nullptr;
    }

    void packInteriors(const Eigen::VectorXd& interiors)
    {
        const Eigen::Index stride = 3 * n_atoms_;
        Eigen::Map<Eigen::VectorXd>(full_.data() + stride, interior_dof_) =
            interiors;
    }

    [[nodiscard]] Eigen::VectorXd unpackInteriors() const
    {
        const Eigen::Index stride = 3 * n_atoms_;
        return Eigen::Map<const Eigen::VectorXd>(full_.data() + stride,
                                                 interior_dof_);
    }

    RgsaddleClient* client_ = nullptr;
    RgsaddleClient::Band band_ = nullptr;
    rgsaddle_surface_fn surface_ = nullptr;
    void* user_ = nullptr;
    int64_t n_images_ = 0;
    int64_t n_atoms_ = 0;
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
