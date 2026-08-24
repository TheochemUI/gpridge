// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_DEST_EON_NEB_ENGINE_H_
#define GPR_NEB_DEST_EON_NEB_ENGINE_H_

#include <cstdint>
#include <vector>

#include "EonRelaxClient.h"
#include "GPNEB.h"

namespace gpr {
namespace neb {
namespace detail {

/// BandRelaxationEngine over dest eon_relax_step. The dest plugin
/// owns NEB force assembly and one LBFGS step; the host owns the
/// band buffers and the surface. Production gpNEB stays
/// InternalLbfgsEngine.
class DestEonNebEngine final : public BandRelaxationEngine {
public:
    DestEonNebEngine() = default;
    ~DestEonNebEngine() override = default;

    DestEonNebEngine(const DestEonNebEngine&) = delete;
    DestEonNebEngine& operator=(const DestEonNebEngine&) = delete;

    /// Bind a created dest client and a caller-owned band. n_images
    /// must be dest NSDMI 7 (image_count + 2). Returns false if the
    /// client is not created or the band is too short.
    bool bind(EonRelaxClient& client, eon_relax_band_t band,
              eon_relax_surface_fn surface, void* user)
    {
        if (!client.created() || band.n_images < 3 || band.n_atoms <= 0 ||
            band.positions == nullptr || band.atomic_nrs == nullptr ||
            band.boxes == nullptr || surface == nullptr) {
            return false;
        }
        client_ = &client;
        band_ = band;
        surface_ = surface;
        user_ = user;
        interior_dof_ =
            static_cast<Eigen::Index>((band.n_images - 2) * 3 * band.n_atoms);
        iteration_ = 0;
        return true;
    }

    void reset() override
    {
        iteration_ = 0;
        if (client_ != nullptr) client_->reset();
    }

    bool step(GlobalLBFGSObjective& objective, double,
              std::optional<double> = std::nullopt) override
    {
        if (client_ == nullptr || surface_ == nullptr) return false;
        Eigen::VectorXd interiors = objective.positions();
        if (interiors.size() != interior_dof_) return false;
        packInteriors(interiors);
        eon_relax_outcome_t out{};
        const int rc =
            client_->step(band_, surface_, user_, out);
        if (rc != EON_RELAX_OK) return false;
        objective.setPositions(unpackInteriors());
        if (!objective.refresh(false)) return false;
        ++iteration_;
        last_status_ = out.status;
        last_max_force_ = out.max_force;
        return true;
    }

    void rebuildSketchedH0(
        const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>&,
        int) override
    {
    }
    void setCurvatureExclusion(Eigen::Index, Eigen::Index) noexcept override {}
    [[nodiscard]] int iteration() const override { return iteration_; }
    [[nodiscard]] int historySize() const override { return 0; }
    [[nodiscard]] double lastCurvatureDot() const override { return 0.0; }
    [[nodiscard]] double lastCurvatureScale() const override { return 0.0; }
    [[nodiscard]] int lastStatus() const noexcept { return last_status_; }
    [[nodiscard]] double lastMaxForce() const noexcept
    {
        return last_max_force_;
    }

private:
    void packInteriors(const Eigen::VectorXd& interiors)
    {
        const Eigen::Index stride = 3 * band_.n_atoms;
        Eigen::Map<Eigen::VectorXd>(
            band_.positions + stride, interior_dof_) = interiors;
    }

    [[nodiscard]] Eigen::VectorXd unpackInteriors() const
    {
        const Eigen::Index stride = 3 * band_.n_atoms;
        return Eigen::Map<const Eigen::VectorXd>(band_.positions + stride,
                                                 interior_dof_);
    }

    EonRelaxClient* client_ = nullptr;
    eon_relax_band_t band_{};
    eon_relax_surface_fn surface_ = nullptr;
    void* user_ = nullptr;
    Eigen::Index interior_dof_ = 0;
    int iteration_ = 0;
    int last_status_ = 0;
    double last_max_force_ = 0.0;
};

}  // namespace detail
}  // namespace neb
}  // namespace gpr

#endif
