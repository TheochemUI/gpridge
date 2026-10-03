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
/// band buffers and the surface. Dest trial interiors go through
/// GlobalLBFGSObjective::stepPositions so geodesic / inactive-image
/// / min-distance retraction stay on the host. Production gpNEB is
/// DestLbfgsEngine when USE_RGMIN; this engine is opt-in.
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

    bool step(GlobalLBFGSObjective& objective, double max_move,
              std::optional<double> = std::nullopt) override
    {
        if (client_ == nullptr || surface_ == nullptr) return false;
        const Eigen::VectorXd before = objective.positions();
        if (before.size() != interior_dof_) return false;
        packInteriors(before);
        eon_relax_outcome_t out{};
        const int rc = client_->step(band_, surface_, user_, out);
        if (rc != EON_RELAX_OK) return false;
        Eigen::VectorXd after = unpackInteriors();
        if (!after.allFinite() || after.size() != before.size()) {
            packInteriors(before);
            client_->reset();
            return false;
        }
        if (max_move > 0.0) {
            const Eigen::VectorXd limited =
                clipAtomMaxmove(before, after, max_move);
            if ((limited - after).cwiseAbs().maxCoeff() > 0.0) {
                after = limited;
                client_->reset();
            }
        }
        const Eigen::VectorXd next =
            objective.stepPositions(before, after - before);
        if (!next.allFinite() || next.size() != before.size()) {
            packInteriors(before);
            client_->reset();
            return false;
        }
        packInteriors(next);
        if ((next - after).cwiseAbs().maxCoeff() > 0.0) {
            client_->reset();
        }
        objective.setPositions(next);
        if (!objective.refresh(false)) {
            packInteriors(before);
            objective.setPositions(before);
            client_->reset();
            return false;
        }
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
    [[nodiscard]] int lastStatus() const noexcept
    {
        return last_status_;
    }
    [[nodiscard]] double lastMaxForce() const noexcept
    {
        return last_max_force_;
    }

private:
    void packInteriors(const Eigen::VectorXd& interiors)
    {
        const Eigen::Index stride = 3 * band_.n_atoms;
        Eigen::Map<Eigen::VectorXd>(band_.positions + stride, interior_dof_) =
            interiors;
    }

    [[nodiscard]] Eigen::VectorXd unpackInteriors() const
    {
        const Eigen::Index stride = 3 * band_.n_atoms;
        return Eigen::Map<const Eigen::VectorXd>(band_.positions + stride,
                                                 interior_dof_);
    }

    /// Unweighted per-atom Cartesian cap in Angstrom. Each atom whose
    /// step exceeds max_move is scaled by max_move / ||dr||. The
    /// displacement is not divided by mass (not an eOn Matter weight).
    [[nodiscard]] Eigen::VectorXd clipAtomMaxmove(const Eigen::VectorXd& before,
                                                  const Eigen::VectorXd& after,
                                                  double max_move) const
    {
        Eigen::VectorXd clipped = after;
        const Eigen::Index n_atoms = band_.n_atoms;
        if (n_atoms <= 0 || max_move <= 0.0) return clipped;
        const Eigen::Index n_images = interior_dof_ / (3 * n_atoms);
        for (Eigen::Index im = 0; im < n_images; ++im) {
            for (Eigen::Index a = 0; a < n_atoms; ++a) {
                const Eigen::Index off = (im * n_atoms + a) * 3;
                const Eigen::Vector3d d =
                    after.segment<3>(off) - before.segment<3>(off);
                const double n = d.norm();
                if (n > max_move)
                    clipped.segment<3>(off) =
                        before.segment<3>(off) + d * (max_move / n);
            }
        }
        return clipped;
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
