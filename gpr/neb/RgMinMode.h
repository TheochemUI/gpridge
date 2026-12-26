// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <cstdint>
#include <optional>
#include <rgsaddle/session.hpp>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "RgsaddleClient.h"

namespace gpr::neb {

/// @brief Invert the lowest mode on a host surface with rgsaddle.
class RgMinMode {
public:
    enum class Kind {
        Dimer = RGSADDLE_MINMODE_DIMER,
        Lanczos = RGSADDLE_MINMODE_LANCZOS
    };

    /// OCINEB uses a dimer even when the separate index test uses Lanczos.
    static constexpr Kind kOciBurstKind = Kind::Dimer;

    static Kind indexTestKind(const char* name)
    {
        return name && std::string_view(name) == "dimer" ? Kind::Dimer
                                                         : Kind::Lanczos;
    }

    RgMinMode() = default;
    RgMinMode(const RgMinMode&) = delete;
    RgMinMode& operator=(const RgMinMode&) = delete;

    bool bind(RgsaddleClient& client, int64_t n_atoms, const double* position,
              const double* mode, double force_tol, Kind kind = Kind::Dimer,
              int32_t force_gate = RGSADDLE_FORCE_MAX_ATOM,
              int32_t max_rotations = 16, double rotation_tol = 1e-3)
    {
        if (!client.loaded() || !client.hasMinMode() || n_atoms < 1 ||
            !position || !mode ||
            (kind != Kind::Lanczos && kind != Kind::Dimer) ||
            force_gate < RGSADDLE_FORCE_L2 ||
            force_gate > RGSADDLE_FORCE_MAX_ATOM)
            return false;

        auto cfg = rgsaddle::minmode_config();
        // Keep the residual-only rotation stop of the original ABI.
        cfg.version.minor = 0;
        cfg.kind = static_cast<int32_t>(kind);
        cfg.method = RGSADDLE_METHOD_FIRE;
        cfg.dr = 0.01;
        cfg.rotation_tol = rotation_tol;
        cfg.max_rotations = max_rotations;
        cfg.krylov_dim = 8;
        if (force_tol > 0.0) cfg.force_tol = force_tol;
        try {
            rgsaddle::MinMode candidate(cfg, n_atoms, position, mode);
            candidate.set_force_gate(
                static_cast<rgsaddle_force_gate_t>(force_gate));
            session_.emplace(std::move(candidate));
        } catch (const std::runtime_error&) {
            return false;
        }
        n_atoms_ = n_atoms;
        return true;
    }

    bool step(rgsaddle_surface_fn surface, void* user,
              rgsaddle_report_t& report)
    {
        // The host needs the evaluation count in the full C report.
        return session_ && surface &&
               rgsaddle_minmode_step(session_->native(), surface, user,
                                     &report) == RGSADDLE_OK;
    }

    bool position(double* out) const
    {
        return session_ && out &&
               rgsaddle_minmode_position(session_->native(), out) ==
                   RGSADDLE_OK;
    }

    [[nodiscard]] int64_t nAtoms() const noexcept
    {
        return n_atoms_;
    }

private:
    std::optional<rgsaddle::MinMode> session_;
    int64_t n_atoms_ = 0;
};

}  // namespace gpr::neb
