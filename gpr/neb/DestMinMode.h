// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_DEST_MIN_MODE_H_
#define GPR_NEB_DEST_MIN_MODE_H_

#include <cstdint>

#include "DestRgsaddleClient.h"

namespace gpr {
namespace neb {

/// Dest MinMode (dimer / Lanczos) on a host surface (ActiveGP via
/// activeGpRgsaddleSurface). Opt-in lowest-mode invert step.
class DestMinMode {
public:
    enum class Kind { Dimer = 0, Lanczos = 1 };

    /// OCINEB climbing-image burst. The burst is a dimer by contract;
    /// the gprn index test is a different seat and may use Lanczos.
    static constexpr Kind kOciBurstKind = Kind::Dimer;

    /// gprn `--index-test` token. Unrecognised names are Lanczos.
    static Kind indexTestKind(const char* name)
    {
        if (name != nullptr && name[0] == 'd' && name[1] == 'i' &&
            name[2] == 'm' && name[3] == 'e' && name[4] == 'r' &&
            name[5] == '\0') {
            return Kind::Dimer;
        }
        return Kind::Lanczos;
    }

    DestMinMode() = default;
    ~DestMinMode()
    {
        release();
    }
    DestMinMode(const DestMinMode&) = delete;
    DestMinMode& operator=(const DestMinMode&) = delete;

    bool bind(DestRgsaddleClient& client, int64_t n_atoms,
              const double* position, const double* mode, double force_tol,
              Kind kind = Kind::Dimer, int32_t force_gate = 2,
              int32_t max_rotations = 16, double rotation_tol = 1e-3)
    {
        if (!client.hasMinMode() || n_atoms < 1 || position == nullptr ||
            mode == nullptr) {
            return false;
        }
        release();
        if (force_gate < RGSADDLE_FORCE_L2 ||
            force_gate > RGSADDLE_FORCE_MAX_ATOM) {
            return false;
        }
        rgsaddle_minmode_config_t cfg{};
        cfg.version.major = RGSADDLE_ABI_MAJOR;
        cfg.version.minor = 0;
        cfg.kind = kind == Kind::Lanczos ? 1 : 0;
        cfg.method = 0;
        cfg.dr = 0.01;
        cfg.rotation_tol = rotation_tol;
        cfg.max_rotations = max_rotations;
        cfg.krylov_dim = 8;
        cfg.force_tol = force_tol > 0.0 ? force_tol : 1e-3;
        cfg.max_move = 0.1;
        sess_ = client.minModeCreate(&cfg, n_atoms, position, mode);
        if (sess_ == nullptr) return false;
        if (client.minModeSetForceGate(
                sess_, static_cast<rgsaddle_force_gate_t>(force_gate)) !=
            RGSADDLE_OK) {
            client.minModeFree(sess_);
            sess_ = nullptr;
            return false;
        }
        client_ = &client;
        n_atoms_ = n_atoms;
        return true;
    }

    bool step(rgsaddle_surface_fn surface, void* user,
              rgsaddle_report_t& report)
    {
        if (client_ == nullptr || sess_ == nullptr || surface == nullptr)
            return false;
        return client_->minModeStep(sess_, surface, user, &report) == 0;
    }

    bool position(double* out)
    {
        if (client_ == nullptr || sess_ == nullptr || out == nullptr)
            return false;
        return client_->minModePosition(sess_, out) == 0;
    }

    [[nodiscard]] int64_t nAtoms() const noexcept
    {
        return n_atoms_;
    }

private:
    void release()
    {
        if (client_ != nullptr && sess_ != nullptr) client_->minModeFree(sess_);
        sess_ = nullptr;
        client_ = nullptr;
    }

    DestRgsaddleClient* client_ = nullptr;
    DestRgsaddleClient::MinMode sess_ = nullptr;
    int64_t n_atoms_ = 0;
};

}  // namespace neb
}  // namespace gpr

#endif
