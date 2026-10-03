// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_DEST_SELLA_MIN_H_
#define GPR_NEB_DEST_SELLA_MIN_H_

#include <cstdint>
#include <vector>

#include "DestRgsaddleClient.h"

namespace gpr {
namespace neb {

/// Dest SellaMin settle on a host surface (ActiveGP via
/// activeGpRgsaddleSurface). Product-side roll-down after IRC.
class DestSellaMin {
public:
    DestSellaMin() = default;
    ~DestSellaMin()
    {
        release();
    }
    DestSellaMin(const DestSellaMin&) = delete;
    DestSellaMin& operator=(const DestSellaMin&) = delete;

    bool bind(DestRgsaddleClient& client, int64_t n_atoms,
              const double* position, const double* masses, double force_tol,
              int32_t force_gate = 2)
    {
        if (!client.loaded() || n_atoms < 1 || position == nullptr ||
            masses == nullptr) {
            return false;
        }
        if (force_gate < RGSADDLE_FORCE_L2 ||
            force_gate > RGSADDLE_FORCE_MAX_ATOM) {
            return false;
        }
        release();
        rgsaddle_sella_min_config_t cfg{};
        cfg.version.major = RGSADDLE_ABI_MAJOR;
        cfg.version.minor = 0;
        cfg.delta = 0.1;
        cfg.force_tol = force_tol > 0.0 ? force_tol : 1e-3;
        cfg.force_gate = static_cast<rgsaddle_force_gate_t>(force_gate);
        sess_ = client.sellaMinCreate(&cfg, n_atoms, position, masses);
        if (sess_ == nullptr) return false;
        client_ = &client;
        n_atoms_ = n_atoms;
        pos_.assign(static_cast<std::size_t>(3 * n_atoms), 0.0);
        return true;
    }

    bool step(rgsaddle_surface_fn surface, void* user,
              rgsaddle_report_t& report)
    {
        if (client_ == nullptr || sess_ == nullptr || surface == nullptr)
            return false;
        return client_->sellaMinStep(sess_, surface, user, &report) == 0;
    }

    bool position(double* out)
    {
        if (client_ == nullptr || sess_ == nullptr || out == nullptr)
            return false;
        return client_->sellaMinPosition(sess_, out) == 0;
    }

    [[nodiscard]] int64_t nAtoms() const noexcept
    {
        return n_atoms_;
    }

private:
    void release()
    {
        if (client_ != nullptr && sess_ != nullptr)
            client_->sellaMinFree(sess_);
        sess_ = nullptr;
        client_ = nullptr;
    }

    DestRgsaddleClient* client_ = nullptr;
    DestRgsaddleClient::SellaMin sess_ = nullptr;
    int64_t n_atoms_ = 0;
    std::vector<double> pos_;
};

}  // namespace neb
}  // namespace gpr

#endif
