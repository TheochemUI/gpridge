// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <cstdint>
#include <memory>

#include "RgsaddleClient.h"

namespace gpr::neb::detail {

// Sella exposes its sessions through the C API. Keep the linked handle
// alive independently of the client that checked the ABI at bind time.
template <class Handle, auto Free, auto Step, auto Position>
class SellaSession {
public:
    SellaSession() = default;
    SellaSession(const SellaSession&) = delete;
    SellaSession& operator=(const SellaSession&) = delete;

    bool step(rgsaddle_surface_fn surface, void* user,
              rgsaddle_report_t& report)
    {
        return session_ && surface &&
               Step(session_.get(), surface, user, &report) == RGSADDLE_OK;
    }

    bool position(double* out) const
    {
        return session_ && out && Position(session_.get(), out) == RGSADDLE_OK;
    }

    [[nodiscard]] int64_t nAtoms() const noexcept
    {
        return n_atoms_;
    }

protected:
    Handle* rawHandle() noexcept
    {
        return session_.get();
    }

    const Handle* rawHandle() const noexcept
    {
        return session_.get();
    }

    void resetHandle(Handle* handle, int64_t n_atoms) noexcept
    {
        session_.reset(handle);
        n_atoms_ = handle ? n_atoms : 0;
    }

    template <class Config, class Create>
    bool bindSession(RgsaddleClient& client, Create create, Config cfg,
                     int64_t n_atoms, const double* position,
                     const double* masses, double force_tol, int32_t force_gate)
    {
        if (!client.loaded() || n_atoms < 1 || !position || !masses ||
            force_gate < RGSADDLE_FORCE_L2 ||
            force_gate > RGSADDLE_FORCE_MAX_ATOM)
            return false;

        cfg.version.major = RGSADDLE_ABI_MAJOR;
        cfg.delta = 0.1;
        cfg.force_tol = force_tol > 0.0 ? force_tol : 1e-3;
        cfg.force_gate = static_cast<rgsaddle_force_gate_t>(force_gate);
        auto* candidate = (client.*create)(&cfg, n_atoms, position, masses);
        if (!candidate) return false;
        session_.reset(candidate);
        n_atoms_ = n_atoms;
        return true;
    }

private:
    std::unique_ptr<Handle, decltype(Free)> session_{nullptr, Free};
    int64_t n_atoms_ = 0;
};

}  // namespace gpr::neb::detail
