// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <cmath>

#include "RgSellaSession.h"

namespace gpr::neb {

/// @brief Run a partitioned RFO saddle search on the host surface.
class RgSellaSaddle
    : public detail::SellaSession<
          RgsaddleSellaSaddle, rgsaddle_sella_saddle_free,
          rgsaddle_sella_saddle_step, rgsaddle_sella_saddle_position> {
public:
    /// @brief Bind a Cartesian Sella partitioned-RFO saddle session.
    bool bind(RgsaddleClient& client, int64_t n_atoms, const double* position,
              const double* masses, double force_tol,
              int32_t force_gate = RGSADDLE_FORCE_MAX_ATOM, int64_t order = 1)
    {
        if (!client.hasSellaSaddle()) return false;
        rgsaddle_sella_saddle_config_t cfg{};
        cfg.order = order > 0 ? order : 1;
        const bool ok =
            bindSession(client, &RgsaddleClient::sellaSaddleCreate, cfg,
                        n_atoms, position, masses, force_tol, force_gate);
        if (ok) internal_ = false;
        return ok;
    }

    /// @brief Bind an automatic redundant-internal Sella saddle session.
    /// When `fixed` is non-null, binds the ABI 2.88 frozen active-region
    /// internal session holding atoms with `fixed[i] != 0` stationary.
    /// `delta` is the per-coordinate trust scale passed to `rgsaddle` (which
    /// scales the internal radius by `n_int`).
    bool bindAutoInternal(RgsaddleClient& client, int64_t n_atoms,
                          const double* position, const double* masses,
                          const uint8_t* elements, double force_tol,
                          int32_t force_gate = RGSADDLE_FORCE_MAX_ATOM,
                          int64_t order = 1, const double* cell = nullptr,
                          const rgsaddle_topology_config_t* topology = nullptr,
                          const uint8_t* fixed = nullptr,
                          double delta = 0.1)
    {
        if (n_atoms < 1 || !position || !masses || !elements ||
            force_gate < RGSADDLE_FORCE_L2 ||
            force_gate > RGSADDLE_FORCE_MAX_ATOM)
            return false;
        if (fixed != nullptr ? !client.hasSellaAutoInternalFrozen()
                             : !client.hasSellaAutoInternal())
            return false;
        rgsaddle_sella_saddle_config_t cfg{};
        cfg.version.major = RGSADDLE_ABI_MAJOR;
        cfg.delta = (delta > 0.0 && std::isfinite(delta)) ? delta : 0.1;
        cfg.force_tol = force_tol > 0.0 ? force_tol : 1e-3;
        cfg.force_gate = static_cast<rgsaddle_force_gate_t>(force_gate);
        cfg.order = order > 0 ? order : 1;
        auto* candidate = fixed != nullptr
                              ? client.sellaSaddleCreateAutoInternalFrozen(
                                    &cfg, n_atoms, position, masses, elements,
                                    cell, fixed, topology)
                              : client.sellaSaddleCreateAutoInternal(
                                    &cfg, n_atoms, position, masses, elements,
                                    cell, topology);
        if (!candidate) return false;
        resetHandle(candidate, n_atoms);
        internal_ = true;
        return true;
    }

    /// @brief Select the restricted-step policy (0 = TrustRegion,
    /// 1 = MaxInternalStep, 2 = RestrictedAtomicStep).
    bool setRestricted(int32_t restricted)
    {
        if (!rawHandle()) return false;
        return rgsaddle_sella_saddle_set_restricted(rawHandle(), restricted) ==
               RGSADDLE_OK;
    }

    /// @brief Register an analytic Cartesian Hessian-vector product callback.
    bool setHvp(rgsaddle_minmode_hvp_fn hvp, void* user)
    {
        if (!rawHandle() || nAtoms() < 1) return false;
        return rgsaddle_sella_saddle_set_hvp(rawHandle(), hvp, user,
                                             3 * nAtoms()) == RGSADDLE_OK;
    }

    /// @brief Seed the session's Hessian with a 3N Cartesian mode and
    /// curvature.
    bool seedMode(const double* mode, double curvature)
    {
        if (!rawHandle() || !mode) return false;
        return rgsaddle_sella_saddle_seed_mode(rawHandle(), mode, curvature) ==
               RGSADDLE_OK;
    }

    /// @brief True when the bound session uses automatic redundant internals.
    [[nodiscard]] bool isInternal() const noexcept
    {
        return internal_;
    }

private:
    bool internal_ = false;
};

}  // namespace gpr::neb
