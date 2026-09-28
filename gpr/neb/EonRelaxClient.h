// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_EONRELAXCLIENT_H_
#define GPR_NEB_EONRELAXCLIENT_H_

#include <cstdint>
#include <string>

#include "eon_relax_engine.h"

namespace pot {
class GprMeanPotential;
}

namespace gpr {
namespace neb {

/// dlopen client for the eOn tier-2 relaxation engine
/// (gpr_optim-u243, peel step 3 of gpr_optim-11yy): the host hands a
/// band and a surface callback to eOn, which owns NudgedElasticBand /
/// MinModeSaddleSearch. The GP stays the surface; the saddle
/// mechanics leave the tree.
///
/// Discovery: an explicit path, else the GPR_EON_RELAX_ENGINE
/// environment variable. The ABI stamp is checked on load: a major or
/// layout mismatch refuses the library (closed contract, no silent
/// fallback).
class EonRelaxClient {
public:
    EonRelaxClient() = default;
    ~EonRelaxClient();
    EonRelaxClient(const EonRelaxClient&) = delete;
    EonRelaxClient& operator=(const EonRelaxClient&) = delete;

    /// Load the engine library. Empty path consults
    /// GPR_EON_RELAX_ENGINE. Returns false with a reason in
    /// lastMessage() on failure.
    bool load(const std::string& path = {});
    [[nodiscard]] bool loaded() const noexcept
    {
        return run_ != nullptr;
    }

    /// Create the engine instance from a Cap'n Proto RelaxEngineParams
    /// flat-array message; NULL/empty config selects the engine's
    /// documented defaults (kind=NEB).
    bool create(const void* config = nullptr, std::size_t config_len = 0);
    [[nodiscard]] bool created() const noexcept
    {
        return engine_ != nullptr;
    }

    /// Run the bound engine over a caller-owned band. Returns the raw
    /// eon_relax_rc_t; on 0 the outcome is filled and band positions
    /// are updated in place.
    int run(eon_relax_band_t& band, eon_relax_surface_fn surface, void* user,
            eon_relax_outcome_t& outcome);

    /// One dest NEB optimizer step. Surface and user must stay the
    /// same across steps until reset().
    int step(eon_relax_band_t& band, eon_relax_surface_fn surface, void* user,
             eon_relax_outcome_t& outcome);

    int reset();
    int setSurfaceEpoch(std::uint64_t epoch);
    [[nodiscard]] int lastError() const;

    void destroy();

    [[nodiscard]] const std::string& lastMessage() const noexcept
    {
        return message_;
    }
    [[nodiscard]] eon_relax_version_t stamp() const noexcept
    {
        return stamp_;
    }

private:
    void* lib_ = nullptr;
    EonRelaxEngine* engine_ = nullptr;
    std::string message_;
    eon_relax_version_t stamp_{0, 0};

    using abi_stamp_fn = int (*)(eon_relax_version_t*);
    using available_fn = int (*)(void);
    using create_fn = EonRelaxEngine* (*)(const void*, size_t, char*, size_t);
    using run_fn = int (*)(EonRelaxEngine*, eon_relax_band_t*,
                           eon_relax_surface_fn, void*, eon_relax_outcome_t*);
    using step_fn = int (*)(EonRelaxEngine*, eon_relax_band_t*,
                            eon_relax_surface_fn, void*, eon_relax_outcome_t*);
    using reset_fn = int (*)(EonRelaxEngine*);
    using set_epoch_fn = int (*)(EonRelaxEngine*, std::uint64_t);
    using last_error_fn = int (*)(const EonRelaxEngine*);
    using destroy_fn = void (*)(EonRelaxEngine*);

    create_fn create_ = nullptr;
    run_fn run_ = nullptr;
    step_fn step_ = nullptr;
    reset_fn reset_ = nullptr;
    set_epoch_fn set_epoch_ = nullptr;
    last_error_fn last_error_ = nullptr;
    destroy_fn destroy_ = nullptr;
};

/// Surface trampoline: the frozen-or-live GP surface behind the
/// eon_relax_surface_fn contract. user is a GprMeanPotential*. Every
/// image is evaluated through the cached-factor force path; the
/// request's epoch_out carries surfaceEpoch() so eOn's Matter cache
/// keys on the model generation. A request whose version major is
/// unknown is refused.
int gprMeanSurfaceCallback(void* user, eon_relax_surface_request_t* req);

}  // namespace neb
}  // namespace gpr

#endif
