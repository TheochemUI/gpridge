// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include "RgSellaSession.h"

namespace gpr::neb {

/// @brief Settle a product on the host surface after the IRC.
class RgSellaMin
    : public detail::SellaSession<RgsaddleSellaMin, rgsaddle_sella_min_free,
                                  rgsaddle_sella_min_step,
                                  rgsaddle_sella_min_position> {
public:
    bool bind(RgsaddleClient& client, int64_t n_atoms, const double* position,
              const double* masses, double force_tol,
              int32_t force_gate = RGSADDLE_FORCE_MAX_ATOM)
    {
        rgsaddle_sella_min_config_t cfg{};
        return bindSession(client, &RgsaddleClient::sellaMinCreate, cfg,
                           n_atoms, position, masses, force_tol, force_gate);
    }
};

}  // namespace gpr::neb
