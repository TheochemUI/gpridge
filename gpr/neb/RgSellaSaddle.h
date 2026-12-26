// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include "RgSellaSession.h"

namespace gpr::neb {

/// @brief Run a partitioned RFO saddle search on the host surface.
class RgSellaSaddle
    : public detail::SellaSession<RgsaddleSellaSaddle, rgsaddle_sella_saddle_free,
                                  rgsaddle_sella_saddle_step,
                                  rgsaddle_sella_saddle_position> {
public:
    bool bind(RgsaddleClient& client, int64_t n_atoms, const double* position,
              const double* masses, double force_tol,
              int32_t force_gate = RGSADDLE_FORCE_MAX_ATOM, int64_t order = 1)
    {
        if (!client.hasSellaSaddle()) return false;
        rgsaddle_sella_saddle_config_t cfg{};
        cfg.order = order > 0 ? order : 1;
        return bindSession(client, &RgsaddleClient::sellaSaddleCreate, cfg,
                           n_atoms, position, masses, force_tol, force_gate);
    }
};

}  // namespace gpr::neb
