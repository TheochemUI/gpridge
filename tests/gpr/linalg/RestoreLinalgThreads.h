// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include "../../../gpr/linalg/LinalgThreads.h"
#include "../../../gpr/linalg/TileParallel.h"

namespace gpr::test_helpers {

/// @brief Restore both budgets on early test failures as well as normal exits.
struct RestoreLinalgThreads {
    int workers = linalg::configuredLinalgThreads();
    int tiles = linalg::tileThreadCount().load();
    ~RestoreLinalgThreads()
    {
        linalg::configureLinalgThreads(workers);
        linalg::configureTileThreads(tiles);
    }
};

}  // namespace gpr::test_helpers
