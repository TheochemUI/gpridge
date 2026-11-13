// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "OptimAbi.h"

namespace gpr::optim_abi {

ResultLayoutStamp libraryResultLayout()
{
    // Compiled into libgpr_optim, so sizeof is the library's layout.
    return compiledResultLayout();
}

} // namespace gpr::optim_abi
