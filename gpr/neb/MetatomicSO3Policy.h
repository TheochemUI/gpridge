// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#pragma once

namespace gpr::neb {

/// Rotational averaging policy shared by file and command-line configuration.
enum class MetatomicSO3Policy {
    Raw,
    Adaptive,
    Always,
};

}  // namespace gpr::neb
