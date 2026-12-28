// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

namespace gpr::geometry {

/// @brief Cordero single-bond radius in angstrom or the caller's fallback.
[[nodiscard]] double covalentRadiusOr(int number, double fallback) noexcept;

/// @brief Standard mass in atomic mass units or the caller's fallback.
[[nodiscard]] double atomicMassOr(int number, double fallback) noexcept;

}  // namespace gpr::geometry
