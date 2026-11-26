// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <stdexcept>
#include <string_view>

namespace gpr::optim {

/// Coordinates a true-oracle Hessian stencil displaces.
/// Full measures every Cartesian coordinate. Vibrational measures the
/// complement of mass-weighted rigid motion. The vibrational resolution is
/// the antisymmetric norm of that measured block, so a borderline mode can
/// be called resolved where Full, whose resolution still includes the rigid
/// columns, calls it unresolved.
enum class VibrationalStencil {
    Full = 0,
    Vibrational = 1,
};

inline const char* vibrationalStencilName(VibrationalStencil mode) noexcept
{
    return mode == VibrationalStencil::Vibrational ? "vibrational" : "full";
}

inline bool parseVibrationalStencil(std::string_view text,
                                    VibrationalStencil& out) noexcept
{
    if (text == "full") {
        out = VibrationalStencil::Full;
        return true;
    }
    if (text == "vibrational") {
        out = VibrationalStencil::Vibrational;
        return true;
    }
    return false;
}

inline VibrationalStencil vibrationalStencilFromInt(int value)
{
    if (value == static_cast<int>(VibrationalStencil::Full))
        return VibrationalStencil::Full;
    if (value == static_cast<int>(VibrationalStencil::Vibrational))
        return VibrationalStencil::Vibrational;
    throw std::invalid_argument(
        "vibrational_stencil must be 0 (full) or 1 (vibrational)");
}

}  // namespace gpr::optim
