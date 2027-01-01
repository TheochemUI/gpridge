// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <stdexcept>
#include <string_view>

namespace gpr::optim {

/// Coordinates a true-oracle Hessian stencil displaces, or the solver that
/// certifies the saddle index.
/// Full measures every Cartesian coordinate. Vibrational measures the
/// complement of mass-weighted rigid motion. The vibrational resolution is
/// the antisymmetric norm of that measured block, so a borderline mode can
/// be called resolved where Full, whose resolution still includes the rigid
/// columns, calls it unresolved. Lanczos certifies the index with rgsaddle's
/// block-Lanczos solver using O(1) Hessian-vector actions.
enum class VibrationalStencil {
    Full = 0,
    Vibrational = 1,
    Lanczos = 2,
};

inline const char* vibrationalStencilName(VibrationalStencil mode) noexcept
{
    switch (mode) {
        case VibrationalStencil::Vibrational:
            return "vibrational";
        case VibrationalStencil::Lanczos:
            return "lanczos";
        case VibrationalStencil::Full:
        default:
            return "full";
    }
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
    if (text == "lanczos") {
        out = VibrationalStencil::Lanczos;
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
    if (value == static_cast<int>(VibrationalStencil::Lanczos))
        return VibrationalStencil::Lanczos;
    throw std::invalid_argument(
        "vibrational_stencil must be 0 (full), 1 (vibrational), or 2 "
        "(lanczos)");
}

}  // namespace gpr::optim
