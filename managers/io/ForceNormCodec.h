// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <stdexcept>

#include "gpr/Enums.h"
#include "schema/params.capnp.h"

namespace gpr::io {

// Keep the wire ordinals independent of both the search enum and rgconf.
template <class Wire>
struct ForceNormCode {
    ConvergenceNormType search;
    Wire wire;
};

template <class Wire>
inline constexpr ForceNormCode<Wire> forceNormCodes[] = {
    {ConvergenceNormType::L2_NORM, Wire::L2_NORM},
    {ConvergenceNormType::LINF_NORM, Wire::LINF_NORM},
    {ConvergenceNormType::MAX_FORCE_ON_ATOM, Wire::MAX_FORCE_ON_ATOM},
};

/// @brief Encode a selected search norm in the unified configuration.
inline schema::ConvergenceForceNorm encodeForceNorm(ConvergenceNormType norm)
{
    for (const auto& code: forceNormCodes<schema::ConvergenceForceNorm>)
        if (code.search == norm) return code.wire;
    throw std::invalid_argument("Unknown convergence force norm");
}

/// @brief Reject wire values that the search cannot represent.
template <class Error = std::invalid_argument, class Wire>
inline ConvergenceNormType decodeForceNorm(Wire norm, const char* message)
{
    for (const auto& code: forceNormCodes<Wire>)
        if (code.wire == norm) return code.search;
    throw Error(message);
}

}  // namespace gpr::io
