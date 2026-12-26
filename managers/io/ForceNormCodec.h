// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <stdexcept>

#include "gpr/Enums.h"
#include "schema/params.capnp.h"

namespace gpr::io {

// Keep the wire ordinals independent of both the search enum and rgconf.
struct ForceNormCode {
    ConvergenceNormType search;
    schema::ConvergenceForceNorm wire;
};

inline constexpr ForceNormCode forceNormCodes[] = {
    {ConvergenceNormType::L2_NORM, schema::ConvergenceForceNorm::L2_NORM},
    {ConvergenceNormType::LINF_NORM, schema::ConvergenceForceNorm::LINF_NORM},
    {ConvergenceNormType::MAX_FORCE_ON_ATOM,
     schema::ConvergenceForceNorm::MAX_FORCE_ON_ATOM},
};

/// @brief Encode a selected search norm in the unified configuration.
inline schema::ConvergenceForceNorm encodeForceNorm(ConvergenceNormType norm)
{
    for (const auto& code: forceNormCodes)
        if (code.search == norm) return code.wire;
    throw std::invalid_argument("Unknown convergence force norm");
}

/// @brief Reject wire values that the search cannot represent.
inline ConvergenceNormType decodeForceNorm(schema::ConvergenceForceNorm norm,
                                           const char* message)
{
    for (const auto& code: forceNormCodes)
        if (code.wire == norm) return code.search;
    throw std::invalid_argument(message);
}

}  // namespace gpr::io
