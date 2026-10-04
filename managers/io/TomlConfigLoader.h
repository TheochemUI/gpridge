// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#pragma once

#ifdef USE_CAPNP
#include <capnp/message.h>

#include <string>

namespace gpr::io {

/**
 * @brief Parse NEB configuration into the unified Cap'n Proto schema.
 *
 * The band, gp, uncertainty, acquisition, trust, oracle and run tables
 * populate the corresponding schema blocks. The method union selects NEB.
 * Unset fields retain the schema defaults. An explicit command-line option
 * overrides the file value when the driver applies this message as its
 * baseline. Invalid enum names and incompatible value types throw.
 */
void loadInputParametersFromToml(const std::string& path,
                                 capnp::MallocMessageBuilder& message);

}  // namespace gpr::io
#endif
