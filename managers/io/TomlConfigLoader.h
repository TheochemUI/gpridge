// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <string_view>

#include "gpr/auxiliary/ForceNorm.h"

#ifdef USE_CAPNP
#include <capnp/message.h>

#include <stdexcept>
#include <string>

namespace gpr::io {

/// A number that the integer field of a configuration key cannot hold: an
/// infinity or NaN, a fraction, or a whole number outside the range of the
/// field. The key is the name within its table, as in the other loader errors.
class ConfigValueRangeError : public std::invalid_argument {
public:
    enum class Reason { NotFinite, NotIntegral, OutOfRange };

    ConfigValueRangeError(std::string key, Reason reason);

    [[nodiscard]] const std::string& key() const noexcept
    {
        return key_;
    }
    [[nodiscard]] Reason reason() const noexcept
    {
        return reason_;
    }

private:
    std::string key_;
    Reason reason_;
};

/**
 * @brief Parse NEB configuration into the unified Cap'n Proto schema.
 *
 * The band, gp, uncertainty, acquisition, trust, oracle and run tables
 * populate the corresponding schema blocks. The method union selects NEB.
 * Unset fields retain the schema defaults. An explicit command-line option
 * overrides the file value when the driver applies this message as its
 * baseline. Invalid enum names and incompatible value types throw.
 * A number that an integer field cannot hold throws ConfigValueRangeError.
 * When the loader is built with GPRN_HAS_RGCONF, rgconf profile
 * gpridgeLegacyToml resolves the same file. Explicit canonical fields are
 * written onto the message; profile defaults are not.
 */
void loadInputParametersFromToml(const std::string& path,
                                 capnp::MallocMessageBuilder& message);

/// True when this binary resolves TOML through rgconf.
bool rgconfBridgeActive();

/// @brief Resolve a driver force norm without importing profile defaults.
std::optional<ConvergenceNormType> parseForceNormOption(std::string_view value);

}  // namespace gpr::io
#else
namespace gpr::io {

/// @brief Parse the driver vocabulary in builds without the config reader.
inline std::optional<ConvergenceNormType> parseForceNormOption(
    std::string_view value)
{
    return gpr::parseForceNorm(value);
}

}  // namespace gpr::io
#endif
