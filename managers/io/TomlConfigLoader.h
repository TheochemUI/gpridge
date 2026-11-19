// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#ifdef USE_CAPNP
#include <capnp/message.h>

#include <stdexcept>
#include <string>

namespace gpr::io {

/// A number that the integer field of a configuration key cannot hold: an
/// infinity or NaN, a fraction, or a whole number outside the range of the
/// field. key() is the leaf key name within its table; path() is the full
/// dotted configuration key path.
class ConfigValueRangeError : public std::invalid_argument {
public:
    enum class Reason { NotFinite, NotIntegral, OutOfRange };

    ConfigValueRangeError(std::string path, Reason reason);

    [[nodiscard]] const std::string& key() const noexcept
    {
        return key_;
    }
    [[nodiscard]] const std::string& path() const noexcept
    {
        return path_;
    }
    [[nodiscard]] Reason reason() const noexcept
    {
        return reason_;
    }

private:
    std::string key_;
    std::string path_;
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
 */
void loadInputParametersFromToml(const std::string& path,
                                 capnp::MallocMessageBuilder& message);

}  // namespace gpr::io
#endif
