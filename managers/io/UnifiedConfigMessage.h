// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#ifdef USE_CAPNP
#include <capnp/message.h>

#include <memory>
#include <string>
#include <vector>

#include "schema/params.capnp.h"

namespace gpr::io {

[[nodiscard]] bool isTomlConfigPath(const std::string& path);

/// The oracle a configuration names, as gprn and gprd both read it.
struct OracleSelection {
    /// Empty when the configuration does not name a potential.
    std::string potential;
    /// Flat rgpot PotentialConfig message; empty when absent.
    std::vector<unsigned char> potential_config;
    /// InputParameters.oraclePlugin: an engine library and the parameters
    /// message it is created from. Empty strings when absent.
    std::string plugin_name;
    std::string library_path;
    std::string params_path;
    std::vector<unsigned char> opaque_payload;
};

[[nodiscard]] OracleSelection readOracleSelection(
    gpr::schema::InputParameters::Reader params);

enum class UnifiedConfigMethod {
    AsWritten,
    Dimer,
    /// Require the legacy binary layout regardless of the file extension.
    LegacyDimerBinary,
};

/**
 * @brief Own the backing storage for a unified binary or TOML config.
 *
 * By default a case-insensitive .toml extension selects TOML. Other paths
 * contain an unpacked Cap'n Proto message. Readers remain valid for the
 * lifetime of this object, which cannot be copied or moved.
 */
class UnifiedConfigMessage {
public:
    explicit UnifiedConfigMessage(
        const std::string& path,
        UnifiedConfigMethod method = UnifiedConfigMethod::AsWritten);
    ~UnifiedConfigMessage();

    UnifiedConfigMessage(const UnifiedConfigMessage&) = delete;
    UnifiedConfigMessage& operator=(const UnifiedConfigMessage&) = delete;
    UnifiedConfigMessage(UnifiedConfigMessage&&) = delete;
    UnifiedConfigMessage& operator=(UnifiedConfigMessage&&) = delete;

    [[nodiscard]] gpr::schema::InputParameters::Reader reader() const;

private:
    struct BinaryStorage;
    std::unique_ptr<capnp::MallocMessageBuilder> toml_message_;
    std::unique_ptr<BinaryStorage> binary_;
};

}  // namespace gpr::io
#endif
