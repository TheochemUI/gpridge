// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#ifdef USE_CAPNP
#include <capnp/message.h>

#include <memory>
#include <string>

#include "schema/params.capnp.h"

namespace gpr::io {

[[nodiscard]] bool isTomlConfigPath(const std::string& path);

enum class UnifiedConfigMethod {
    AsWritten,
    Dimer,
};

/**
 * @brief Own the backing storage for a unified binary or TOML config.
 *
 * A case-insensitive .toml extension selects TOML parsing. Other paths
 * contain an unpacked Cap'n Proto message. Readers remain valid for the
 * lifetime of this object, which cannot be copied or moved.
 */
class UnifiedConfigMessage {
public:
    explicit UnifiedConfigMessage(
        const std::string& path,
        UnifiedConfigMethod toml_method = UnifiedConfigMethod::AsWritten);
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
