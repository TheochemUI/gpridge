// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <string>
#include <vector>

namespace gpr::runtime {

/// A runtime dependency expressed using the component vocabulary shared by
/// CycloneDX and stackhands/eb-stack: a stable identity plus attestable
/// properties.  Components are process-local and append-only.
struct Component {
    std::string name;
    std::string version;
    std::string role;
    std::string load = "linked";  ///< linked, dlopen, or inprocess
    std::string path;
    std::string sha256;
    bool verified = false;
};

/// Register a component observed by a driver or loader. Re-registering the
/// same role/name replaces it, so repeated setup stays deterministic.
void registerComponent(Component component);

/// A stable snapshot including the linked ABI dependencies.
[[nodiscard]] std::vector<Component> components();

/// Canonical JSON record used by run provenance. Keys and components are
/// sorted. The top-level sha256 identifies the same record with that digest
/// field omitted, avoiding a self-referential hash.
[[nodiscard]] std::string manifestJson();
[[nodiscard]] std::string manifestSha256();

}  // namespace gpr::runtime
