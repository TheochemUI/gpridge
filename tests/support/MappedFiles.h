// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <fstream>
#include <optional>
#include <string>

namespace gpr_test {

/// Whether this process maps a file whose path contains `part`, or nothing
/// on a system without /proc/self/maps.
inline std::optional<bool> mapsFile(const std::string& part)
{
    std::ifstream maps("/proc/self/maps");
    if (!maps) return std::nullopt;
    for (std::string line; std::getline(maps, line);)
        if (line.find(part) != std::string::npos) return true;
    return false;
}

}  // namespace gpr_test
