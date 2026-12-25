// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <fstream>
#include <string>

namespace gpr_test {

/// Whether this process maps a file whose path contains `part`. Read from
/// /proc, so a system without it answers no.
inline bool mapsFile(const std::string& part)
{
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);)
        if (line.find(part) != std::string::npos) return true;
    return false;
}

}  // namespace gpr_test
