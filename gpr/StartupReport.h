// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

// One line format for everything the programs report about themselves at
// start: "[startup] <topic> key=value key=value". The engine report and the
// ABI report use it, so a campaign log is parsed one way.

#include <string>
#include <utility>
#include <vector>

namespace gpr::startup {

using Field = std::pair<std::string, std::string>;

[[nodiscard]] inline std::string line(const std::string& topic,
                                      const std::vector<Field>& fields)
{
    std::string out = "[startup] " + topic;
    for (const auto& [key, value]: fields)
        out += " " + key + "=" + value;
    return out;
}

/// Whether the anneal box-ensemble stage is compiled into this build.
[[nodiscard]] constexpr bool annealStageCompiled() noexcept
{
#ifdef USE_ANNEAL
    return true;
#else
    return false;
#endif
}

/// "[startup] anneal stage=compiled|absent requested=true|false".
[[nodiscard]] inline std::string annealLine(bool requested)
{
    return line("anneal",
                {{"stage", annealStageCompiled() ? "compiled" : "absent"},
                 {"requested", requested ? "true" : "false"}});
}

/// "[startup] linalg mode=reproducible|library threads=N".
[[nodiscard]] inline std::string linalgLine(const std::string& mode,
                                            int threads)
{
    return line("linalg",
                {{"mode", mode}, {"threads", std::to_string(threads)}});
}

}  // namespace gpr::startup
