// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_AUXILIARY_INTEGER_PARSE_H_
#define GPR_AUXILIARY_INTEGER_PARSE_H_

#include <charconv>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace gpr {

/// The whole of @p text is a base-10 integer in [INT_MIN, INT_MAX].
/// One leading '+' is accepted. Whitespace and trailing characters are not.
[[nodiscard]] inline int parseStrictInt(std::string_view text)
{
    if (text.empty()) {
        throw std::invalid_argument("expected a base-10 integer");
    }
    std::string_view body = text;
    if (body.front() == '+') {
        body.remove_prefix(1);
        if (body.empty() || body.front() == '+' || body.front() == '-') {
            throw std::invalid_argument("expected a base-10 integer");
        }
    }
    int value = 0;
    const char* const first = body.data();
    const char* const last = first + body.size();
    const std::from_chars_result parsed = std::from_chars(first, last, value);
    if (parsed.ec != std::errc{} || parsed.ptr != last) {
        throw std::invalid_argument(
            "expected a base-10 integer in [" +
            std::to_string(std::numeric_limits<int>::min()) + ", " +
            std::to_string(std::numeric_limits<int>::max()) + "]");
    }
    return value;
}

/// Optimizer and model report levels are stored in a uint8_t.
[[nodiscard]] inline std::uint8_t requireReportLevel(int level)
{
    if (level < 0 ||
        level > static_cast<int>(std::numeric_limits<std::uint8_t>::max())) {
        throw std::invalid_argument("report_level must be in [0, 255]");
    }
    return static_cast<std::uint8_t>(level);
}

}  // namespace gpr

#endif  // GPR_AUXILIARY_INTEGER_PARSE_H_
