// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gpr::cli {

/// @brief True when @p end consumed a number and only whitespace remains.
inline bool cliNumberConsumed(const char* start, const char* end,
                              const char* stop)
{
    if (end == start) return false;
    for (const char* p = end; p != stop; ++p) {
        switch (*p) {
            case ' ':
            case '\t':
            case '\n':
            case '\r':
            case '\v':
            case '\f':
                break;
            default:
                return false;
        }
    }
    return true;
}

/// @brief Report a numeric token the driver did not accept.
inline std::string cliNumberError(const char* flag, std::string_view token)
{
    const std::string detail =
        "expects a number, got '" + std::string(token) + "'";
    if (flag == nullptr || flag[0] == '\0') return detail;
    return std::string(flag) + " " + detail;
}

/// @brief Parse a complete double, leaving non-finite tokens for the caller.
///
/// Overflow stays infinite and underflow stays zero, matching the previous
/// `atof` result, so a later finite-and-positive check still names `nan` and
/// `inf`. A unit suffix is not part of the number.
inline double requireCliDouble(const char* flag, std::string_view value)
{
    const std::string text(value);
    char* end = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (!cliNumberConsumed(text.c_str(), end, text.c_str() + text.size()))
        throw std::invalid_argument(cliNumberError(flag, value));
    return parsed;
}

/// @brief Parse a complete base-10 integer that fits in `int`.
inline int requireCliInt(const char* flag, std::string_view value)
{
    const std::string text(value);
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(text.c_str(), &end, 10);
    if (errno == ERANGE ||
        !cliNumberConsumed(text.c_str(), end, text.c_str() + text.size()) ||
        parsed < std::numeric_limits<int>::min() ||
        parsed > std::numeric_limits<int>::max())
        throw std::invalid_argument(cliNumberError(flag, value));
    return static_cast<int>(parsed);
}

/// @brief Parse a complete base-10 integer that fits in `long`.
inline long requireCliLong(const char* flag, std::string_view value)
{
    const std::string text(value);
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(text.c_str(), &end, 10);
    if (errno == ERANGE ||
        !cliNumberConsumed(text.c_str(), end, text.c_str() + text.size()) ||
        parsed < std::numeric_limits<long>::min() ||
        parsed > std::numeric_limits<long>::max())
        throw std::invalid_argument(cliNumberError(flag, value));
    return static_cast<long>(parsed);
}

/// @brief Parse a complete base-10 integer into `unsigned int`.
///
/// A negative value that fits in `int` wraps the way assigning that `int`
/// to `unsigned int` does, so `--seed -1` stays the all-bits seed.
inline unsigned int requireCliUnsigned(const char* flag, std::string_view value)
{
    const std::string text(value);
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(text.c_str(), &end, 10);
    if (errno == ERANGE ||
        !cliNumberConsumed(text.c_str(), end, text.c_str() + text.size()) ||
        parsed < std::numeric_limits<int>::min() ||
        parsed >
            static_cast<long long>(std::numeric_limits<unsigned int>::max()))
        throw std::invalid_argument(cliNumberError(flag, value));
    return static_cast<unsigned int>(parsed);
}

/// @brief Parse a complete base-10 integer into `uint64_t`.
///
/// A leading minus wraps in the unsigned width, matching `atoll` cast to
/// `uint64_t`.
inline std::uint64_t requireCliUint64(const char* flag, std::string_view value)
{
    const std::string text(value);
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(text.c_str(), &end, 10);
    if (errno == ERANGE ||
        !cliNumberConsumed(text.c_str(), end, text.c_str() + text.size()))
        throw std::invalid_argument(cliNumberError(flag, value));
    return static_cast<std::uint64_t>(parsed);
}

}  // namespace gpr::cli
