// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <cmath>
#include <ios>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace pot {

/// Value of the potential parameter @p key written as @p text. The whole text
/// is the value, so white space or a trailing character is refused, as are
/// numbers out of range and non-finite ones. Numbers are read in the classic
/// locale: a host that writes a decimal comma does not change what "0.5"
/// means. Throws std::invalid_argument naming the key.
template <typename T>
T parameterFromText(const std::string& key, const std::string& text)
{
    const auto refused = [&](const char* expected) {
        return std::invalid_argument("potential parameter '" + key +
                                     "' expects " + expected + ", got '" +
                                     text + "'");
    };
    if constexpr (std::is_same_v<T, std::string>) {
        return text;
    } else if constexpr (std::is_same_v<T, bool>) {
        if (text == "true" || text == "yes" || text == "on" || text == "1")
            return true;
        if (text == "false" || text == "no" || text == "off" || text == "0")
            return false;
        throw refused("true or false");
    } else {
        // A stream wraps a negative number stored into an unsigned type.
        static_assert(std::is_arithmetic_v<T> && std::is_signed_v<T>,
                      "unsupported parameter type");
        std::istringstream input(text);
        input.imbue(std::locale::classic());
        T value{};
        const bool whole =
            (input >> std::noskipws >> value) &&
            input.peek() == std::istringstream::traits_type::eof();
        if (!whole || !std::isfinite(static_cast<double>(value)))
            throw refused(std::is_integral_v<T> ? "an integer"
                                                : "a finite number");
        return value;
    }
}

/// The refusal of a parameter @p owner does not read, naming those it reads.
inline std::invalid_argument unknownParameter(
    const std::string& owner, const std::string& key,
    const std::set<std::string>& known)
{
    std::string message = owner + " has no parameter '" + key + "'; it " +
                          (known.empty() ? "takes no key=value parameters"
                                         : "reads");
    const char* separator = " ";
    for (const auto& name: known) {
        message += separator + name;
        separator = ", ";
    }
    return std::invalid_argument(message);
}

/// Refuses a parameter that has to be a positive finite number.
inline void requirePositiveParameter(const std::string& key, double value)
{
    if (!(value > 0.0) || !std::isfinite(value))
        throw std::invalid_argument("potential parameter must be positive: " +
                                    key);
}

}  // namespace pot
