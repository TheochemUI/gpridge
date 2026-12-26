// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace gpr::native_abi {

/// @brief A version stamp specific to one native library.
template <class Library>
struct Stamp {
    std::uint32_t major = 0;
    std::uint32_t minor = 0;
    std::uint32_t layout = 0;

    [[nodiscard]] bool sameLayout(const Stamp& header) const noexcept
    {
        return major == header.major && layout == header.layout;
    }

    [[nodiscard]] bool covers(const Stamp& header) const noexcept
    {
        return sameLayout(header) && minor >= header.minor;
    }
};

/// @brief Format the header and library identities consistently.
template <class Library>
[[nodiscard]] inline std::string describe(const Stamp<Library>& stamp)
{
    return std::to_string(stamp.major) + "." + std::to_string(stamp.minor) +
           " layout " + std::to_string(stamp.layout);
}

/// @brief Cache the result of a single library check, including rejections.
template <std::string (*Check)()>
inline void requireCompatible()
{
    // The initializer owns the string. A callback resolved in a different
    // shared object must never write to a separately guarded static.
    static const std::string failure = Check();
    if (!failure.empty()) throw std::runtime_error(failure);
}

}  // namespace gpr::native_abi
