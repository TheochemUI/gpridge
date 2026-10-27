// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

// ABI contract with readcon-core. The header must carry the major gpr_optim
// is written for and a minor at or above the lowest minor that declares the
// frame calls gpr_optim makes; the loaded library must report the same
// major and layout revision as that header.

#include <readcon-core.h>

#include <cstdint>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

/// Major of the readcon-core C ABI gpr_optim is written against.
#define GPR_READCON_ABI_MAJOR 1
/// Lowest minor: the stamp (RKR_ABI_VERSION_*, rkr_abi_version_*) first
/// appears with the frame view and builder calls at minor 0.
#define GPR_READCON_ABI_MIN_MINOR 0

static_assert(RKR_ABI_VERSION_MAJOR == GPR_READCON_ABI_MAJOR,
              "gpr_optim is written against readcon-core C ABI major "
              "GPR_READCON_ABI_MAJOR; the readcon-core.h found declares "
              "another major");
static_assert(RKR_ABI_VERSION_MINOR >= GPR_READCON_ABI_MIN_MINOR,
              "readcon-core C ABI is older than gpr_optim needs "
              "(see subprojects/readcon-core.wrap)");

namespace gpr::readcon_abi {

struct Stamp {
    std::uint32_t major = 0;
    std::uint32_t minor = 0;
    std::uint32_t layout = 0;
};

[[nodiscard]] inline std::string describe(const Stamp& stamp)
{
    std::ostringstream out;
    out << stamp.major << '.' << stamp.minor << " layout " << stamp.layout;
    return out.str();
}

/// Empty when the library agrees with the header on major and layout
/// revision and is not older in minor; otherwise a message naming both.
[[nodiscard]] inline std::string mismatch(const Stamp& header,
                                          const Stamp& library)
{
    if (header.major == library.major && header.layout == library.layout &&
        library.minor >= header.minor)
        return {};
    return "readcon-core ABI mismatch: gpr_optim was built against "
           "readcon-core.h " +
           describe(header) + " and the loaded library reports " +
           describe(library);
}

[[nodiscard]] inline Stamp headerStamp() noexcept
{
    return {RKR_ABI_VERSION_MAJOR, RKR_ABI_VERSION_MINOR,
            RKR_ABI_LAYOUT_REVISION};
}

[[nodiscard]] inline Stamp libraryStamp()
{
    return {readcon::rkr_abi_version_major(), readcon::rkr_abi_version_minor(),
            readcon::rkr_abi_layout_revision()};
}

/// Checks the loaded library once, before the first readcon call. Throws
/// std::runtime_error on a mismatch; there is no fallback.
inline void requireCompatibleLibrary()
{
    static std::once_flag checked;
    static std::string failure;
    std::call_once(checked,
                   [] { failure = mismatch(headerStamp(), libraryStamp()); });
    if (!failure.empty()) throw std::runtime_error(failure);
}

}  // namespace gpr::readcon_abi
