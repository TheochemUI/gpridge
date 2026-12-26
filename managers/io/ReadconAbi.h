// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

// ABI contract with readcon-core. The header must carry the major gpridge
// is written for and a minor at or above the lowest minor that declares the
// frame calls gpridge makes; the loaded library must report the same
// major and layout revision as that header.

#include <readcon-core.h>

#include <cstdint>
#include <string>

#include "../../gpr/NativeAbi.h"

/// Major of the readcon-core C ABI gpridge is written against.
#define GPR_READCON_ABI_MAJOR 2
/// Lowest minor: the stamp (RKR_ABI_VERSION_*, rkr_abi_version_*) first
/// appears with the frame view and builder calls at minor 0.
#define GPR_READCON_ABI_MIN_MINOR 0

static_assert(RKR_ABI_VERSION_MAJOR == GPR_READCON_ABI_MAJOR,
              "gpridge is written against readcon-core C ABI major "
              "GPR_READCON_ABI_MAJOR; the readcon-core.h found declares "
              "another major");
static_assert(RKR_ABI_VERSION_MINOR >= GPR_READCON_ABI_MIN_MINOR,
              "readcon-core C ABI is older than gpridge needs "
              "(see subprojects/readcon-core.wrap)");

namespace gpr::readcon_abi {

struct Library;
using Stamp = native_abi::Stamp<Library>;
using native_abi::describe;

/// Empty when the library agrees with the header on major and layout
/// revision and is not older in minor; otherwise a message naming both.
[[nodiscard]] inline std::string mismatch(const Stamp& header,
                                          const Stamp& library)
{
    if (library.covers(header))
        return {};
    return "readcon-core ABI mismatch: gpridge was built against "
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

[[nodiscard]] inline std::string loadedLibraryMismatch()
{
    return mismatch(headerStamp(), libraryStamp());
}

/// Checks the loaded library once, before the first readcon call. Throws
/// std::runtime_error on a mismatch; there is no fallback.
inline void requireCompatibleLibrary()
{
    native_abi::requireCompatible<loadedLibraryMismatch>();
}

}  // namespace gpr::readcon_abi
