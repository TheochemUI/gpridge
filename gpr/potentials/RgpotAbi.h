// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

// ABI contract with rgpot-core, the Rust core that librgpot carries. The
// rgpot.h gpr_optim compiles against must declare the major gpr_optim is
// written for; the library loaded at run time must accept the stamp built
// from that header and agree on major and layout revision. The stamp covers
// the C interface of rgpot-core. It does not cover the layout of rgpot's
// header-only C++ classes (Potential, ForceOut, the potential frontends)
// that gpr_optim compiles into itself; those follow the revision pinned in
// subprojects/rgpot.wrap.
//
// Builds without rgpot-core have no rgpot.h and no stamp; the check is
// then absent at compile time and a no-op at run time.

#if __has_include(<rgpot.h>)
#define GPR_RGPOT_ABI_CHECKED 1
#include <rgpot.h>

#include <cstdint>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

/// Major of the rgpot-core C ABI gpr_optim is written against.
#define GPR_RGPOT_ABI_MAJOR 1
/// Lowest minor: the stamp (RGPOT_ABI_VERSION_*, rgpot_abi_stamp) first
/// appears at minor 0.
#define GPR_RGPOT_ABI_MIN_MINOR 0

static_assert(RGPOT_ABI_VERSION_MAJOR == GPR_RGPOT_ABI_MAJOR,
              "gpr_optim is written against rgpot-core C ABI major "
              "GPR_RGPOT_ABI_MAJOR; the rgpot.h found declares another major");
static_assert(RGPOT_ABI_VERSION_MINOR >= GPR_RGPOT_ABI_MIN_MINOR,
              "rgpot-core C ABI is older than gpr_optim needs "
              "(see subprojects/rgpot.wrap)");

namespace gpr::rgpot_abi {

struct Stamp {
    unsigned major = 0;
    unsigned minor = 0;
    unsigned layout = 0;
};

[[nodiscard]] inline std::string describe(const Stamp& stamp)
{
    std::ostringstream out;
    out << stamp.major << '.' << stamp.minor << " layout " << stamp.layout;
    return out.str();
}

/// Empty when the library accepts the header's stamp and agrees with it on
/// major and layout revision; otherwise a message naming both stamps.
/// `library_accepts` is the result of rgpot_abi_compatible on the header's
/// stamp.
[[nodiscard]] inline std::string mismatch(const Stamp& header,
                                          const Stamp& library,
                                          bool library_accepts)
{
    if (library_accepts && header.major == library.major &&
        header.layout == library.layout)
        return {};
    return "rgpot ABI mismatch: gpr_optim was built against rgpot.h " +
           describe(header) + " and the loaded rgpot library reports " +
           describe(library) +
           (library_accepts ? "" : " and rejects the header's stamp");
}

[[nodiscard]] inline Stamp headerStamp() noexcept
{
    return {RGPOT_ABI_VERSION_MAJOR, RGPOT_ABI_VERSION_MINOR,
            RGPOT_ABI_LAYOUT_REVISION};
}

[[nodiscard]] inline Stamp libraryStamp()
{
    const rgpot_abi_stamp_t stamp = rgpot_abi_stamp();
    return {stamp.abi_major, stamp.abi_minor, stamp.layout_revision};
}

/// The mismatch message for the loaded library; empty when compatible.
[[nodiscard]] inline std::string loadedLibraryMismatch()
{
    const Stamp header = headerStamp();
    rgpot_abi_stamp_t compiled{};
    compiled.abi_major = static_cast<std::uint16_t>(header.major);
    compiled.abi_minor = static_cast<std::uint16_t>(header.minor);
    compiled.layout_revision = static_cast<std::uint16_t>(header.layout);
    return mismatch(header, libraryStamp(),
                    rgpot_abi_compatible(&compiled) != 0);
}

/// Checks the loaded library once, before the first rgpot potential is
/// built. Throws std::runtime_error on a mismatch; there is no fallback.
inline void requireCompatibleLibrary()
{
    static std::once_flag checked;
    static std::string failure;
    std::call_once(checked, [] { failure = loadedLibraryMismatch(); });
    if (!failure.empty()) throw std::runtime_error(failure);
}

}  // namespace gpr::rgpot_abi
#else
namespace gpr::rgpot_abi {
inline void requireCompatibleLibrary() { }
}  // namespace gpr::rgpot_abi
#endif
