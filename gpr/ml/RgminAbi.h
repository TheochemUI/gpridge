// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

// ABI contract with rgmin. The header gpr_optim compiles against must
// carry the major gpr_optim is written for and a minor at or above the
// lowest minor that declares every rgmin symbol gpr_optim calls. The
// library found at run time must accept the stamp built from that header.

#include <rgmin.h>

#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

/// Major of the rgmin C ABI gpr_optim is written against.
#define GPR_RGMIN_ABI_MAJOR 1
/// Lowest minor with the session semantics gpr_optim relies on. Minor 27
/// declares rgmin_solver_rebase, rgmin_solver_push_pair,
/// rgmin_solver_pair_count, rgmin_solver_search_direction,
/// rgmin_minimize_scg_with_options and rgmin_lowest_eigenpair. Minor 28
/// makes rgmin_solver_rebase also reset the step scale and the acceptance
/// window (rgmin CHANGELOG, "C ABI minor 28"); the persistent MAP session
/// restarts each warm fit from the control's opening step and an empty
/// acceptance window, so the floor is 28.
#define GPR_RGMIN_ABI_MIN_MINOR 28

static_assert(RGMIN_ABI_VERSION_MAJOR == GPR_RGMIN_ABI_MAJOR,
              "gpr_optim is written against rgmin C ABI major "
              "GPR_RGMIN_ABI_MAJOR; the rgmin.h found declares another "
              "major");
static_assert(RGMIN_ABI_VERSION_MINOR >= GPR_RGMIN_ABI_MIN_MINOR,
              "gpr_optim needs rgmin C ABI minor GPR_RGMIN_ABI_MIN_MINOR or "
              "newer; the rgmin.h found is older (see subprojects/rgmin.wrap)");

namespace gpr::rgmin_abi {

/// Header and library identities as plain numbers.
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
/// `library_accepts` is the result of rgmin_abi_compatible on the header's
/// stamp.
[[nodiscard]] inline std::string mismatch(const Stamp& header,
                                          const Stamp& library,
                                          bool library_accepts)
{
    if (library_accepts && header.major == library.major &&
        header.layout == library.layout)
        return {};
    return "rgmin ABI mismatch: gpr_optim was built against rgmin.h " +
           describe(header) + " and the loaded rgmin library reports " +
           describe(library) +
           (library_accepts ? "" : " and rejects the header's stamp");
}

[[nodiscard]] inline Stamp headerStamp() noexcept
{
    return {RGMIN_ABI_VERSION_MAJOR, RGMIN_ABI_VERSION_MINOR,
            RGMIN_ABI_LAYOUT_REVISION};
}

[[nodiscard]] inline Stamp libraryStamp()
{
    const rgmin_abi_stamp_t stamp = rgmin_abi_stamp();
    return {stamp.abi_major, stamp.abi_minor, stamp.layout_revision};
}

/// The mismatch message for the linked library; empty when compatible.
[[nodiscard]] inline std::string linkedLibraryMismatch()
{
    const Stamp header = headerStamp();
    const rgmin_abi_stamp_t compiled{static_cast<uint16_t>(header.major),
                                     static_cast<uint16_t>(header.minor),
                                     static_cast<uint16_t>(header.layout)};
    return mismatch(header, libraryStamp(),
                    rgmin_abi_compatible(&compiled) != 0);
}

/// Checks the linked library once, before the first rgmin call. Throws
/// std::runtime_error on a mismatch; there is no fallback.
inline void requireCompatibleLibrary()
{
    static std::once_flag checked;
    static std::string failure;
    std::call_once(checked, [] { failure = linkedLibraryMismatch(); });
    if (!failure.empty()) throw std::runtime_error(failure);
}

}  // namespace gpr::rgmin_abi
