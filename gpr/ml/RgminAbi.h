// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

// ABI contract with rgmin. The header gpridge compiles against must
// carry the major gpridge is written for and a minor at or above the
// lowest minor that declares every rgmin symbol gpridge calls. The
// library found at run time must accept the stamp built from that header.

#include <rgmin.h>

#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

/// Major of the rgmin C ABI gpridge is written against.
#define GPR_RGMIN_ABI_MAJOR 1
/// ABI minor 66 adds rgmin_minimize_hvp_precond and minor 68 the value
/// noise of rgmin_control_t. Meson also checks for the BFGS and SR1
/// exports when selecting the linked package.
#define GPR_RGMIN_ABI_MIN_MINOR 68

static_assert(RGMIN_ABI_VERSION_MAJOR == GPR_RGMIN_ABI_MAJOR,
              "gpridge is written against rgmin C ABI major "
              "GPR_RGMIN_ABI_MAJOR; the rgmin.h found declares another "
              "major");
static_assert(RGMIN_ABI_VERSION_MINOR >= GPR_RGMIN_ABI_MIN_MINOR,
              "gpridge needs rgmin C ABI minor GPR_RGMIN_ABI_MIN_MINOR or "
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
    return "rgmin ABI mismatch: gpridge was built against rgmin.h " +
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

/// The message for a linked library without HiGHS; empty when it has it.
/// rgmin keeps a step inside bounds with HiGHS only. The L-BFGS fits of the
/// hyperparameters have bounds, so all of them would fail.
[[nodiscard]] inline std::string missingHighs()
{
    const rgmin_control_t control = rgmin_control_default();
    rgmin_solver_t* probe = rgmin_solver_create(RGMIN_LBFGS, &control, 1);
    const bool available =
        probe != nullptr && rgmin_solver_set_highs(probe, 1) == 0;
    rgmin_solver_free(probe);
    if (available) return {};
    return "the loaded rgmin library was built without HiGHS, which gpridge "
           "needs to keep the hyperparameters inside their bounds; build "
           "rgmin with its cargo feature highs "
           "(-Drgmin:rgmin_features=capi,highs)";
}

/// Checks the linked library once, before the first rgmin call. Throws
/// std::runtime_error on an ABI mismatch or without HiGHS; there is no
/// fallback.
inline void requireCompatibleLibrary()
{
    static std::once_flag checked;
    static std::string failure;
    std::call_once(checked, [] {
        failure = linkedLibraryMismatch();
        if (failure.empty()) failure = missingHighs();
    });
    if (!failure.empty()) throw std::runtime_error(failure);
}

}  // namespace gpr::rgmin_abi
