// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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
/// Lowest minor that declares every rgmin symbol gpr_optim calls. Minor 43
/// adds rgmin_lbfgs_pairs_push_rho, which LBFGS.cpp uses to preserve the
/// caller-computed reciprocal curvature.
///
/// rgmin_bfgs_hessian_update and rgmin_sr1_hessian_update are not part of
/// minor 43, and minor 52's changelog does not include them.
/// has_header_symbol is the gate until Saddle tags the minor that adds
/// the exports. This floor must move to that minor once the tag exists.
#define GPR_RGMIN_ABI_MIN_MINOR 43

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
