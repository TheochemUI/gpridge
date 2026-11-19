// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

// Layout stamp between gprn/gprd and libgpr_optim.
//
// GPNEBResult and OCINEBResult are filled by the library and destroyed by
// the driver. A driver built against an older header frees the wrong
// offsets and segfaults. The byte counts below are compiled into the
// driver from this header, and libraryResultLayout() returns the counts
// compiled into libgpr_optim. They disagree exactly when the two were not
// built together.
//
// Bump kResultLayoutVersion when either struct's layout changes, including
// a reorder that keeps the size. A size change is caught even if the
// version is left alone.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "neb/OCINEBController.h"

namespace gpr::optim_abi {

/// Bump when GPNEBResult or OCINEBResult changes layout.
/// 2: GPNEBResult::prior_observations (OCINEBResult embeds that result).
inline constexpr std::uint32_t kResultLayoutVersion = 2;

struct ResultLayoutStamp {
    std::uint32_t version = 0;
    std::uint32_t gpneb_result_bytes = 0;
    std::uint32_t ocineb_result_bytes = 0;
};

[[nodiscard]] inline bool operator==(const ResultLayoutStamp& a,
                                     const ResultLayoutStamp& b) noexcept
{
    return a.version == b.version &&
           a.gpneb_result_bytes == b.gpneb_result_bytes &&
           a.ocineb_result_bytes == b.ocineb_result_bytes;
}

/// What this translation unit compiled against.
[[nodiscard]] inline ResultLayoutStamp compiledResultLayout() noexcept
{
    return {kResultLayoutVersion,
            static_cast<std::uint32_t>(sizeof(neb::GPNEBResult)),
            static_cast<std::uint32_t>(sizeof(neb::OCINEBResult))};
}

/// What libgpr_optim was built with. Defined in the library, not inline,
/// so a stale driver cannot satisfy the check with its own copy.
[[nodiscard]] ResultLayoutStamp libraryResultLayout();

[[nodiscard]] inline std::string describe(const ResultLayoutStamp& stamp)
{
    return std::to_string(stamp.version) + "/" +
           std::to_string(stamp.gpneb_result_bytes) + "/" +
           std::to_string(stamp.ocineb_result_bytes);
}

/// Empty when the stamps agree. Otherwise a message naming both.
[[nodiscard]] inline std::string resultLayoutMismatch(
    const ResultLayoutStamp& driver, const ResultLayoutStamp& library)
{
    if (driver == library)
        return {};
    return "libgpr_optim result layout mismatch: this program was built "
           "against layout " +
           std::to_string(driver.version) + " (GPNEBResult " +
           std::to_string(driver.gpneb_result_bytes) +
           " bytes, OCINEBResult " +
           std::to_string(driver.ocineb_result_bytes) +
           " bytes) but the loaded library reports layout " +
           std::to_string(library.version) + " (GPNEBResult " +
           std::to_string(library.gpneb_result_bytes) +
           " bytes, OCINEBResult " +
           std::to_string(library.ocineb_result_bytes) +
           " bytes). Rebuild gprn and gprd against this libgpr_optim; a "
           "stale driver frees the wrong offsets in OCINEBResult's "
           "destructor.";
}

inline void refuseMismatchedResultLayout(const ResultLayoutStamp& driver,
                                         const ResultLayoutStamp& library)
{
    const std::string message = resultLayoutMismatch(driver, library);
    if (!message.empty())
        throw std::runtime_error(message);
}

inline void requireResultLayout()
{
    refuseMismatchedResultLayout(compiledResultLayout(),
                                 libraryResultLayout());
}

} // namespace gpr::optim_abi
