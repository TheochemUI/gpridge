// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

// ABI contract with readcon-db. The header must carry the major gpridge is
// written for and a minor at or above the lowest minor that declares the
// archive and trajectory calls gpridge makes; the loaded library must
// accept the stamp built from that header.

#include <readcon-db.h>

#include <cstdint>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

/// Major of the readcon-db C ABI gpridge is written against.
#define GPR_READCON_DB_ABI_MAJOR 1
/// Lowest minor: trajectory metadata (`rkrdb_set_trajectory_metadata`) and
/// in-memory string extension (`rkrdb_extend_trajectory_str`) require minor 4.
#define GPR_READCON_DB_ABI_MIN_MINOR 4

static_assert(RKRDB_ABI_VERSION_MAJOR == GPR_READCON_DB_ABI_MAJOR,
              "gpridge is written against readcon-db C ABI major "
              "GPR_READCON_DB_ABI_MAJOR; the readcon-db.h found declares "
              "another major");
static_assert(RKRDB_ABI_VERSION_MINOR >= GPR_READCON_DB_ABI_MIN_MINOR,
              "readcon-db C ABI is older than gpridge needs "
              "(see subprojects/readcon-db.wrap)");

namespace gpr::readcon_db_abi {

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

/// Empty when the library accepts the header's stamp and the loaded
/// major, minor, and layout revision can serve that header. Otherwise a
/// message naming both stamps. `library_accepts` is the result of
/// rkrdb_abi_compatible on the header's stamp. The numeric minor is checked
/// again here so a library that reports an older minor cannot pass by
/// returning a true compatibility flag alone.
[[nodiscard]] inline std::string mismatch(const Stamp& header,
                                          const Stamp& library,
                                          bool library_accepts)
{
    if (library_accepts && header.major == library.major &&
        header.layout == library.layout && library.minor >= header.minor)
        return {};
    return "readcon-db ABI mismatch: gpridge was built against "
           "readcon-db.h " +
           describe(header) + " and the loaded library reports " +
           describe(library) +
           (library_accepts ? "" : " and rejects the header's stamp");
}

[[nodiscard]] inline Stamp headerStamp() noexcept
{
    return {RKRDB_ABI_VERSION_MAJOR, RKRDB_ABI_VERSION_MINOR,
            RKRDB_ABI_LAYOUT_REVISION};
}

[[nodiscard]] inline Stamp libraryStamp()
{
    return {rkrdb_abi_version_major(), rkrdb_abi_version_minor(),
            rkrdb_abi_layout_revision()};
}

/// The mismatch message for the loaded library; empty when compatible.
[[nodiscard]] inline std::string loadedLibraryMismatch()
{
    const Stamp header = headerStamp();
    return mismatch(
        header, libraryStamp(),
        rkrdb_abi_compatible(header.major, header.minor, header.layout) != 0);
}

/// Checks the loaded library once, before the first readcon-db call. Throws
/// std::runtime_error on a mismatch; there is no fallback.
inline void requireCompatibleLibrary()
{
    static std::once_flag checked;
    static std::string failure;
    std::call_once(checked, [] { failure = loadedLibraryMismatch(); });
    if (!failure.empty()) throw std::runtime_error(failure);
}

}  // namespace gpr::readcon_db_abi
