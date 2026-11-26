// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

// One line per native library naming the ABI stamp of the header gpr_optim
// was built against, the stamp of the library that is loaded, and whether
// the two agree. A campaign record that keeps the program output or the
// --dump-cli-args output therefore shows which libraries were verified and
// which could not be.

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "StartupReport.h"

#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif

#ifdef USE_RGMIN
#include "ml/RgminAbi.h"
#endif
#ifdef USE_READCON
#include "managers/io/ReadconAbi.h"
#endif
#ifdef USE_READCON_DB
#include "managers/io/ReadconDbAbi.h"
#endif
#include "OptimAbi.h"
#include "optimization/GPMinimizer.h"
#include "potentials/RgpotAbi.h"

namespace gpr::abi {

struct LibraryStatus {
    std::string name;
    std::string header;   ///< stamp of the header, or why there is none
    std::string library;  ///< stamp of the loaded library, or why there is none
    bool verified = false;
};

[[nodiscard]] inline std::string format(const LibraryStatus& status)
{
    // Stamps print as "<major>.<minor>/<layout>"; a reason has no spaces.
    const auto compact = [](std::string text) {
        for (std::size_t at; (at = text.find(" layout ")) != std::string::npos;)
            text.replace(at, 8, "/");
        for (char& c: text)
            if (c == ' ') c = '_';
        return text;
    };
    return startup::line(
        "abi", {{"library", status.name},
                {"header", compact(status.header)},
                {"loaded", compact(status.library)},
                {"status", status.verified ? "verified" : "UNVERIFIED"}});
}

/// Every library gpr_optim checks, in a fixed order. A library that is not
/// part of the build, or that ships no stamp in this configuration, is
/// listed as unverified with the reason; none is skipped silently.
[[nodiscard]] inline std::vector<LibraryStatus> libraries()
{
    std::vector<LibraryStatus> out;
#ifdef USE_RGMIN
    out.push_back({"rgmin", rgmin_abi::describe(rgmin_abi::headerStamp()),
                   rgmin_abi::describe(rgmin_abi::libraryStamp()),
                   rgmin_abi::linkedLibraryMismatch().empty()});
#else
    out.push_back({"rgmin", "not built", "not loaded", false});
#endif
#ifdef USE_READCON
    out.push_back({"readcon-core",
                   readcon_abi::describe(readcon_abi::headerStamp()),
                   readcon_abi::describe(readcon_abi::libraryStamp()),
                   readcon_abi::mismatch(readcon_abi::headerStamp(),
                                         readcon_abi::libraryStamp())
                       .empty()});
#else
    out.push_back({"readcon-core", "not built", "not loaded", false});
#endif
#ifdef USE_READCON_DB
    out.push_back({"readcon-db",
                   readcon_db_abi::describe(readcon_db_abi::headerStamp()),
                   readcon_db_abi::describe(readcon_db_abi::libraryStamp()),
                   readcon_db_abi::loadedLibraryMismatch().empty()});
#else
    out.push_back({"readcon-db", "not built", "not loaded", false});
#endif
#ifdef GPR_RGPOT_ABI_CHECKED
    out.push_back({"rgpot-core", rgpot_abi::describe(rgpot_abi::headerStamp()),
                   rgpot_abi::describe(rgpot_abi::libraryStamp()),
                   rgpot_abi::loadedLibraryMismatch().empty()});
#else
    out.push_back({"rgpot-core",
                   "no rgpot.h (rgpot built without the Rust core)", "no stamp",
                   false});
#endif
    out.push_back(
        {"gpr_optim", optim_abi::describe(optim_abi::compiledResultLayout()),
         optim_abi::describe(optim_abi::libraryResultLayout()),
         optim_abi::resultLayoutMismatch(optim_abi::compiledResultLayout(),
                                         optim_abi::libraryResultLayout())
             .empty()});
    return out;
}

[[nodiscard]] inline std::vector<std::string> reportLines()
{
    std::vector<std::string> lines;
    for (const auto& status: libraries())
        lines.push_back(format(status));
    return lines;
}

/// Checks every library gpr_optim is built with. Throws std::runtime_error
/// naming both stamps on the first mismatch.
inline void requireAll()
{
    optim_abi::requireResultLayout();
    optim::requireMinimizationLayout();
#ifdef USE_RGMIN
    rgmin_abi::requireCompatibleLibrary();
#endif
#ifdef USE_READCON
    readcon_abi::requireCompatibleLibrary();
#endif
#ifdef USE_READCON_DB
    readcon_db_abi::requireCompatibleLibrary();
#endif
    rgpot_abi::requireCompatibleLibrary();
}

/// requireAll for a program entry point, called on every rank before any
/// collective call: a mismatch ends the whole job with MPI_Abort, so no
/// rank is left waiting for one that stopped.
inline void requireAllOrExit()
{
    try {
        requireAll();
    } catch (const std::exception& error) {
        std::cerr << "[startup] abi-error " << error.what() << std::endl;
#ifdef GPR_LINALG_SCALAPACK
        int up = 0;
        int finalized = 0;
        MPI_Initialized(&up);
        MPI_Finalized(&finalized);
        if (up != 0 && finalized == 0) MPI_Abort(MPI_COMM_WORLD, 2);
#endif
        std::exit(2);
    }
}

}  // namespace gpr::abi
