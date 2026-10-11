// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_POTENTIALS_AOTIPACKAGEISA_H_
#define GPR_POTENTIALS_AOTIPACKAGEISA_H_

/**
 * @file AotiPackageIsa.h
 * @brief Host check for the instruction set an AOTInductor package needs.
 *
 * torch.export packages a model (.pt2, a stored zip) with a shared library
 * compiled for the CPU it was exported on: AOTInductor builds with
 * -march=native and vectorizes for the widest ISA it finds. A package
 * exported on an AVX-512 host executes AVX-512 instructions, and on a host
 * without them (AMD EPYC 7713 and 7742, for instance) the first force call
 * dies with SIGILL. The package records the ISA in the AOTI_CPU_ISA field of
 * its *_metadata.json entries; this module reads that field and compares it
 * with CPUID before the package is loaded, so a mismatch stops the run with
 * a message naming the package, its ISA and what the host lacks.
 */

#include <string>
#include <vector>

namespace pot {

/// The fields of an AOTInductor package that name the hardware it targets.
struct AotiPackageTarget {
    bool metadata_found = false;  ///< any *_metadata.json entry read
    std::string device;           ///< AOTI_DEVICE_KEY, e.g. "cpu" or "cuda"
    std::vector<std::string> cpu_isa;  ///< AOTI_CPU_ISA tokens, upper case
};

/// Extensions of the host CPU that the package ISA tokens refer to, each
/// true only when CPUID reports it and the OS saves its register state.
struct HostIsa {
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
    bool avx512dq = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool avx512_vnni = false;
    bool avx512_bf16 = false;
    bool amx_tile = false;
    bool amx_bf16 = false;
    bool amx_int8 = false;

    /// CPUID and XGETBV of the calling host; all false off x86-64.
    static HostIsa detect() noexcept;
};

/// Reads the target fields of the package at path. A file that is not a
/// zip archive, or a package without metadata entries, gives
/// metadata_found == false. Throws std::runtime_error when the file cannot
/// be opened.
AotiPackageTarget readAotiPackageTarget(const std::string& path);

/// The ISA tokens of target that host does not provide. A token this module
/// does not know is returned prefixed with "unknown:" so the caller can
/// tell it from a known missing extension.
std::vector<std::string> missingIsa(const AotiPackageTarget& target,
                                    const HostIsa& host);

/// Throws std::runtime_error, before the package is loaded, when the
/// package at path needs a known CPU extension the calling host lacks. A
/// path that is not a readable file, a package without metadata, or one
/// naming only unknown tokens passes (the loader reports a missing model);
/// unknown tokens are reported on stderr.
void requireAotiPackageRunsOnHost(const std::string& path);

/// requireAotiPackageRunsOnHost against an explicit host description.
void requireAotiPackageRunsOn(const std::string& path, const HostIsa& host);

}  // namespace pot

#endif  // GPR_POTENTIALS_AOTIPACKAGEISA_H_
