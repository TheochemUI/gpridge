// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// libFuzzer driver for the environment-type text loader.
//
// The input is the file body. The destination configuration is a fixed
// two-hydrogen geometry, so a well-formed body can pass validation and
// a malformed one must throw rather than crash.

#include <cstddef>
#include <cstdint>
#include <new>
#include <sstream>
#include <string>

#include "managers/io/ReadConLoader.h"

namespace {

gpr::AtomsConfiguration twoHydrogens()
{
    gpr::AtomsConfiguration atoms;
    atoms.positions.resize(1, 6);
    atoms.positions << 0.0, 0.0, 0.0, 0.74, 0.0, 0.0;
    atoms.atomicNrs = gpr::FieldMatrixi::Ones(1, 2);
    atoms.is_frozen = gpr::FieldMatrixU8::Zero(1, 2);
    atoms.type = gpr::FieldMatrixIdx::Zero(1, 2);
    return atoms;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size)
{
    // A multi-megabyte line does not change the grammar. Cap the body so
    // one input cannot spend the whole campaign in the allocator.
    constexpr std::size_t kMaxBytes = 1 << 16;
    if (size > kMaxBytes) size = kMaxBytes;
    try {
        gpr::AtomsConfiguration atoms = twoHydrogens();
        gpr::InputParameters parameters;
        const std::string text(reinterpret_cast<const char*>(data), size);
        std::istringstream input(text);
        gpr::io::loadEnvironmentAtomTypes(input, atoms, parameters);
    } catch (const std::bad_alloc&) {
        throw;
    } catch (...) {
        // A rejected table is the successful outcome.
    }
    return 0;
}
