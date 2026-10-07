// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_SHA256_H_
#define GPR_AUXILIARY_SHA256_H_

#include <cstddef>
#include <string>

namespace gpr {

/// Lowercase hexadecimal SHA-256 digest of a byte range (FIPS 180-4).
std::string sha256Hex(const void* data, std::size_t size);

/// Digest of a file's contents; empty when the file cannot be read.
std::string sha256File(const std::string& path);

}  // namespace gpr

#endif
