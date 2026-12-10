// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// CON-cell.1 parser. Included only by the translation units that read a
// frame's metadata. The functions stay in an anonymous namespace so they
// are not part of the dynamic symbol table.

#ifndef MANAGERS_IO_CON_LATTICE_VECTORS_INL_
#define MANAGERS_IO_CON_LATTICE_VECTORS_INL_

#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace gpr::io {
namespace {

bool jsonSpace(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

const char* skipJsonSpace(const char* p, const char* end)
{
    while (p < end && jsonSpace(*p))
        ++p;
    return p;
}

bool consumeJson(const char*& p, const char* end, char token)
{
    p = skipJsonSpace(p, end);
    if (p >= end || *p != token) return false;
    ++p;
    return true;
}

const char* parseJsonNumber(const char* p, const char* end, double& out)
{
    p = skipJsonSpace(p, end);
    if (p >= end) return nullptr;
    double value = 0.0;
    const auto parsed = std::from_chars(p, end, value);
    if (parsed.ec != std::errc{} || !std::isfinite(value)) return nullptr;
    out = value;
    return parsed.ptr;
}

bool parseLatticeMatrix(const char* p, const char* end,
                        std::array<double, 9>& matrix)
{
    if (!consumeJson(p, end, '[')) return false;
    for (int row = 0; row < 3; ++row) {
        if (row > 0 && !consumeJson(p, end, ',')) return false;
        if (!consumeJson(p, end, '[')) return false;
        for (int col = 0; col < 3; ++col) {
            if (col > 0 && !consumeJson(p, end, ',')) return false;
            double value = 0.0;
            const char* next = parseJsonNumber(p, end, value);
            if (next == nullptr) return false;
            matrix[static_cast<std::size_t>(3 * row + col)] = value;
            p = next;
        }
        if (!consumeJson(p, end, ']')) return false;
    }
    return consumeJson(p, end, ']');
}

// False when @p metadata_json is null, empty, or has no lattice_vectors
// key. A present key that is not a finite 3x3 throws std::invalid_argument.
bool readConLatticeVectors(const char* metadata_json,
                           std::array<double, 9>& matrix)
{
    if (metadata_json == nullptr || metadata_json[0] == '\0') return false;
    const char* const begin = metadata_json;
    const char* const end = metadata_json + std::strlen(metadata_json);
    constexpr char key[] = "\"lattice_vectors\"";
    constexpr std::size_t key_len = sizeof key - 1;
    const char* cursor = begin;
    while (cursor + key_len <= end) {
        if (std::memcmp(cursor, key, key_len) != 0) {
            ++cursor;
            continue;
        }
        const char* before = cursor;
        while (before > begin && jsonSpace(*(before - 1)))
            --before;
        const bool is_key =
            before > begin && (*(before - 1) == '{' || *(before - 1) == ',');
        const char* after = skipJsonSpace(cursor + key_len, end);
        if (!is_key || after >= end || *after != ':') {
            cursor += key_len;
            continue;
        }
        if (!parseLatticeMatrix(after + 1, end, matrix)) {
            throw std::invalid_argument(
                "lattice_vectors must be a finite 3x3 numeric array");
        }
        return true;
    }
    return false;
}

}  // namespace
}  // namespace gpr::io

#endif  // MANAGERS_IO_CON_LATTICE_VECTORS_INL_
