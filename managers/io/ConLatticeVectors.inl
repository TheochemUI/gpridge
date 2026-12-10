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

const char* skipJsonString(const char* p, const char* end)
{
    if (p >= end || *p != '"') return nullptr;
    ++p;
    while (p < end) {
        if (*p == '\\') {
            if (p + 1 >= end) return nullptr;
            p += 2;
            continue;
        }
        if (*p == '"') return p + 1;
        ++p;
    }
    return nullptr;
}

const char* skipJsonValue(const char* p, const char* end)
{
    p = skipJsonSpace(p, end);
    if (p >= end) return nullptr;
    if (*p == '"') return skipJsonString(p, end);
    if (*p == '{' || *p == '[') {
        int depth = 0;
        while (p < end) {
            if (*p == '"') {
                p = skipJsonString(p, end);
                if (p == nullptr) return nullptr;
                continue;
            }
            if (*p == '{' || *p == '[') {
                ++depth;
            } else if (*p == '}' || *p == ']') {
                --depth;
                if (depth == 0) return p + 1;
            }
            ++p;
        }
        return nullptr;
    }
    const char* start = p;
    while (p < end && !jsonSpace(*p) && *p != ',' && *p != '}' && *p != ']')
        ++p;
    return p > start ? p : nullptr;
}

bool parseLatticeMatrix(const char*& p, const char* end,
                        std::array<double, 9>& matrix)
{
    std::array<double, 9> parsed{};
    if (!consumeJson(p, end, '[')) return false;
    for (int row = 0; row < 3; ++row) {
        if (row > 0 && !consumeJson(p, end, ',')) return false;
        if (!consumeJson(p, end, '[')) return false;
        for (int col = 0; col < 3; ++col) {
            if (col > 0 && !consumeJson(p, end, ',')) return false;
            double value = 0.0;
            const char* next = parseJsonNumber(p, end, value);
            if (next == nullptr) return false;
            parsed[static_cast<std::size_t>(3 * row + col)] = value;
            p = next;
        }
        if (!consumeJson(p, end, ']')) return false;
    }
    if (!consumeJson(p, end, ']')) return false;
    p = skipJsonSpace(p, end);
    if (p >= end || (*p != ',' && *p != '}')) return false;
    matrix = parsed;
    return true;
}

// False when @p metadata_json is null, empty, or has no top-level
// lattice_vectors key. A present top-level key that is not a finite 3x3
// throws std::invalid_argument.
bool readConLatticeVectors(const char* metadata_json,
                           std::array<double, 9>& matrix)
{
    if (metadata_json == nullptr || metadata_json[0] == '\0') return false;
    const char* const end = metadata_json + std::strlen(metadata_json);
    const char* p = skipJsonSpace(metadata_json, end);
    if (p >= end || *p != '{') return false;
    ++p;

    constexpr char key[] = "\"lattice_vectors\"";
    constexpr std::size_t key_len = sizeof key - 1;
    while (true) {
        p = skipJsonSpace(p, end);
        if (p >= end || *p == '}') return false;
        const char* key_start = p;
        const char* key_end = skipJsonString(p, end);
        if (key_end == nullptr) return false;
        p = key_end;
        if (!consumeJson(p, end, ':')) return false;
        const bool is_lattice_key =
            static_cast<std::size_t>(key_end - key_start) == key_len &&
            std::memcmp(key_start, key, key_len) == 0;
        if (is_lattice_key) {
            if (!parseLatticeMatrix(p, end, matrix)) {
                throw std::invalid_argument(
                    "lattice_vectors must be a finite 3x3 numeric array");
            }
            return true;
        }
        p = skipJsonValue(p, end);
        if (p == nullptr) return false;
        p = skipJsonSpace(p, end);
        if (p < end && *p == ',') {
            ++p;
            continue;
        }
        return false;
    }
}

}  // namespace
}  // namespace gpr::io

#endif  // MANAGERS_IO_CON_LATTICE_VECTORS_INL_
