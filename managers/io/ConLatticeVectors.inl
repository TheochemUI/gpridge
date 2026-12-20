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
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>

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

// True when the double overload of std::from_chars is declared. The
// feature-test macro value 201611 only covers integers, and __APPLE__ is not
// a stand-in for "this overload is missing".
template <typename T>
struct CanFromChars {
    template <typename U>
    static auto probe(int)
        -> decltype(std::from_chars(static_cast<const char*>(nullptr),
                                    static_cast<const char*>(nullptr),
                                    *static_cast<U*>(nullptr)),
                    std::true_type{});

    template <typename>
    static std::false_type probe(...);

    static constexpr bool value = decltype(probe<T>(0))::value;
};

template <typename T>
constexpr bool jsonForceIstream() noexcept
{
    // sizeof keeps T dependent so if constexpr can discard the other backend.
    static_cast<void>(sizeof(T));
#if defined(GPR_CON_FORCE_JSON_ISTREAM)
    return true;
#else
    return false;
#endif
}

enum class JsonConvert { Ok, Range, Bad };

template <typename T>
JsonConvert convertJsonDouble(const char* start, const char* stop, T& value)
{
    if constexpr (CanFromChars<T>::value && !jsonForceIstream<T>()) {
        value = T{0};
        const auto parsed = std::from_chars(start, stop, value);
        if (parsed.ptr != stop) return JsonConvert::Bad;
        if (parsed.ec == std::errc{}) {
            return std::isfinite(value) ? JsonConvert::Ok : JsonConvert::Range;
        }
        if (parsed.ec == std::errc::result_out_of_range)
            return JsonConvert::Range;
        return JsonConvert::Bad;
    } else {
        std::istringstream stream{
            std::string(start, static_cast<std::size_t>(stop - start))};
        stream.imbue(std::locale::classic());
        if (!(stream >> value) || !stream.eof() || !std::isfinite(value))
            return JsonConvert::Range;
        return JsonConvert::Ok;
    }
}

double jsonSignedZero(bool negative) noexcept
{
    return negative ? std::copysign(0.0, -1.0) : 0.0;
}

bool jsonSignificandIsZero(const char* s, const char* end) noexcept
{
    if (s < end && *s == '-') ++s;
    for (; s < end; ++s) {
        if (*s == 'e' || *s == 'E') break;
        if (*s >= '1' && *s <= '9') return false;
    }
    return true;
}

// Saturated floor(log10(|x|)) for a grammar-valid non-zero JSON number.
// The cap is far outside the binary64 exponent range.
int jsonFloorLog10(const char* s, const char* end) noexcept
{
    constexpr long long kCap = 1000000000LL;
    if (s < end && *s == '-') ++s;
    const char* const int_begin = s;
    const char* p = s;
    while (p < end && *p >= '0' && *p <= '9')
        ++p;
    const char* const int_end = p;
    const char* frac_begin = nullptr;
    const char* frac_end = nullptr;
    if (p < end && *p == '.') {
        ++p;
        frac_begin = p;
        while (p < end && *p >= '0' && *p <= '9')
            ++p;
        frac_end = p;
    }
    long long exp = 0;
    if (p < end && (*p == 'e' || *p == 'E')) {
        ++p;
        int exp_sign = 1;
        if (p < end && *p == '+') {
            ++p;
        } else if (p < end && *p == '-') {
            exp_sign = -1;
            ++p;
        }
        while (p < end && *p == '0')
            ++p;
        int exp_abs = 0;
        bool saturated = false;
        while (p < end && *p >= '0' && *p <= '9') {
            if (exp_abs > 100000000) {
                saturated = true;
                break;
            }
            exp_abs = exp_abs * 10 + (*p - '0');
            ++p;
        }
        exp = saturated ? kCap : static_cast<long long>(exp_abs);
        if (exp_sign < 0) exp = -exp;
    }
    auto clamp = [](long long v) noexcept -> int {
        if (v > kCap) return static_cast<int>(kCap);
        if (v < -kCap) return static_cast<int>(-kCap);
        return static_cast<int>(v);
    };
    const char* sig = int_begin;
    while (sig < int_end && *sig == '0')
        ++sig;
    if (sig < int_end) {
        const long long places = static_cast<long long>(int_end - sig);
        return clamp(exp + places - 1);
    }
    if (frac_begin != nullptr) {
        const char* frac = frac_begin;
        while (frac < frac_end && *frac == '0')
            ++frac;
        if (frac < frac_end) {
            const long long zeros = static_cast<long long>(frac - frac_begin);
            return clamp(exp - zeros - 1);
        }
    }
    return 0;
}

const char* parseJsonNumber(const char* p, const char* end, double& out)
{
    p = skipJsonSpace(p, end);
    if (p >= end) return nullptr;
    // RFC 8259 grammar first, so NaN, Inf, a leading '+', and hex literals are
    // rejected before any C library conversion. Overflow becomes a hard
    // failure. A non-zero value that rounds to zero under binary64 becomes a
    // signed zero, matching strtod in the C locale (and the istream fallback).
    // std::from_chars reports that underflow as result_out_of_range and leaves
    // the output unmodified, so the exponent class below is what keeps the two
    // backends from disagreeing on inputs such as 1e-400 versus 1e400.
    const char* const start = p;
    if (*p == '-') {
        ++p;
        if (p >= end) return nullptr;
    }
    if (*p == '0') {
        ++p;
    } else if (*p >= '1' && *p <= '9') {
        while (p < end && *p >= '0' && *p <= '9')
            ++p;
    } else {
        return nullptr;
    }
    if (p < end && *p == '.') {
        ++p;
        if (p >= end || *p < '0' || *p > '9') return nullptr;
        while (p < end && *p >= '0' && *p <= '9')
            ++p;
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
        ++p;
        if (p < end && (*p == '+' || *p == '-')) ++p;
        if (p >= end || *p < '0' || *p > '9') return nullptr;
        while (p < end && *p >= '0' && *p <= '9')
            ++p;
    }
    const bool negative = (*start == '-');
    if (jsonSignificandIsZero(start, p)) {
        out = jsonSignedZero(negative);
        return p;
    }
    const int mag = jsonFloorLog10(start, p);
    // 10^309 is past DBL_MAX. 10^-325 is below half the tiniest subnormal.
    if (mag >= 309) return nullptr;
    if (mag <= -325) {
        out = jsonSignedZero(negative);
        return p;
    }
    double value = 0.0;
    const JsonConvert converted = convertJsonDouble(start, p, value);
    if (converted == JsonConvert::Ok) {
        out = value;
        return p;
    }
    // floor(log10) == -324 is the only decade that contains both values that
    // round to zero and values that round to a subnormal. A range error there
    // means the correctly rounded result is zero. Larger magnitudes are
    // rejected so a failed parse of an ordinary fraction cannot become 0.
    if (converted == JsonConvert::Range && mag <= -324) {
        out = jsonSignedZero(negative);
        return p;
    }
    return nullptr;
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
