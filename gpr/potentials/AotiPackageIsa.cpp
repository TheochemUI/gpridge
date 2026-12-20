// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "AotiPackageIsa.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace pot {
namespace {

constexpr std::uint32_t kEndOfCentralDirectory = 0x06054b50;
constexpr std::uint32_t kZip64Locator = 0x07064b50;
constexpr std::uint32_t kZip64EndOfCentralDirectory = 0x06064b50;
constexpr std::uint32_t kCentralEntry = 0x02014b50;
constexpr std::uint32_t kLocalHeader = 0x04034b50;
/// Metadata entries are a few hundred bytes; anything larger is not one.
constexpr std::uint64_t kMetadataLimit = 1 << 20;

std::uint64_t little(const std::string& bytes, std::size_t at, int width)
{
    // at + width wraps when at is near the top of size_t, and the
    // comparison then passes. A tail of 18 to 21 bytes takes that path.
    if (width <= 0 || width > 8 || at > bytes.size() ||
        static_cast<std::size_t>(width) > bytes.size() - at)
        throw std::out_of_range("truncated zip record");
    std::uint64_t value = 0;
    for (int b = width - 1; b >= 0; --b)
        value = (value << 8) | static_cast<unsigned char>(
                                   bytes[at + static_cast<std::size_t>(b)]);
    return value;
}

std::string readAt(std::ifstream& file, std::uint64_t offset,
                   std::uint64_t count)
{
    if (count == 0) return {};
    // streamoff and streamsize are signed. A wrapped zip64 size cast
    // to either one seeks backward or asks for a negative read.
    if (offset > static_cast<std::uint64_t>(
                     std::numeric_limits<std::streamoff>::max()) ||
        count > static_cast<std::uint64_t>(
                    std::numeric_limits<std::streamsize>::max()) ||
        count >
            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        return {};
    std::string bytes(static_cast<std::size_t>(count), '\0');
    file.clear();
    file.seekg(static_cast<std::streamoff>(offset));
    if (!file) return {};
    file.read(bytes.data(), static_cast<std::streamsize>(count));
    const auto got = file.gcount();
    if (got < 0) return {};
    bytes.resize(static_cast<std::size_t>(got));
    return bytes;
}

bool endsWith(const std::string& text, const std::string& suffix)
{
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) ==
               0;
}

/// The string value of "key" in a flat JSON object, or empty.
std::string jsonString(const std::string& json, const std::string& key)
{
    const std::string quoted = "\"" + key + "\"";
    std::size_t at = json.find(quoted);
    if (at == std::string::npos) return {};
    at = json.find(':', at + quoted.size());
    if (at == std::string::npos) return {};
    at = json.find('"', at + 1);
    if (at == std::string::npos) return {};
    const std::size_t end = json.find('"', at + 1);
    if (end == std::string::npos) return {};
    return json.substr(at + 1, end - at - 1);
}

/// Contents of every stored *_metadata.json entry of the zip at path.
std::vector<std::string> metadataEntries(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open model package " + path);
    file.seekg(0, std::ios::end);
    const auto end_pos = file.tellg();
    std::vector<std::string> entries;
    // tellg failure is -1. Casting that to uint64_t makes the tail
    // scan start past the buffer.
    if (end_pos < 0) return entries;
    const auto size = static_cast<std::uint64_t>(end_pos);
    if (size < 22) return entries;
    // The end record sits within the last 22 + 65535 (comment) bytes.
    const std::uint64_t tail_size = std::min<std::uint64_t>(size, 22 + 65535);
    const std::string tail = readAt(file, size - tail_size, tail_size);
    if (tail.size() < 22) return entries;
    std::size_t end = std::string::npos;
    std::size_t fallback = std::string::npos;
    for (std::size_t at = tail.size() - 22 + 1; at-- > 0;) {
        if (little(tail, at, 4) != kEndOfCentralDirectory) continue;
        // A comment that runs past the buffer is not this record. Prefer
        // the record whose comment lands on EOF. If none does, keep the
        // rightmost record whose comment still fits, so a few trailing
        // bytes do not hide the real directory.
        const auto comment = static_cast<std::size_t>(little(tail, at + 20, 2));
        if (comment > tail.size() - at - 22) continue;
        if (fallback == std::string::npos) fallback = at;
        if (comment == tail.size() - at - 22) {
            end = at;
            break;
        }
    }
    if (end == std::string::npos) end = fallback;
    if (end == std::string::npos) return entries;
    std::uint64_t count = little(tail, end + 10, 2);
    std::uint64_t directory_size = little(tail, end + 12, 4);
    std::uint64_t directory = little(tail, end + 16, 4);
    if ((count == 0xffff || directory == 0xffffffff ||
         directory_size == 0xffffffff) &&
        end >= 20 && little(tail, end - 20, 4) == kZip64Locator) {
        const std::uint64_t record = little(tail, end - 20 + 8, 8);
        const std::string zip64 = readAt(file, record, 56);
        if (zip64.size() == 56 &&
            little(zip64, 0, 4) == kZip64EndOfCentralDirectory) {
            count = little(zip64, 32, 8);
            directory_size = little(zip64, 40, 8);
            directory = little(zip64, 48, 8);
        }
    }
    // A wrapping add (zip64 sizes near 2^64) is not inside the file.
    if (directory > size || directory_size > size - directory) return entries;
    const std::string listing = readAt(file, directory, directory_size);
    std::size_t at = 0;
    for (std::uint64_t entry = 0; entry < count; ++entry) {
        if (at > listing.size() || listing.size() - at < 46 ||
            little(listing, at, 4) != kCentralEntry)
            break;
        const auto method = little(listing, at + 10, 2);
        std::uint64_t stored = little(listing, at + 20, 4);
        std::uint64_t original = little(listing, at + 24, 4);
        const auto name_length =
            static_cast<std::size_t>(little(listing, at + 28, 2));
        const auto extra_length =
            static_cast<std::size_t>(little(listing, at + 30, 2));
        const auto comment_length =
            static_cast<std::size_t>(little(listing, at + 32, 2));
        std::uint64_t local = little(listing, at + 42, 4);
        if (name_length > listing.size() - at - 46) break;
        if (extra_length > listing.size() - at - 46 - name_length) break;
        if (comment_length >
            listing.size() - at - 46 - name_length - extra_length)
            break;
        const std::string name = listing.substr(at + 46, name_length);
        // ZIP64 extra field: the 64-bit values of the fields set to ~0.
        // Stay inside the declared extra block. A short field must not
        // read the next entry, and must not throw out of this archive.
        const std::size_t extra_begin = at + 46 + name_length;
        const std::size_t extra_end = extra_begin + extra_length;
        for (std::size_t extra = extra_begin; extra_end - extra >= 4;) {
            const auto id = little(listing, extra, 2);
            const auto length =
                static_cast<std::size_t>(little(listing, extra + 2, 2));
            if (length > extra_end - extra - 4) break;
            if (id == 0x0001) {
                std::size_t field = extra + 4;
                const std::size_t field_end = field + length;
                if (original == 0xffffffff) {
                    if (field > field_end || field_end - field < 8) break;
                    original = little(listing, field, 8);
                    field += 8;
                }
                if (stored == 0xffffffff) {
                    if (field > field_end || field_end - field < 8) break;
                    stored = little(listing, field, 8);
                    field += 8;
                }
                if (local == 0xffffffff) {
                    if (field > field_end || field_end - field < 8) break;
                    local = little(listing, field, 8);
                }
            }
            extra += 4 + length;
        }
        at += 46 + name_length + extra_length + comment_length;
        if (!endsWith(name, "_metadata.json") || method != 0 ||
            stored != original || stored > kMetadataLimit)
            continue;
        const std::string header = readAt(file, local, 30);
        if (header.size() < 30 || little(header, 0, 4) != kLocalHeader)
            continue;
        const std::uint64_t name_len = little(header, 26, 2);
        const std::uint64_t extra_len = little(header, 28, 2);
        constexpr std::uint64_t kMax =
            std::numeric_limits<std::uint64_t>::max();
        if (local > kMax - 30 || name_len > kMax - 30 - local ||
            extra_len > kMax - 30 - local - name_len)
            continue;
        const std::uint64_t data = local + 30 + name_len + extra_len;
        entries.push_back(readAt(file, data, stored));
    }
    return entries;
}

#if defined(__x86_64__) || defined(__i386__)
std::uint64_t extendedControlRegister() noexcept
{
    std::uint32_t low = 0, high = 0;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (static_cast<std::uint64_t>(high) << 32) | low;
}
#endif

}  // namespace

HostIsa HostIsa::detect() noexcept
{
    HostIsa host;
#if defined(__x86_64__) || defined(__i386__)
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return host;
    const bool osxsave = c & (1u << 27);
    const bool avx = c & (1u << 28);
    const bool fma = c & (1u << 12);
    const std::uint64_t xcr0 = osxsave ? extendedControlRegister() : 0;
    // The OS saves YMM (bits 1, 2), the AVX-512 opmask and ZMM state
    // (bits 5 to 7) and the AMX tile state (bits 17, 18).
    const bool ymm = (xcr0 & 0x6) == 0x6;
    const bool zmm = ymm && (xcr0 & 0xe0) == 0xe0;
    const bool tiles = (xcr0 & (3ull << 17)) == (3ull << 17);
    if (__get_cpuid_max(0, nullptr) < 7) return host;
    unsigned leaf7a = 0;
    __cpuid_count(7, 0, leaf7a, b, c, d);
    host.fma = ymm && avx && fma;
    host.avx2 = ymm && avx && (b & (1u << 5));
    host.avx512f = zmm && (b & (1u << 16));
    host.avx512dq = zmm && (b & (1u << 17));
    host.avx512bw = zmm && (b & (1u << 30));
    host.avx512vl = zmm && (b & (1u << 31));
    host.avx512_vnni = zmm && (c & (1u << 11));
    host.amx_bf16 = tiles && (d & (1u << 22));
    host.amx_tile = tiles && (d & (1u << 24));
    host.amx_int8 = tiles && (d & (1u << 25));
    if (leaf7a >= 1) {
        __cpuid_count(7, 1, a, b, c, d);
        host.avx512_bf16 = zmm && (a & (1u << 5));
    }
#endif
    return host;
}

AotiPackageTarget readAotiPackageTarget(const std::string& path)
{
    AotiPackageTarget target;
    std::vector<std::string> entries;
    try {
        entries = metadataEntries(path);
    } catch (const std::out_of_range&) {
        // A truncated archive carries no readable metadata; the loader
        // reports the damaged package itself.
        return target;
    }
    for (const std::string& json: entries) {
        target.metadata_found = true;
        if (target.device.empty())
            target.device = jsonString(json, "AOTI_DEVICE_KEY");
        std::istringstream words(jsonString(json, "AOTI_CPU_ISA"));
        for (std::string word; words >> word;) {
            std::transform(word.begin(), word.end(), word.begin(),
                           [](unsigned char ch) {
                               return static_cast<char>(std::toupper(ch));
                           });
            if (std::find(target.cpu_isa.begin(), target.cpu_isa.end(), word) ==
                target.cpu_isa.end())
                target.cpu_isa.push_back(word);
        }
    }
    return target;
}

std::vector<std::string> missingIsa(const AotiPackageTarget& target,
                                    const HostIsa& host)
{
    std::vector<std::string> missing;
    for (const std::string& token: target.cpu_isa) {
        bool present = true;
        if (token == "DEFAULT" || token == "NONE")
            present = true;
        else if (token == "AVX2")
            present = host.avx2 && host.fma;
        else if (token == "AVX512")
            present =
                host.avx512f && host.avx512dq && host.avx512bw && host.avx512vl;
        else if (token == "AVX512_VNNI")
            present = host.avx512_vnni;
        else if (token == "AVX512_BF16")
            present = host.avx512_bf16;
        else if (token == "AMX" || token == "AMX_TILE")
            present = host.amx_tile;
        else if (token == "AMX_BF16")
            present = host.amx_bf16;
        else if (token == "AMX_INT8")
            present = host.amx_int8;
        else {
            missing.push_back("unknown:" + token);
            continue;
        }
        if (!present) missing.push_back(token);
    }
    return missing;
}

void requireAotiPackageRunsOn(const std::string& path, const HostIsa& host)
{
    // A model that cannot be read is the loader's to report, with its own
    // message; this check only refuses packages it can read.
    std::error_code ignored;
    if (!std::filesystem::is_regular_file(path, ignored)) return;
    const AotiPackageTarget target = readAotiPackageTarget(path);
    if (!target.metadata_found || target.cpu_isa.empty()) return;
    std::string lacking, unknown;
    for (const std::string& token: missingIsa(target, host)) {
        if (token.rfind("unknown:", 0) == 0)
            unknown += (unknown.empty() ? "" : " ") + token.substr(8);
        else
            lacking += (lacking.empty() ? "" : " ") + token;
    }
    if (!unknown.empty())
        std::cerr << "[model] " << path << " names CPU extensions this check "
                  << "does not know (" << unknown
                  << "); loading it unchecked\n";
    if (lacking.empty()) return;
    std::string isa;
    for (const std::string& token: target.cpu_isa)
        isa += (isa.empty() ? "" : " ") + token;
    std::string available;
    const std::pair<const char*, bool> extensions[] = {
        {"AVX2", host.avx2 && host.fma},
        {"AVX512",
         host.avx512f && host.avx512dq && host.avx512bw && host.avx512vl},
        {"AVX512_VNNI", host.avx512_vnni},
        {"AVX512_BF16", host.avx512_bf16},
        {"AMX_TILE", host.amx_tile},
        {"AMX_BF16", host.amx_bf16},
        {"AMX_INT8", host.amx_int8}};
    for (const auto& [name, present]: extensions)
        if (present)
            available += (available.empty() ? "" : " ") + std::string(name);
    if (available.empty())
        available = "none of the vector extensions above SSE";
    throw std::runtime_error(
        "model package " + path + " requires CPU extensions " + isa +
        "; this host provides " + available + " and lacks " + lacking +
        ", so the package would stop with an illegal instruction. AOTInductor "
        "packages are compiled per host family: run on a host with " +
        lacking + " or pass a package exported on this host family");
}

void requireAotiPackageRunsOnHost(const std::string& path)
{
    requireAotiPackageRunsOn(path, HostIsa::detect());
}

}  // namespace pot
