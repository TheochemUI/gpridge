// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "RuntimeManifest.h"

#include <algorithm>
#include <mutex>
#include <sstream>
#include <tuple>
#include <utility>

#include "AbiReport.h"
#include "auxiliary/Sha256.h"

namespace gpr::runtime {
namespace {

std::mutex registry_mutex;
std::vector<Component> registry;

std::string quote(const std::string& value)
{
    std::string out = "\"";
    for (const char c: value) {
        switch (c) {
            case '\\':
                out += "\\\\";
                break;
            case '"':
                out += "\\\"";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default: {
                const unsigned char byte = static_cast<unsigned char>(c);
                if (byte < 0x20u) {
                    constexpr char hex[] = "0123456789abcdef";
                    out += "\\u00";
                    out += hex[byte >> 4];
                    out += hex[byte & 0x0fu];
                } else {
                    out += c;
                }
                break;
            }
        }
    }
    return out + '"';
}

std::vector<Component> linkedComponents()
{
    std::vector<Component> out;
    for (const auto& library: abi::libraries())
        out.push_back({library.name,
                       library.library,
                       library.name,
                       "linked",
                       {},
                       {},
                       library.verified});
    return out;
}

std::vector<Component> sortedSnapshot()
{
    auto out = linkedComponents();
    {
        const std::lock_guard<std::mutex> lock(registry_mutex);
        for (const auto& component: registry) {
            const auto match = std::find_if(
                out.begin(), out.end(), [&](const Component& current) {
                    return current.role == component.role &&
                           current.name == component.name;
                });
            if (match == out.end())
                out.push_back(component);
            else
                *match = component;
        }
    }
    std::sort(
        out.begin(), out.end(),
        [](const Component& left, const Component& right) {
            return std::tie(left.role, left.name, left.version, left.path) <
                   std::tie(right.role, right.name, right.version, right.path);
        });
    return out;
}

std::string componentJson(const Component& component)
{
    std::ostringstream out;
    out << "{\"load\":" << quote(component.load)
        << ",\"name\":" << quote(component.name)
        << ",\"path\":" << quote(component.path)
        << ",\"role\":" << quote(component.role)
        << ",\"sha256\":" << quote(component.sha256)
        << ",\"verified\":" << (component.verified ? "true" : "false")
        << ",\"version\":" << quote(component.version) << "}";
    return out.str();
}

std::string manifestJsonWithoutDigest(const std::vector<Component>& snapshot)
{
    std::ostringstream out;
    out << "{\"components\":[";
    for (std::size_t i = 0; i < snapshot.size(); ++i) {
        if (i) out << ',';
        out << componentJson(snapshot[i]);
    }
    out << "],\"format\":\"gpridge-runtime-components\",\"version\":1}";
    return out.str();
}
}  // namespace

void registerComponent(Component component)
{
    const std::lock_guard<std::mutex> lock(registry_mutex);
    const auto existing = std::find_if(
        registry.begin(), registry.end(), [&](const Component& current) {
            return current.role == component.role &&
                   current.name == component.name;
        });
    if (existing == registry.end())
        registry.push_back(std::move(component));
    else
        *existing = std::move(component);
}

std::vector<Component> components()
{
    return sortedSnapshot();
}

std::string manifestJson()
{
    const auto snapshot = sortedSnapshot();
    const auto payload = manifestJsonWithoutDigest(snapshot);
    const auto digest = sha256Hex(payload.data(), payload.size());
    std::ostringstream out;
    out << "{\"components\":[";
    for (std::size_t i = 0; i < snapshot.size(); ++i) {
        if (i) out << ',';
        out << componentJson(snapshot[i]);
    }
    out << "],\"format\":\"gpridge-runtime-components\",\"sha256\":"
        << quote(digest) << ",\"version\":1}";
    return out.str();
}

std::string manifestSha256()
{
    const auto manifest = manifestJsonWithoutDigest(sortedSnapshot());
    return sha256Hex(manifest.data(), manifest.size());
}

}  // namespace gpr::runtime
