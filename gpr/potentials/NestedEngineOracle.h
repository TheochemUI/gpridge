// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_POTENTIALS_NESTEDENGINEORACLE_H_
#define GPR_POTENTIALS_NESTEDENGINEORACLE_H_

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "ActiveGP.h"

namespace pot {

/// An oracle built by hosting another engine plugin.
///
/// The learning engine's config names its ground truth as a nested
/// PotentialSpec rather than receiving it through callbacks, because the
/// host that loads a learning engine may have no way to supply one:
/// eOn's GenericEngineLoader resolves create, destroy and force, and
/// never calls set_callbacks. An engine that waits for a callback is
/// loadable there and unusable.
///
/// So this does to its oracle exactly what a host does to it. Backend
/// selection stays "which library gets dlopened", one level down: the
/// spec names a backend, that names a library, and the nested params
/// travel to it as its own capnp message over the same C ABI.
class NestedEngineOracle {
public:
    /// @param library   engine library to dlopen, e.g. "libuma_engine.so".
    /// @param config    capnp message for THAT engine's params arm.
    /// @param err       failure detail when construction returns nullptr.
    static std::unique_ptr<NestedEngineOracle> open(
        const std::string& library, const std::vector<unsigned char>& config,
        std::string& err);

    ~NestedEngineOracle();
    NestedEngineOracle(const NestedEngineOracle&) = delete;
    NestedEngineOracle& operator=(const NestedEngineOracle&) = delete;

    /// Ground truth in the shape ActiveGP consumes.
    [[nodiscard]] ActiveGP::OracleFn asOracle();

    [[nodiscard]] const std::string& library() const noexcept
    {
        return library_;
    }

private:
    NestedEngineOracle() = default;

    void* handle_ = nullptr;
    void* pot_ = nullptr;
    void* force_ = nullptr;
    void* destroy_ = nullptr;
    std::string library_;
};

/// Library name for a PotentialSpec arm. Kept next to the loader so the
/// mapping from a wire arm to a plugin is stated once.
///
/// Returns an empty string for an arm with no engine plugin, which the
/// caller reports rather than guessing at a filename.
std::string engineLibraryForSpecArm(const std::string& arm_name);

}  // namespace pot

#endif
