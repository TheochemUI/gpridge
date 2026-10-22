// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "PotentialWrapper.h"

#include <mutex>
#include <unordered_map>

#include "rgpot/Potential.hpp"

namespace pot {

namespace {
std::shared_ptr<std::mutex> processSerialMutex()
{
    static auto mutex = std::make_shared<std::mutex>();
    return mutex;
}

std::shared_ptr<std::mutex> instanceMutex(const rgpot::PotentialBase* potential)
{
    static std::mutex registry_mutex;
    static std::unordered_map<const rgpot::PotentialBase*,
                              std::weak_ptr<std::mutex>>
        mutexes;
    std::lock_guard lock(registry_mutex);
    for (auto entry = mutexes.begin(); entry != mutexes.end();) {
        if (entry->second.expired())
            entry = mutexes.erase(entry);
        else
            ++entry;
    }
    auto mutex = mutexes[potential].lock();
    if (!mutex) {
        mutex = std::make_shared<std::mutex>();
        mutexes[potential] = mutex;
    }
    return mutex;
}

struct OwnedRgpot {
    std::shared_ptr<rgpot::PotentialBase> potential;
    std::shared_ptr<std::mutex> mutex;

    explicit OwnedRgpot(std::shared_ptr<rgpot::PotentialBase> value)
        : potential(std::move(value))
    {
        const auto reentrancy = potential->caps().reentrancy;
        if (reentrancy == rgpot::Reentrancy::ProcessSerial)
            mutex = processSerialMutex();
        else if (reentrancy == rgpot::Reentrancy::PerInstance)
            mutex = instanceMutex(potential.get());
    }

    auto operator()(const rgpot::types::AtomMatrix& positions,
                    const std::vector<int>& types,
                    const std::array<std::array<double, 3>, 3>& cell)
    {
        std::unique_lock<std::mutex> lock;
        if (mutex) lock = std::unique_lock<std::mutex>(*mutex);
        return (*potential)(positions, types, cell);
    }

    void forceBatch(const rgpot::ForceBatch& batch)
    {
        std::unique_lock<std::mutex> lock;
        if (mutex) lock = std::unique_lock<std::mutex>(*mutex);
        if (potential->caps().batched) {
            potential->forceBatch(batch);
            return;
        }
        // PotentialBase permits scalar-only implementations. Preserve their
        // uncertainty channel without assuming a forceBatch override exists.
        for (std::size_t b = 0; b < batch.nSystems; ++b) {
            const auto& in = batch.in[b];
            rgpot::types::AtomMatrix positions(in.nAtoms, 3);
            for (std::size_t a = 0; a < in.nAtoms; ++a)
                for (std::size_t d = 0; d < 3; ++d)
                    positions(a, d) = in.pos[3 * a + d];
            std::vector<int> types(in.atmnrs, in.atmnrs + in.nAtoms);
            std::array<std::array<double, 3>, 3> cell{};
            if (in.box)
                for (std::size_t r = 0; r < 3; ++r)
                    for (std::size_t c = 0; c < 3; ++c)
                        cell[r][c] = in.box[3 * r + c];
            auto [energy, forces, noise] = (*potential)(positions, types, cell);
            auto& out = batch.out[b];
            out.energy = energy;
            out.variance = noise;
            if (out.F)
                for (std::size_t a = 0; a < in.nAtoms; ++a)
                    for (std::size_t d = 0; d < 3; ++d)
                        out.F[3 * a + d] = forces(a, d);
        }
    }
};
}  // namespace

PotentialWrapper PotentialWrapper::from_rgpot(
    std::shared_ptr<rgpot::PotentialBase> pot)
{
    if (!pot)
        throw std::invalid_argument(
            "PotentialWrapper: rgpot shared pointer must not be null");
    return from_rgpot(std::make_shared<OwnedRgpot>(std::move(pot)));
}

} /* End namespace pot */
