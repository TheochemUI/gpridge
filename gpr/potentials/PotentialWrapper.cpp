// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "PotentialWrapper.h"

#include <atomic>
#include <limits>
#include <mutex>
#include <unordered_map>

#include "ActiveGPPotential.h"
#include "rgpot/Potential.hpp"

namespace pot {

namespace {
std::atomic<long> oracle_evaluations{0};
thread_local int oracle_evaluation_depth = 0;
}  // namespace

void resetOracleEvaluations() noexcept
{
    oracle_evaluations.store(0, std::memory_order_relaxed);
}

long oracleEvaluations() noexcept
{
    return oracle_evaluations.load(std::memory_order_relaxed);
}

void pushOracleEvaluations(long evaluations) noexcept
{
    if (oracle_evaluation_depth == 0 && evaluations > 0)
        oracle_evaluations.fetch_add(evaluations, std::memory_order_relaxed);
    ++oracle_evaluation_depth;
}

void popOracleEvaluations() noexcept
{
    if (oracle_evaluation_depth > 0) --oracle_evaluation_depth;
}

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

/// ActiveGPPotential publishes a standard deviation. Square a positive
/// value so the wrapper's one root restores it. Other surfaces keep the
/// variance rgpot documents.
double varianceFromActiveGpSlot(const rgpot::PotentialBase* surface,
                                double slot)
{
    if (slot > 0.0 && surface != nullptr &&
        dynamic_cast<const ActiveGPPotential*>(surface) != nullptr)
        return slot * slot;
    return slot;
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
        auto result = (*potential)(positions, types, cell);
        std::get<2>(result) =
            varianceFromActiveGpSlot(potential.get(), std::get<2>(result));
        return result;
    }

    void forceBatch(const rgpot::ForceBatch& batch)
    {
        std::unique_lock<std::mutex> lock;
        if (mutex) lock = std::unique_lock<std::mutex>(*mutex);
        if (potential->caps().batched) {
            potential->forceBatch(batch);
        } else {
            // PotentialBase permits scalar-only implementations. Preserve their
            // uncertainty channel without assuming a forceBatch override
            // exists.
            for (std::size_t b = 0; b < batch.nSystems; ++b) {
                const auto& in = batch.in[b];
                if (in.nAtoms == 0 || in.pos == nullptr || in.atmnrs == nullptr)
                    throw std::invalid_argument(
                        "PotentialWrapper: n_atoms must be positive");
                if (in.nAtoms > std::numeric_limits<std::size_t>::max() / 3)
                    throw std::invalid_argument(
                        "PotentialWrapper: n_atoms must be positive");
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
                auto [energy, forces, variance] =
                    (*potential)(positions, types, cell);
                if (forces.rows() !=
                        static_cast<decltype(forces.rows())>(in.nAtoms) ||
                    forces.cols() != 3)
                    throw std::invalid_argument(
                        "PotentialWrapper: force rows do not match atom count");
                auto& out = batch.out[b];
                out.energy = energy;
                out.variance = variance;
                if (out.F)
                    for (std::size_t a = 0; a < in.nAtoms; ++a)
                        for (std::size_t d = 0; d < 3; ++d)
                            out.F[3 * a + d] = forces(a, d);
            }
        }
        // The header takes one root of ForceOut::variance. An active GP
        // stored a standard deviation in that slot.
        if (dynamic_cast<const ActiveGPPotential*>(potential.get()) !=
            nullptr) {
            for (std::size_t b = 0; b < batch.nSystems; ++b) {
                if (batch.out[b].variance > 0.0)
                    batch.out[b].variance *= batch.out[b].variance;
            }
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
