// SPDX-License-Identifier: MIT
#pragma once
#include <dlfcn.h>

#include <atomic>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "gpr/quantum/PotentialPath.h"

namespace gpr::potentials {
// Corchado, Bravo and Espinosa-Garcia, JCP 130, 184314 (2009).
// The native plugin exports the unmodified i-PI prepot_ and ch4hpot_inter_
// routines. Coordinates are Bohr in H,C,H,H,H,H order; energy is Hartree.
class CbeMethaneOracle {
    struct State {
        using Initialize = void (*)();
        using Energy = void (*)(double*, double*);
        void* library{};
        Energy energy{};
        std::mutex mutex;
        explicit State(void* handle) : library(handle)
        {
            auto initialize =
                reinterpret_cast<Initialize>(dlsym(library, "prepot_"));
            energy = reinterpret_cast<Energy>(dlsym(library, "ch4hpot_inter_"));
            if (!initialize || !energy)
                throw std::runtime_error("Incomplete native CBE interface");
            initialize();
        }
        ~State()
        {
            if (library) dlclose(library);
        }
    };
    static std::shared_ptr<State> acquire(const std::string& path)
    {
        static std::mutex registryMutex;
        static std::map<void*, std::weak_ptr<State>> registry;
        std::lock_guard lock(registryMutex);
        void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle)
            throw std::runtime_error(
                std::string("Cannot load CBE potential: ") + dlerror());
        auto existing = registry[handle].lock();
        if (existing) {
            dlclose(handle);
            return existing;
        }
        try {
            auto state = std::make_shared<State>(handle);
            registry[handle] = state;
            return state;
        } catch (...) {
            dlclose(handle);
            throw;
        }
    }
    std::shared_ptr<State> state_;
    double step_;
    std::atomic<std::size_t> energies_{}, gradients_{};
    double energyUnlocked(const Eigen::VectorXd& x)
    {
        double coordinates[18], value;
        for (int atom = 0; atom < 6; ++atom)
            for (int axis = 0; axis < 3; ++axis)
                coordinates[axis * 6 + atom] = x[atom * 3 + axis];
        state_->energy(coordinates, &value);
        ++energies_;
        if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite native CBE energy");
        return value;
    }

public:
    // The finite-difference step matches the pinned i-PI driver. Counts
    // distinguish force requests from the 37 native energy calls per request.
    explicit CbeMethaneOracle(const std::string& library, double step = 1e-5)
        : state_(acquire(library)), step_(step)
    {
        if (!(step > 0) || !std::isfinite(step))
            throw std::invalid_argument(
                "Positive CBE derivative step required");
    }
    quantum::PotentialEvaluation evaluate(const Eigen::VectorXd& x)
    {
        if (x.size() != 18 || !x.allFinite())
            throw std::invalid_argument(
                "CBE requires 18 finite Cartesian coordinates");
        std::lock_guard lock(state_->mutex);
        quantum::PotentialEvaluation out{energyUnlocked(x),
                                         Eigen::VectorXd(18)};
        for (int k = 0; k < 18; ++k) {
            Eigen::VectorXd plus = x, minus = x;
            plus[k] += step_;
            minus[k] -= step_;
            out.gradient[k] =
                (energyUnlocked(plus) - energyUnlocked(minus)) / (2 * step_);
        }
        if (!out.gradient.allFinite())
            throw std::runtime_error("Nonfinite native CBE gradient");
        ++gradients_;
        return out;
    }
    double energy(const Eigen::VectorXd& x)
    {
        if (x.size() != 18 || !x.allFinite())
            throw std::invalid_argument(
                "CBE requires 18 finite Cartesian coordinates");
        std::lock_guard lock(state_->mutex);
        return energyUnlocked(x);
    }
    std::size_t energyCalls() const noexcept
    {
        return energies_.load();
    }
    std::size_t gradientCalls() const noexcept
    {
        return gradients_.load();
    }
};
}  // namespace gpr::potentials
