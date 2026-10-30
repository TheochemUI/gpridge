// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "NestedEngineOracle.h"

namespace pot {

std::string engineLibraryForSpecArm(const std::string& arm)
{
    if (arm == "uma") return "libuma_engine.so";
    if (arm == "metatomic") return "libmetatomic_engine.so";
    if (arm == "nwchem") return "libnwchem_engine.so";
    if (arm == "cpmd") return "libcpmd_engine.so";
    if (arm == "cp2k") return "libcp2k_engine.so";
    if (arm == "lammps") return "liblammps_engine.so";
    // builtin carries its own library path when it needs one, and the
    // analytic potentials have no plugin at all.
    return {};
}

std::unique_ptr<NestedEngineOracle> NestedEngineOracle::open(
    const std::string& library, const std::vector<unsigned char>& config,
    std::string& err)
{
    auto engine = EnginePotential::open(library, config, err);
    if (!engine) return nullptr;
    std::unique_ptr<NestedEngineOracle> self(new NestedEngineOracle());
    self->engine_ = std::move(engine);
    return self;
}

NestedEngineOracle::~NestedEngineOracle() = default;

const std::string& NestedEngineOracle::library() const noexcept
{
    return engine_->library();
}

ActiveGP::OracleFn NestedEngineOracle::asOracle()
{
    EnginePotential* engine = engine_.get();
    return
        [engine](long n_atoms, const double* positions, const int* atomic_nrs,
                 const double* box, double* energy, double* forces) -> int {
            // Variance is not requested: the surrogate reports its own, and an
            // oracle's uncertainty is not what the gate is measured in.
            return engine->force(n_atoms, positions, atomic_nrs, box, forces,
                                 energy, nullptr);
        };
}

}  // namespace pot
