// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// LAMMPS engine behind the generic rgpot engine C ABI. The calculator is
// liblammpc.so (OmniPotentRPC lammpc): this plugin dlopens it and never
// links liblammps. Create takes a flat LammpsParams message. Each force
// call sends a ForceInput in angstrom and eV and reads the PotentialResult
// in those units (eV, eV/Angstrom), which is the engine ABI.

#define RGPOT_ENGINE_BUILD
#include <capnp/message.h>
#include <capnp/serialize.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "rgpot/engine_c_abi.h"
#include "rgpot/rpc/Potentials.capnp.h"

namespace {

// Layout of lammpc.h LammpcResult. The struct is part of lammpc ABI 0 and
// is returned by value from the session calls resolved with dlsym.
struct LammpcResult {
    int ok;
    double energy_h;
    char message[512];
};

struct LammpcSession;

using SessionCreateFn = LammpcSession* (*)(const void*, size_t);
using SessionCalcFn = LammpcResult (*)(LammpcSession*, const void*, size_t,
                                       void*, size_t, size_t*);
using SessionDestroyFn = void (*)(LammpcSession*);
using ResultSizeFn = size_t (*)(const void*, size_t);
using LastErrorFn = const char* (*)();
using AvailableFn = int (*)();

struct LammpcApi {
    void* handle = nullptr;
    SessionCreateFn create = nullptr;
    SessionCalcFn calculate = nullptr;
    SessionDestroyFn destroy = nullptr;
    ResultSizeFn result_size = nullptr;
    LastErrorFn last_error = nullptr;
    AvailableFn available = nullptr;
};

void set_err(char* errbuf, size_t errlen, const char* msg)
{
    if (errbuf == nullptr || errlen == 0) return;
    std::snprintf(errbuf, errlen, "%s", msg != nullptr ? msg : "unknown");
}

const char* api_error(const LammpcApi& api, const char* fallback)
{
    if (api.last_error == nullptr) return fallback;
    const char* msg = api.last_error();
    return (msg != nullptr && msg[0] != '\0') ? msg : fallback;
}

std::string lammpcLibraryPath()
{
    if (const char* env = std::getenv("LAMMPC_LIBRARY")) {
        if (env[0] != '\0') return env;
    }
    if (const char* env = std::getenv("RGPOT_LAMMPC_ENGINE")) {
        if (env[0] != '\0') return env;
    }
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&lammpcLibraryPath), &info) == 0 ||
        info.dli_fname == nullptr) {
        return "liblammpc.so";
    }
    const auto beside =
        std::filesystem::path(info.dli_fname).parent_path() / "liblammpc.so";
    std::error_code ec;
    if (std::filesystem::exists(beside, ec)) return beside.string();
    return "liblammpc.so";
}

bool loadApi(LammpcApi& api, std::string& err)
{
    const std::string path = lammpcLibraryPath();
    api.handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (api.handle == nullptr) {
        const char* why = dlerror();
        err = "dlopen " + path + ": " + (why != nullptr ? why : "unknown");
        return false;
    }
    auto sym = [&](const char* name) { return dlsym(api.handle, name); };
    api.create =
        reinterpret_cast<SessionCreateFn>(sym("lammpc_session_create"));
    api.calculate =
        reinterpret_cast<SessionCalcFn>(sym("lammpc_session_calculate_result"));
    api.destroy =
        reinterpret_cast<SessionDestroyFn>(sym("lammpc_session_destroy"));
    api.result_size = reinterpret_cast<ResultSizeFn>(
        sym("lammpc_potential_result_size_for_force_input"));
    api.last_error = reinterpret_cast<LastErrorFn>(sym("lammpc_last_error"));
    api.available = reinterpret_cast<AvailableFn>(sym("lammpc_available"));
    if (api.create == nullptr || api.calculate == nullptr ||
        api.destroy == nullptr || api.result_size == nullptr) {
        err = path + ": lammpc C ABI incomplete";
        dlclose(api.handle);
        api.handle = nullptr;
        return false;
    }
    if (api.available != nullptr && api.available() == 0) {
        err = path +
              ": lammpc was built without LAMMPS (stub); rebuild lammpc "
              "with -Dwith_lammps=true";
        dlclose(api.handle);
        api.handle = nullptr;
        return false;
    }
    return true;
}

}  // namespace

struct RgpotEnginePot {
    LammpcApi api{};
    LammpcSession* session = nullptr;
};

extern "C" {

int rgpot_engine_abi_version(void)
{
    return RGPOT_ENGINE_ABI_VERSION;
}

int rgpot_engine_available(void)
{
    return 1;
}

RgpotEnginePot* rgpot_engine_create(const void* config, size_t config_len,
                                    char* errbuf, size_t errlen)
{
    if (config == nullptr || config_len == 0 ||
        config_len % sizeof(capnp::word) != 0) {
        set_err(errbuf, errlen,
                "rgpot_engine_create(lammps): capnp LammpsParams message "
                "required");
        return nullptr;
    }
    auto pot = std::make_unique<RgpotEnginePot>();
    std::string err;
    if (!loadApi(pot->api, err)) {
        set_err(errbuf, errlen, err.c_str());
        return nullptr;
    }
    pot->session = pot->api.create(config, config_len);
    if (pot->session == nullptr) {
        set_err(errbuf, errlen,
                api_error(pot->api, "lammpc_session_create failed"));
        dlclose(pot->api.handle);
        return nullptr;
    }
    return pot.release();
}

void rgpot_engine_destroy(RgpotEnginePot* pot)
{
    if (pot == nullptr) return;
    if (pot->session != nullptr && pot->api.destroy != nullptr)
        pot->api.destroy(pot->session);
    if (pot->api.handle != nullptr) dlclose(pot->api.handle);
    delete pot;
}

int rgpot_engine_force(RgpotEnginePot* pot, long nAtoms,
                       const double* positions, const int* atomicNrs,
                       double* forces, double* energy, double* variance,
                       const double* box,
                       rgpot_engine_coord_transform transform,
                       void* transform_user)
{
    constexpr long kMaxLammpsAtoms =
        static_cast<long>(std::numeric_limits<unsigned>::max() / 3);
    if (pot == nullptr || pot->session == nullptr || positions == nullptr ||
        atomicNrs == nullptr || forces == nullptr || energy == nullptr ||
        nAtoms <= 0 || nAtoms > kMaxLammpsAtoms) {
        return 1;
    }
    try {
        std::vector<double> R(positions, positions + 3 * nAtoms);
        std::vector<double> cell(9, 0.0);
        const bool have_box = box != nullptr;
        if (have_box) std::copy(box, box + 9, cell.begin());
        if (transform != nullptr) {
            const int rc =
                transform(transform_user, nAtoms, R.data(), cell.data());
            if (rc != 0) return rc;
        }

        capnp::MallocMessageBuilder message;
        auto input = message.initRoot<::ForceInput>();
        auto pos = input.initPos(static_cast<unsigned>(3 * nAtoms));
        for (long i = 0; i < 3 * nAtoms; ++i)
            pos.set(static_cast<unsigned>(i), R[static_cast<size_t>(i)]);
        auto z = input.initAtmnrs(static_cast<unsigned>(nAtoms));
        for (long i = 0; i < nAtoms; ++i)
            z.set(static_cast<unsigned>(i), atomicNrs[i]);
        bool diagonal = true;
        for (int i: {1, 2, 3, 5, 6, 7}) {
            if (cell[static_cast<size_t>(i)] != 0.0) diagonal = false;
        }
        if (have_box && diagonal && cell[0] > 0.0 && cell[4] > 0.0 &&
            cell[8] > 0.0) {
            auto capnp_box = input.initBox(9);
            for (int i = 0; i < 9; ++i)
                capnp_box.set(i, cell[static_cast<size_t>(i)]);
        }
        input.setLengthUnit("angstrom");
        input.setEnergyUnit("eV");

        const kj::Array<capnp::word> words = capnp::messageToFlatArray(message);
        const kj::ArrayPtr<const kj::byte> bytes = words.asBytes();
        const size_t need = pot->api.result_size(bytes.begin(), bytes.size());
        if (need == 0) {
            std::fprintf(stderr,
                         "rgpot_engine_force(lammps): ForceInput rejected\n");
            return 2;
        }
        // PotentialResult is a capnp flat array: the buffer has to be
        // aligned to a word, which unsigned char storage is not.
        std::vector<capnp::word> out((need + sizeof(capnp::word) - 1) /
                                     sizeof(capnp::word));
        size_t wrote = 0;
        const LammpcResult result = pot->api.calculate(
            pot->session, bytes.begin(), bytes.size(), out.data(),
            out.size() * sizeof(capnp::word), &wrote);
        if (result.ok == 0 || wrote == 0 || wrote % sizeof(capnp::word) != 0) {
            std::fprintf(stderr, "rgpot_engine_force(lammps): %s\n",
                         result.message[0] != '\0'
                             ? result.message
                             : api_error(pot->api, "lammpc force failed"));
            return 2;
        }
        const kj::ArrayPtr<const capnp::word> out_words(
            out.data(), wrote / sizeof(capnp::word));
        capnp::FlatArrayMessageReader reader(out_words);
        const auto decoded = reader.getRoot<::PotentialResult>();
        const auto f = decoded.getForces();
        if (f.size() != static_cast<unsigned>(3 * nAtoms)) {
            std::fprintf(
                stderr,
                "rgpot_engine_force(lammps): force length %u, expected "
                "%ld\n",
                f.size(), 3 * nAtoms);
            return 2;
        }
        *energy = decoded.getEnergy();
        for (unsigned i = 0; i < f.size(); ++i)
            forces[i] = f[i];
        if (variance != nullptr) *variance = 0.0;
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "rgpot_engine_force(lammps): %s\n", ex.what());
        return 2;
    } catch (...) {
        std::fprintf(stderr, "rgpot_engine_force(lammps): unknown exception\n");
        return 2;
    }
}

int rgpot_engine_force_batch(RgpotEnginePot* pot, long nSystems, long nAtoms,
                             const double* positions, const int* atomicNrs,
                             double* forces, double* energies,
                             double* variances, const double* boxes,
                             rgpot_engine_coord_transform transform,
                             void* transform_user)
{
    constexpr long kMaxLammpsAtoms =
        static_cast<long>(std::numeric_limits<unsigned>::max() / 3);
    if (nSystems <= 0 || nAtoms <= 0 || nAtoms > kMaxLammpsAtoms ||
        pot == nullptr || positions == nullptr || atomicNrs == nullptr ||
        forces == nullptr || energies == nullptr ||
        (boxes != nullptr && nSystems > std::numeric_limits<long>::max() / 9) ||
        nSystems > std::numeric_limits<long>::max() / (nAtoms * 3)) {
        return 1;
    }
    const size_t stride = static_cast<size_t>(nAtoms) * 3;
    for (long i = 0; i < nSystems; ++i) {
        const int rc = rgpot_engine_force(
            pot, nAtoms, positions + i * static_cast<long>(stride), atomicNrs,
            forces + i * static_cast<long>(stride), energies + i,
            variances != nullptr ? variances + i : nullptr,
            boxes != nullptr ? boxes + i * 9 : nullptr, transform,
            transform_user);
        if (rc != 0) return rc;
    }
    return 0;
}

}  // extern "C"
