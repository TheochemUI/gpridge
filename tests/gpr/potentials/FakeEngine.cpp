// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// A harmonic engine behind the rgpot engine C function table, for tests of
// the host side. A config message of exactly one native double is the spring
// constant, so a test needs no capnp to configure it; two doubles also set
// the reported force variance. A longer message is accepted and ignored.
// The model-state counter counts evaluations.
// A first coordinate above 1e6 fails recoverably (status 3), below -1e6
// fatally (status -2). A first coordinate of exactly 5.0e5 succeeds and
// reports a negative force variance for that system.

#define RGPOT_ENGINE_BUILD
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <cstdio>
#include <cstring>
#include <new>

#include "gpr/potentials/rgpot_engine_c_abi.h"

struct RgpotEnginePot {
    double k = 1.0;
    double variance = 0.25;
    unsigned long long state = 0;
    unsigned long long hints = 0;
    int last_omp_max_threads = 1;
    int configured_threads = 1;
};

namespace {

int query_omp_max_threads()
{
#ifndef _WIN32
    using GetThreads = int (*)();
    static const auto fn = reinterpret_cast<GetThreads>(
        dlsym(RTLD_DEFAULT, "omp_get_max_threads"));
    if (fn != nullptr) return fn();
#endif
    return 1;
}

int evaluate(RgpotEnginePot* pot, long n, const double* x, double* f, double* e)
{
    pot->last_omp_max_threads = query_omp_max_threads();
    if (n > 0 && x[0] > 1.0e6) return 3;
    if (n > 0 && x[0] < -1.0e6) return -2;
    double energy = 0.0;
    for (long i = 0; i < 3 * n; ++i) {
        energy += 0.5 * pot->k * x[i] * x[i];
        if (f != nullptr) f[i] = -pot->k * x[i];
    }
    if (e != nullptr) *e = energy;
    ++pot->state;
    return 0;
}

// The host batch passes scratch, or nullptr when the caller pointer is
// null. Tests read this record; a numeric comparison cannot see which.
double* g_last_batch_forces = nullptr;
double* g_last_batch_energies = nullptr;
const double* g_last_batch_boxes = nullptr;

double reportedVariance(const RgpotEnginePot* pot, long n, const double* x)
{
    if (pot->k == 999.0) {
        return static_cast<double>(10 * pot->configured_threads +
                                   pot->last_omp_max_threads);
    }
    if (n > 0 && x != nullptr && x[0] == 5.0e5) return -1.0;
    return pot->variance;
}

}  // namespace

extern "C" {

int rgpot_engine_abi_version(void)
{
    return RGPOT_ENGINE_ABI_VERSION;
}

int rgpot_engine_available(void)
{
    return 1;
}

RgpotEnginePot* rgpot_engine_create(const void* config, size_t len, char* err,
                                    size_t errlen)
{
    auto* pot = new (std::nothrow) RgpotEnginePot();
    if (pot == nullptr) return nullptr;
    // Exactly one double is a spring constant; two doubles also configure
    // the reported force variance. A longer message (a capnp params arm)
    // leaves the defaults.
    if (len == sizeof(double)) std::memcpy(&pot->k, config, sizeof(double));
    if (len == 2 * sizeof(double)) {
        std::memcpy(&pot->k, config, sizeof(double));
        std::memcpy(&pot->variance,
                    static_cast<const char*>(config) + sizeof(double),
                    sizeof(double));
    }
    if (!(pot->k > 0.0)) {
        std::snprintf(err, errlen, "spring constant must be positive");
        delete pot;
        return nullptr;
    }
    return pot;
}

void rgpot_engine_destroy(RgpotEnginePot* pot)
{
    delete pot;
}

int rgpot_engine_force(RgpotEnginePot* pot, long n, const double* x, const int*,
                       double* f, double* e, double* variance, const double*,
                       rgpot_engine_coord_transform, void*)
{
    const int status = evaluate(pot, n, x, f, e);
    if (status == 0 && variance != nullptr) {
        *variance = reportedVariance(pot, n, x);
    }
    return status;
}

int rgpot_engine_force_batch(RgpotEnginePot* pot, long systems, long n,
                             const double* x, const int*, double* f, double* e,
                             double* variances, const double* boxes,
                             rgpot_engine_coord_transform, void*)
{
    g_last_batch_forces = f;
    g_last_batch_energies = e;
    g_last_batch_boxes = boxes;
    for (long s = 0; s < systems; ++s) {
        double* forces = f != nullptr ? f + 3 * n * s : nullptr;
        double* energy = e != nullptr ? e + s : nullptr;
        const int status = evaluate(pot, n, x + 3 * n * s, forces, energy);
        if (status != 0) return status;
        if (variances != nullptr) {
            variances[s] = reportedVariance(pot, n, x + 3 * n * s);
        }
    }
    return 0;
}

void rgpot_fake_last_batch_pointers(double** forces, double** energies,
                                    const double** boxes)
{
    if (forces != nullptr) *forces = g_last_batch_forces;
    if (energies != nullptr) *energies = g_last_batch_energies;
    if (boxes != nullptr) *boxes = g_last_batch_boxes;
}

unsigned long long rgpot_engine_model_state(const RgpotEnginePot* pot)
{
    return pot->state;
}

int rgpot_engine_hint(RgpotEnginePot* pot, const void* msg, size_t len,
                      char* err, size_t errlen)
{
    if (msg == nullptr || len == 0) {
        std::snprintf(err, errlen, "empty hint");
        return 1;
    }
    ++pot->hints;
    return 0;
}

int rgpot_engine_set_num_threads(RgpotEnginePot* pot, int intra_op,
                                 int inter_op)
{
    if (intra_op < 1 || inter_op != 1) return 2;
    pot->configured_threads = intra_op;
    return 0;
}

}  // extern "C"
