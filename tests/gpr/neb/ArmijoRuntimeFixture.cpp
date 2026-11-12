// SPDX-License-Identifier: MIT
// A stand-in for librgsaddle.so that records one Armijo dimer step.
// The real step lives in rgsaddle; this fixture only checks that the
// host calls it, passes zero controls, and keeps the length it writes.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "gpr/neb/rgsaddle_c_abi.h"

namespace {

int calls = 0;
double last_alpha = -1.0;
double last_length = -1.0;
double last_theta = 99.0;
double last_psi = 99.0;
double last_tol_v = 99.0;
int last_surface = -1;

constexpr double kAccepted = 0.2;

}  // namespace

extern "C" {

int gpr_test_armijo_calls()
{
    return calls;
}

void gpr_test_armijo_reset()
{
    calls = 0;
    last_alpha = -1.0;
    last_length = -1.0;
    last_theta = 99.0;
    last_psi = 99.0;
    last_tol_v = 99.0;
    last_surface = -1;
}

double gpr_test_armijo_last_alpha()
{
    return last_alpha;
}

double gpr_test_armijo_last_length()
{
    return last_length;
}

double gpr_test_armijo_last_theta()
{
    return last_theta;
}

double gpr_test_armijo_last_psi()
{
    return last_psi;
}

double gpr_test_armijo_last_tol_v()
{
    return last_tol_v;
}

int gpr_test_armijo_last_surface()
{
    return last_surface;
}

rgsaddle_status_t rgsaddle_abi_stamp(rgsaddle_version_t* output)
{
    if (output == nullptr) return RGSADDLE_SHAPE;
    *output = {RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR};
    return RGSADDLE_OK;
}

RgsaddleBand* rgsaddle_band_create(const rgsaddle_band_config_t*, std::int64_t,
                                   std::int64_t, const double*)
{
    return nullptr;
}
rgsaddle_status_t rgsaddle_band_step(RgsaddleBand*, rgsaddle_surface_fn, void*,
                                     rgsaddle_report_t*)
{
    return RGSADDLE_NULL_BAND;
}
rgsaddle_status_t rgsaddle_band_positions(const RgsaddleBand*, double*)
{
    return RGSADDLE_NULL_BAND;
}
rgsaddle_status_t rgsaddle_band_set_positions(RgsaddleBand*, const double*)
{
    return RGSADDLE_NULL_BAND;
}
rgsaddle_status_t rgsaddle_band_reset(RgsaddleBand*)
{
    return RGSADDLE_NULL_BAND;
}
rgsaddle_status_t rgsaddle_band_set_force_gate(RgsaddleBand*,
                                               rgsaddle_force_gate_t)
{
    return RGSADDLE_NULL_BAND;
}
void rgsaddle_band_free(RgsaddleBand*) { }

RgsaddleSellaMin* rgsaddle_sella_min_create(const rgsaddle_sella_min_config_t*,
                                            std::int64_t, const double*,
                                            const double*)
{
    return nullptr;
}
rgsaddle_status_t rgsaddle_sella_min_step(RgsaddleSellaMin*,
                                          rgsaddle_surface_fn, void*,
                                          rgsaddle_report_t*)
{
    return RGSADDLE_NULL_SESSION;
}
rgsaddle_status_t rgsaddle_sella_min_position(const RgsaddleSellaMin*, double*)
{
    return RGSADDLE_NULL_SESSION;
}
void rgsaddle_sella_min_free(RgsaddleSellaMin*) { }

rgsaddle_status_t rgsaddle_armijo_step(const rgsaddle_armijo_config_t* config,
                                       std::int64_t n_atoms, double* position,
                                       double* mode, double* length,
                                       double* alpha_prev, double* beta_prev,
                                       rgsaddle_surface_fn surface, void* user,
                                       rgsaddle_armijo_report_t* out)
{
    if (out == nullptr) return RGSADDLE_NULL_REPORT;
    if (position == nullptr || mode == nullptr || length == nullptr ||
        n_atoms < 1)
        return RGSADDLE_INVALID_PARAMETER;
    if (surface == nullptr) return RGSADDLE_NULL_SURFACE;
    ++calls;
    last_length = *length;
    last_alpha = alpha_prev == nullptr ? -1.0 : *alpha_prev;
    if (config != nullptr) {
        last_theta = config->theta;
        last_psi = config->psi;
        last_tol_v = config->tol_v;
    }
    std::vector<double> energy(1, 0.0);
    std::vector<double> gradient(static_cast<std::size_t>(3 * n_atoms), 0.0);
    rgsaddle_surface_request_t request{};
    request.version = {RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR};
    request.n_images = 1;
    request.n_atoms = n_atoms;
    request.image = -1;
    request.positions = position;
    request.energies = energy.data();
    request.gradients = gradient.data();
    last_surface = surface(user, &request);
    if (last_surface != RGSADDLE_OK) return RGSADDLE_SURFACE_FAILED;

    // A coordinate the in-tree positive-curvature step does not write
    // when the mode and the force both lie on the first axis.
    position[1] = 7.5;
    const double decayed = (*length) * std::exp(-kAccepted);
    const double matched = std::sqrt(kAccepted);
    *length = std::min(decayed, matched);
    if (alpha_prev != nullptr) *alpha_prev = kAccepted;
    if (beta_prev != nullptr) *beta_prev = 0.05;
    *out = {};
    out->version = {RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR};
    out->force = 0.4;
    out->curvature = -0.2;
    out->rotation_tolerance = 0.1;
    out->alpha = kAccepted;
    out->length = *length;
    out->status = 0;
    out->rotations = 1;
    return RGSADDLE_OK;
}

}  // extern "C"
