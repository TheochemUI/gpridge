// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "gpr/neb/rgsaddle_c_abi.h"

struct EscapeSession {
    std::vector<double> positions;
    int kind = 0;
    bool stepped = false;
};

struct RgsaddleSellaSaddle : EscapeSession { };
struct RgsaddleIndex1 : EscapeSession { };

namespace {

struct CapturedPrediction {
    std::vector<double> positions;
    std::vector<double> gradients;
    double energy = 0.0;
    int session_kind = 0;
};

CapturedPrediction captured;
bool stationary_escape = false;

template <class Session>
Session* createSession(std::int64_t n_atoms, const double* positions, int kind)
{
    if (n_atoms <= 0 || positions == nullptr) return nullptr;
    auto session = std::make_unique<Session>();
    session->kind = kind;
    session->positions.assign(positions, positions + 3 * n_atoms);
    captured = {};
    return session.release();
}

rgsaddle_status_t takeStep(EscapeSession* session, rgsaddle_surface_fn surface,
                           void* user, rgsaddle_report_t* report)
{
    if (session == nullptr) return RGSADDLE_NULL_SESSION;
    if (surface == nullptr) return RGSADDLE_NULL_SURFACE;
    if (report == nullptr) return RGSADDLE_NULL_REPORT;
    if (!session->stepped) {
        if (!stationary_escape) session->positions.front() += 0.01;
        session->stepped = true;
    }
    CapturedPrediction endpoint;
    endpoint.session_kind = session->kind;
    endpoint.positions = session->positions;
    endpoint.gradients.resize(endpoint.positions.size());
    rgsaddle_surface_request_t request{};
    request.version = {RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR};
    request.n_images = 1;
    request.n_atoms = static_cast<std::int64_t>(endpoint.positions.size() / 3);
    request.positions = endpoint.positions.data();
    request.energies = &endpoint.energy;
    request.gradients = endpoint.gradients.data();
    if (surface(user, &request) != 0) return RGSADDLE_SURFACE_FAILED;
    captured = std::move(endpoint);
    *report = {};
    report->version = {RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR};
    report->status = RGSADDLE_STATUS_CONVERGED;
    report->iteration = 1;
    return RGSADDLE_OK;
}

rgsaddle_status_t copyPosition(const EscapeSession* session, double* output)
{
    if (session == nullptr) return RGSADDLE_NULL_SESSION;
    if (output == nullptr) return RGSADDLE_SHAPE;
    std::copy(session->positions.begin(), session->positions.end(), output);
    return RGSADDLE_OK;
}

}  // namespace

extern "C" {

int gpr_test_escape_set_stationary(int enabled)
{
    const bool previous = stationary_escape;
    stationary_escape = enabled != 0;
    return previous ? 1 : 0;
}

int gpr_test_escape_session_kind()
{
    return captured.session_kind;
}

int gpr_test_escape_prediction(std::int64_t n_atoms, const double* positions,
                               double* energy, double* gradients)
{
    if (n_atoms <= 0 || positions == nullptr || energy == nullptr ||
        gradients == nullptr ||
        captured.positions.size() != static_cast<std::size_t>(3 * n_atoms) ||
        !std::equal(captured.positions.begin(), captured.positions.end(),
                    positions))
        return RGSADDLE_SHAPE;
    *energy = captured.energy;
    std::copy(captured.gradients.begin(), captured.gradients.end(), gradients);
    return RGSADDLE_OK;
}

rgsaddle_status_t rgsaddle_abi_stamp(rgsaddle_version_t* output)
{
    if (output == nullptr) return RGSADDLE_SHAPE;
    *output = {RGSADDLE_ABI_MAJOR, RGSADDLE_ABI_MINOR};
    return RGSADDLE_OK;
}

// The loader requires band and minimum symbols. Refusing those operations
// keeps this fixture confined to the successful saddle escape contract.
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

RgsaddleSellaSaddle* rgsaddle_sella_saddle_create(
    const rgsaddle_sella_saddle_config_t* config, std::int64_t n_atoms,
    const double* positions, const double*)
{
    if (config == nullptr || config->version.major != RGSADDLE_ABI_MAJOR)
        return nullptr;
    return createSession<RgsaddleSellaSaddle>(n_atoms, positions, 1);
}
rgsaddle_status_t rgsaddle_sella_saddle_step(RgsaddleSellaSaddle* session,
                                             rgsaddle_surface_fn surface,
                                             void* user,
                                             rgsaddle_report_t* report)
{
    return takeStep(session, surface, user, report);
}
rgsaddle_status_t rgsaddle_sella_saddle_position(
    const RgsaddleSellaSaddle* session, double* output)
{
    return copyPosition(session, output);
}
void rgsaddle_sella_saddle_free(RgsaddleSellaSaddle* session)
{
    delete session;
}

RgsaddleIndex1* rgsaddle_index1_create(const rgsaddle_index1_config_t* config,
                                       std::int64_t n_atoms,
                                       const double* positions, const double*,
                                       const double*)
{
    if (config == nullptr || config->version.major != RGSADDLE_ABI_MAJOR)
        return nullptr;
    return createSession<RgsaddleIndex1>(n_atoms, positions, 2);
}
rgsaddle_status_t rgsaddle_index1_step(RgsaddleIndex1* session,
                                       rgsaddle_surface_fn surface, void* user,
                                       rgsaddle_report_t* report)
{
    return takeStep(session, surface, user, report);
}
rgsaddle_status_t rgsaddle_index1_position(const RgsaddleIndex1* session,
                                           double* output)
{
    return copyPosition(session, output);
}
void rgsaddle_index1_free(RgsaddleIndex1* session)
{
    delete session;
}

}  // extern "C"
