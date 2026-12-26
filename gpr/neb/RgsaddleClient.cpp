// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "RgsaddleClient.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../potentials/ActiveGP.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/optimization/SecantHessian.h"

namespace gpr {
namespace neb {

RgsaddleClient::RgsaddleClient()
{
    load();
}

void RgsaddleClient::requireCompatible()
{
    static const RgsaddleClient client;
    if (!client.loaded()) throw std::runtime_error(client.lastMessage());
}

bool RgsaddleClient::load(const std::string&)
{
    major_ = 0;
    minor_ = 0;
    rgsaddle_version_t ver{};
    if (rgsaddle_abi_stamp(&ver) != RGSADDLE_OK) {
        message_ = "rgsaddle_abi_stamp failed";
        return false;
    }
    if (ver.major != RGSADDLE_ABI_MAJOR || ver.minor < kMinimumAbiMinor) {
        message_ = "rgsaddle requires ABI major " +
                   std::to_string(RGSADDLE_ABI_MAJOR) + " and minor " +
                   std::to_string(kMinimumAbiMinor) + " or later";
        return false;
    }
    major_ = ver.major;
    minor_ = ver.minor;
    message_.clear();
    return true;
}

int RgsaddleClient::idppFixedPath(int64_t n_images, int64_t n_atoms,
                                  const double* reactant, const double* product,
                                  const double* cell, const uint8_t* mask,
                                  int64_t max_iterations, double grad_tol,
                                  double max_move, double* out)
{
    return rgsaddle_idpp_fixed_path(n_images, n_atoms, reactant, product, cell,
                                    mask, max_iterations, grad_tol, max_move,
                                    out);
}

int RgsaddleClient::sidppAlternatingPath(
    bool inverse_distance, int64_t n_images, int64_t n_atoms,
    const double* reactant, const double* product, const double* cell,
    const uint8_t* mask, double alpha, int64_t short_iterations,
    int64_t final_iterations, double force_tol, double max_move, double spring,
    double* out)
{
    if (inverse_distance) {
        return rgsaddle_sidpp_alternating_inverse_distance_path(
            n_images, n_atoms, reactant, product, cell, mask, alpha,
            short_iterations, final_iterations, force_tol, max_move, spring,
            out);
    }
    return rgsaddle_sidpp_alternating_path(
        n_images, n_atoms, reactant, product, cell, mask, alpha,
        short_iterations, final_iterations, force_tol, max_move, spring, out);
}

int RgsaddleClient::kappaDimerForce(const rgsaddle_kappa_config_t* config,
                                    int64_t dof, const double* gradient,
                                    const double* mode, int64_t n_excluded,
                                    const double* excluded,
                                    rgsaddle_hessian_fn hessian, void* user,
                                    double* force,
                                    rgsaddle_kappa_report_t* report)
{
    return rgsaddle_kappa_dimer_force(config, dof, gradient, mode, n_excluded,
                                      excluded, hessian, user, force, report);
}

int RgsaddleClient::hessianBofill(int64_t n, const double* step,
                                  const double* dgradient, double* hessian)
{
    return rgsaddle_hessian_bofill(n, step, dgradient, hessian);
}

RgsaddleClient::Band RgsaddleClient::bandCreate(
    const rgsaddle_band_config_t* cfg, int64_t n_images, int64_t n_atoms,
    const double* positions)
{
    if (cfg == nullptr) return nullptr;
    return rgsaddle_band_create(cfg, n_images, n_atoms, positions);
}

int RgsaddleClient::bandStep(Band band, rgsaddle_surface_fn surface, void* user,
                             rgsaddle_report_t* out)
{
    if (band == nullptr) return -1;
    return rgsaddle_band_step(band, surface, user, out);
}

int RgsaddleClient::bandPositions(Band band, double* out)
{
    if (band == nullptr) return -1;
    return rgsaddle_band_positions(band, out);
}

int RgsaddleClient::bandSetPositions(Band band, const double* positions)
{
    if (band == nullptr) return -1;
    return rgsaddle_band_set_positions(band, positions);
}

int RgsaddleClient::bandReset(Band band)
{
    if (band == nullptr) return -1;
    return rgsaddle_band_reset(band);
}

int RgsaddleClient::bandSetForceGate(Band band, rgsaddle_force_gate_t gate)
{
    if (band == nullptr) return RGSADDLE_NULL_BAND;
    return rgsaddle_band_set_force_gate(band, gate);
}

int RgsaddleClient::bandSetExpPrecon(Band band, double a, double c_stab,
                                     double mu, double r_cut_factor)
{
    if (band == nullptr) return RGSADDLE_NULL_BAND;
    return rgsaddle_band_set_exp_precon(band, a, c_stab, mu, r_cut_factor);
}

void RgsaddleClient::bandFree(Band band)
{
    if (band != nullptr) rgsaddle_band_free(band);
}

RgsaddleClient::SellaMin RgsaddleClient::sellaMinCreate(
    const rgsaddle_sella_min_config_t* cfg, int64_t n_atoms,
    const double* position, const double* masses)
{
    if (cfg == nullptr) return nullptr;
    return rgsaddle_sella_min_create(cfg, n_atoms, position, masses);
}

int RgsaddleClient::sellaMinStep(SellaMin sess, rgsaddle_surface_fn surface,
                                 void* user, rgsaddle_report_t* out)
{
    if (sess == nullptr) return -1;
    return rgsaddle_sella_min_step(sess, surface, user, out);
}

int RgsaddleClient::sellaMinPosition(SellaMin sess, double* out)
{
    if (sess == nullptr) return -1;
    return rgsaddle_sella_min_position(sess, out);
}

void RgsaddleClient::sellaMinFree(SellaMin sess)
{
    if (sess != nullptr) rgsaddle_sella_min_free(sess);
}

RgsaddleClient::SellaSaddle RgsaddleClient::sellaSaddleCreate(
    const rgsaddle_sella_saddle_config_t* cfg, int64_t n_atoms,
    const double* position, const double* masses)
{
    if (cfg == nullptr) return nullptr;
    auto* session =
        rgsaddle_sella_saddle_create(cfg, n_atoms, position, masses);
    if (session != nullptr) order_one_kind_ = 1;
    return session;
}

int RgsaddleClient::sellaSaddleStep(SellaSaddle sess,
                                    rgsaddle_surface_fn surface, void* user,
                                    rgsaddle_report_t* out)
{
    if (sess == nullptr) return -1;
    return rgsaddle_sella_saddle_step(sess, surface, user, out);
}

int RgsaddleClient::sellaSaddlePosition(SellaSaddle sess, double* out)
{
    if (sess == nullptr) return -1;
    return rgsaddle_sella_saddle_position(sess, out);
}

void RgsaddleClient::sellaSaddleFree(SellaSaddle sess)
{
    if (sess != nullptr) rgsaddle_sella_saddle_free(sess);
}

RgsaddleClient::Index1 RgsaddleClient::index1Create(
    const rgsaddle_index1_config_t* cfg, int64_t n_atoms,
    const double* position, const double* hessian, const double* masses)
{
    if (cfg == nullptr) return nullptr;
    auto* session =
        rgsaddle_index1_create(cfg, n_atoms, position, hessian, masses);
    if (session != nullptr) order_one_kind_ = 2;
    return session;
}

int RgsaddleClient::index1Step(Index1 sess, rgsaddle_surface_fn surface,
                               void* user, rgsaddle_report_t* out)
{
    if (sess == nullptr) return -1;
    return rgsaddle_index1_step(sess, surface, user, out);
}

int RgsaddleClient::index1Position(Index1 sess, double* out)
{
    if (sess == nullptr) return -1;
    return rgsaddle_index1_position(sess, out);
}

void RgsaddleClient::index1Free(Index1 sess)
{
    if (sess != nullptr) rgsaddle_index1_free(sess);
}

RgsaddleClient::MinMode RgsaddleClient::minModeCreate(
    const rgsaddle_minmode_config_t* cfg, int64_t n_atoms,
    const double* position, const double* mode)
{
    if (cfg == nullptr) return nullptr;
    return rgsaddle_minmode_create(cfg, n_atoms, position, mode);
}

int RgsaddleClient::minModeStep(MinMode sess, rgsaddle_surface_fn surface,
                                void* user, rgsaddle_report_t* out)
{
    if (sess == nullptr) return -1;
    return rgsaddle_minmode_step(sess, surface, user, out);
}

int RgsaddleClient::minModePosition(MinMode sess, double* out)
{
    if (sess == nullptr) return -1;
    return rgsaddle_minmode_position(sess, out);
}

int RgsaddleClient::minModeSetForceGate(MinMode sess,
                                        rgsaddle_force_gate_t gate)
{
    if (sess == nullptr) return RGSADDLE_NULL_SESSION;
    return rgsaddle_minmode_set_force_gate(sess, gate);
}

void RgsaddleClient::minModeFree(MinMode sess)
{
    if (sess != nullptr) rgsaddle_minmode_free(sess);
}

RgsaddleClient::Irc RgsaddleClient::ircCreate(const rgsaddle_irc_config_t* cfg,
                                              int64_t n_atoms,
                                              const double* saddle,
                                              const double* masses,
                                              const double* mode)
{
    if (cfg == nullptr) return nullptr;
    return rgsaddle_irc_create(cfg, n_atoms, saddle, masses, mode);
}

RgsaddleClient::Irc RgsaddleClient::ircCreateFromSurface(
    const rgsaddle_irc_config_t* cfg, int64_t n_atoms, const double* saddle,
    const double* masses, const double* seed, rgsaddle_surface_fn surface,
    void* user)
{
    if (cfg == nullptr) return nullptr;
    return rgsaddle_irc_create_from_surface(cfg, n_atoms, saddle, masses, seed,
                                            surface, user);
}

int RgsaddleClient::ircStep(Irc session, rgsaddle_surface_fn surface,
                            void* user, rgsaddle_report_t* out)
{
    if (session == nullptr) return RGSADDLE_NULL_SESSION;
    return rgsaddle_irc_step(session, surface, user, out);
}

int RgsaddleClient::ircPosition(const Irc session, double* out)
{
    if (session == nullptr) return RGSADDLE_NULL_SESSION;
    return rgsaddle_irc_position(session, out);
}

int RgsaddleClient::ircSetDirection(Irc session, int32_t direction)
{
    if (session == nullptr) return RGSADDLE_NULL_SESSION;
    return rgsaddle_irc_set_direction(session, direction);
}

int RgsaddleClient::ircReset(Irc session)
{
    if (session == nullptr) return RGSADDLE_NULL_SESSION;
    return rgsaddle_irc_reset(session);
}

void RgsaddleClient::ircFree(Irc session)
{
    if (session != nullptr) rgsaddle_irc_free(session);
}

int RgsaddleClient::ircSetLengths(Irc session, double kick, double max_step,
                                  double min_step, int adaptive)
{
    if (session == nullptr) return RGSADDLE_NULL_SESSION;
    return rgsaddle_irc_set_lengths(session, kick, max_step, min_step,
                                    adaptive);
}

rgsaddle_status_t activeGpRgsaddleSurface(void* user,
                                          rgsaddle_surface_request_t* req)
{
    if (user == nullptr || req == nullptr || req->positions == nullptr ||
        req->energies == nullptr || req->gradients == nullptr ||
        req->n_images <= 0 || req->n_atoms <= 0) {
        return RGSADDLE_NULL_SESSION;
    }
    if (req->version.major != RGSADDLE_ABI_MAJOR) return RGSADDLE_ABI_MISMATCH;
    try {
        auto* ctx = static_cast<ActiveGpRgsaddleUser*>(user);
        if (ctx->gp == nullptr || ctx->atomic_nrs == nullptr)
            return RGSADDLE_NULL_SESSION;
        // One-image requests carry a single geometry. n_images is the
        // band length on that path, not the buffer length.
        const int64_t n_eval = (req->flags & RGSADDLE_REQ_ONE_IMAGE) != 0
                                   ? static_cast<int64_t>(1)
                                   : req->n_images;
        if (req->n_atoms > std::numeric_limits<int64_t>::max() / 3)
            return RGSADDLE_SHAPE;
        const int64_t dof64 = req->n_atoms * 3;
        if (dof64 > std::numeric_limits<long>::max() ||
            n_eval >
                std::numeric_limits<long>::max() / static_cast<long>(dof64))
            return RGSADDLE_SHAPE;
        const long n_atoms = static_cast<long>(req->n_atoms);
        const long dof = static_cast<long>(dof64);
        const long n_geom = static_cast<long>(n_eval);
        std::vector<double> energies(static_cast<std::size_t>(n_geom));
        std::vector<double> gradients(static_cast<std::size_t>(n_geom) *
                                      static_cast<std::size_t>(dof));
        std::vector<double> forces(static_cast<std::size_t>(dof));
        for (long im = 0; im < n_geom; ++im) {
            const double* p = req->positions + im * dof;
            double e = 0.0;
            double var = 0.0;
            const int rc = ctx->gp->force(n_atoms, p, ctx->atomic_nrs,
                                          forces.data(), &e, &var, ctx->box);
            if (rc != 0) return RGSADDLE_SURFACE_FAILED;
            if (!std::isfinite(e)) return RGSADDLE_NON_FINITE;
            double* gout = gradients.data() + static_cast<std::size_t>(im) *
                                                  static_cast<std::size_t>(dof);
            for (long k = 0; k < dof; ++k) {
                const double gk = -forces[static_cast<std::size_t>(k)];
                if (!std::isfinite(gk)) return RGSADDLE_NON_FINITE;
                gout[k] = gk;
            }
            energies[static_cast<std::size_t>(im)] = e;
        }
        for (long im = 0; im < n_geom; ++im) {
            req->energies[im] = energies[static_cast<std::size_t>(im)];
            double* g = req->gradients + im * dof;
            const double* src =
                gradients.data() +
                static_cast<std::size_t>(im) * static_cast<std::size_t>(dof);
            for (long k = 0; k < dof; ++k)
                g[k] = src[k];
        }
        return RGSADDLE_OK;
    } catch (...) {
        return RGSADDLE_SURFACE_FAILED;
    }
}

rgsaddle_status_t gprRgsaddleSurface(void* user,
                                     rgsaddle_surface_request_t* req)
{
    if (user == nullptr || req == nullptr || req->positions == nullptr ||
        req->energies == nullptr || req->gradients == nullptr ||
        req->n_images <= 0 || req->n_atoms <= 0) {
        return RGSADDLE_NULL_SESSION;
    }
    if (req->version.major != RGSADDLE_ABI_MAJOR) return RGSADDLE_ABI_MISMATCH;
    try {
        auto* ctx = static_cast<GprRgsaddleUser*>(user);
        if (ctx->gp == nullptr) return RGSADDLE_NULL_SESSION;
        // One-image requests carry a single geometry. n_images is the
        // band length on that path, not the buffer length.
        const int64_t n_eval = (req->flags & RGSADDLE_REQ_ONE_IMAGE) != 0
                                   ? static_cast<int64_t>(1)
                                   : req->n_images;
        if (req->n_atoms > std::numeric_limits<int64_t>::max() / 3)
            return RGSADDLE_SHAPE;
        const int64_t dof64 = req->n_atoms * 3;
        if (dof64 > std::numeric_limits<long>::max() ||
            n_eval >
                std::numeric_limits<long>::max() / static_cast<long>(dof64))
            return RGSADDLE_SHAPE;
        const long dof = static_cast<long>(dof64);
        const long n_geom = static_cast<long>(n_eval);
        std::vector<double> energies(static_cast<std::size_t>(n_geom));
        std::vector<double> gradients(static_cast<std::size_t>(n_geom) *
                                      static_cast<std::size_t>(dof));
        for (long im = 0; im < n_geom; ++im) {
            const double* p = req->positions + im * dof;
            Observation probe;
            probe.R.resize(1, dof);
            for (long k = 0; k < dof; ++k)
                probe.R(0, k) = p[k];
            ctx->gp->calculatePotentialDispatched(probe);
            if (probe.E.rows() < 1 || probe.E.cols() < 1 ||
                probe.G.rows() < 1 || probe.G.cols() < dof)
                return RGSADDLE_SURFACE_FAILED;
            const double energy = probe.E(0, 0);
            if (!std::isfinite(energy)) return RGSADDLE_NON_FINITE;
            double* gout = gradients.data() + static_cast<std::size_t>(im) *
                                                  static_cast<std::size_t>(dof);
            for (long k = 0; k < dof; ++k) {
                const double gk = probe.G(0, k);
                if (!std::isfinite(gk)) return RGSADDLE_NON_FINITE;
                gout[k] = gk;
            }
            energies[static_cast<std::size_t>(im)] = energy;
        }
        for (long im = 0; im < n_geom; ++im) {
            req->energies[im] = energies[static_cast<std::size_t>(im)];
            double* g = req->gradients + im * dof;
            const double* src =
                gradients.data() +
                static_cast<std::size_t>(im) * static_cast<std::size_t>(dof);
            for (long k = 0; k < dof; ++k)
                g[k] = src[k];
        }
        return RGSADDLE_OK;
    } catch (...) {
        return RGSADDLE_SURFACE_FAILED;
    }
}

}  // namespace neb

namespace {

std::string& bofillLibraryOverride()
{
    static std::string path;
    return path;
}

// rgsaddle_hessian_bofill shipped when the header's ABI minor became 3.
// The pinned rgsaddle.h still declares that signature.
constexpr std::uint32_t kHessianBofillAbiMinor = 3;

std::string& bofillAbiRefusalSlot()
{
    static std::string text;
    return text;
}

std::string formatBofillAbiRefusal(int stamp, const rgsaddle_version_t& ver)
{
    std::string text = "rgsaddle_hessian_bofill requires rgsaddle ABI major " +
                       std::to_string(RGSADDLE_ABI_MAJOR) + " and minor " +
                       std::to_string(kHessianBofillAbiMinor) + "; found ";
    if (stamp != RGSADDLE_OK) {
        text += "rgsaddle_abi_stamp status " + std::to_string(stamp);
        return text;
    }
    text += "major " + std::to_string(ver.major) + " and minor " +
            std::to_string(ver.minor);
    return text;
}

}  // namespace

std::string optim::bofillRgsaddleAbiRefusal()
{
    if (!bofillAbiRefusalSlot().empty()) return bofillAbiRefusalSlot();
    rgsaddle_version_t ver{};
    const int stamp = rgsaddle_abi_stamp(&ver);
    return formatBofillAbiRefusal(stamp, ver);
}

void optim::setBofillRgsaddleLibrary(const char* path)
{
    bofillLibraryOverride() = path == nullptr ? std::string() : path;
}

int optim::bofillThroughLoadedRgsaddle(std::int64_t n, double* hessian,
                                       const double* step,
                                       const double* gradient_change)
{
    if (n < 1 || hessian == nullptr || step == nullptr ||
        gradient_change == nullptr)
        return 0;
    // The recorded path is the index-test choice. The Hessian update is
    // the linked symbol, present from ABI minor 3.
    (void)bofillLibraryOverride();
    rgsaddle_version_t ver{};
    const int stamp = rgsaddle_abi_stamp(&ver);
    if (stamp != RGSADDLE_OK || ver.major != RGSADDLE_ABI_MAJOR ||
        ver.minor < kHessianBofillAbiMinor) {
        bofillAbiRefusalSlot() = formatBofillAbiRefusal(stamp, ver);
        return -1;
    }
    bofillAbiRefusalSlot().clear();
    const int status =
        rgsaddle_hessian_bofill(n, step, gradient_change, hessian);
    return status == RGSADDLE_OK ? 1 : 0;
}

}  // namespace gpr
