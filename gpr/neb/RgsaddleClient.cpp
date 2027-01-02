// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "RgsaddleClient.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../auxiliary/CorderoRadii.h"
#include "../potentials/ActiveGP.h"
#include "RgsaddleSurface.h"
#include "gpr/NativeAbi.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/optimization/SecantHessian.h"

namespace gpr {
namespace {

struct SaddleLibrary {
    int status;
    native_abi::Stamp<neb::RgsaddleClient> version;

    bool covers(std::uint32_t minor) const noexcept
    {
        return status == RGSADDLE_OK &&
               version.covers({RGSADDLE_ABI_MAJOR, minor});
    }
};

const SaddleLibrary& linkedSaddle()
{
    static const SaddleLibrary library = [] {
        rgsaddle_version_t version{};
        const int status = rgsaddle_abi_stamp(&version);
        return SaddleLibrary{status, {version.major, version.minor}};
    }();
    return library;
}

// The Bofill kernel predates the band and path APIs.
constexpr std::uint32_t kHessianBofillAbiMinor = 3;

}  // namespace

namespace geometry {

double covalentRadiusOr(int number, double fallback) noexcept
{
    // Fill once at first use. Pair loops reuse the library's table.
    static const auto radii = [] {
        std::array<double, 97> values{};
        if (linkedSaddle().covers(neb::RgsaddleClient::kMinimumAbiMinor)) {
            for (std::size_t z = 1; z < values.size(); ++z) {
                if (rgsaddle_covalent_radius(static_cast<int>(z), &values[z]) !=
                    RGSADDLE_OK)
                    values[z] = 0.0;
            }
        }
        return values;
    }();
    if (number < 1 || static_cast<std::size_t>(number) >= radii.size())
        return fallback;
    const double r = radii[static_cast<std::size_t>(number)];
    return r > 0.0 ? r : fallback;
}

double atomicMassOr(int number, double fallback) noexcept
{
    double mass = 0.0;
    return linkedSaddle().covers(neb::RgsaddleClient::kMinimumAbiMinor) &&
                   rgsaddle_atomic_mass(number, &mass) == RGSADDLE_OK
               ? mass
               : fallback;
}

}  // namespace geometry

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
    const auto& library = linkedSaddle();
    if (library.status != RGSADDLE_OK) {
        message_ = "rgsaddle_abi_stamp failed";
        return false;
    }
    if (!library.covers(kMinimumAbiMinor)) {
        message_ = "rgsaddle requires ABI major " +
                   std::to_string(RGSADDLE_ABI_MAJOR) + " and minor " +
                   std::to_string(kMinimumAbiMinor) + " or later";
        return false;
    }
    major_ = library.version.major;
    minor_ = library.version.minor;
    message_.clear();
    return true;
}

Coord RgsaddleClient::seedPath(const Eigen::VectorXd& initial,
                               const Eigen::VectorXd& final_state,
                               int n_intermediate, int n_atoms,
                               const PathSeed& seed,
                               std::span<const char> moving_atoms,
                               const std::array<double, 9>* cell)
{
    if (!hasPathSeeds())
        throw std::runtime_error("rgsaddle path seed: " + lastMessage());
    if (n_intermediate < 1 ||
        n_intermediate > std::numeric_limits<int>::max() - 2)
        throw std::invalid_argument("invalid rgsaddle path image count");
    if (n_atoms <= 0 || initial.size() != 3LL * n_atoms ||
        final_state.size() != initial.size() || !initial.allFinite() ||
        !final_state.allFinite())
        throw std::invalid_argument(
            "rgsaddle path seed requires finite xyz endpoints for n_atoms");

    const Eigen::Index n_images = n_intermediate + 2;
    const Eigen::Index dof = initial.size();
    if (dof > std::numeric_limits<Eigen::Index>::max() / n_images /
                  static_cast<Eigen::Index>(sizeof(double)))
        throw std::invalid_argument("rgsaddle path size overflows");

    // rgsaddle marks held atoms. The band marks moving atoms.
    std::vector<uint8_t> mask;
    if (!moving_atoms.empty()) {
        if (moving_atoms.size() != static_cast<std::size_t>(n_atoms))
            throw std::invalid_argument(
                "rgsaddle path seed: moving_atoms size does not match n_atoms");
        mask.reserve(moving_atoms.size());
        for (char moves: moving_atoms)
            mask.push_back(moves ? 0 : 1);
    }
    const auto* held = mask.empty() ? nullptr : mask.data();
    const auto* lattice = cell ? cell->data() : nullptr;
    Coord path(n_images, dof);
    const int status =
        seed.kind == PathSeed::Kind::Idpp
            ? idppFixedPath(n_images, n_atoms, initial.data(),
                            final_state.data(), lattice, held, seed.max_iter,
                            seed.force_tol, seed.step_size, path.data())
            : sidppAlternatingPath(
                  seed.kind == PathSeed::Kind::SidppInverseDistance, n_images,
                  n_atoms, initial.data(), final_state.data(), lattice, held,
                  seed.alpha, seed.relax_steps, seed.max_iter, seed.force_tol,
                  seed.step_size, seed.spring, path.data());
    if (status != RGSADDLE_OK)
        throw std::runtime_error("rgsaddle path seed failed with status " +
                                 std::to_string(status));
    if (!path.allFinite())
        throw std::runtime_error("rgsaddle returned a nonfinite path");
    return path;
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

int RgsaddleClient::topologyConfigDefault(rgsaddle_topology_config_t* out) const
{
    return rgsaddle_topology_config_default(out);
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

RgsaddleClient::SellaSaddle RgsaddleClient::sellaSaddleCreateAutoInternal(
    const rgsaddle_sella_saddle_config_t* cfg, int64_t n_atoms,
    const double* position, const double* masses, const uint8_t* elements,
    const double* cell, const rgsaddle_topology_config_t* topology)
{
    if (cfg == nullptr || elements == nullptr) return nullptr;
    auto* session = rgsaddle_sella_saddle_create_auto_internal(
        cfg, n_atoms, position, masses, elements, cell, topology);
    if (session != nullptr) order_one_kind_ = 1;
    return session;
}

RgsaddleClient::SellaSaddle RgsaddleClient::sellaSaddleCreateAutoInternalFrozen(
    const rgsaddle_sella_saddle_config_t* cfg, int64_t n_atoms,
    const double* position, const double* masses, const uint8_t* elements,
    const double* cell, const uint8_t* fixed,
    const rgsaddle_topology_config_t* topology)
{
    if (cfg == nullptr || elements == nullptr) return nullptr;
    auto* session = rgsaddle_sella_saddle_create_auto_internal_frozen(
        cfg, n_atoms, position, masses, elements, cell, fixed, topology);
    if (session != nullptr) order_one_kind_ = 1;
    return session;
}

int RgsaddleClient::sellaSaddleSetHvp(SellaSaddle sess,
                                      rgsaddle_minmode_hvp_fn hvp, void* user,
                                      int64_t n_dof)
{
    if (sess == nullptr) return RGSADDLE_NULL_SESSION;
    return rgsaddle_sella_saddle_set_hvp(sess, hvp, user, n_dof);
}

int RgsaddleClient::sellaSaddleSeedMode(SellaSaddle sess, const double* mode,
                                        double curvature)
{
    if (sess == nullptr) return RGSADDLE_NULL_SESSION;
    return rgsaddle_sella_saddle_seed_mode(sess, mode, curvature);
}

int RgsaddleClient::sellaSaddleSetRestricted(SellaSaddle sess,
                                             int32_t restricted)
{
    if (sess == nullptr) return RGSADDLE_NULL_SESSION;
    return rgsaddle_sella_saddle_set_restricted(sess, restricted);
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

int RgsaddleClient::saddleCheckDefault(rgsaddle_saddle_check_t* out) const
{
    return rgsaddle_saddle_check_default(out);
}

int RgsaddleClient::saddleIndexWithModes(
    const rgsaddle_saddle_check_t* check, int64_t n_atoms,
    const double* position, const double* gradient, const double* mode,
    const uint8_t* fixed, rgsaddle_surface_fn surface, void* user,
    rgsaddle_minmode_hvp_fn hvp, void* hvp_user, rgsaddle_saddle_index_t* out,
    double* curvatures, int64_t capacity, double* modes,
    int64_t mode_capacity) const
{
    return rgsaddle_saddle_index_with_modes(
        check, n_atoms, position, gradient, mode, fixed, surface, user, hvp,
        hvp_user, out, curvatures, capacity, modes, mode_capacity);
}

int RgsaddleClient::saddleIndexWithModesBatched(
    const rgsaddle_saddle_check_t* check, int64_t n_atoms,
    const double* position, const double* gradient, const double* mode,
    const uint8_t* fixed, rgsaddle_surface_fn surface, void* user,
    rgsaddle_minmode_hvp_batch_fn hvp_batch, void* hvp_user,
    rgsaddle_saddle_index_t* out, double* curvatures, int64_t capacity,
    double* modes, int64_t mode_capacity) const
{
    return rgsaddle_saddle_index_with_modes_batched(
        check, n_atoms, position, gradient, mode, fixed, surface, user,
        hvp_batch, hvp_user, out, curvatures, capacity, modes, mode_capacity);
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
    auto* ctx = static_cast<ActiveGpRgsaddleUser*>(user);
    if (!ctx || !ctx->gp || !ctx->atomic_nrs) return RGSADDLE_NULL_SESSION;
    // Each acquisition may affect the next image. Preserve the request order.
    return detail::evaluateSurface(req, [&](const auto& positions,
                                            Observation& batch) {
        batch.E.resize(1, positions.rows());
        batch.G.resize(positions.rows(), positions.cols());
        for (Eigen::Index i = 0; i < positions.rows(); ++i) {
            double variance = 0.0;
            if (ctx->gp->force(req->n_atoms, positions.row(i).data(),
                               ctx->atomic_nrs, batch.G.row(i).data(),
                               &batch.E(0, i), &variance, ctx->box) != 0)
                return RGSADDLE_SURFACE_FAILED;
            if (!std::isfinite(batch.E(0, i)) || !batch.G.row(i).allFinite())
                return RGSADDLE_NON_FINITE;
        }
        batch.G *= -1;
        return RGSADDLE_OK;
    });
}

rgsaddle_status_t gprRgsaddleSurface(void* user,
                                     rgsaddle_surface_request_t* req)
{
    auto* ctx = static_cast<GprRgsaddleUser*>(user);
    if (!ctx || !ctx->gp) return RGSADDLE_NULL_SESSION;
    return detail::evaluateSurface(
        req, [&](const auto& positions, Observation& batch) {
            batch.R = positions;
            ctx->gp->calculatePotentialDispatched(batch);
            return RGSADDLE_OK;
        });
}

int gprRgsaddleHvp(void* user, int64_t n_dof, const double* position,
                   const double* vector, double* action)
{
    auto* ctx = static_cast<GprRgsaddleUser*>(user);
    if (!ctx || !ctx->gp || n_dof < 1 || position == nullptr ||
        vector == nullptr || action == nullptr)
        return RGSADDLE_INVALID_PARAMETER;
    try {
        const auto dof = static_cast<Eigen::Index>(n_dof);
        Coord at_pos(1, dof);
        Eigen::Map<const Eigen::RowVectorXd> pos_map(position, dof);
        Eigen::Map<const Eigen::VectorXd> dir_map(vector, dof);
        if (!pos_map.allFinite() || !dir_map.allFinite())
            return RGSADDLE_NON_FINITE;
        at_pos.row(0) = pos_map;
        Eigen::VectorXd hv;
        if (!ctx->gp->calculateMeanHessianVectorDispatched(
                at_pos, Eigen::VectorXd(dir_map), hv))
            return RGSADDLE_SURFACE_FAILED;
        if (hv.size() != dof || !hv.allFinite()) return RGSADDLE_NON_FINITE;
        Eigen::Map<Eigen::VectorXd>(action, dof) = hv;
        return RGSADDLE_OK;
    } catch (...) {
        return RGSADDLE_SURFACE_FAILED;
    }
}

int gprRgsaddleHvpBatch(void* user, int64_t n_dirs, int64_t n_dof,
                        const double* position, const double* directions,
                        double* actions)
{
    auto* ctx = static_cast<GprRgsaddleUser*>(user);
    if (!ctx || !ctx->gp || n_dirs < 0 || n_dof < 1 || position == nullptr)
        return RGSADDLE_INVALID_PARAMETER;
    if (n_dirs == 0) return RGSADDLE_OK;
    if (directions == nullptr || actions == nullptr)
        return RGSADDLE_INVALID_PARAMETER;
    try {
        const auto dof = static_cast<Eigen::Index>(n_dof);
        Eigen::Map<const Eigen::RowVectorXd> pos_map(position, dof);
        if (!pos_map.allFinite()) return RGSADDLE_NON_FINITE;
        Coord at_pos(1, dof);
        at_pos.row(0) = pos_map;
        Eigen::VectorXd hv;
        for (int64_t k = 0; k < n_dirs; ++k) {
            Eigen::Map<const Eigen::VectorXd> dir_map(directions + k * n_dof,
                                                      dof);
            if (!dir_map.allFinite()) return RGSADDLE_NON_FINITE;
            if (!ctx->gp->calculateMeanHessianVectorDispatched(
                    at_pos, Eigen::VectorXd(dir_map), hv))
                return RGSADDLE_SURFACE_FAILED;
            if (hv.size() != dof || !hv.allFinite()) return RGSADDLE_NON_FINITE;
            Eigen::Map<Eigen::VectorXd>(actions + k * n_dof, dof) = hv;
        }
        return RGSADDLE_OK;
    } catch (...) {
        return RGSADDLE_SURFACE_FAILED;
    }
}

}  // namespace neb

std::string optim::bofillRgsaddleAbiRefusal()
{
    const auto& [stamp, ver] = linkedSaddle();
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

void optim::setBofillRgsaddleLibrary(const char*) { }

int optim::bofillThroughLoadedRgsaddle(std::int64_t n, double* hessian,
                                       const double* step,
                                       const double* gradient_change)
{
    if (n < 1 || hessian == nullptr || step == nullptr ||
        gradient_change == nullptr)
        return 0;
    if (!linkedSaddle().covers(kHessianBofillAbiMinor)) return -1;
    const int status =
        rgsaddle_hessian_bofill(n, step, gradient_change, hessian);
    return status == RGSADDLE_OK ? 1 : 0;
}

}  // namespace gpr
