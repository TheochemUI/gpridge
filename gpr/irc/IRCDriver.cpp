// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "IRCDriver.h"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "../neb/RgsaddleClient.h"
#include "../optimization/StencilIndex.h"

namespace gpr {
namespace irc {

namespace {

struct IrcSurface {
    const GradientFn* gradient = nullptr;
    int* evals = nullptr;
    Eigen::Index ndof = 0;
    bool capture = false;
    bool captured = false;
    Eigen::VectorXd position;
    Eigen::VectorXd gradient_value;
    double energy = 0.0;
    bool saw_last = false;
    Eigen::VectorXd last_position;
    Eigen::VectorXd last_gradient;
    double last_energy = 0.0;
};

extern "C" rgsaddle_status_t ircSurface(void* user,
                                        rgsaddle_surface_request_t* req)
{
    auto* surface = static_cast<IrcSurface*>(user);
    if (surface == nullptr || surface->gradient == nullptr || req == nullptr ||
        req->positions == nullptr || req->energies == nullptr ||
        req->gradients == nullptr || req->n_images != 1 ||
        req->n_atoms * 3 != surface->ndof) {
        return RGSADDLE_SHAPE;
    }
    try {
        Eigen::VectorXd position(surface->ndof);
        for (Eigen::Index i = 0; i < surface->ndof; ++i)
            position(i) = req->positions[i];
        const auto evaluated = (*surface->gradient)(position);
        if (evaluated.second.size() != surface->ndof) return RGSADDLE_SHAPE;
        req->energies[0] = evaluated.first;
        for (Eigen::Index i = 0; i < surface->ndof; ++i)
            req->gradients[i] = evaluated.second(i);
        if (surface->evals != nullptr) ++(*surface->evals);
        if (surface->capture) {
            // The first evaluation is the point the step started from.
            // A later evaluation can be the geometry the library accepts.
            if (!surface->captured) {
                surface->position = position;
                surface->gradient_value = evaluated.second;
                surface->energy = evaluated.first;
                surface->captured = true;
            }
            surface->last_position = std::move(position);
            surface->last_gradient = evaluated.second;
            surface->last_energy = evaluated.first;
            surface->saw_last = true;
        }
    } catch (...) {
        return RGSADDLE_SURFACE_FAILED;
    }
    return RGSADDLE_OK;
}

Eigen::VectorXd buildSqrtMasses(const Eigen::VectorXd& masses)
{
    const Eigen::Index n = masses.size();
    Eigen::VectorXd s(3 * n);
    for (Eigen::Index a = 0; a < n; ++a) {
        const double sm = std::sqrt(masses(a));
        for (int k = 0; k < 3; ++k)
            s(3 * a + k) = sm;
    }
    return s;
}

Eigen::MatrixXd hessianToMassWeighted(const Eigen::MatrixXd& h_plain,
                                      const Eigen::VectorXd& sqrt_masses)
{
    const Eigen::VectorXd inv_s = sqrt_masses.cwiseInverse();
    return inv_s.asDiagonal() * h_plain * inv_s.asDiagonal();
}

// rgsaddle makes the first Cartesian kick component above 1e-16
// positive, then Reverse negates that vector. Forward follows +mode,
// so a negative leading entry of that kick selects REVERSE. Pass
// kick * mode / ||sqrt(M) * mode||, which is the vector rgsaddle
// normalizes. sqrt(M) * mode crosses 1e-16 on a different coordinate
// when masses differ, and Forward and Reverse come out swapped.
int32_t rgsaddleDirection(bool along_positive_mode,
                          const Eigen::VectorXd& cartesian_kick)
{
    bool flipped = false;
    for (Eigen::Index i = 0; i < cartesian_kick.size(); ++i) {
        if (std::abs(cartesian_kick(i)) > 1e-16) {
            flipped = cartesian_kick(i) < 0.0;
            break;
        }
    }
    const bool library_reverse = (along_positive_mode == flipped);
    return library_reverse ? RGSADDLE_IRC_REVERSE : RGSADDLE_IRC_FORWARD;
}

rgsaddle_irc_config_t ircConfig(const IRCOptions& options, int32_t direction)
{
    // Stamp the header this driver was compiled against. load() accepts
    // any librgsaddle minor >= 71, so the runtime minor can be newer than
    // this struct. The library reads past direction only when this stamp
    // says those fields exist.
    rgsaddle_irc_config_t cfg{};
    cfg.version.major = RGSADDLE_ABI_MAJOR;
    cfg.version.minor = RGSADDLE_ABI_MINOR;
    cfg.dx = options.step_size;
    cfg.force_tol = options.conv_tol;
    cfg.force_gate = RGSADDLE_FORCE_MW_L2;
    cfg.max_inner = 2;
    cfg.kind = RGSADDLE_IRC_MOROKUMA;
    cfg.direction = direction;
    cfg.flags = options.method == IRCMethod::MorokumaExtended
                    ? RGSADDLE_IRC_ADAPTIVE
                    : 0;
    cfg.kick = options.initial_displacement;
    cfg.max_step = options.max_step;
    cfg.min_step = options.min_step;
    cfg.dr = options.hv_eps;
    cfg.krylov_dim = 0;
    cfg.eigen_kind = 0;
    return cfg;
}

uint64_t splitmix64(uint64_t& state)
{
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// The develop driver's Nystrom sketch: one Box-Muller normal per draw.
// sketch_seed 0 is 1, so an unset seed stays reproducible.
Eigen::VectorXd gaussianSketch(uint64_t sketch_seed, Eigen::Index ndof)
{
    uint64_t state = sketch_seed != 0 ? sketch_seed : 1ULL;
    const double pi = std::acos(-1.0);
    Eigen::VectorXd draw(ndof);
    for (Eigen::Index i = 0; i < ndof; ++i) {
        const uint64_t z1 = splitmix64(state);
        const double u1 =
            static_cast<double>(z1 & 0xFFFFFFFFULL) / 4294967296.0 + 1e-12;
        const uint64_t z2 = splitmix64(state);
        const double u2 = static_cast<double>(z2 >> 32) / 4294967296.0;
        draw(i) = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * pi * u2);
    }
    return draw;
}

void projectOut(Eigen::VectorXd& vector, const Eigen::MatrixXd& directions)
{
    if (directions.cols() == 0 || vector.size() != directions.rows()) return;
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(directions,
                                                Eigen::ComputeThinU);
    const auto& values = svd.singularValues();
    const double scale =
        values.size() > 0 ? values(0) : std::numeric_limits<double>::min();
    const double cut =
        1e-10 * std::max(scale, std::numeric_limits<double>::min());
    Eigen::Index rank = 0;
    for (Eigen::Index k = 0; k < values.size(); ++k)
        if (values(k) > cut) ++rank;
    if (rank == 0) return;
    const Eigen::MatrixXd span = svd.matrixU().leftCols(rank);
    vector -= span * (span.transpose() * vector);
}

// Cartesian seed whose mass-weighted image is the projected Gaussian.
// rgsaddle multiplies the Cartesian seed by M^{1/2} before Lanczos, which
// is the same weighting as the surface Hessian. This driver has no cell,
// so rotations are rigid once three atoms can define them.
Eigen::VectorXd surfaceLaunchSeed(uint64_t sketch_seed,
                                  const Eigen::VectorXd& positions,
                                  const Eigen::VectorXd& masses,
                                  const Eigen::VectorXd& sqrt_masses)
{
    Eigen::VectorXd weighted = gaussianSketch(sketch_seed, sqrt_masses.size())
                                   .cwiseProduct(sqrt_masses);
    Eigen::MatrixXd rigid =
        gpr::optim::massWeightedRigidMotions(positions, masses);
    if (masses.size() < 3) rigid.conservativeResize(rigid.rows(), 3);
    projectOut(weighted, rigid);
    const double floor = 64.0 * std::numeric_limits<double>::epsilon() *
                         std::max(1.0, static_cast<double>(weighted.size()));
    if (!(weighted.norm() > floor)) {
        const Eigen::MatrixXd vibrational =
            gpr::optim::vibrationalComplement(positions, masses);
        if (vibrational.cols() > 0) weighted = vibrational.col(0);
    }
    return weighted.cwiseQuotient(sqrt_masses);
}

// Rayleigh quotient of M^{-1/2} H M^{-1/2} along a Cartesian kick. The
// kick is parallel to the mode rgsaddle returned.
double massWeightedCurvature(const Eigen::VectorXd& saddle,
                             const Eigen::VectorXd& kick,
                             const Eigen::VectorXd& sqrt_masses, double eps,
                             const GradientFn& gradient)
{
    const double scale = kick.norm();
    if (!(scale > 0.0) || !kick.allFinite()) return 0.0;
    const Eigen::VectorXd dir = kick / scale;
    const auto plus = gradient(saddle + eps * dir);
    const auto minus = gradient(saddle - eps * dir);
    if (plus.second.size() != dir.size() || minus.second.size() != dir.size()) {
        throw std::invalid_argument(
            "IRCDriver::run: gradient length differs from the positions");
    }
    const double directional =
        dir.dot(plus.second - minus.second) / (2.0 * eps);
    const double mass_norm = dir.cwiseProduct(sqrt_masses).squaredNorm();
    if (!(mass_norm > 0.0)) return 0.0;
    return directional / mass_norm;
}

void requireRgsaddle(gpr::neb::RgsaddleClient& client)
{
    if (!client.load()) {
        throw std::runtime_error(
            "IRCDriver: rgsaddle is required and is not available (" +
            client.lastMessage() +
            "). IRC does not fall back to a local stepper.");
    }
    if (!client.hasIrc()) {
        throw std::runtime_error(
            "IRCDriver: the linked librgsaddle has no IRC entry points "
            "(rgsaddle_irc_create, rgsaddle_irc_step, "
            "rgsaddle_irc_set_direction). IRC does not fall back to a "
            "local stepper.");
    }
    if (!client.hasIrcControls()) {
        throw std::runtime_error(
            "IRCDriver: the linked librgsaddle has no "
            "rgsaddle_irc_set_lengths. IRC needs the carried rgsaddle "
            "controls (adaptive Morokuma length, a kick length, and the "
            "mass-weighted force gate). IRC does not fall back to a "
            "local stepper.");
    }
}

class IrcSessionGuard {
public:
    IrcSessionGuard(gpr::neb::RgsaddleClient& client,
                    gpr::neb::RgsaddleClient::Irc session)
        : client_(&client), session_(session)
    {
    }
    ~IrcSessionGuard()
    {
        if (client_ != nullptr) client_->ircFree(session_);
    }
    IrcSessionGuard(const IrcSessionGuard&) = delete;
    IrcSessionGuard& operator=(const IrcSessionGuard&) = delete;
    gpr::neb::RgsaddleClient::Irc get() const
    {
        return session_;
    }

private:
    gpr::neb::RgsaddleClient* client_;
    gpr::neb::RgsaddleClient::Irc session_;
};

}  // namespace

IRCDriver::IRCDriver(GradientFn gradient_fn, Eigen::VectorXd masses,
                     IRCOptions options)
    : gradient_fn_(std::move(gradient_fn)),
      masses_(std::move(masses)),
      options_(options)
{
    if (!gradient_fn_) {
        throw std::invalid_argument(
            "IRCDriver: gradient functor must not be null");
    }
    if (masses_.size() < 1) {
        throw std::invalid_argument(
            "IRCDriver: masses vector must have at least one atom");
    }
    for (Eigen::Index a = 0; a < masses_.size(); ++a) {
        if (!(masses_(a) > 0.0) || !std::isfinite(masses_(a))) {
            throw std::invalid_argument(
                "IRCDriver: each mass must be finite and positive");
        }
    }
    sqrt_masses_ = buildSqrtMasses(masses_);
}

IRCResult IRCDriver::run(const Eigen::VectorXd& saddle_positions,
                         const Eigen::MatrixXd& saddle_hessian)
{
    const Eigen::Index ndof = 3 * masses_.size();
    if (saddle_positions.size() != ndof) {
        throw std::invalid_argument(
            "IRCDriver::run: positions size mismatch with masses");
    }
    if (saddle_hessian.rows() != ndof || saddle_hessian.cols() != ndof) {
        throw std::invalid_argument(
            "IRCDriver::run: hessian shape mismatch with positions");
    }
    if (options_.method != IRCMethod::Morokuma &&
        options_.method != IRCMethod::MorokumaExtended) {
        throw std::invalid_argument("IRCDriver::run: unknown IRC method");
    }

    gpr::neb::RgsaddleClient client;
    requireRgsaddle(client);

    const bool want_forward = options_.direction == IRCDirection::Forward ||
                              options_.direction == IRCDirection::Both;
    const bool want_reverse = options_.direction == IRCDirection::Reverse ||
                              options_.direction == IRCDirection::Both;

    Eigen::VectorXd mode = Eigen::VectorXd::Zero(ndof);
    bool compensate_sign = false;
    if (options_.hessian_sketch_rank > 0) {
        if (options_.mode_to_follow != 1) {
            throw std::runtime_error(
                "IRCDriver::run: rgsaddle_irc_create_from_surface returns "
                "only the lowest mode");
        }
        if (!client.hasIrcFromSurface()) {
            throw std::runtime_error(
                "IRCDriver::run: the linked librgsaddle has no "
                "rgsaddle_irc_create_from_surface");
        }
    } else {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(
            hessianToMassWeighted(saddle_hessian, sqrt_masses_));
        if (es.info() != Eigen::Success) {
            throw std::runtime_error(
                "IRCDriver::run: eigendecomposition of saddle Hessian failed");
        }
        const int k = std::max(1, options_.mode_to_follow) - 1;
        if (k >= es.eigenvalues().size()) {
            throw std::invalid_argument(
                "IRCDriver::run: mode_to_follow exceeds available "
                "eigenmodes");
        }
        if (!(std::isfinite(es.eigenvalues()(k)) &&
              es.eigenvalues()(k) < 0.0)) {
            throw std::runtime_error(
                "IRCDriver::run: requested mode is not imaginary "
                "(eigenvalue >= 0); not a saddle along this coordinate");
        }
        const Eigen::VectorXd v_mw = es.eigenvectors().col(k);
        mode = v_mw.cwiseQuotient(sqrt_masses_);
        compensate_sign = true;
    }

    int evals = 0;
    IrcSurface surface;
    surface.gradient = &gradient_fn_;
    surface.evals = &evals;
    surface.ndof = ndof;

    auto direction_code = [&](bool forward) -> int32_t {
        if (!compensate_sign)
            return forward ? RGSADDLE_IRC_FORWARD : RGSADDLE_IRC_REVERSE;
        // initial_displacement <= 0 means dx, as in rgsaddle set_lengths.
        const double kick_length = options_.initial_displacement > 0.0
                                       ? options_.initial_displacement
                                       : options_.step_size;
        const double mw_norm = mode.cwiseProduct(sqrt_masses_).norm();
        Eigen::VectorXd cartesian_kick = Eigen::VectorXd::Zero(mode.size());
        if (mw_norm > 1e-16) cartesian_kick = mode * (kick_length / mw_norm);
        return rgsaddleDirection(forward, cartesian_kick);
    };

    const bool first_is_forward = want_forward || !want_reverse;
    const int32_t first_direction = direction_code(first_is_forward);
    const rgsaddle_irc_config_t cfg = ircConfig(options_, first_direction);
    gpr::neb::RgsaddleClient::Irc raw = nullptr;
    if (options_.hessian_sketch_rank > 0) {
        const Eigen::VectorXd seed = surfaceLaunchSeed(
            options_.sketch_seed, saddle_positions, masses_, sqrt_masses_);
        raw = client.ircCreateFromSurface(
            &cfg, static_cast<int64_t>(masses_.size()), saddle_positions.data(),
            masses_.data(), seed.data(), ircSurface, &surface);
    } else {
        raw = client.ircCreate(&cfg, static_cast<int64_t>(masses_.size()),
                               saddle_positions.data(), masses_.data(),
                               mode.data());
    }
    if (raw == nullptr) {
        throw std::runtime_error(
            options_.hessian_sketch_rank > 0
                ? "IRCDriver::run: rgsaddle_irc_create_from_surface returned "
                  "null"
                : "IRCDriver::run: rgsaddle_irc_create returned null");
    }
    IrcSessionGuard session(client, raw);
    const int lengths = client.ircSetLengths(
        session.get(), options_.initial_displacement, options_.max_step,
        options_.min_step,
        options_.method == IRCMethod::MorokumaExtended ? 1 : 0);
    if (lengths != RGSADDLE_OK) {
        throw std::runtime_error(
            "IRCDriver::run: rgsaddle_irc_set_lengths failed with status " +
            std::to_string(lengths));
    }
    if (options_.hessian_sketch_rank > 0) {
        // The kick displacement is parallel to the mode Lanczos returned.
        // Put the session back on the saddle before the branch is traced.
        surface.capture = true;
        surface.captured = false;
        surface.saw_last = false;
        rgsaddle_report_t launch{};
        const int stepped =
            client.ircStep(session.get(), ircSurface, &surface, &launch);
        if (stepped != RGSADDLE_OK) {
            throw std::runtime_error(
                "IRCDriver::run: rgsaddle_irc_step failed with status " +
                std::to_string(stepped));
        }
        if (!surface.captured) {
            throw std::runtime_error(
                "IRCDriver::run: rgsaddle_irc_step did not evaluate "
                "the surface");
        }
        const Eigen::VectorXd kick = surface.position - saddle_positions;
        const int restored =
            client.ircSetDirection(session.get(), first_direction);
        if (restored != RGSADDLE_OK) {
            throw std::runtime_error(
                "IRCDriver::run: rgsaddle_irc_set_direction failed "
                "with status " +
                std::to_string(restored));
        }
        const double eps =
            options_.hv_eps > 0.0 && std::isfinite(options_.hv_eps)
                ? options_.hv_eps
                : 1e-3;
        const double curvature = massWeightedCurvature(
            saddle_positions, kick, sqrt_masses_, eps, gradient_fn_);
        if (!(std::isfinite(curvature) && curvature < 0.0)) {
            throw std::runtime_error(
                "IRCDriver::run: requested mode is not imaginary "
                "(eigenvalue >= 0); not a saddle along this coordinate");
        }
    }

    auto trace = [&]() {
        IRCBranch branch;
        branch.path.reserve(
            static_cast<std::size_t>(std::max(options_.max_steps, 0)) + 1);
        const int evals_before = evals;
        IRCStep saddle_step;
        saddle_step.positions = saddle_positions;
        if (options_.record_energy) {
            const auto evaluated = gradient_fn_(saddle_positions);
            ++evals;
            if (evaluated.second.size() != ndof) {
                throw std::invalid_argument(
                    "IRCDriver::run: gradient length differs from the "
                    "positions");
            }
            saddle_step.energy = evaluated.first;
            saddle_step.gradient = evaluated.second;
            saddle_step.g_norm =
                evaluated.second.cwiseQuotient(sqrt_masses_).norm();
        }
        branch.path.push_back(std::move(saddle_step));

        Eigen::VectorXd previous = saddle_positions;
        double arc = 0.0;
        for (int step = 0; step < options_.max_steps; ++step) {
            surface.capture = true;
            surface.captured = false;
            surface.saw_last = false;
            rgsaddle_report_t report{};
            const int rc =
                client.ircStep(session.get(), ircSurface, &surface, &report);
            if (rc != RGSADDLE_OK) {
                throw std::runtime_error(
                    "IRCDriver::run: rgsaddle_irc_step failed with status " +
                    std::to_string(rc));
            }
            if (!surface.captured) {
                throw std::runtime_error(
                    "IRCDriver::run: rgsaddle_irc_step did not evaluate "
                    "the surface");
            }
            IRCStep sample;
            sample.positions = surface.position;
            sample.gradient = surface.gradient_value;
            sample.energy = surface.energy;
            sample.g_norm =
                surface.gradient_value.cwiseQuotient(sqrt_masses_).norm();
            arc +=
                (surface.position - previous).cwiseProduct(sqrt_masses_).norm();
            sample.cumulative_arc = arc;
            previous = surface.position;
            const bool small_gradient = sample.g_norm <= options_.conv_tol;
            branch.path.push_back(std::move(sample));
            // The kick keeps at_minimum false, so a small force on that
            // first sample is the saddle neighborhood. A later step that
            // is already inside tolerance returns at_minimum without
            // moving; that sample is the stop. The block below does not
            // append a point the session did not leave.
            const bool library_done =
                report.status == RGSADDLE_STATUS_CONVERGED;
            if (small_gradient && library_done) {
                branch.converged = true;
                break;
            }
            // status 1 describes the session position after the step, which
            // can be a later evaluation than the sample just stored. Stop
            // only when that accepted geometry is inside conv_tol.
            if (report.status == RGSADDLE_STATUS_CONVERGED) {
                Eigen::VectorXd accepted(ndof);
                if (client.ircPosition(session.get(), accepted.data()) !=
                    RGSADDLE_OK) {
                    throw std::runtime_error(
                        "IRCDriver::run: rgsaddle_irc_position failed");
                }
                if ((accepted - branch.path.back().positions).norm() > 1e-12) {
                    IRCStep arrived;
                    const bool last_is_accepted =
                        surface.saw_last &&
                        (surface.last_position - accepted).norm() <= 1e-12;
                    if (last_is_accepted) {
                        arrived.positions = surface.last_position;
                        arrived.gradient = surface.last_gradient;
                        arrived.energy = surface.last_energy;
                    } else {
                        const auto evaluated = gradient_fn_(accepted);
                        ++evals;
                        if (evaluated.second.size() != ndof) {
                            throw std::invalid_argument(
                                "IRCDriver::run: gradient length differs "
                                "from the positions");
                        }
                        arrived.positions = accepted;
                        arrived.energy = evaluated.first;
                        arrived.gradient = evaluated.second;
                    }
                    arrived.g_norm =
                        arrived.gradient.cwiseQuotient(sqrt_masses_).norm();
                    if (arrived.g_norm <= options_.conv_tol) {
                        arc += (arrived.positions - previous)
                                   .cwiseProduct(sqrt_masses_)
                                   .norm();
                        arrived.cumulative_arc = arc;
                        previous = arrived.positions;
                        branch.path.push_back(std::move(arrived));
                        branch.converged = true;
                        break;
                    }
                }
            }
        }
        branch.gradient_evals = evals - evals_before;
        branch.final_energy =
            branch.path.empty() ? 0.0 : branch.path.back().energy;
        return branch;
    };

    IRCResult out;
    if (want_forward) out.forward = trace();
    if (want_reverse) {
        if (want_forward) {
            const int rc =
                client.ircSetDirection(session.get(), direction_code(false));
            if (rc != RGSADDLE_OK) {
                throw std::runtime_error(
                    "IRCDriver::run: rgsaddle_irc_set_direction failed "
                    "with status " +
                    std::to_string(rc));
            }
        }
        out.reverse = trace();
    }
    return out;
}

}  // namespace irc
}  // namespace gpr
