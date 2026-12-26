// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "IRCDriver.h"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <rgsaddle/session.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include "../linalg/SafeMath.h"
#include "../neb/RgsaddleClient.h"
#include "../neb/RgsaddleSurface.h"
#include "../numerics/SplitMix64.h"
#include "../optimization/StencilIndex.h"

namespace gpr {
namespace irc {

namespace {

struct IrcSurface {
    const GradientFn& gradient;
    Eigen::Index ndof;
    int evals = 0;
    bool capture = false;
    std::optional<IRCStep> first;
    std::optional<IRCStep> last;

    rgsaddle_status_t sample(IRCStep& step)
    {
        if (step.positions.size() != ndof) return RGSADDLE_SHAPE;
        if (!step.positions.allFinite()) return RGSADDLE_NON_FINITE;
        ++evals;
        auto result = gradient(step.positions);
        if (result.second.size() != ndof) return RGSADDLE_SHAPE;
        if (!std::isfinite(result.first) || !result.second.allFinite())
            return RGSADDLE_NON_FINITE;
        step.energy = result.first;
        step.gradient = std::move(result.second);
        return RGSADDLE_OK;
    }

    IRCStep evaluate(Eigen::VectorXd position)
    {
        IRCStep step;
        step.positions = std::move(position);
        const auto status = sample(step);
        if (status == RGSADDLE_SHAPE)
            throw std::invalid_argument(
                "IRCDriver::run: gradient length differs from the positions");
        rgsaddle::check(status);
        return step;
    }
};

extern "C" rgsaddle_status_t ircSurface(void* user,
                                        rgsaddle_surface_request_t* req)
{
    auto* surface = static_cast<IrcSurface*>(user);
    if (!surface || !req || req->n_images != 1 || surface->ndof % 3 ||
        req->n_atoms != surface->ndof / 3)
        return RGSADDLE_SHAPE;
    return neb::detail::evaluateSurface(
        req, [&](const auto& positions, Observation& batch) {
            IRCStep step;
            step.positions = positions.row(0).transpose();
            const auto status = surface->sample(step);
            if (status != RGSADDLE_OK) return status;
            batch.E.setConstant(1, 1, step.energy);
            batch.G = step.gradient.transpose();
            // The first evaluation is the start of the step. A corrector
            // can accept a later evaluation on the same call.
            if (surface->capture) {
                auto& target = surface->first ? surface->last : surface->first;
                target.emplace(std::move(step));
            }
            return RGSADDLE_OK;
        });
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
    auto cfg = rgsaddle::irc_config();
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
    return cfg;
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
    numerics::SplitMix64 generator(sketch_seed == 0 ? 1 : sketch_seed);
    Eigen::VectorXd weighted(sqrt_masses.size());
    numerics::fillSketchNormal(generator, weighted);
    weighted.array() *= sqrt_masses.array();
    Eigen::MatrixXd rigid =
        gpr::optim::massWeightedRigidMotions(positions, masses);
    if (masses.size() < 3) rigid.conservativeResize(rigid.rows(), 3);
    projectOut(weighted, rigid);
    const double floor = 64.0 * std::numeric_limits<double>::epsilon() *
                         std::max(1.0, static_cast<double>(weighted.size()));
    if (!(safemath::blueNorm2(weighted) > floor)) {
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
                             IrcSurface& surface)
{
    const double scale = safemath::blueNorm2(kick);
    if (!(scale > 0.0) || !kick.allFinite()) return 0.0;
    const Eigen::VectorXd dir = kick / scale;
    const auto plus = surface.evaluate(saddle + eps * dir);
    const auto minus = surface.evaluate(saddle - eps * dir);
    const double directional =
        safemath::dot2(dir, plus.gradient - minus.gradient) / (2.0 * eps);
    const double mass_norm = dir.cwiseProduct(sqrt_masses).squaredNorm();
    if (!(mass_norm > 0.0)) return 0.0;
    return directional / mass_norm;
}

void requireRgsaddle(gpr::neb::RgsaddleClient& client)
{
    if (!client.loaded()) {
        throw std::runtime_error(
            "IRCDriver: rgsaddle is required and is not available (" +
            client.lastMessage() +
            "). IRC does not fall back to a local stepper.");
    }
}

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

    if (!saddle_positions.allFinite() ||
        (options_.hessian_sketch_rank <= 0 && !saddle_hessian.allFinite()))
        throw std::invalid_argument("IRCDriver::run: non-finite saddle data");
    if (options_.max_steps < 0 || options_.mode_to_follow < 1)
        throw std::invalid_argument(
            "IRCDriver::run: invalid step count or mode");
    gpr::neb::RgsaddleClient client;
    requireRgsaddle(client);

    const bool want_forward = options_.direction == IRCDirection::Forward ||
                              options_.direction == IRCDirection::Both;
    const bool want_reverse = options_.direction == IRCDirection::Reverse ||
                              options_.direction == IRCDirection::Both;

    if (!want_forward && !want_reverse)
        throw std::invalid_argument("IRCDriver::run: unknown IRC direction");

    Eigen::VectorXd mode = Eigen::VectorXd::Zero(ndof);
    bool compensate_sign = false;
    if (options_.hessian_sketch_rank > 0) {
        if (options_.mode_to_follow != 1) {
            throw std::runtime_error(
                "IRCDriver::run: rgsaddle_irc_create_from_surface returns "
                "only the lowest mode");
        }
    } else {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(
            hessianToMassWeighted(saddle_hessian, sqrt_masses_));
        if (es.info() != Eigen::Success) {
            throw std::runtime_error(
                "IRCDriver::run: eigendecomposition of saddle Hessian failed");
        }
        const int k = options_.mode_to_follow - 1;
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

    IrcSurface surface{gradient_fn_, ndof, 0, false, {}, {}};

    auto direction_code = [&](bool forward) -> int32_t {
        if (!compensate_sign)
            return forward ? RGSADDLE_IRC_FORWARD : RGSADDLE_IRC_REVERSE;
        // initial_displacement <= 0 means dx, as in rgsaddle set_lengths.
        const double kick_length = options_.initial_displacement > 0.0
                                       ? options_.initial_displacement
                                       : options_.step_size;
        const double mw_norm =
            safemath::blueNorm2(mode.cwiseProduct(sqrt_masses_));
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
    std::unique_ptr<RgsaddleIrc, decltype(&rgsaddle_irc_free)> session(
        raw, &rgsaddle_irc_free);
    rgsaddle::check(client.ircSetLengths(
        session.get(), cfg.kick, cfg.max_step, cfg.min_step,
        options_.method == IRCMethod::MorokumaExtended ? 1 : 0));
    auto takeStep = [&] {
        surface.capture = true;
        surface.first.reset();
        surface.last.reset();
        rgsaddle_report_t report{};
        rgsaddle::check(
            client.ircStep(session.get(), ircSurface, &surface, &report));
        if (!surface.first)
            throw std::runtime_error(
                "IRCDriver::run: rgsaddle_irc_step did not evaluate the "
                "surface");
        return report;
    };
    if (options_.hessian_sketch_rank > 0) {
        // Recover the Lanczos mode from the kick and reset before tracing.
        takeStep();
        const Eigen::VectorXd kick =
            surface.first->positions - saddle_positions;
        rgsaddle::check(client.ircSetDirection(session.get(), first_direction));
        const double eps =
            options_.hv_eps > 0.0 && std::isfinite(options_.hv_eps)
                ? options_.hv_eps
                : 1e-3;
        const double curvature = massWeightedCurvature(
            saddle_positions, kick, sqrt_masses_, eps, surface);
        if (!(std::isfinite(curvature) && curvature < 0.0)) {
            throw std::runtime_error(
                "IRCDriver::run: requested mode is not imaginary "
                "(eigenvalue >= 0); not a saddle along this coordinate");
        }
    }

    auto trace = [&]() {
        IRCBranch branch;
        branch.path.reserve(static_cast<std::size_t>(options_.max_steps) + 1);
        const auto forceNorm = [&](const IRCStep& sample) {
            return safemath::blueNorm2(
                sample.gradient.cwiseQuotient(sqrt_masses_));
        };
        IRCStep saddle;
        if (options_.record_energy) {
            saddle = surface.evaluate(saddle_positions);
            saddle.g_norm = forceNorm(saddle);
        } else {
            saddle.positions = saddle_positions;
        }
        branch.path.push_back(std::move(saddle));

        auto append = [&](IRCStep&& sample) {
            const auto& previous = branch.path.back();
            sample.cumulative_arc =
                previous.cumulative_arc +
                safemath::blueNorm2((sample.positions - previous.positions)
                                        .cwiseProduct(sqrt_masses_));
            sample.g_norm = forceNorm(sample);
            branch.path.push_back(std::move(sample));
        };
        for (int step = 0; step < options_.max_steps; ++step) {
            const auto report = takeStep();
            append(std::move(*surface.first));
            // A small force on the kick alone does not signal a minimum.
            if (report.status != RGSADDLE_STATUS_CONVERGED) continue;
            if (branch.path.back().g_norm <= options_.conv_tol) {
                branch.converged = true;
                break;
            }

            // A corrector can converge after the first evaluation. Use its
            // final sample only if it is at the accepted position.
            Eigen::VectorXd accepted(ndof);
            rgsaddle::check(client.ircPosition(session.get(), accepted.data()));
            auto atAccepted = [&](const IRCStep& sample) {
                return safemath::blueNorm2(sample.positions - accepted) <=
                       1e-12;
            };
            if (atAccepted(branch.path.back())) continue;
            auto arrived = surface.last && atAccepted(*surface.last)
                               ? std::move(*surface.last)
                               : surface.evaluate(std::move(accepted));
            if (forceNorm(arrived) <= options_.conv_tol) {
                append(std::move(arrived));
                branch.converged = true;
                break;
            }
        }
        // The first requested branch pays for the shared Lanczos launch
        // and its curvature check. Each subsequent call starts at zero.
        branch.gradient_evals = std::exchange(surface.evals, 0);
        branch.final_energy = branch.path.back().energy;
        return branch;
    };

    IRCResult out;
    if (want_forward) out.forward = trace();
    if (want_reverse) {
        if (want_forward)
            rgsaddle::check(
                client.ircSetDirection(session.get(), direction_code(false)));
        out.reverse = trace();
    }
    return out;
}

}  // namespace irc
}  // namespace gpr
