// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "IRCDriver.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gpr {
namespace irc {

namespace {

// Build the 3N x 1 vector of per-coord sqrt(m). plain[i] -> mw[i] = sqrt(m_a) *
// x_i.
Eigen::VectorXd buildSqrtMasses(const Eigen::VectorXd& masses)
{
    const Eigen::Index n = masses.size();
    Eigen::VectorXd s(3 * n);
    for (Eigen::Index a = 0; a < n; ++a) {
        const double sm = std::sqrt(std::max(masses(a), 1e-12));
        for (int k = 0; k < 3; ++k)
            s(3 * a + k) = sm;
    }
    return s;
}

Eigen::VectorXd toMassWeighted(const Eigen::VectorXd& x_plain,
                               const Eigen::VectorXd& sqrt_masses)
{
    return x_plain.cwiseProduct(sqrt_masses);
}

Eigen::VectorXd toPlain(const Eigen::VectorXd& x_mw,
                        const Eigen::VectorXd& sqrt_masses)
{
    return x_mw.cwiseQuotient(sqrt_masses);
}

Eigen::MatrixXd hessianToMassWeighted(const Eigen::MatrixXd& H_plain,
                                      const Eigen::VectorXd& sqrt_masses)
{
    // H_mw_ij = H_ij / (sqrt(m_i) sqrt(m_j)). Equivalent to
    // diag(1/sqrt(m)) * H * diag(1/sqrt(m)).
    const Eigen::VectorXd inv_s = sqrt_masses.cwiseInverse();
    return inv_s.asDiagonal() * H_plain * inv_s.asDiagonal();
}

// Powell-symmetric BFGS Hessian update (Bofill-style, symmetric and
// stable for negative-curvature regions of an IRC). Conventional
// secant BFGS can blow up near the saddle where y^T s changes sign;
// PSB stays symmetric and keeps the trace-of-Hessian behaviour
// reasonable. Used by the Extended branch.
void psbHessianUpdate(Eigen::MatrixXd& B, const Eigen::VectorXd& s,
                      const Eigen::VectorXd& y)
{
    const double s_dot_s = s.dot(s);
    if (s_dot_s < 1e-20) return;
    const Eigen::VectorXd Bs = B * s;
    const Eigen::VectorXd r = y - Bs;
    const double inv_ss = 1.0 / s_dot_s;
    const double rs = r.dot(s) * inv_ss * inv_ss;
    B += inv_ss * (r * s.transpose() + s * r.transpose());
    B -= rs * (s * s.transpose());
}

}  // namespace

IRCDriver::IRCDriver(GradientFn gradient_fn, Eigen::VectorXd masses,
                     IRCOptions options)
    : gradient_fn_(std::move(gradient_fn)),
      masses_(std::move(masses)),
      sqrt_masses_(buildSqrtMasses(masses_)),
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

    // Mass-weight the saddle position.
    const Eigen::VectorXd saddle_mw =
        toMassWeighted(saddle_positions, sqrt_masses_);

    // Mass-weighted Hessian source: caller-supplied 3N x 3N matrix, or
    // a low-rank Nystrom sketch built on the fly. The sketch needs k
    // Hessian-vector products instead of 3N FD gradient probes; for
    // typical small molecules this is no faster, but on systems with
    // 50+ atoms it saves an order of magnitude in seed cost.
    Eigen::MatrixXd hess_mw;
    if (options_.hessian_sketch_rank > 0) {
        const int k =
            std::min<int>(options_.hessian_sketch_rank, static_cast<int>(ndof));
        // splitmix64-seeded Gaussian sketch Omega (3N x k).
        Eigen::MatrixXd Omega(ndof, k);
        uint64_t s = options_.sketch_seed != 0 ? options_.sketch_seed : 1ULL;
        for (Eigen::Index i = 0; i < Omega.size(); ++i) {
            s += 0x9E3779B97F4A7C15ULL;
            uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            const double u1 = (z & 0xFFFFFFFFULL) / 4294967296.0 + 1e-12;
            s += 0x9E3779B97F4A7C15ULL;
            uint64_t z2 = s;
            z2 = (z2 ^ (z2 >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z2 = (z2 ^ (z2 >> 27)) * 0x94D049BB133111EBULL;
            z2 = z2 ^ (z2 >> 31);
            const double u2 = (z2 >> 32) / 4294967296.0;
            // Box-Muller for a deterministic Gaussian sketch.
            Omega(i / k, i % k) =
                std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
        }

        // Y = H_mw Omega via FD of the mass-weighted gradient. The MW
        // gradient at MW position x_mw is g_mw = g_plain(x_mw / sqrt(m))
        // / sqrt(m); the MW Hessian-vector product is
        // (g_mw(x_mw + eps v) - g_mw(x_mw - eps v)) / (2 eps).
        Eigen::MatrixXd Y(ndof, k);
        for (int j = 0; j < k; ++j) {
            const Eigen::VectorXd v_mw = Omega.col(j);
            const Eigen::VectorXd x_plus_plain =
                toPlain(saddle_mw + options_.hv_eps * v_mw, sqrt_masses_);
            const Eigen::VectorXd x_minus_plain =
                toPlain(saddle_mw - options_.hv_eps * v_mw, sqrt_masses_);
            const auto [_e_p, g_plus_plain] = gradient_fn_(x_plus_plain);
            const auto [_e_m, g_minus_plain] = gradient_fn_(x_minus_plain);
            (void)_e_p;
            (void)_e_m;
            const Eigen::VectorXd g_plus_mw =
                g_plus_plain.cwiseQuotient(sqrt_masses_);
            const Eigen::VectorXd g_minus_mw =
                g_minus_plain.cwiseQuotient(sqrt_masses_);
            Y.col(j) = (g_plus_mw - g_minus_mw) / (2.0 * options_.hv_eps);
        }
        // Nystrom: H_approx = Y (Omega^T Y)^{-1} Y^T.
        const Eigen::MatrixXd Mid = Omega.transpose() * Y;
        const Eigen::MatrixXd Mid_sym = 0.5 * (Mid + Mid.transpose());
        Eigen::LDLT<Eigen::MatrixXd> ldlt(Mid_sym);
        if (ldlt.info() != Eigen::Success) {
            throw std::runtime_error(
                "IRCDriver::run: Nystrom mid-matrix factorisation failed");
        }
        const Eigen::MatrixXd MidInvYt = ldlt.solve(Y.transpose());
        hess_mw = Y * MidInvYt;
        hess_mw = (0.5 * (hess_mw + hess_mw.transpose())).eval();
    } else {
        hess_mw = hessianToMassWeighted(saddle_hessian, sqrt_masses_);
    }

    // Eigendecompose the mass-weighted Hessian; pick the
    // mode_to_follow-th most-negative eigenvalue as the IRC direction.
    // (eOn / ORCA convention: 1-indexed, smallest first.)
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(hess_mw);
    if (es.info() != Eigen::Success) {
        throw std::runtime_error(
            "IRCDriver::run: eigendecomposition of saddle Hessian failed");
    }
    const auto& evals = es.eigenvalues();
    const auto& evecs = es.eigenvectors();

    const int k = std::max(1, options_.mode_to_follow) - 1;
    if (k >= evals.size()) {
        throw std::invalid_argument(
            "IRCDriver::run: mode_to_follow exceeds available eigenmodes");
    }
    if (evals(k) >= 0.0) {
        throw std::runtime_error(
            "IRCDriver::run: requested mode is not imaginary "
            "(eigenvalue >= 0); not a saddle along this coordinate");
    }
    const Eigen::VectorXd v_mw = evecs.col(k);  // unit-norm

    IRCResult out;
    if (options_.direction == IRCDirection::Forward ||
        options_.direction == IRCDirection::Both) {
        out.forward = trace_branch(
            saddle_mw, +options_.initial_displacement * v_mw, hess_mw);
    }
    if (options_.direction == IRCDirection::Reverse ||
        options_.direction == IRCDirection::Both) {
        out.reverse = trace_branch(
            saddle_mw, -options_.initial_displacement * v_mw, hess_mw);
    }
    return out;
}

IRCBranch IRCDriver::trace_branch(const Eigen::VectorXd& start_positions_mw,
                                  const Eigen::VectorXd& initial_step_mw,
                                  Eigen::MatrixXd hessian_mw)
{
    IRCBranch branch;
    branch.path.reserve(static_cast<std::size_t>(options_.max_steps) + 2);

    // Path[0] = saddle itself.
    {
        IRCStep first;
        first.positions = toPlain(start_positions_mw, sqrt_masses_);
        first.cumulative_arc = 0.0;
        if (options_.record_energy) {
            const auto [e, g] = gradient_fn_(first.positions);
            ++branch.gradient_evals;
            first.energy = e;
            first.gradient = g;
            first.g_norm =
                toMassWeighted(g, sqrt_masses_.cwiseInverse()).norm();
        }
        branch.path.push_back(std::move(first));
    }

    Eigen::VectorXd x_mw = start_positions_mw + initial_step_mw;
    double cumulative_arc = initial_step_mw.norm();
    double h = options_.step_size;
    double prev_energy = std::numeric_limits<double>::quiet_NaN();

    for (int step = 0; step < options_.max_steps; ++step) {
        // Gradient at the current MW position (in plain Cartesian).
        const Eigen::VectorXd x_plain = toPlain(x_mw, sqrt_masses_);
        const auto [e_k, g_plain_k] = gradient_fn_(x_plain);
        ++branch.gradient_evals;
        // gradient in mass-weighted coords: g_mw = g_plain / sqrt(m)
        const Eigen::VectorXd g_mw_k = g_plain_k.cwiseQuotient(sqrt_masses_);
        const double g_norm_mw = g_mw_k.norm();

        IRCStep s_record;
        s_record.positions = x_plain;
        s_record.gradient = g_plain_k;
        s_record.energy = e_k;
        s_record.g_norm = g_norm_mw;
        s_record.cumulative_arc = cumulative_arc;
        branch.path.push_back(s_record);

        if (g_norm_mw <= options_.conv_tol) {
            branch.converged = true;
            break;
        }

        // Morokuma predictor: half-step downhill in mass-weighted
        // gradient direction.
        const Eigen::VectorXd dir_pred = -g_mw_k / g_norm_mw;
        const Eigen::VectorXd x_pred_mw = x_mw + h * dir_pred;
        const Eigen::VectorXd x_pred_plain = toPlain(x_pred_mw, sqrt_masses_);
        const auto [e_pred, g_plain_pred] = gradient_fn_(x_pred_plain);
        ++branch.gradient_evals;
        const Eigen::VectorXd g_mw_pred =
            g_plain_pred.cwiseQuotient(sqrt_masses_);

        // Corrector: full step along averaged gradient direction.
        const Eigen::VectorXd g_avg = 0.5 * (g_mw_k + g_mw_pred);
        const double g_avg_norm = g_avg.norm();
        if (g_avg_norm < 1e-12) {
            branch.converged = true;
            break;
        }
        const Eigen::VectorXd dx_mw = -h * g_avg / g_avg_norm;
        const Eigen::VectorXd x_next_mw = x_mw + dx_mw;

        cumulative_arc += dx_mw.norm();

        // Extended branch: adapt h from the linear-model trust ratio
        //   rho = (e_k - e_pred) / (|g_mw| h).
        // dir_pred is the unit downhill direction, so
        //   pred_reduction = -g_mw.dot(dir_pred) * h = |g_mw| * h
        // is strictly positive whenever the gradient is nonzero.
        // Both numerator and denominator are energy *reductions*
        // (positive when the predictor drops the energy). rho ~ 1
        // means the linear model holds; grow above 0.75, shrink
        // below 0.25. A sign-inverted guard on pred_reduction < 0
        // never fires and leaves Extended identical to fixed-h
        // Morokuma.
        if (options_.method == IRCMethod::MorokumaExtended) {
            const double pred_reduction = -g_mw_k.dot(dir_pred) * h;
            const double actual_reduction = e_k - e_pred;
            if (pred_reduction > 0.0) {
                const double ratio = actual_reduction / pred_reduction;
                if (ratio > 0.75) {
                    h = std::min(options_.max_step, 1.2 * h);
                } else if (ratio < 0.25) {
                    h = std::max(options_.min_step, 0.5 * h);
                }
            }

            // Update BFGS-like Hessian via PSB if the step was big
            // enough to carry useful curvature info.
            const Eigen::VectorXd y_mw = g_mw_pred - g_mw_k;
            const Eigen::VectorXd s_mw = x_pred_mw - x_mw;
            if (s_mw.squaredNorm() > 1e-12) {
                psbHessianUpdate(hessian_mw, s_mw, y_mw);
            }
        }

        x_mw = x_next_mw;
        prev_energy = e_k;
        (void)prev_energy;
    }

    branch.final_energy = branch.path.empty() ? 0.0 : branch.path.back().energy;
    return branch;
}

}  // namespace irc
}  // namespace gpr
