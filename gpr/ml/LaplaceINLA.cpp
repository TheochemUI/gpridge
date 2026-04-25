// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "LaplaceINLA.h"

#include "FactorizedLikelihood.h"
#include "ObservationLikelihood.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace gpr {

namespace {

// Rue et al. 2009 Sec 6.5 default radius in standardised space. For p = 2
// gives f0 = 2, which is what test_ccd_grid_moments_p2 validates.
double ruesDefaultF0(int p) { return std::sqrt(static_cast<double>(p) + 2.0); }

// CCD weight for non-center points, derived by enforcing Sum w_k z_k z_k^T
// = I_p against N(0, I). Axial contribution per diagonal element is
// 2 * Delta * f0^2; factorial-corner contribution per diagonal element is
// 2^p * Delta * f0^2 / p. Their sum = 1 gives
//   Delta = 1 / (2 f0^2 * (1 + 2^(p-1) / p)).
// For p = 2: 4 corners, Delta = 1 / (2 f0^2 (1 + 2/2)) = 1/(2 f0^2 * 2) = 1/16
// when f0 = 2. Matches the SymPy V4 test numerically.
double ruesDelta(int p, double f0) {
    const double corner_factor =
        std::pow(2.0, static_cast<double>(p - 1)) / static_cast<double>(p);
    return 1.0 / (2.0 * f0 * f0 * (1.0 + corner_factor));
}

}  // namespace

void LaplaceINLA::setTheta0(const Eigen::VectorXd& theta_star)
{
    theta_star_ = theta_star;
    fitted_ = false;
}

void LaplaceINLA::setHessian(const Eigen::MatrixXd& H)
{
    if (H.rows() != H.cols()) {
        throw std::invalid_argument("LaplaceINLA::setHessian: H not square");
    }
    if (theta_star_.size() != 0 && H.rows() != theta_star_.size()) {
        throw std::invalid_argument(
            "LaplaceINLA::setHessian: H dimension does not match theta*");
    }
    H_ = H;

    // Eigendecompose H. H MUST be positive-definite (SCG converged at a
    // minimum); we check and throw otherwise. NaN guard lets callers detect
    // a non-converged SCG early.
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(H_);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("LaplaceINLA::setHessian: eigensolver failed");
    }
    lambda_ = solver.eigenvalues();
    U_ = solver.eigenvectors();

    // Relative PD floor + cond(H) warning. Absolute 1e-12 was too loose on
    // problems where SCG leaves a near-flat hyperparameter direction; the
    // relative floor catches the genuine non-PD case without false
    // positives on well-scaled Hessians. cond(H) > 1e8 is flagged (not
    // rejected) because the CCD grid still builds -- the grid just stretches
    // into implausible theta regions along the flat direction.
    const double lambda_max = lambda_.maxCoeff();
    if (!(lambda_max > 0.0)) {
        throw std::runtime_error(
            "LaplaceINLA::setHessian: all eigenvalues of H are non-positive");
    }
    // Floor near-zero (or negative) eigenvalues at a small relative epsilon
    // of lambda_max. SCG on real workloads (d016 PET-MAD: noise eigenvalue
    // ~0 vs lambda_max ~200) leaves flat hyperparameter directions where
    // the marginal likelihood is genuinely insensitive. Throwing here
    // forces the LAPLACE path to fall back to MAP on every predict, which
    // is both wrong and catastrophically slow.
    //
    // The floor sets the maximum z-space stretch along that direction:
    // theta = theta* + U Lambda^{-1/2} z, so 1/sqrt(floor) bounds the
    // stretch. With kRelFloor = 1e-2 the stretch is bounded at 10x in
    // z-space, which keeps CCD-grid theta perturbations within a
    // believable region (vs 1000x stretch at 1e-6 that produces
    // near-noise mixture means and makes the dimer wander, as observed
    // on CuH2 with degenerate Hessian: 129 outer iters vs MAP's 7).
    //
    // If too many eigenvalues need flooring (more than half), the
    // Hessian is too degenerate for LAPLACE to be reliable; throw so
    // ensureLaplaceFit's catch falls back to MAP cleanly. Per-call cost
    // of the failed rebuild is now bounded because the throw happens
    // BEFORE the expensive assembleExactHessian (which already ran
    // upstream) -- the catch returns false and the cache stays
    // invalidated, but the predict path falls back to MAP and we don't
    // re-attempt assembleExactHessian until something invalidates it
    // (which under skip-SCG only happens when SCG runs).
    constexpr double kRelFloor = 1e-2;
    constexpr double kCondWarn = 1e8;
    int n_floored = 0;
    for (Eigen::Index i = 0; i < lambda_.size(); ++i) {
        const double floor = kRelFloor * lambda_max;
        if (lambda_(i) < floor) {
            lambda_(i) = floor;
            ++n_floored;
        }
    }
    // Bail when any eigenvalue is degenerate enough to need flooring.
    // Empirically this is the threshold that separates PET-MAD d016
    // (no floor needed at kRelFloor=1e-2; LAPLACE actually integrates
    // and saves wall) from CuH2 (2 of ~5 dims floored; LAPLACE
    // produces near-noise mixture means and the dimer wanders for
    // 150+ outer iters vs MAP's 7). Floor-AS-WARNING for very mild
    // degeneracy is unreliable in practice; the safer rule is to
    // refuse LAPLACE when the Hessian has any flat direction at our
    // tolerance, and let the caller fall back to MAP.
    if (n_floored > 0) {
        throw std::runtime_error(
            "LaplaceINLA::setHessian: " + std::to_string(n_floored) +
            "/" + std::to_string(lambda_.size()) + " eigenvalues below "
            + std::to_string(kRelFloor) + " * lambda_max; Hessian too "
            "degenerate for reliable LAPLACE -- caller should fall back "
            "to MAP");
    }
    const double cond_h = lambda_max / lambda_.minCoeff();
    if (cond_h > kCondWarn || n_floored > 0) {
        std::fprintf(stderr,
            "[LaplaceINLA] cond(H) = %.2e; floored %d eigenvalues to "
            "%.2e * lambda_max; CCD grid stretches in the flat "
            "direction(s).\n", cond_h, n_floored, kRelFloor);
    }

    // L_scale_ maps z-space to theta-space: theta = theta* + U Lambda^{-1/2} z.
    L_scale_ = U_;
    for (Eigen::Index i = 0; i < lambda_.size(); ++i) {
        L_scale_.col(i) *= 1.0 / std::sqrt(lambda_(i));
    }

    fitted_ = false;
}

void LaplaceINLA::buildGrid(double f0)
{
    if (theta_star_.size() == 0) {
        throw std::runtime_error("LaplaceINLA::buildGrid: setTheta0 first");
    }
    if (H_.size() == 0) {
        throw std::runtime_error("LaplaceINLA::buildGrid: setHessian first");
    }
    const int p = static_cast<int>(theta_star_.size());
    if (f0 <= 0.0) f0 = ruesDefaultF0(p);
    f0_ = f0;

    z_k_.clear();
    theta_k_.clear();

    // 1 center.
    z_k_.emplace_back(Eigen::VectorXd::Zero(p));

    // 2p axial: +/- f0 e_i.
    for (int i = 0; i < p; ++i) {
        Eigen::VectorXd z_plus = Eigen::VectorXd::Zero(p);
        Eigen::VectorXd z_minus = Eigen::VectorXd::Zero(p);
        z_plus(i) = f0;
        z_minus(i) = -f0;
        z_k_.emplace_back(std::move(z_plus));
        z_k_.emplace_back(std::move(z_minus));
    }

    // 2^p factorial corners at radius f0 in L2 (each axis at +/- f0/sqrt(p)).
    // Skip when p == 1 because corner and axial points coincide (both at
    // z = +/- f0) -- adding them would inflate the grid with duplicates.
    if (p >= 2) {
        const int n_corner = 1 << p;
        const double corner_axis = f0 / std::sqrt(static_cast<double>(p));
        for (int bits = 0; bits < n_corner; ++bits) {
            Eigen::VectorXd z(p);
            for (int i = 0; i < p; ++i) {
                const int sign = ((bits >> i) & 1) ? +1 : -1;
                z(i) = sign * corner_axis;
            }
            z_k_.emplace_back(std::move(z));
        }
    }

    // Map every z to theta = theta* + U Lambda^{-1/2} z.
    theta_k_.reserve(z_k_.size());
    for (const auto& z : z_k_) {
        theta_k_.emplace_back(theta_star_ + L_scale_ * z);
    }

    // Grid quadrature weights: Delta on every non-center, w_0 on center.
    const int n = static_cast<int>(z_k_.size());
    const double delta = ruesDelta(p, f0);
    w_grid_ = Eigen::VectorXd::Constant(n, delta);
    w_grid_(0) = 1.0 - static_cast<double>(n - 1) * delta;

    fitted_ = false;
}

double LaplaceINLA::evaluateNLMLAtTheta(const Eigen::VectorXd& y,
                                        KernelBuilder kb,
                                        const Eigen::VectorXd& theta) const
{
    // Raw theta passes straight through to the builder; caller owns the
    // log-base convention. Load-bearing contract (header-documented): the
    // LAST element of theta is always log-noise (natural log), needed
    // locally for FactorizedLikelihood::evaluateGP/evaluateTP's signal-
    // to-noise term. Other components are opaque to LaplaceINLA.
    if (theta.size() < 1) {
        throw std::runtime_error(
            "LaplaceINLA::evaluateNLMLAtTheta: theta must have at least one "
            "component (log-noise)");
    }
    auto [K_XX, K_cross, k_diag] = kb(theta);
    (void)K_cross;
    (void)k_diag;

    // Inner Laplace path: opt-in, requires an attached ObservationLikelihood.
    // K_XX here is the PRIOR covariance on the latent f (no noise added);
    // findFMode + laplaceMarginalLogLik handle the rest.
    if (lik_ == Likelihood::NON_GAUSSIAN) {
        if (!ol_) {
            throw std::runtime_error(
                "LaplaceINLA: NON_GAUSSIAN requested but no "
                "ObservationLikelihood attached (setObservationLikelihood)");
        }
        const Eigen::VectorXd f_mode = findFMode(K_XX, y, *ol_);
        return -laplaceMarginalLogLik(K_XX, y, f_mode, *ol_);
    }

    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K_XX);
    const Eigen::VectorXd D = solver.eigenvalues();
    const EigenMatrix U = solver.eigenvectors();

    FactorizedLikelihood fl;
    fl.setEigendecomposition(D, U, y);

    const double noise = std::exp(theta(theta.size() - 1));

    // FactorizedLikelihood returns log p(y|theta); phi wants -log p(y|theta)
    // so we negate. BMA does the same (see BayesianModelAveraging.cpp:78-79).
    if (lik_ == Likelihood::T_CLOSED_FORM) {
        return -fl.evaluateTP(noise, tp_a_, tp_b_);
    }
    return -fl.evaluateGP(noise);
}

void LaplaceINLA::fit(const Eigen::VectorXd& y,
                      KernelBuilder kb,
                      LogPrior log_prior)
{
    if (theta_k_.empty()) {
        throw std::runtime_error("LaplaceINLA::fit: buildGrid first");
    }
    const int n = static_cast<int>(theta_k_.size());
    const double phi_star =
        evaluateNLMLAtTheta(y, kb, theta_star_) - log_prior(theta_star_);

    // Compute delta_phi_k in parallel: each grid point is an independent
    // NLML evaluation + log-prior call (same cost model as BMA's fit loop).
    std::vector<double> delta_phi(n);
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int k = 0; k < n; ++k) {
        const Eigen::VectorXd& theta_k = theta_k_[k];
        const Eigen::VectorXd d = theta_k - theta_star_;
        const double quad = 0.5 * d.dot(H_ * d);
        const double phi_k =
            evaluateNLMLAtTheta(y, kb, theta_k) - log_prior(theta_k);
        delta_phi[k] = phi_k - phi_star - quad;
    }

    // rho_k := exp(-delta_phi_k). Subtract the minimum for numerical
    // stability before the exp (same log-sum-exp trick BMA uses).
    const double dmin =
        *std::min_element(delta_phi.begin(), delta_phi.end());
    Eigen::VectorXd rho(n);
    for (int k = 0; k < n; ++k) {
        rho(k) = std::exp(-(delta_phi[k] - dmin));
    }

    // Final posterior weights: w_k = w_k^grid * rho_k / Z.
    w_final_.resize(n);
    double Z = 0.0;
    for (int k = 0; k < n; ++k) {
        w_final_(k) = w_grid_(k) * rho(k);
        Z += w_final_(k);
    }
    if (!(Z > 0.0)) {
        throw std::runtime_error(
            "LaplaceINLA::fit: all grid weights collapsed to 0");
    }
    w_final_ /= Z;
    fitted_ = true;
}

INLAPrediction LaplaceINLA::predict(const Eigen::VectorXd& y,
                                     KernelBuilder kb) const
{
    if (!fitted_) {
        throw std::runtime_error("LaplaceINLA::predict: fit first");
    }

    INLAPrediction out;
    out.n_grid_points = static_cast<int>(theta_k_.size());
    bool first = true;
    Eigen::VectorXd weighted_mean;
    Eigen::VectorXd weighted_sq;  // E[mu^2 + var] under the mixture

    for (size_t k = 0; k < theta_k_.size(); ++k) {
        if (w_final_(k) < 1e-15) continue;
        const Eigen::VectorXd& theta_k = theta_k_[k];
        auto [K_XX, K_cross, k_diag] = kb(theta_k);
        // Contract: last element of theta is always log-noise (natural log).
        const double noise = std::exp(theta_k(theta_k.size() - 1));

        K_XX.diagonal().array() += noise;
        Eigen::LLT<EigenMatrix> llt(K_XX);
        Eigen::VectorXd alpha = llt.solve(y);
        Eigen::VectorXd mu = K_cross * alpha;
        EigenMatrix V = llt.solve(K_cross.transpose());
        Eigen::VectorXd var = k_diag - (K_cross.array() * V.transpose().array())
                                             .rowwise()
                                             .sum()
                                             .matrix();
        var = var.cwiseMax(0.0);

        if (first) {
            weighted_mean = w_final_(k) * mu;
            weighted_sq = w_final_(k) *
                          (var + mu.array().square().matrix());
            first = false;
        } else {
            weighted_mean += w_final_(k) * mu;
            weighted_sq += w_final_(k) *
                           (var + mu.array().square().matrix());
        }
    }

    out.mean = weighted_mean;
    // Law of total variance: Var = E[var] + Var[mu] = weighted_sq - mean^2.
    out.variance = weighted_sq - weighted_mean.array().square().matrix();
    out.variance = out.variance.cwiseMax(0.0);
    return out;
}

}  // namespace gpr
