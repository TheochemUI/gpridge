// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "LaplaceINLA.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "FactorizedLikelihood.h"
#include "ObservationLikelihood.h"
#include "gpr/linalg/BackendContext.h"
#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace gpr {

namespace {

// Rue et al. 2009 Sec 6.5 default radius in standardised space. For p = 2
// gives f0 = 2, which is what test_ccd_grid_moments_p2 validates.
double ruesDefaultF0(int p)
{
    return std::sqrt(static_cast<double>(p) + 2.0);
}

// The selected grid integrates z z^T to I. Each diagonal receives
// 2 * Delta * f0^2 from the axes and n_corners * Delta * f0^2 / p
// from the corners. An axial grid, including the one-dimensional rule
// without duplicate corners, therefore has Delta = 1 / (2 * f0^2).
double ruesDelta(int p, double f0, int n_corners)
{
    return 1.0 / (f0 * f0 * (2.0 + static_cast<double>(n_corners) / p));
}

}  // namespace

void LaplaceINLA::setTheta0(const Eigen::VectorXd& theta_star)
{
    theta_star_ = theta_star;
    fitted_ = false;
}

void LaplaceINLA::setHessian(const Eigen::MatrixXd& H)
{
    setHessian(H, Eigen::MatrixXd{});
}

void LaplaceINLA::setHessian(const Eigen::MatrixXd& H,
                             const Eigen::MatrixXd& parameter_directions)
{
    if (H.rows() <= 0 || H.rows() != H.cols()) {
        throw std::invalid_argument("LaplaceINLA::setHessian: H not square");
    }
    const bool constrained = parameter_directions.size() > 0;
    const Eigen::Index ambient_dimension =
        constrained ? parameter_directions.rows() : H.rows();
    if (theta_star_.size() != 0 && ambient_dimension != theta_star_.size()) {
        throw std::invalid_argument(
            "LaplaceINLA::setHessian: H dimension does not match theta*");
    }
    Eigen::MatrixXd dual_directions;
    if (constrained) {
        if (parameter_directions.cols() != H.rows() ||
            parameter_directions.rows() < parameter_directions.cols() ||
            !parameter_directions.allFinite()) {
            throw std::invalid_argument(
                "LaplaceINLA::setHessian: invalid parameter directions");
        }
        const Eigen::MatrixXd gram =
            parameter_directions.transpose() * parameter_directions;
        Eigen::LLT<Eigen::MatrixXd> factor(gram);
        if (factor.info() != Eigen::Success) {
            throw std::invalid_argument(
                "LaplaceINLA::setHessian: dependent parameter directions");
        }
        dual_directions =
            factor.solve(parameter_directions.transpose()).transpose();
    }
    if (!H.allFinite()) {
        throw std::runtime_error("LaplaceINLA::setHessian: H is not finite");
    }
    H_ = H;

    // Eigendecompose the observed information. The posterior precision used
    // for CCD must be proper even when weakly informed likelihood directions
    // have mixed curvature, but a spectrum with no positive direction carries
    // no local quadratic information to centre the approximation.
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(H_);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("LaplaceINLA::setHessian: eigensolver failed");
    }
    lambda_ = solver.eigenvalues();
    U_ = solver.eigenvectors();

    const double lambda_max = lambda_.maxCoeff();
    if (!lambda_.allFinite() || !(lambda_max > 0.0)) {
        throw std::runtime_error(
            "LaplaceINLA::setHessian: all eigenvalues of H are non-positive");
    }

    const double spectral_floor =
        std::max(std::numeric_limits<double>::epsilon() * lambda_max,
                 std::numeric_limits<double>::min());
    for (Eigen::Index i = 0; i < lambda_.size(); ++i) {
        if (!(lambda_(i) > spectral_floor)) {
            lambda_(i) = spectral_floor;
        }
    }

    // Precision-form regularization, applied ONLY when needed. Rue,
    // Martino, Chopin 2009; Martins, Simpson, Lindgren, Rue 2013
    // "Bayesian computing with INLA: new features" Section 3.4.
    //
    // Weakly informed hyperparameters can give flat or mixed observed
    // curvature. The eigenspace projection keeps positive observed
    // directions, lifts non-positive directions by a backward-error-scale
    // floor, and adds a Gaussian theta prior with precision
    // tau * lambda_max * I:
    //   Q_eff = U max(Lambda, eps * lambda_max I) U^T
    //           + tau * lambda_max I
    //   Lambda_eff(i) = max(Lambda(i), eps * lambda_max)
    //                   + tau * lambda_max
    // so the CCD grid has finite axes and the local precision remains
    // anchored to the observed spectral scale.
    //
    // Conditional application is critical: the bump shifts the
    // eigenvalues uniformly, which moves moments. On well-conditioned
    // H (cond < 1/kPrior) the bump is unnecessary and produces a
    // (1 + tau)-factor on the unit-Gaussian moment recovery test.
    // Skip when lambda_min/lambda_max >= kPrior so the no-flat-
    // direction case stays bit-identical to the un-regularized form.
    //
    constexpr double kPrior = 1e-2;
    const double prior_precision = kPrior * lambda_max;
    const double lambda_min = lambda_.minCoeff();
    const bool needs_regularization = (lambda_min < prior_precision);
    if (needs_regularization) {
        for (Eigen::Index i = 0; i < lambda_.size(); ++i) {
            lambda_(i) += prior_precision;
        }
    }

    // L_scale_ maps z-space to theta-space: theta = theta* + U
    // Lambda_eff^{-1/2} z. Lambda_eff = Lambda + tau * lambda_max * I is
    // well-conditioned by construction; cond(Lambda_eff) <= (lambda_max +
    // prior) / prior = 1 + 1/tau = ~100 here, so the CCD grid is bounded.
    L_scale_ = U_;
    for (Eigen::Index i = 0; i < lambda_.size(); ++i) {
        L_scale_.col(i) *= 1.0 / std::sqrt(lambda_(i));
    }
    if (constrained) {
        L_scale_ = (parameter_directions * L_scale_).eval();
        // Covariance lifts with J; its ambient precision lifts with the
        // transpose of J's left inverse, so quadratic forms agree on J beta.
        U_ = (dual_directions * U_).eval();
    }

    fitted_ = false;
}

void LaplaceINLA::buildGrid(double f0, bool include_corners)
{
    if (theta_star_.size() == 0) {
        throw std::runtime_error("LaplaceINLA::buildGrid: setTheta0 first");
    }
    if (H_.size() == 0) {
        throw std::runtime_error("LaplaceINLA::buildGrid: setHessian first");
    }
    const int p = static_cast<int>(L_scale_.cols());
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
    // Skipped when include_corners == false to bound the per-call BMA /
    // LAPLACE-CCD wall to the K = 1 + 2p axial subset.
    // Both rules preserve the Gaussian mean and covariance; the corner
    // points change the higher mixed moments of the quadrature.
    if (include_corners && p >= 2) {
        if (p >= 31) {
            throw std::invalid_argument(
                "LaplaceINLA::buildGrid: corner count is not representable");
        }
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
    for (const auto& z: z_k_) {
        theta_k_.emplace_back(theta_star_ + L_scale_ * z);
    }

    // Grid quadrature weights: Delta on every non-center, w_0 on center.
    const int n = static_cast<int>(z_k_.size());
    const int n_corners = n - 1 - 2 * p;
    const double delta = ruesDelta(p, f0, n_corners);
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
        const double marginal = -laplaceMarginalLogLik(K_XX, y, f_mode, *ol_);
        if (std::isnan(marginal)) {
            return std::numeric_limits<double>::infinity();
        }
        return marginal;
    }

    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K_XX);
    if (solver.info() != Eigen::Success) {
        return std::numeric_limits<double>::infinity();
    }
    const Eigen::VectorXd D = solver.eigenvalues();
    const EigenMatrix U = solver.eigenvectors();
    if (D.size() != K_XX.rows() || !D.allFinite() || !U.allFinite()) {
        return std::numeric_limits<double>::infinity();
    }

    FactorizedLikelihood fl;
    fl.setEigendecomposition(D, U, y);

    const double noise = std::exp(theta(theta.size() - 1));
    if (!std::isfinite(noise) || !(noise > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }

    // FactorizedLikelihood::evaluateGP and evaluateTP are negative log
    // marginal likelihoods (lower is better). phi is that NLML minus the
    // log prior, so the Rue weight exp(-(phi_k - phi* - quad)) is the
    // joint p(y|theta) p(theta) divided by the Laplace Gaussian. BMA stores
    // the same NLML and weights with exp(-NLML). Negating here would attach
    // the prior to the log likelihood and invert the likelihood ratio.
    if (lik_ == Likelihood::T_CLOSED_FORM) {
        return fl.evaluateTP(noise, tp_a_, tp_b_);
    }
    return fl.evaluateGP(noise);
}

void LaplaceINLA::fit(const Eigen::VectorXd& y, KernelBuilder kb,
                      LogPrior log_prior)
{
    if (theta_k_.empty()) {
        throw std::runtime_error("LaplaceINLA::fit: buildGrid first");
    }
    const int n = static_cast<int>(theta_k_.size());
    if (w_grid_.size() != n) {
        throw std::runtime_error("LaplaceINLA::fit: grid weights are stale");
    }
    const double phi_star =
        evaluateNLMLAtTheta(y, kb, theta_star_) - log_prior(theta_star_);
    if (!std::isfinite(phi_star)) {
        throw std::runtime_error(
            "LaplaceINLA::fit: mode evidence is not finite");
    }

    // Compute delta_phi_k in parallel: each grid point is an independent
    // NLML evaluation + log-prior call (same cost model as BMA's fit loop).
    std::vector<double> delta_phi(n);
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int k = 0; k < n; ++k) {
        const Eigen::VectorXd& theta_k = theta_k_[k];
        const Eigen::VectorXd d = theta_k - theta_star_;
        const double quad = 0.5 * d.dot(precisionMatrix() * d);
        const double phi_k =
            evaluateNLMLAtTheta(y, kb, theta_k) - log_prior(theta_k);
        delta_phi[k] = phi_k - phi_star - quad;
    }

    // rho_k := exp(-delta_phi_k). NaN and +inf evidence contribute no
    // weight. -inf evidence means the Laplace correction has collapsed.
    // Finite nodes are shifted by their minimum so the largest factor is 1.
    bool any_finite = false;
    double dmin = std::numeric_limits<double>::infinity();
    for (int k = 0; k < n; ++k) {
        const double delta = delta_phi[static_cast<std::size_t>(k)];
        if (std::isnan(delta) ||
            delta == std::numeric_limits<double>::infinity()) {
            continue;
        }
        if (!(delta > -std::numeric_limits<double>::infinity()) ||
            !std::isfinite(delta)) {
            throw std::runtime_error(
                "LaplaceINLA::fit: grid evidence is infinite");
        }
        any_finite = true;
        if (delta < dmin) dmin = delta;
    }
    if (!any_finite) {
        throw std::runtime_error(
            "LaplaceINLA::fit: all grid weights collapsed to 0");
    }
    Eigen::VectorXd rho(n);
    for (int k = 0; k < n; ++k) {
        const double delta = delta_phi[static_cast<std::size_t>(k)];
        if (!std::isfinite(delta)) {
            rho(k) = 0.0;
            continue;
        }
        rho(k) = std::exp(-(delta - dmin));
    }

    // Final posterior weights: w_k = w_k^grid * rho_k / Z.
    w_final_.resize(n);
    double Z = 0.0;
    for (int k = 0; k < n; ++k) {
        const double wk = w_grid_(k) * rho(k);
        if (!std::isfinite(wk)) {
            w_final_(k) = 0.0;
            continue;
        }
        w_final_(k) = wk;
        Z += wk;
    }
    if (!(Z > 0.0) || !std::isfinite(Z)) {
        throw std::runtime_error(
            "LaplaceINLA::fit: all grid weights collapsed to 0");
    }
    w_final_ /= Z;
    fitted_ = true;
}

INLAPrediction LaplaceINLA::predict(const Eigen::VectorXd& y,
                                    KernelBuilder kb) const
{
    linalg::BackendContext workspace;
    return predict(y, std::move(kb), workspace);
}

INLAPrediction LaplaceINLA::predict(const Eigen::VectorXd& y, KernelBuilder kb,
                                    linalg::BackendContext& workspace) const
{
    if (!fitted_) {
        throw std::runtime_error("LaplaceINLA::predict: fit first");
    }

    INLAPrediction out;
    out.n_grid_points = static_cast<int>(theta_k_.size());
    bool first = true;
    Eigen::VectorXd weighted_mean;
    Eigen::VectorXd weighted_sq;  // E[mu^2 + var] under the mixture
    // Dropping negligible components renormalises the mixture, so the law of
    // total variance below is applied to weights that no longer sum to one.
    // Track the retained mass and divide it back out.
    double retained_weight = 0.0;

    for (size_t k = 0; k < theta_k_.size(); ++k) {
        if (!std::isfinite(w_final_(k)) || std::abs(w_final_(k)) < 1e-15)
            continue;
        retained_weight += w_final_(k);
        const Eigen::VectorXd& theta_k = theta_k_[k];
        auto [K_XX, K_cross, k_diag] = kb(theta_k);
        // Contract: last element of theta is always log-noise (natural log).
        const double noise = std::exp(theta_k(theta_k.size() - 1));

        K_XX.diagonal().array() += noise;
        EigenMatrix L;
        if (!workspace.cholesky(K_XX, L)) {
            throw std::runtime_error(
                "LaplaceINLA::predict: covariance is not positive definite");
        }
        Eigen::VectorXd alpha =
            workspace.back_solve(L, workspace.forward_solve(L, y));
        Eigen::VectorXd mu = K_cross * alpha;
        EigenMatrix V = workspace.back_solve_mat(
            L, workspace.forward_solve_mat(L, K_cross.transpose()));
        Eigen::VectorXd var =
            k_diag -
            (K_cross.array() * V.transpose().array()).rowwise().sum().matrix();
        var = var.cwiseMax(0.0);

        if (first) {
            weighted_mean = w_final_(k) * mu;
            weighted_sq = w_final_(k) * (var + mu.array().square().matrix());
            first = false;
        } else {
            weighted_mean += w_final_(k) * mu;
            weighted_sq += w_final_(k) * (var + mu.array().square().matrix());
        }
    }

    if (first || !(retained_weight > 0.0)) {
        // Every component fell below the inclusion threshold, so there is no
        // posterior to report. Returning the default-constructed empty vectors
        // would look like a valid zero-length prediction.
        throw std::runtime_error(
            "LaplaceINLA::predict: every mixture component has negligible "
            "weight");
    }

    weighted_mean /= retained_weight;
    weighted_sq /= retained_weight;

    out.mean = weighted_mean;
    // Law of total variance: Var = E[var] + Var[mu] = weighted_sq - mean^2.
    out.variance = weighted_sq - weighted_mean.array().square().matrix();
    out.variance = out.variance.cwiseMax(0.0);
    return out;
}

}  // namespace gpr
