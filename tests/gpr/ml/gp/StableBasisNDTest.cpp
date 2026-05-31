// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// C++ validation of the gradient-enhanced, d-dimensional HS-SVD stable basis
// StableBasisND: mirrors scripts/hssvd_gradient_prototype.py. cond(K_full) of
// the direct gradient-enhanced kernel [[K_EE,K_Eg],[K_gE,K_gg]] collapses to
// O(1) under the stable basis, while the interpolant reproduces a smooth
// target's energy AND gradient off-node. Standalone (no gtest).

#include "gpr/ml/gp/StableBasis.h"

#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {
constexpr double EPS = 0.5;  // per-dim shape (flat -> ill-conditioned direct K)
constexpr double ALPHA = 1.0;
constexpr int DIM = 2;

// Smooth test energy f(x) and its gradient on points X (M x DIM).
void target(const Eigen::MatrixXd& X, Eigen::VectorXd& f, Eigen::MatrixXd& g)
{
    const Eigen::Index m = X.rows();
    f.resize(m);
    g.resize(m, DIM);
    for (Eigen::Index i = 0; i < m; ++i) {
        const double x1 = X(i, 0), x2 = X(i, 1);
        const double env = std::exp(-0.1 * (x1 * x1 + x2 * x2));
        f(i) = std::sin(2.0 * x1) * env + 0.5 * std::cos(x2);
        g(i, 0) = 2.0 * std::cos(2.0 * x1) * env +
                  std::sin(2.0 * x1) * env * (-0.2 * x1);
        g(i, 1) = std::sin(2.0 * x1) * env * (-0.2 * x2) - 0.5 * std::sin(x2);
    }
}

// Dense gradient-enhanced kernel K_full = [[K_EE,K_Eg],[K_gE,K_gg]] (closed
// form) for the conditioning headline / reference.
Eigen::MatrixXd directKernelFull(const Eigen::MatrixXd& X)
{
    const int n = static_cast<int>(X.rows());
    const int nobs = n * (1 + DIM);
    Eigen::MatrixXd K(nobs, nobs);
    auto block = [&](int i, int k) {
        const Eigen::RowVectorXd d = X.row(i) - X.row(k);
        const double kij = std::exp(-EPS * EPS * d.squaredNorm());
        K(i, k) = kij;  // EE
        for (int b = 0; b < DIM; ++b) {
            K(i, n + k * DIM + b) = 2.0 * EPS * EPS * d(b) * kij;       // Eg
            K(n + i * DIM + b, k) = -2.0 * EPS * EPS * d(b) * kij;      // gE
        }
        for (int a = 0; a < DIM; ++a)
            for (int b = 0; b < DIM; ++b)
                K(n + i * DIM + a, n + k * DIM + b) =
                    (2.0 * EPS * EPS * (a == b ? 1.0 : 0.0) -
                     4.0 * EPS * EPS * EPS * EPS * d(a) * d(b)) * kij;  // gg
    };
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) block(i, k);
    return K;
}

// Cross-covariance k*(x*, obs) for ENERGY prediction: energy-energy K(x*,x_k)
// and energy-grad d/dz_b K(x*,x_k), blocked [E | per-point grad] like y.
Eigen::MatrixXd kstarEnergy(const Eigen::MatrixXd& Xstar,
                            const Eigen::MatrixXd& X)
{
    const int ns = static_cast<int>(Xstar.rows());
    const int n = static_cast<int>(X.rows());
    Eigen::MatrixXd Ks(ns, n * (1 + DIM));
    for (int i = 0; i < ns; ++i)
        for (int k = 0; k < n; ++k) {
            const Eigen::RowVectorXd d = Xstar.row(i) - X.row(k);
            const double kij = std::exp(-EPS * EPS * d.squaredNorm());
            Ks(i, k) = kij;
            for (int b = 0; b < DIM; ++b)
                Ks(i, n + k * DIM + b) = 2.0 * EPS * EPS * d(b) * kij;
        }
    return Ks;
}

Eigen::MatrixXd jitteredGrid(int side, double lo, double hi, double jitter,
                             std::mt19937& rng)
{
    std::uniform_real_distribution<double> jd(-jitter, jitter);
    Eigen::MatrixXd X(side * side, DIM);
    int row = 0;
    for (int a = 0; a < side; ++a)
        for (int c = 0; c < side; ++c) {
            X(row, 0) = lo + (hi - lo) * a / (side - 1) + jd(rng);
            X(row, 1) = lo + (hi - lo) * c / (side - 1) + jd(rng);
            ++row;
        }
    return X;
}

// Production-regime kernel match. The benign EPS=0.5 / O(1)-data case above
// hides a failure mode: production descriptors are OFFSET inverse distances with
// a SMALL per-feature std, so the kernel length scale l_k = std(q_k) is small
// and eps_k = 1/(sqrt(2) l_k) is LARGE. Feeding the raw, un-centered q with that
// large eps places the data many eps-lengths from the Hermite-Mercer origin, so
// the graded-degree truncation under-resolves the series and A A^T no longer
// equals the SE kernel. The kernel value exp(-0.5 sum((q-q')/l)^2) is invariant
// under standardizing q~ = (q - mean)/l with the UNIT shape eps~ = 1/sqrt(2),
// which restores the convergent regime. factorizeStableBasisFromTraining must
// standardize for exactly this reason; this test pins the property.
bool productionRegimeKernelMatch()
{
    const int d = 3, n = 10;
    std::mt19937 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    const double mu[3] = {0.62, 0.48, 0.35};  // inverse-distance-like offsets
    const double sd[3] = {0.15, 0.10, 0.22};  // small spreads -> large eps
    Eigen::MatrixXd Q(n, d);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < d; ++k) Q(i, k) = mu[k] + sd[k] * nd(rng);

    Eigen::VectorXd l(d), mean(d);
    for (int k = 0; k < d; ++k) {
        mean(k) = Q.col(k).mean();
        l(k) = std::sqrt((Q.col(k).array() - mean(k)).square().sum() / n);
    }
    const double magn = 1.7;  // overall_scale (magnSigma2)
    // Production SexpatCF convention (SexpatCF.cpp: two_inv_l2 = 2/l^2 inside
    // exp(-0.5 dist_sq)) -> K = magn * prod_k exp(-(1/l_k^2) (q_k - q'_k)^2);
    // the shape is eps_k = 1/l_k (NOT 1/(sqrt(2) l_k)).
    Eigen::MatrixXd Kref(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < d; ++k) {
                const double dk = (Q(i, k) - Q(j, k)) / l(k);
                s += dk * dk;  // (Delta q / l)^2, no 0.5: eps = 1/l
            }
            Kref(i, j) = magn * std::exp(-s);
        }

    std::vector<Eigen::MatrixXd> jac(n, Eigen::MatrixXd::Identity(d, d));
    auto eeRelErr = [&](const gpr::StableBasisND& sb) {
        const Eigen::MatrixXd Kee =
            sb.reconstructKernel(false).topLeftCorner(n, n);
        return (Kee - Kref).norm() / (Kref.norm() + 1e-300);
    };

    // Raw (current production descriptors): eps = 1/l, un-centered Q.
    Eigen::VectorXd eps_raw(d);
    for (int k = 0; k < d; ++k) eps_raw(k) = 1.0 / l(k);
    gpr::StableBasisND raw;
    raw.factorizeGPCartesian(Q, eps_raw, ALPHA, magn, /*max_degree=*/24, jac);
    const double raw_err = eeRelErr(raw);

    // Standardized (the fix): q~ = (q-mean)/l, unit shape eps~ = 1.
    Eigen::MatrixXd Qs(n, d);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < d; ++k) Qs(i, k) = (Q(i, k) - mean(k)) / l(k);
    const Eigen::VectorXd eps_unit = Eigen::VectorXd::Constant(d, 1.0);
    gpr::StableBasisND norm;
    norm.factorizeGPCartesian(Qs, eps_unit, ALPHA, magn, /*max_degree=*/24, jac);
    const double std_err = eeRelErr(norm);

    std::printf("--- production-regime EE kernel match (d=%d n=%d) ---\n", d, n);
    std::printf("raw  eps=1/l, uncentered         : EE relErr = %.3e\n", raw_err);
    std::printf("std  centered + unit eps         : EE relErr = %.3e\n", std_err);
    // The standardized path MUST reproduce the analytic SE kernel; the raw path
    // demonstrates the under-resolved regime the fix avoids. The bound is the
    // graded-degree-24 Hermite-Mercer convergence floor for this spread (~1e-7;
    // tighter real-descriptor spreads reach ~1e-10), still six orders below the
    // raw path's mismatch so it fails for ANY wrong kernel shape/descriptor.
    return std_err < 1e-6 && raw_err > 1e-3;
}

// Randomized range finder (HMT) must reproduce the deterministic BDCSVD factor:
// same training kernel K = Psi diag(Sr^2) Psi^T and same noisy-GP alpha =
// (K+sigma2 I)^{-1} y, to the truncation tolerance, WITHOUT forming A A^T. Uses
// the gradient-enhanced production design (factorizeGPCartesian) at a sketch
// size above the numerical rank.
bool randomizedMatchesDeterministic()
{
    const int d = 3, n = 24;  // nobs = n*(1+d) = 96, as in the cachegrind A/B
    std::mt19937 rng(11);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd X(n, d);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < d; ++k) X(i, k) = nd(rng);  // standardized inputs
    const std::vector<Eigen::MatrixXd> jac(
        n, Eigen::MatrixXd::Identity(d, d));
    const Eigen::VectorXd eps = Eigen::VectorXd::Constant(d, 1.0);
    const double magn = 1.7;
    Eigen::VectorXd y(n * (1 + d));
    for (Eigen::Index i = 0; i < y.size(); ++i) y(i) = nd(rng);
    const double sigma2 = 1e-7;

    gpr::StableBasisND det;
    det.factorizeGPCartesian(X, eps, 1.0, magn, 24, jac, true, 1e-13,
                             /*sketch_size=*/0);
    gpr::StableBasisND rnd;
    rnd.factorizeGPCartesian(X, eps, 1.0, magn, 24, jac, true, 1e-13,
                             /*sketch_size=*/64, /*n_power_iter=*/2);

    const Eigen::MatrixXd Kd = det.reconstructKernel(false);
    const Eigen::MatrixXd Kr = rnd.reconstructKernel(false);
    const double kerr = (Kr - Kd).norm() / (Kd.norm() + 1e-300);
    const Eigen::VectorXd ad = det.solveNoisy(y, sigma2);
    const Eigen::VectorXd ar = rnd.solveNoisy(y, sigma2);
    const double aerr = (ar - ad).cwiseAbs().maxCoeff() / (ad.norm() + 1e-300);
    const double condr = rnd.conditionNumber();

    std::printf("--- randomized vs deterministic (HMT range finder) ---\n");
    std::printf("rank det=%d rand=%d  cond(Psi_rand)=%.6f\n", det.rank(),
                rnd.rank(), condr);
    std::printf("relErr(K_rand,K_det)=%.3e  relErr(alpha)=%.3e\n", kerr, aerr);
    // Same kernel + same posterior weights, and the sketched basis is still
    // O(1)-conditioned (the whole point -- no Gram squaring).
    return kerr < 1e-8 && aerr < 1e-7 && condr < 10.0;
}
}  // namespace

int main()
{
    std::mt19937 rng(0);
    const Eigen::MatrixXd X = jitteredGrid(6, -1.8, 1.8, 0.12, rng);  // M=36
    const int M = static_cast<int>(X.rows());
    Eigen::VectorXd f;
    Eigen::MatrixXd g;
    target(X, f, g);
    // y = [E ; per-point gradient components]
    Eigen::VectorXd y(M * (1 + DIM));
    y.head(M) = f;
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < DIM; ++j) y(M + i * DIM + j) = g(i, j);

    // Direct gradient-enhanced kernel conditioning.
    const Eigen::MatrixXd K = directKernelFull(X);
    Eigen::JacobiSVD<Eigen::MatrixXd> ksvd(K);
    const double condK = ksvd.singularValues()(0) /
                         ksvd.singularValues()(ksvd.singularValues().size() - 1);

    // HS-SVD gradient-enhanced stable basis.
    gpr::StableBasisND sb;
    Eigen::VectorXd eps = Eigen::VectorXd::Constant(DIM, EPS);
    sb.factorize(X, eps, ALPHA, /*max_degree=*/22, /*gradient_enhanced=*/true);
    const double condPsi = sb.conditionNumber();
    const Eigen::VectorXd b = sb.solve(y);

    // Off-node accuracy vs the analytic target (energy and gradient).
    const Eigen::MatrixXd Xt = jitteredGrid(9, -1.6, 1.6, 0.0, rng);
    Eigen::VectorXd ft;
    Eigen::MatrixXd gt;
    target(Xt, ft, gt);
    const Eigen::VectorXd e_pred = sb.predictEnergy(Xt, b);
    const Eigen::MatrixXd g_pred = sb.predictGradient(Xt, b);
    const double e_err = (e_pred - ft).cwiseAbs().maxCoeff();
    const double g_err = (g_pred - gt).cwiseAbs().maxCoeff();

    // Training E+G consistency.
    const Eigen::VectorXd e_tr = sb.predictEnergy(X, b);
    const Eigen::MatrixXd g_tr = sb.predictGradient(X, b);
    const double train_rmse =
        std::sqrt(((e_tr - f).squaredNorm() + (g_tr - g).squaredNorm()) /
                  (M * (1 + DIM)));

    std::printf("dim=%d  M=%d  observations=%d  basis N=%d  rank=%d\n", DIM, M,
                M * (1 + DIM), sb.numBasis(), sb.rank());
    std::printf("cond(K_full)     = %.3e   (gradient-enhanced, direct)\n", condK);
    std::printf("cond(Psi)        = %.6f   (HS-SVD stable basis)\n", condPsi);
    std::printf("cond improvement = %.3e x\n", condK / condPsi);
    std::printf("max|E_pred  - f_true|  = %.3e   (off-node energy)\n", e_err);
    std::printf("max|grad_pred - g_true|= %.3e   (off-node gradient)\n", g_err);
    std::printf("gradient-enhanced train RMSE = %.3e\n", train_rmse);

    // --- Noisy GP API: validate the eigen-form solve/logdet/mean/var that
    // replaces Cholesky, against a direct (K + sigma2 I) reference. ---
    const double sigma2 = 1e-4;
    Eigen::MatrixXd Kreg = K;
    Kreg.diagonal().array() += sigma2;
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
    const Eigen::VectorXd alpha_ref = ldlt.solve(y);
    const Eigen::VectorXd alpha = sb.solveNoisy(y, sigma2);
    const double alpha_err = (alpha - alpha_ref).cwiseAbs().maxCoeff();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Kreg);
    const double logdet_ref = es.eigenvalues().array().log().sum();
    const double logdet_err = std::abs(sb.logDetNoisy(sigma2) - logdet_ref);

    const Eigen::MatrixXd Ks = kstarEnergy(Xt, X);            // m x nobs
    const Eigen::VectorXd mu_ref = Ks * alpha_ref;
    const Eigen::VectorXd mu = sb.posteriorMeanEnergy(Xt, alpha);
    const double mu_err = (mu - mu_ref).cwiseAbs().maxCoeff();

    const Eigen::MatrixXd KinvKs = ldlt.solve(Ks.transpose());  // nobs x m
    Eigen::VectorXd var_ref(Xt.rows());
    for (Eigen::Index i = 0; i < Xt.rows(); ++i)
        var_ref(i) = 1.0 - Ks.row(i).dot(KinvKs.col(i));        // k(x*,x*)=1
    const Eigen::VectorXd var = sb.posteriorVarianceEnergy(Xt, sigma2);
    const double var_err = (var - var_ref).cwiseAbs().maxCoeff();

    std::printf("--- noisy GP (sigma2=%.0e) vs direct (K+sigma2 I) ---\n",
                sigma2);
    std::printf("max|alpha - alpha_ref|     = %.3e\n", alpha_err);
    std::printf("|logDet - logDet_ref|      = %.3e\n", logdet_err);
    std::printf("max|mu - mu_ref|           = %.3e\n", mu_err);
    std::printf("max|var - var_ref|         = %.3e\n", var_err);

    const bool core_ok = (condPsi < condK / 1e6) && (e_err < 1e-4) &&
                         (g_err < 1e-4) && (train_rmse < 1e-7);
    const bool noisy_ok = (alpha_err < 1e-6) && (logdet_err < 1e-6) &&
                          (mu_err < 1e-7) && (var_err < 1e-7);

    // --- factorizeGPCartesian: with identity Jacobians per config the
    // Cartesian-force rows reduce to the descriptor-gradient rows, so this must
    // reproduce the gradient-enhanced kernel exactly (cond collapse + the same
    // noisy-GP solve). This exercises the production-GP design-matrix builder
    // (energy + Jacobian-contracted gradient rows, magnSigma2 scaling). ---
    std::vector<Eigen::MatrixXd> jac(M, Eigen::MatrixXd::Identity(DIM, DIM));
    gpr::StableBasisND sbc;
    sbc.factorizeGPCartesian(X, eps, ALPHA, /*overall_scale=*/1.0,
                             /*max_degree=*/22, jac);
    const double condPsiC = sbc.conditionNumber();
    const Eigen::VectorXd alphaC = sbc.solveNoisy(y, sigma2);
    const double alphaC_err = (alphaC - alpha_ref).cwiseAbs().maxCoeff();
    const double logdetC_err = std::abs(sbc.logDetNoisy(sigma2) - logdet_ref);
    std::printf("--- factorizeGPCartesian (identity Jacobians) ---\n");
    std::printf("cond(Psi_cart)             = %.6f\n", condPsiC);
    std::printf("max|alpha_cart - alpha_ref|= %.3e\n", alphaC_err);
    std::printf("|logDet_cart - logDet_ref| = %.3e\n", logdetC_err);
    const bool cart_ok =
        (condPsiC < 10.0) && (alphaC_err < 1e-6) && (logdetC_err < 1e-6);

    const bool regime_ok = productionRegimeKernelMatch();
    const bool rand_ok = randomizedMatchesDeterministic();

    const bool ok = core_ok && noisy_ok && cart_ok && regime_ok && rand_ok;
    std::printf("\nSTABLE_BASIS_ND_PASS=%d\n", ok ? 1 : 0);
    return ok ? 0 : 1;
}
