// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// Deterministic A/B of the GP posterior-weight solve: the Cholesky path
// (dense LLT of the gradient-enhanced kernel K + sigma2 I) vs the HS-SVD
// eigen-form (StableBasisND::factorizeKernel + solveNoisy), at a production-
// representative size. No PET-MAD, no MPI -- so callgrind gives a reproducible
// instruction count (Ir) and cachegrind a reproducible D1/LL miss profile for
// the linear algebra alone. Pick the path with argv[1]:
// (chol | hssvd | hssvd_chop | hssvd_lapack_rrr | hssvd_rand_dual |
// hssvd_split | hssvd_weights | hssvd_split_refresh |
// hssvd_weights_refresh | hssvd_tensor); argv[2] =
// repetitions. The Cholesky, hssvd, hssvd_chop, hssvd_split, hssvd_weights, and
// refresh-only paths use the SAME dense gradient-enhanced kernel; hssvd_tensor
// keeps the explicit Mercer feature path available for separate profiling.

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "gpr/ml/gp/StableBasis.h"

namespace {
constexpr int DIM = 3;       // inverse-distance descriptors (HCN-like)
constexpr double EPS = 1.0;  // unit shape on standardized coords (eps = 1/l)
constexpr double MAGN = 1.7;
constexpr double SIGMA2 = 1e-7;  // LikGaussian nugget (production-scale)

// Dense gradient-enhanced kernel K_full = [[K_EE,K_Eg],[K_gE,K_gg]] for the
// SE kernel k = MAGN exp(-EPS^2 |x-x'|^2), component-major rows
// [E_0..E_{n-1} ; G_{*,0} ; G_{*,1} ; ...] (matches StableBasisND
// component_major = true).
Eigen::MatrixXd kernelFull(const Eigen::MatrixXd& X)
{
    const int n = static_cast<int>(X.rows());
    const int nobs = n * (1 + DIM);
    Eigen::MatrixXd K(nobs, nobs);
    const double e2 = EPS * EPS;
    auto gidx = [&](int i, int c) { return n + c * n + i; };  // component-major
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const Eigen::RowVectorXd d = X.row(i) - X.row(k);
            const double kij = MAGN * std::exp(-e2 * d.squaredNorm());
            K(i, k) = kij;  // EE
            for (int b = 0; b < DIM; ++b) {
                K(i, gidx(k, b)) = 2.0 * e2 * d(b) * kij;   // E-g
                K(gidx(i, b), k) = -2.0 * e2 * d(b) * kij;  // g-E
            }
            for (int a = 0; a < DIM; ++a)
                for (int b = 0; b < DIM; ++b)
                    K(gidx(i, a), gidx(k, b)) =
                        (2.0 * e2 * (a == b ? 1.0 : 0.0) -
                         4.0 * e2 * e2 * d(a) * d(b)) *
                        kij;  // g-g
        }
    return K;
}
}  // namespace

int main(int argc, char** argv)
{
    const std::string mode = argc > 1 ? argv[1] : "hssvd";
    const int reps = argc > 2 ? std::atoi(argv[2]) : 200;
    // Representative mid-run training set: n configs, DIM descriptors. nobs =
    // n*(1+DIM); n=24 -> nobs=96 (close to the 100 seen in the live 01_hcn GP).
    const int n = argc > 3 ? std::atoi(argv[3]) : 24;

    std::mt19937 rng(12345);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd X(n, DIM);  // already standardized (zero-mean, unit-std)
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < DIM; ++k)
            X(i, k) = nd(rng);
    Eigen::VectorXd y(n * (1 + DIM));
    for (Eigen::Index i = 0; i < y.size(); ++i)
        y(i) = nd(rng);

    double checksum = 0.0;
    if (mode == "chol") {
        for (int r = 0; r < reps; ++r) {
            Eigen::MatrixXd K = kernelFull(X);
            K.diagonal().array() += SIGMA2;
            const Eigen::LLT<Eigen::MatrixXd> llt(K);
            const Eigen::VectorXd alpha = llt.solve(y);
            checksum += alpha.norm();
        }
    } else if (mode == "hssvd_tensor" || mode == "hssvd_rand") {
        // sketch>0 selects the randomized range finder (mode "hssvd_rand").
        const int sketch = (mode == "hssvd_rand") ? 64 : 0;
        const std::vector<Eigen::MatrixXd> jac(
            n, Eigen::MatrixXd::Identity(DIM, DIM));
        const Eigen::VectorXd eps = Eigen::VectorXd::Constant(DIM, EPS);
        for (int r = 0; r < reps; ++r) {
            gpr::StableBasisND sb;
            sb.factorizeGPCartesian(X, eps, /*alpha=*/1.0, MAGN,
                                    /*max_degree=*/24, jac,
                                    /*component_major=*/true, /*sv_rtol=*/1e-13,
                                    sketch, /*n_power_iter=*/2);
            const Eigen::VectorXd alpha = sb.solveNoisy(y, SIGMA2);
            checksum += alpha.norm();
        }
    } else if (mode == "hssvd_split" || mode == "hssvd_weights" ||
               mode == "hssvd_chop" || mode == "hssvd_lapack_rrr" ||
               mode == "hssvd_rand_dual") {
        for (int r = 0; r < reps; ++r) {
            const Eigen::MatrixXd K = kernelFull(X);
            gpr::StableBasisND sb;
            const double chop_tol = mode == "hssvd_chop" ? 1.0e-6 : 0.0;
            if (mode == "hssvd_rand_dual") {
                sb.factorizeKernelRandomized(
                    K, /*sketch_size=*/64, /*n_power_iter=*/2,
                    /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
            } else if (mode == "hssvd_lapack_rrr") {
                if (!sb.factorizeKernelLapackRrr(
                        K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0, chop_tol)) {
                    std::fprintf(stderr,
                                 "hssvd_lapack_rrr unavailable for this LAPACK"
                                 " runtime\n");
                    return 2;
                }
            } else {
                sb.factorizeKernel(K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0,
                                   chop_tol);
            }
            if (mode == "hssvd_split") {
                const Eigen::VectorXd alpha = sb.solveNoisy(y, SIGMA2);
                const Eigen::VectorXd reduced =
                    sb.posteriorMeanReducedCoeffs(y, SIGMA2);
                checksum += alpha.norm() + reduced.norm();
            } else if (mode == "hssvd_weights") {
                const gpr::StableBasisPosteriorWeights weights =
                    sb.noisyPosteriorWeights(y, SIGMA2);
                checksum += weights.alpha.norm() + weights.reduced.norm();
            } else {
                const Eigen::VectorXd alpha = sb.solveNoisy(y, SIGMA2);
                checksum += alpha.norm() + static_cast<double>(sb.rank());
            }
        }
    } else if (mode == "hssvd_split_refresh" ||
               mode == "hssvd_weights_refresh") {
        const Eigen::MatrixXd K = kernelFull(X);
        gpr::StableBasisND sb;
        sb.factorizeKernel(K, /*sv_rtol=*/1e-13, /*sv_abs_tol=*/0.0);
        for (int r = 0; r < reps; ++r) {
            if (mode == "hssvd_split_refresh") {
                const Eigen::VectorXd alpha = sb.solveNoisy(y, SIGMA2);
                const Eigen::VectorXd reduced =
                    sb.posteriorMeanReducedCoeffs(y, SIGMA2);
                checksum += alpha.norm() + reduced.norm();
            } else {
                const gpr::StableBasisPosteriorWeights weights =
                    sb.noisyPosteriorWeights(y, SIGMA2);
                checksum += weights.alpha.norm() + weights.reduced.norm();
            }
        }
    } else {
        for (int r = 0; r < reps; ++r) {
            const Eigen::MatrixXd K = kernelFull(X);
            gpr::StableBasisND sb;
            sb.factorizeKernel(K, /*sv_rtol=*/1e-13,
                               /*sv_abs_tol=*/0.0);
            const Eigen::VectorXd alpha = sb.solveNoisy(y, SIGMA2);
            checksum += alpha.norm();
        }
    }
    std::printf("mode=%s reps=%d n=%d nobs=%d checksum=%.10e\n", mode.c_str(),
                reps, n, n * (1 + DIM), checksum);
    return 0;
}
