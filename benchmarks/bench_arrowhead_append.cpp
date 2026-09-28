// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// What factorizeKernelAppend could cost if it used the structure it builds.
//
// The appended block is assembled as
//
//           r_old      q        n_new
//   r_old [ diag(S^2)  0        UtC  ]
//   q     [ 0          0        QtC  ]
//   n_new [ UtC^T      QtC^T    D    ]
//
// because U already diagonalises the old kernel. An acquisition adds one
// or two rows, so that is a diagonal of order ~4000 bordered by two or
// three columns -- and it is handed to a general dense eigensolver at
// O(m^3). The structure has an O(m^2) solver: the secular equation, which
// is what LAPACK divide-and-conquer runs at its own merge steps.
//
// This measures the gap on the rank-one border. Production wants dlaed4
// for the roots (Gu-Eisenstat, machine precision in a few iterations
// against the eighty bisections here) and dlaed2-style deflation for the
// close-diagonal and tiny-border cases, the q block especially since its
// diagonal is all zeros.
//
// Arrowhead eigenproblem: general dense O(m^3) against the secular
// equation O(m^2), on the structure factorizeKernelAppend actually builds.
//
// A = [ diag(d)  z ]   with d the OLD eigenvalues (U already diagonalises
//     [ z^T      a ]   the old kernel) and one appended row.
#include <dlfcn.h>

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using dsyevr_t = void (*)(const char*, const char*, const char*, const int*,
                          double*, const int*, const double*, const double*,
                          const int*, const int*, const double*, int*, double*,
                          double*, const int*, int*, double*, const int*, int*,
                          const int*, int*);

/// Secular equation f(l) = a - l - sum z_i^2/(d_i - l); one root strictly
/// between consecutive d_i. Bisection on the pole-free interval is enough
/// to show the cost and the attainable residual; production would use
/// dlaed4's Gu-Eisenstat iteration for the last bits of orthogonality.
static double secular_root(const Eigen::VectorXd& d, const Eigen::VectorXd& z,
                           double a, double lo, double hi)
{
    auto f = [&](double l) {
        double s = a - l;
        for (int i = 0; i < d.size(); ++i)
            s -= z(i) * z(i) / (d(i) - l);
        return s;
    };
    const int iters =
        std::getenv("SECITERS") ? std::atoi(std::getenv("SECITERS")) : 80;
    for (int it = 0; it < iters; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (f(mid) > 0.0)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi);
}

int main(int argc, char** argv)
{
    const int m = argc > 1 ? std::atoi(argv[1]) : 4400;  // diagonal size
    void* h = dlopen("libopenblas.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) h = dlopen("libopenblasp-r0.3.33.so", RTLD_NOW | RTLD_GLOBAL);
    auto dsyevr = reinterpret_cast<dsyevr_t>(h ? dlsym(h, "dsyevr_") : nullptr);
    if (!dsyevr) {
        std::printf("no dsyevr_\n");
        return 1;
    }

    // Flat spectrum over 8 decades, which is the regime these kernels sit in.
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Eigen::VectorXd d(m);
    for (int i = 0; i < m; ++i)
        d(i) = std::pow(10.0, -8.0 * u(rng));
    std::sort(d.data(), d.data() + m);
    Eigen::VectorXd z(m);
    for (int i = 0; i < m; ++i)
        z(i) = 1e-2 * (u(rng) - 0.5);
    const double a = 1.0;

    const int n = m + 1;
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
    A.topLeftCorner(m, m).diagonal() = d;
    A.block(0, m, m, 1) = z;
    A.block(m, 0, 1, m) = z.transpose();
    A(m, m) = a;

    // Dense reference.
    Eigen::MatrixXd work_a = A;
    Eigen::VectorXd w(n);
    Eigen::MatrixXd zz(n, n);
    int lda = n, il = 0, iu = 0, mf = 0, ldz = n, info = 0;
    double vl = 0, vu = 0, abstol = 0;
    std::vector<int> isuppz(2 * n);
    double wq = 0;
    int iwq = 0, lwork = -1, liwork = -1;
    const char jobz = 'V', range = 'A', uplo = 'L';
    dsyevr(&jobz, &range, &uplo, &n, work_a.data(), &lda, &vl, &vu, &il, &iu,
           &abstol, &mf, w.data(), zz.data(), &ldz, isuppz.data(), &wq, &lwork,
           &iwq, &liwork, &info);
    lwork = (int)wq;
    liwork = iwq;
    std::vector<double> wk(lwork);
    std::vector<int> iwk(liwork);
    auto t0 = std::chrono::steady_clock::now();
    dsyevr(&jobz, &range, &uplo, &n, work_a.data(), &lda, &vl, &vu, &il, &iu,
           &abstol, &mf, w.data(), zz.data(), &ldz, isuppz.data(), wk.data(),
           &lwork, iwk.data(), &liwork, &info);
    auto t1 = std::chrono::steady_clock::now();
    const double dense = std::chrono::duration<double>(t1 - t0).count();

    // Secular equation: one root per gap, eigenvector in closed form.
    auto t2 = std::chrono::steady_clock::now();
    Eigen::VectorXd lam(n);
    Eigen::MatrixXd V(n, n);
    for (int k = 0; k < m - 1; ++k) {
        lam(k) = secular_root(d, z, a, d(k), d(k + 1));
    }
    lam(m - 1) =
        secular_root(d, z, a, d(m - 1), d(m - 1) + 1.0 + z.squaredNorm());
    lam(m) = secular_root(d, z, a, d(m - 1) + 1.0 + z.squaredNorm(),
                          d(m - 1) + 10.0 + 10.0 * z.squaredNorm());
    for (int k = 0; k < n; ++k) {
        Eigen::VectorXd x(n);
        for (int i = 0; i < m; ++i)
            x(i) = z(i) / (d(i) - lam(k));
        x(m) = -1.0;
        V.col(k) = x.normalized();
    }
    auto t3 = std::chrono::steady_clock::now();
    const double secular = std::chrono::duration<double>(t3 - t2).count();

    // Accuracy of the structured solve, measured not assumed.
    double resid = 0.0;
    for (int k = 0; k < n; k += std::max(1, n / 64)) {
        const double r =
            (A * V.col(k) - lam(k) * V.col(k)).cwiseAbs().maxCoeff();
        resid = std::max(resid, r);
    }
    std::printf(
        "m=%-5d dense dsyevr %.4f s | secular %.4f s | %.1fx | "
        "sampled max |Ax-lx| = %.2e\n",
        n, dense, secular, dense / secular, resid);
    return 0;
}
