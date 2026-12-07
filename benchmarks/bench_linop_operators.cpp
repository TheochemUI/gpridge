// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Performance benchmark of gpr::linalg::linop structured operators,
// active-column mBCG, Randomized Nystrom vs Pivoted Cholesky preconditioners,
// Hutchinson++ trace estimation, OpenMP Kronecker SPDE (up to 64^3), and
// OpenMP TT-SVD (117,912 DOFs).

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "gpr/bo/SpectralApproximations.h"
#include "gpr/bo/TensorTrain.h"
#include "gpr/linalg/linop/Krylov.h"
#include "gpr/linalg/linop/Operator.h"
#include "gpr/linalg/linop/Preconditioner.h"
#include "gpr/linalg/linop/StructuredOperators.h"

namespace linop = gpr::linalg::linop;
using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int main()
{
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::printf("=== gpridge Structured Linear Operator Benchmark (threads=%d) ===\n",
                threads);

    // 1. ToeplitzFftOperator vs DenseOperator (n = 512, 2048, 8192; rhs = 16)
    std::printf("\n--- 1. ToeplitzFftOperator vs DenseOperator (rhs=16) ---\n");
    for (Eigen::Index n : {512, 2048, 8192}) {
        Eigen::VectorXd row(n);
        for (Eigen::Index k = 0; k < n; ++k) {
            const double r = static_cast<double>(k) / (0.05 * static_cast<double>(n));
            row[k] = (1.0 + std::sqrt(5.0) * r + (5.0 / 3.0) * r * r) *
                     std::exp(-std::sqrt(5.0) * r);
        }
        const linop::ToeplitzFftOperator fft_op(row);
        const Eigen::MatrixXd X = linop::standardNormalProbes(n, 16, 11);
        Eigen::MatrixXd Y_fft;
        fft_op.apply(X, Y_fft);  // warmup
        const int reps = n <= 2048 ? 20 : 8;
        const auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) fft_op.apply(X, Y_fft);
        const double fft_ms = ms(t0, Clock::now()) / reps;

        Eigen::MatrixXd T(n, n);
        for (Eigen::Index i = 0; i < n; ++i)
            for (Eigen::Index j = 0; j < n; ++j) T(i, j) = row[std::abs(i - j)];
        const linop::DenseOperator dense_op(T);
        Eigen::MatrixXd Y_dense;
        dense_op.apply(X, Y_dense);
        const auto t1 = Clock::now();
        for (int r = 0; r < reps; ++r) dense_op.apply(X, Y_dense);
        const double dense_ms = ms(t1, Clock::now()) / reps;

        const double err = (Y_fft - Y_dense).norm() / Y_dense.norm();
        std::printf(
            "  n=%4ld | Dense=%7.2f ms (%.1f MiB) | ToeplitzFFT=%6.2f ms (%.2f MiB) | "
            "speedup=%5.1fx | rel_err=%.2e\n",
            static_cast<long>(n), dense_ms,
            static_cast<double>(n * n * 8) / (1024.0 * 1024.0), fft_ms,
            static_cast<double>(n * 8) / (1024.0 * 1024.0), dense_ms / fft_ms,
            err);
    }

    // 2. Preconditioner build & mBCG solve: Randomized Nystrom vs Pivoted Cholesky
    std::printf("\n--- 2. Randomized Nystrom vs Pivoted Cholesky on 2D Kronecker-Toeplitz (N=4096, rhs=16) ---\n");
    {
        const Eigen::Index m = 64;
        Eigen::VectorXd r0(m), r1(m);
        for (Eigen::Index k = 0; k < m; ++k) {
            const double d = static_cast<double>(k) / 14.0;
            r0[k] = std::exp(-0.5 * d * d);
            r1[k] = std::exp(-0.5 * d * d);
        }
        auto f0 = std::make_shared<linop::ToeplitzFftOperator>(r0);
        auto f1 = std::make_shared<linop::ToeplitzFftOperator>(r1);
        auto A0 = std::make_shared<linop::KroneckerOperator>(
            std::vector<std::shared_ptr<const linop::SymmetricOperator>>{f0, f1});
        const Eigen::Index N = A0->order();
        const Eigen::VectorXd shift = Eigen::VectorXd::Constant(N, 1e-3);
        const linop::ShiftedOperator K(A0, shift);
        const Eigen::MatrixXd B = linop::standardNormalProbes(N, 16, 22);
        linop::BatchSolveSettings settings;
        settings.tolerance = Eigen::VectorXd::Constant(16, 1e-7);
        settings.tolerance.head(8).setConstant(1e-3);  // heterogeneous tolerances!
        settings.flop_budget = std::numeric_limits<double>::infinity();

        // Unpreconditioned CG
        const linop::PivotedCholeskyPreconditioner P_none(
            Eigen::MatrixXd::Zero(N, 0), shift);
        const auto t_u0 = Clock::now();
        const auto s_none = linop::batchConjugateGradients(K, P_none, B, settings);
        const double t_none = ms(t_u0, Clock::now());

        // Pivoted Cholesky (rank 48)
        const auto t_p0 = Clock::now();
        const auto pc = linop::partialPivotedCholesky(
            *A0, [](Eigen::Index r, double, double) { return r < 48; });
        const linop::PivotedCholeskyPreconditioner P_pc(pc.factor, shift);
        const double t_pc_build = ms(t_p0, Clock::now());
        const auto t_p1 = Clock::now();
        const auto s_pc = linop::batchConjugateGradients(K, P_pc, B, settings);
        const double t_pc_solve = ms(t_p1, Clock::now());

        // Randomized Nystrom (rank 48)
        const auto t_n0 = Clock::now();
        const auto P_nys =
            linop::randomizedNystromPreconditioner(*A0, shift, 48, 33);
        const double t_nys_build = ms(t_n0, Clock::now());
        const auto t_n1 = Clock::now();
        const auto s_nys = linop::batchConjugateGradients(K, P_nys, B, settings);
        const double t_nys_solve = ms(t_n1, Clock::now());

        std::printf("  Unpreconditioned    | build=  0.00 ms | CG(%3d it)=%7.2f ms | total=%7.2f ms | conv=%d\n",
                    s_none.iterations, t_none, t_none, s_none.converged);
        std::printf("  PivotedCholesky r48 | build=%6.2f ms | CG(%3d it)=%7.2f ms | total=%7.2f ms | conv=%d\n",
                    t_pc_build, s_pc.iterations, t_pc_solve, t_pc_build + t_pc_solve, s_pc.converged);
        std::printf("  RandNystrom     r48 | build=%6.2f ms | CG(%3d it)=%7.2f ms | total=%7.2f ms | conv=%d (build %.1fx faster)\n",
                    t_nys_build, s_nys.iterations, t_nys_solve, t_nys_build + t_nys_solve, s_nys.converged,
                    t_pc_build / t_nys_build);
    }

    // 3. Hutchinson++ vs Plain Hutchinson Trace Accuracy (N=1024)
    std::printf("\n--- 3. Hutchinson++ vs Plain Hutchinson Trace Estimation (N=1024 SE Toeplitz) ---\n");
    {
        const Eigen::Index n = 1024;
        Eigen::VectorXd row(n);
        for (Eigen::Index k = 0; k < n; ++k) {
            const double r = static_cast<double>(k) / 40.0;
            row[k] = std::exp(-0.5 * r * r);
        }
        const linop::ToeplitzFftOperator A(row);
        const double exact = A.diagonal().sum();
        for (Eigen::Index q : {30, 60, 90}) {
            const auto t0 = Clock::now();
            const auto hpp = linop::hutchinsonPlusPlusTrace(A, q, 123);
            const double hpp_ms = ms(t0, Clock::now());

            // Plain Hutchinson with the same number of matvec queries q.
            const Eigen::MatrixXd G = linop::standardNormalProbes(n, q, 123);
            const Eigen::MatrixXd AG = A.apply(G);
            const double hutch = (G.array() * AG.array()).sum() / static_cast<double>(q);
            std::printf(
                "  queries=%2ld | plain_Hutch_err=%.3e | Hutch++_err=%.3e (%.1fx more accurate) | %.2f ms\n",
                static_cast<long>(q), std::abs(hutch - exact) / exact,
                std::abs(hpp.trace - exact) / exact,
                std::abs(hutch - exact) / std::max(1e-16, std::abs(hpp.trace - exact)),
                hpp_ms);
        }
    }

    // 4. TensorTrainMpoOperator (3D FVM elliptic operator at 32^3 and 48^3)
    std::printf("\n--- 4. TensorTrainMpoOperator 3D Elliptic Operator Apply & CG ---\n");
    for (int n_side : {32, 48}) {
        std::vector<double> edges(static_cast<std::size_t>(n_side + 1));
        for (int i = 0; i <= n_side; ++i)
            edges[static_cast<std::size_t>(i)] =
                static_cast<double>(i) / static_cast<double>(n_side);
        const auto ax = gpr::bo::buildFvm1D(edges);
        const std::vector<std::vector<Eigen::MatrixXd>> terms = {
            {ax.mass, ax.mass, ax.mass},
            {ax.stiffness, ax.mass, ax.mass},
            {ax.mass, ax.stiffness, ax.mass},
            {ax.mass, ax.mass, ax.stiffness},
        };
        const auto mpo =
            linop::TensorTrainMpoOperator::fromKroneckerSum(terms, {4.0, 1.0, 1.0, 1.0});
        const Eigen::MatrixXd X = linop::standardNormalProbes(mpo.order(), 4, 55);
        Eigen::MatrixXd Y;
        mpo.apply(X, Y);  // warmup
        const auto t0 = Clock::now();
        for (int r = 0; r < 5; ++r) mpo.apply(X, Y);
        const double app_ms = ms(t0, Clock::now()) / 5.0;
        std::printf("  3D FVM MPO N=%6ld (rhs=4) | apply=%6.2f ms (%.2f ms/vec) | ||Y||=%.2f\n",
                    static_cast<long>(mpo.order()), app_ms, app_ms / 4.0, Y.norm());
    }

    // 5. OpenMP KroneckerSpdeField 3D Scaling (1 thread vs max threads at 64^3 = 262,144 DOFs)
    std::printf("\n--- 5. OpenMP 3D Kronecker SPDE Scaling (64^3 = 262,144 DOFs, FVM TPFA) ---\n");
    {
        std::vector<double> edges(65);
        for (int i = 0; i <= 64; ++i) edges[static_cast<std::size_t>(i)] = i / 64.0;
        const auto ax = gpr::bo::buildFvm1D(edges);
        const gpr::bo::KroneckerSpdeField spde({ax, ax, ax}, 2.0, 2.0, 1.0);
        const Eigen::Index N = spde.size();
        Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(N, -1.0, 1.0);
        std::vector<Eigen::Index> obs;
        Eigen::VectorXd y(64);
        for (int k = 0; k < 64; ++k) {
            obs.push_back((static_cast<Eigen::Index>(k) * (N - 1)) / 63);
            y[k] = std::sin(0.2 * k);
        }

        double t1_solve = 0.0, t1_pcg = 0.0;
        for (int nt : {1, threads}) {
#ifdef _OPENMP
            omp_set_num_threads(nt);
#endif
            auto x = spde.solvePrior(b);  // warmup
            const auto t0 = Clock::now();
            for (int r = 0; r < 5; ++r) x = spde.solvePrior(b);
            const double solve_ms = ms(t0, Clock::now()) / 5.0;
            int pcg_it = 0;
            const auto t1 = Clock::now();
            const auto mu = spde.posteriorMean(obs, y, 1e-2, 1e-8, 200, &pcg_it);
            const double pcg_ms = ms(t1, Clock::now());
            if (nt == 1) {
                t1_solve = solve_ms;
                t1_pcg = pcg_ms;
            }
            std::printf(
                "  threads=%2d | Q^-1b=%6.2f ms (%.2fx) | PCG(%2d it)=%7.2f ms (%.2fx) | ||mu||=%.2f (x0=%.2e)\n",
                nt, solve_ms, t1_solve / solve_ms, pcg_it, pcg_ms,
                t1_pcg / pcg_ms, mu.norm(), x[0]);
            if (threads == 1) break;
        }
    }

    // 6. OpenMP TT-SVD on 18 x 117,912 3D elasticity-sized snapshot tensor
    std::printf("\n--- 6. OpenMP TT-SVD Speedup (18 x 34 x 34 x 102 = 18 x 117,912 snapshot tensor) ---\n");
    {
        const Eigen::Index K = 18, nz = 34, ny = 34, nx3 = 102;
        const Eigen::Index N = nz * ny * nx3;
        gpr::bo::RowMatrixXd U(K, N);
        for (Eigen::Index k = 0; k < K; ++k) {
            const double tk = static_cast<double>(k) / 17.0;
            for (Eigen::Index iz = 0; iz < nz; ++iz) {
                const double z = static_cast<double>(iz) / 33.0;
                for (Eigen::Index iy = 0; iy < ny; ++iy) {
                    const double y = static_cast<double>(iy) / 33.0;
                    const Eigen::Index base = (iz * ny + iy) * nx3;
                    for (Eigen::Index ix = 0; ix < nx3; ++ix) {
                        const double x = static_cast<double>(ix) / 101.0;
                        U(k, base + ix) =
                            (x * (1.0 + 0.4 * tk) + y * z * std::cos(tk)) /
                            (1.2 + 0.2 * tk * x + 0.1 * y);
                    }
                }
            }
        }
        double t1_tt = 0.0;
        for (int nt : {1, threads}) {
#ifdef _OPENMP
            omp_set_num_threads(nt);
#endif
            const auto t0 = Clock::now();
            const auto tt = gpr::bo::TensorTrain::ttSvd(
                U.data(), {K, nz, ny, nx3}, 1e-6, 16);
            const double tt_ms = ms(t0, Clock::now());
            if (nt == 1) t1_tt = tt_ms;
            std::printf(
                "  threads=%2d | TT-SVD=%6.2f ms (%.2fx) | comp=%.1fx | ranks=(%ld,%ld,%ld)\n",
                nt, tt_ms, t1_tt / tt_ms, tt.compressionRatio(),
                static_cast<long>(tt.ranks()[1]),
                static_cast<long>(tt.ranks()[2]),
                static_cast<long>(tt.ranks()[3]));
            if (threads == 1) break;
        }
    }

    return 0;
}
