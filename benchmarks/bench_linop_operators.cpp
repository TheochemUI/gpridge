// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Comprehensive Snellius Genoa performance benchmark of gpr::linalg::linop
// structured operators, preconditioners, active-column mBCG, Hutchinson++,
// SLQ logdet, OpenMP fused Kronecker SPDE + Woodbury (64^3 = 262,144 DOFs),
// OpenMP TT-SVD + incremental appendSnapshot (117,912 DOFs), and TT-MPO.

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "gpr/bo/SpectralApproximations.h"
#include "gpr/bo/TensorTrain.h"
#include "gpr/linalg/linop/CovarianceSolver.h"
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
    std::printf(
        "=== gpridge Structured Linear Operator & Preconditioner Benchmark "
        "(threads=%d) ===\n",
        threads);

    // 1. Split-complex SIMD ToeplitzFftOperator vs DenseOperator +
    // CirculantPreconditioner
    std::printf(
        "\n--- 1. Split-Complex SIMD ToeplitzFftOperator vs DenseOperator + "
        "Circulant PCG (rhs=16) ---\n");
    for (Eigen::Index n: {512, 2048, 8192}) {
        Eigen::VectorXd row(n);
        for (Eigen::Index k = 0; k < n; ++k) {
            const double r =
                static_cast<double>(k) / (0.05 * static_cast<double>(n));
            row[k] = (1.0 + std::sqrt(5.0) * r + (5.0 / 3.0) * r * r) *
                     std::exp(-std::sqrt(5.0) * r);
        }
        auto fft_op = std::make_shared<linop::ToeplitzFftOperator>(row);
        const Eigen::MatrixXd X = linop::standardNormalProbes(n, 16, 11);
        Eigen::MatrixXd Y_fft;
        fft_op->apply(X, Y_fft);
        const int reps = n <= 2048 ? 20 : 8;
        const auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r)
            fft_op->apply(X, Y_fft);
        const double fft_ms = ms(t0, Clock::now()) / reps;

        Eigen::MatrixXd T(n, n);
        for (Eigen::Index i = 0; i < n; ++i)
            for (Eigen::Index j = 0; j < n; ++j)
                T(i, j) = row[std::abs(i - j)];
        const linop::DenseOperator dense_op(T);
        Eigen::MatrixXd Y_dense;
        dense_op.apply(X, Y_dense);
        const auto t1 = Clock::now();
        for (int r = 0; r < reps; ++r)
            dense_op.apply(X, Y_dense);
        const double dense_ms = ms(t1, Clock::now()) / reps;

        // Solve (T + 0.01 I) X = B with T. Chan CirculantPreconditioner!
        const linop::ShiftedOperator K(fft_op,
                                       Eigen::VectorXd::Constant(n, 0.01));
        const linop::CirculantPreconditioner P_circ(row, 0.01);
        linop::BatchSolveSettings cs;
        cs.tolerance = Eigen::VectorXd::Constant(16, 1e-8);
        cs.flop_budget = std::numeric_limits<double>::infinity();
        const auto tc0 = Clock::now();
        const auto csol = linop::batchConjugateGradients(K, P_circ, X, cs);
        const double circ_ms = ms(tc0, Clock::now());

        const double err = (Y_fft - Y_dense).norm() / Y_dense.norm();
        std::printf(
            "  n=%4ld | Dense=%7.2f ms (%.1f MiB) | ToeplitzFFT=%5.2f ms (%.2f "
            "MiB) | "
            "speedup=%6.1fx | CircPCG(%2d it)=%5.2f ms | err=%.1e\n",
            static_cast<long>(n), dense_ms,
            static_cast<double>(n * n * 8) / (1024.0 * 1024.0), fft_ms,
            static_cast<double>(n * 8) / (1024.0 * 1024.0), dense_ms / fft_ms,
            csol.iterations, circ_ms, err);
    }

    // 2. Preconditioner Shootout on 2D Kronecker-Toeplitz (N=4096, rhs=16,
    // heterogeneous noise!)
    std::printf(
        "\n--- 2. Preconditioner Shootout on 2D Heteroscedastic Kronecker GP "
        "(N=4096, rhs=16) ---\n");
    {
        const Eigen::Index m = 64;
        Eigen::VectorXd r0(m), r1(m);
        Eigen::MatrixXd A0_dense(m, m), A1_dense(m, m);
        for (Eigen::Index k = 0; k < m; ++k) {
            const double d = static_cast<double>(k) / 14.0;
            r0[k] = std::exp(-0.5 * d * d);
            r1[k] = std::exp(-0.5 * d * d);
        }
        for (Eigen::Index i = 0; i < m; ++i)
            for (Eigen::Index j = 0; j < m; ++j) {
                A0_dense(i, j) = r0[std::abs(i - j)];
                A1_dense(i, j) = r1[std::abs(i - j)];
            }
        auto f0 = std::make_shared<linop::ToeplitzFftOperator>(r0);
        auto f1 = std::make_shared<linop::ToeplitzFftOperator>(r1);
        auto A0 = std::make_shared<linop::KroneckerOperator>(
            std::vector<std::shared_ptr<const linop::SymmetricOperator>>{f0,
                                                                         f1});
        const Eigen::Index N = A0->order();
        Eigen::VectorXd shift(N);
        for (Eigen::Index i = 0; i < N; ++i)
            shift[i] = 1e-3 * (1.0 + 3.0 * static_cast<double>(i) / N);
        const linop::ShiftedOperator K(A0, shift);
        const Eigen::MatrixXd B = linop::standardNormalProbes(N, 16, 22);
        linop::BatchSolveSettings settings;
        settings.tolerance = Eigen::VectorXd::Constant(16, 1e-7);
        settings.tolerance.head(8).setConstant(1e-3);
        settings.flop_budget = std::numeric_limits<double>::infinity();

        const linop::PivotedCholeskyPreconditioner P_none(
            Eigen::MatrixXd::Zero(N, 0), shift);
        const auto t_u0 = Clock::now();
        const auto s_none =
            linop::batchConjugateGradients(K, P_none, B, settings);
        const double t_none = ms(t_u0, Clock::now());

        const auto t_p0 = Clock::now();
        const auto pc = linop::partialPivotedCholesky(
            *A0, [](Eigen::Index r, double, double) { return r < 48; });
        const linop::PivotedCholeskyPreconditioner P_pc(pc.factor, shift);
        const double t_pc_build = ms(t_p0, Clock::now());
        const auto t_p1 = Clock::now();
        const auto s_pc = linop::batchConjugateGradients(K, P_pc, B, settings);
        const double t_pc_solve = ms(t_p1, Clock::now());

        const auto t_n0 = Clock::now();
        const auto P_nys =
            linop::randomizedNystromPreconditioner(*A0, shift, 48, 33);
        const double t_nys_build = ms(t_n0, Clock::now());
        const auto t_n1 = Clock::now();
        const auto s_nys =
            linop::batchConjugateGradients(K, P_nys, B, settings);
        const double t_nys_solve = ms(t_n1, Clock::now());

        const auto t_k0 = Clock::now();
        const linop::KroneckerSpectralPreconditioner P_kron(
            {A0_dense, A1_dense}, shift.mean());
        const double t_k_build = ms(t_k0, Clock::now());
        const auto t_k1 = Clock::now();
        const auto s_kron =
            linop::batchConjugateGradients(K, P_kron, B, settings);
        const double t_k_solve = ms(t_k1, Clock::now());

        std::printf(
            "  Unpreconditioned       | build=  0.00 ms | CG(%3d it)=%7.2f ms "
            "| total=%7.2f ms\n",
            s_none.iterations, t_none, t_none);
        std::printf(
            "  PivotedCholesky r48    | build=%6.2f ms | CG(%3d it)=%7.2f ms | "
            "total=%7.2f ms\n",
            t_pc_build, s_pc.iterations, t_pc_solve, t_pc_build + t_pc_solve);
        std::printf(
            "  RandNystrom     r48    | build=%6.2f ms | CG(%3d it)=%7.2f ms | "
            "total=%7.2f ms (build %.1fx faster)\n",
            t_nys_build, s_nys.iterations, t_nys_solve,
            t_nys_build + t_nys_solve, t_pc_build / t_nys_build);
        std::printf(
            "  KroneckerSpectral      | build=%6.2f ms | CG(%3d it)=%7.2f ms | "
            "total=%7.2f ms (%.1fx vs unprec)\n",
            t_k_build, s_kron.iterations, t_k_solve, t_k_build + t_k_solve,
            t_none / (t_k_build + t_k_solve));
    }

    // 3. Hutchinson++ vs Plain Hutchinson Trace & Preconditioned SLQ LogDet
    std::printf(
        "\n--- 3. Hutchinson++ vs Plain Hutchinson Trace + Preconditioned SLQ "
        "LogDet (N=1024) ---\n");
    {
        const Eigen::Index n = 1024;
        Eigen::VectorXd row(n);
        for (Eigen::Index k = 0; k < n; ++k) {
            const double r = static_cast<double>(k) / 40.0;
            row[k] = std::exp(-0.5 * r * r);
        }
        auto A = std::make_shared<linop::ToeplitzFftOperator>(row);
        const double exact = A->diagonal().sum();
        for (Eigen::Index q: {30, 60, 90}) {
            const auto t0 = Clock::now();
            const auto hpp = linop::hutchinsonPlusPlusTrace(*A, q, 123);
            const double hpp_ms = ms(t0, Clock::now());
            const Eigen::MatrixXd G = linop::standardNormalProbes(n, q, 123);
            const Eigen::MatrixXd AG = A->apply(G);
            const double hutch =
                (G.array() * AG.array()).sum() / static_cast<double>(q);
            std::printf(
                "  queries=%2ld | plain_Hutch_err=%.3e | Hutch++_err=%.3e "
                "(%.1fx more accurate) | %.2f ms\n",
                static_cast<long>(q), std::abs(hutch - exact) / exact,
                std::abs(hpp.trace - exact) / exact,
                std::abs(hutch - exact) /
                    std::max(1e-16, std::abs(hpp.trace - exact)),
                hpp_ms);
        }
        // Preconditioned SLQ LogDet vs Exact Cholesky LogDet
        const Eigen::VectorXd sh = Eigen::VectorXd::Constant(n, 1e-2);
        const linop::ShiftedOperator K(A, sh);
        Eigen::MatrixXd K_dense(n, n);
        for (Eigen::Index i = 0; i < n; ++i)
            for (Eigen::Index j = 0; j < n; ++j)
                K_dense(i, j) = row[std::abs(i - j)] + (i == j ? 1e-2 : 0.0);
        const auto td0 = Clock::now();
        const Eigen::LLT<Eigen::MatrixXd> llt(K_dense);
        const double exact_ld =
            2.0 * llt.matrixLLT().diagonal().array().log().sum();
        const double dense_ld_ms = ms(td0, Clock::now());

        const auto ts0 = Clock::now();
        const auto P_nys =
            linop::randomizedNystromPreconditioner(*A, sh, 40, 55);
        const auto slq = linop::stochasticLanczosLogDet(K, P_nys, 12, 18, 56);
        const double slq_ms = ms(ts0, Clock::now());
        std::printf(
            "  LogDet N=1024 | Dense LLT=%.2f ms (exact=%.4f) | "
            "Nystrom+SLQ=%.2f ms (est=%.4f, rel_err=%.2e, %.1fx faster)\n",
            dense_ld_ms, exact_ld, slq_ms, slq.logdet,
            std::abs(slq.logdet - exact_ld) / std::abs(exact_ld),
            dense_ld_ms / slq_ms);
    }

    // 4. Pre-Indexed OpenMP TensorTrainMpoOperator (3D FVM elliptic operator at
    // 32^3 and 48^3)
    std::printf(
        "\n--- 4. Pre-Indexed OpenMP TensorTrainMpoOperator (3D FVM Elliptic "
        "Operator, rhs=1 & rhs=4) ---\n");
    for (int n_side: {32, 48}) {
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
        const auto mpo = linop::TensorTrainMpoOperator::fromKroneckerSum(
            terms, {4.0, 1.0, 1.0, 1.0});
        for (Eigen::Index rhs: {1, 4}) {
            const Eigen::MatrixXd X =
                linop::standardNormalProbes(mpo.order(), rhs, 55);
            Eigen::MatrixXd Y;
            mpo.apply(X, Y);
            const auto t0 = Clock::now();
            for (int r = 0; r < 5; ++r)
                mpo.apply(X, Y);
            const double app_ms = ms(t0, Clock::now()) / 5.0;
            std::printf(
                "  3D FVM MPO N=%6ld (rhs=%ld) | apply=%6.2f ms (%.2f ms/vec) "
                "| ||Y||=%.2f\n",
                static_cast<long>(mpo.order()), static_cast<long>(rhs), app_ms,
                app_ms / static_cast<double>(rhs), Y.norm());
        }
    }

    // 5. Fused-L1 OpenMP 3D Kronecker SPDE + Spectral Woodbury Scaling (64^3 =
    // 262,144 DOFs)
    std::printf(
        "\n--- 5. Fused-L1 OpenMP 3D Kronecker SPDE + Spectral Woodbury (64^3 "
        "= 262,144 DOFs) ---\n");
    {
        std::vector<double> edges(65);
        for (int i = 0; i <= 64; ++i)
            edges[static_cast<std::size_t>(i)] = i / 64.0;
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
        for (int nt: {1, threads}) {
#ifdef _OPENMP
            omp_set_num_threads(nt);
#endif
            auto x = spde.solvePrior(b);
            const auto t0 = Clock::now();
            for (int r = 0; r < 5; ++r)
                x = spde.solvePrior(b);
            const double solve_ms = ms(t0, Clock::now()) / 5.0;

            int pcg_it = 0;
            const auto t1 = Clock::now();
            const auto mu_pcg =
                spde.posteriorMeanPcg(obs, y, 1e-2, 1e-8, 200, &pcg_it);
            const double pcg_ms = ms(t1, Clock::now());

            const auto t2 = Clock::now();
            const auto mu_wood = spde.posteriorMeanWoodbury(obs, y, 1e-2);
            const double wood_ms = ms(t2, Clock::now());

            if (nt == 1) {
                t1_solve = solve_ms;
                t1_pcg = pcg_ms;
            }
            const double diff = (mu_wood - mu_pcg).norm() / mu_pcg.norm();
            std::printf(
                "  threads=%2d | Q^-1b=%5.2f ms (%.2fx) | PCG(%2d it)=%6.2f ms "
                "(%.2fx) | "
                "Woodbury=%5.2f ms (%.1fx vs 1T-PCG, diff=%.1e)\n",
                nt, solve_ms, t1_solve / solve_ms, pcg_it, pcg_ms,
                t1_pcg / pcg_ms, wood_ms, t1_pcg / wood_ms, diff);
            if (threads == 1) break;
        }
    }

    // 6. OpenMP TT-SVD + Incremental appendSnapshot (18 -> 19 x 117,912
    // snapshot tensor)
    std::printf(
        "\n--- 6. OpenMP TT-SVD & Incremental appendSnapshot (18 -> 19 x "
        "117,912 DOFs) ---\n");
    {
        const Eigen::Index K = 18, nz = 34, ny = 34, nx3 = 102;
        const Eigen::Index N = nz * ny * nx3;
        gpr::bo::RowMatrixXd U(K + 1, N);
        for (Eigen::Index k = 0; k <= K; ++k) {
            const double tk = static_cast<double>(k) / 18.0;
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
        const Eigen::VectorXd snap19 = U.row(K).transpose();
        double t1_tt = 0.0;
        for (int nt: {1, threads}) {
#ifdef _OPENMP
            omp_set_num_threads(nt);
#endif
            const auto t0 = Clock::now();
            const auto tt18 = gpr::bo::TensorTrain::ttSvd(
                U.data(), {K, nz, ny, nx3}, 1e-6, 16);
            const double tt_ms = ms(t0, Clock::now());
            if (nt == 1) t1_tt = tt_ms;

            const auto t1 = Clock::now();
            const auto tt19 = tt18.appendSnapshot(snap19, 1e-6, 16);
            const double inc_ms = ms(t1, Clock::now());

            Eigen::VectorXd e19 = Eigen::VectorXd::Zero(K + 1);
            e19[K] = 1.0;
            const double rec_err =
                (tt19.contractFirstMode(e19) - snap19).norm() / snap19.norm();
            std::printf(
                "  threads=%2d | Full TT-SVD(18)=%5.2f ms (%.2fx) | "
                "appendSnapshot(+1)=%5.2f ms (%.1fx vs full, rel_err=%.2e) | "
                "comp=%.1fx\n",
                nt, tt_ms, t1_tt / tt_ms, inc_ms, tt_ms / inc_ms, rec_err,
                tt19.compressionRatio());
            if (threads == 1) break;
        }
    }

    return 0;
}
