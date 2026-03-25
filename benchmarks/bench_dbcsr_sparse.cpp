// SPDX-License-Identifier: MIT
// Benchmark: DBCSR sparse precision matrix vs dense Eigen
// for the GP gradient inner loop operations.
//
// The gradient computation repeats for each hyperparameter:
//   1. trace(P * DK)   -- trace of sparse-dense product
//   2. alpha^T DK alpha -- quadratic form (uses sparse P indirectly via alpha = P*y)
//
// If P is sparse (thresholded K^{-1}), these operations can be O(nnz)
// instead of O(n^2). This benchmark measures the actual speedup.
//
// Build: pixi run -e dbcsr meson compile -C builddir bench_dbcsr_sparse
// Run:   ./builddir/benchmarks/bench_dbcsr_sparse

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include <mpi.h>
#include "dbcsr.h"

using EigenMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

// Generate a random SPD matrix with known sparsity in its inverse
static EigenMatrix generate_test_matrix(int n, std::mt19937& rng)
{
    // Diagonal-dominant random SPD: K = A*A^T + n*I
    // This gives a well-conditioned K whose inverse has off-diagonal decay
    std::normal_distribution<double> dist(0.0, 1.0 / std::sqrt(n));
    EigenMatrix A(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            A(i, j) = dist(rng);

    EigenMatrix K = A * A.transpose();
    K.diagonal().array() += static_cast<double>(n);
    return K;
}

// Threshold a dense matrix to create sparsity
static int threshold_matrix(const EigenMatrix& M, double tol, EigenMatrix& M_sparse)
{
    M_sparse = M;
    int nnz = 0;
    double max_val = M.cwiseAbs().maxCoeff();
    for (int i = 0; i < M.rows(); ++i) {
        for (int j = 0; j < M.cols(); ++j) {
            if (std::abs(M(i, j)) < tol * max_val) {
                M_sparse(i, j) = 0.0;
            } else {
                ++nnz;
            }
        }
    }
    return nnz;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    // DBCSR requires a cartesian communicator (2D process grid)
    int dims[2] = {1, 1};
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);

    int io_unit = 6;  // stdout in Fortran
    c_dbcsr_init_lib(cart_comm, &io_unit);

    std::cout << "=== DBCSR Sparse Precision Matrix Benchmark ===" << std::endl;
    std::cout << std::endl;

    std::mt19937 rng(42);

    for (int n : {50, 100, 200, 400}) {
        EigenMatrix K = generate_test_matrix(n, rng);

        // Compute P = K^{-1} via Cholesky
        Eigen::LLT<EigenMatrix> llt(K);
        EigenMatrix P = llt.solve(EigenMatrix::Identity(n, n));

        // Threshold P to create sparsity
        EigenMatrix P_sparse;
        int nnz = threshold_matrix(P, 1e-4, P_sparse);
        double fill = static_cast<double>(nnz) / (n * n) * 100.0;

        // Generate a random DK (derivative kernel matrix, symmetric)
        EigenMatrix DK(n, n);
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j) {
                double v = std::normal_distribution<>(0, 1.0)(rng);
                DK(i, j) = v;
                DK(j, i) = v;
            }

        // Generate random y and compute alpha = P*y
        Eigen::VectorXd y(n);
        for (int i = 0; i < n; ++i) y(i) = std::normal_distribution<>(0, 1.0)(rng);
        Eigen::VectorXd alpha = P * y;

        // --- Dense operations (Eigen) ---
        int n_repeats = 100;

        auto t0 = std::chrono::high_resolution_clock::now();
        double trace_dense = 0;
        for (int rep = 0; rep < n_repeats; ++rep) {
            // trace(P * DK) = sum(P .* DK)
            trace_dense = (P.array() * DK.array()).sum();
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double dense_trace_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / static_cast<double>(n_repeats);

        t0 = std::chrono::high_resolution_clock::now();
        double quad_dense = 0;
        for (int rep = 0; rep < n_repeats; ++rep) {
            // alpha^T DK alpha
            Eigen::VectorXd DKa = DK * alpha;
            quad_dense = alpha.dot(DKa);
        }
        t1 = std::chrono::high_resolution_clock::now();
        double dense_quad_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / static_cast<double>(n_repeats);

        // --- Sparse operations (thresholded, still using Eigen but only nonzero entries) ---
        t0 = std::chrono::high_resolution_clock::now();
        double trace_sparse = 0;
        for (int rep = 0; rep < n_repeats; ++rep) {
            // trace(P_sparse * DK) = sum over nonzero P entries
            double tr = 0;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    if (P_sparse(i, j) != 0.0)
                        tr += P_sparse(i, j) * DK(i, j);
            trace_sparse = tr;
        }
        t1 = std::chrono::high_resolution_clock::now();
        double sparse_trace_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / static_cast<double>(n_repeats);

        // --- DBCSR operations ---
        // Create DBCSR distribution for single process
        dbcsr_distribution dist;
        int row_dist[1] = {0};
        int col_dist[1] = {0};
        c_dbcsr_distribution_new(&dist, cart_comm, row_dist, 1, col_dist, 1);

        // Create DBCSR matrix for P_sparse
        int row_blk_sizes[1] = {n};
        int col_blk_sizes[1] = {n};

        dbcsr_matrix dbcsr_P;
        int dtype = dbcsr_type_real_8;
        c_dbcsr_create_new(&dbcsr_P, "P", dist, dbcsr_type_no_symmetry,
                           row_blk_sizes, 1, col_blk_sizes, 1,
                           nullptr, &dtype, nullptr, nullptr, nullptr, nullptr);

        // Put the thresholded P block
        int row = 0, col = 0;
        c_dbcsr_put_block2d_d(dbcsr_P, row, col, P_sparse.data(), n, n, nullptr, nullptr);
        c_dbcsr_finalize(dbcsr_P);

        // Create DBCSR matrix for DK
        dbcsr_matrix dbcsr_DK;
        c_dbcsr_create_new(&dbcsr_DK, "DK", dist, dbcsr_type_no_symmetry,
                           row_blk_sizes, 1, col_blk_sizes, 1,
                           nullptr, &dtype, nullptr, nullptr, nullptr, nullptr);
        c_dbcsr_put_block2d_d(dbcsr_DK, row, col, DK.data(), n, n, nullptr, nullptr);
        c_dbcsr_finalize(dbcsr_DK);

        // Create result matrix
        dbcsr_matrix dbcsr_result;
        c_dbcsr_create_new(&dbcsr_result, "result", dist, dbcsr_type_no_symmetry,
                           row_blk_sizes, 1, col_blk_sizes, 1,
                           nullptr, &dtype, nullptr, nullptr, nullptr, nullptr);

        t0 = std::chrono::high_resolution_clock::now();
        double trace_dbcsr = 0;
        for (int rep = 0; rep < n_repeats; ++rep) {
            // C = alpha * A * B + beta * C
            c_dbcsr_multiply('N', 'N', 1.0, dbcsr_P, dbcsr_DK, 0.0, dbcsr_result,
                             nullptr, nullptr, nullptr, nullptr,
                             nullptr, nullptr, nullptr, nullptr, nullptr);
            c_dbcsr_trace_d(dbcsr_result, &trace_dbcsr);
        }
        t1 = std::chrono::high_resolution_clock::now();
        double dbcsr_trace_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / static_cast<double>(n_repeats);

        // Cleanup DBCSR
        c_dbcsr_release(&dbcsr_result);
        c_dbcsr_release(&dbcsr_DK);
        c_dbcsr_release(&dbcsr_P);
        c_dbcsr_distribution_release(&dist);

        // Report
        std::cout << "n=" << std::setw(4) << n
                  << "  fill=" << std::fixed << std::setprecision(1) << std::setw(5) << fill << "%"
                  << "  nnz=" << std::setw(8) << nnz
                  << std::endl;
        std::cout << "  trace(P*DK):  dense=" << std::setw(8) << std::setprecision(1) << dense_trace_us << "us"
                  << "  sparse=" << std::setw(8) << sparse_trace_us << "us"
                  << "  dbcsr=" << std::setw(8) << dbcsr_trace_us << "us"
                  << "  speedup_sparse=" << std::setprecision(2) << dense_trace_us / sparse_trace_us << "x"
                  << "  speedup_dbcsr=" << dense_trace_us / dbcsr_trace_us << "x"
                  << std::endl;
        std::cout << "  alpha^T DK alpha: dense=" << std::setw(8) << std::setprecision(1) << dense_quad_us << "us"
                  << std::endl;

        // Verify correctness
        double trace_err = std::abs(trace_dense - trace_sparse) / std::abs(trace_dense);
        double trace_err_dbcsr = std::abs(trace_dense - trace_dbcsr) / std::abs(trace_dense);
        std::cout << "  trace error: sparse=" << std::scientific << trace_err
                  << "  dbcsr=" << trace_err_dbcsr << std::endl;
        std::cout << std::endl;
    }

    c_dbcsr_finalize_lib();
    MPI_Finalize();
    return 0;
}
