// SPDX-License-Identifier: MIT
// Benchmark: DBCSR block-sparse trace(P * DK) using c_dbcsr_dot
// vs dense Eigen element-wise sum.
//
// Key fix: use c_dbcsr_dot (O(nnz)) instead of c_dbcsr_multiply + trace.
// trace(A * B) = sum(A_ij * B_ij) = dbcsr_dot(A, B) for symmetric A,B.
//
// Run: mpirun -np 1 ./bench_dbcsr_sparse   (single process)
//      mpirun -np 4 ./bench_dbcsr_sparse   (4-way MPI parallel)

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

static EigenMatrix generate_block_decaying_spd(int n_blocks, int block_size, double decay_rate,
                                                std::mt19937& rng)
{
    int n = n_blocks * block_size;
    EigenMatrix K = EigenMatrix::Zero(n, n);
    std::normal_distribution<double> dist(0.0, 1.0);

    for (int bi = 0; bi < n_blocks; ++bi) {
        for (int bj = 0; bj < n_blocks; ++bj) {
            double scale = std::exp(-decay_rate * std::abs(bi - bj));
            if (scale < 1e-12) continue;
            for (int di = 0; di < block_size; ++di)
                for (int dj = 0; dj < block_size; ++dj)
                    K(bi * block_size + di, bj * block_size + dj) += scale * dist(rng) / n;
        }
    }
    EigenMatrix KtK = K * K.transpose();
    KtK.diagonal().array() += static_cast<double>(n);
    return KtK;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int nprocs, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Create 2D cartesian grid for DBCSR
    int grid_dims[2] = {0, 0};
    MPI_Dims_create(nprocs, 2, grid_dims);
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, grid_dims, periods, 0, &cart_comm);

    int io_unit = (rank == 0) ? 6 : -1;  // only rank 0 prints
    c_dbcsr_init_lib(cart_comm, &io_unit);

    if (rank == 0) {
        std::cout << "=== DBCSR Block-Sparse Benchmark (dot product) ===" << std::endl;
        std::cout << "MPI processes: " << nprocs
                  << "  grid: " << grid_dims[0] << "x" << grid_dims[1] << std::endl;
        std::cout << std::endl;
    }

    std::mt19937 rng(42);
    int block_size = 7;  // CuH2: energy + 6 derivatives

    struct TestCase { int n_blocks; double decay; };
    std::vector<TestCase> cases = {
        {10, 0.3}, {20, 0.3}, {40, 0.3}, {60, 0.3}, {80, 0.3},
        {10, 0.1}, {20, 0.1}, {40, 0.1}, {60, 0.1}, {80, 0.1},
        {10, 0.05}, {20, 0.05}, {40, 0.05}, {60, 0.05}, {80, 0.05},
    };

    for (auto& tc : cases) {
        int n_blocks = tc.n_blocks;
        double decay_rate = tc.decay;
        int n = n_blocks * block_size;
        int n_repeats = (n < 500) ? 50 : ((n < 2000) ? 10 : 3);

        // Generate test matrices (all ranks generate same data with same seed)
        rng.seed(42 + n_blocks);
        EigenMatrix K = generate_block_decaying_spd(n_blocks, block_size, decay_rate, rng);
        Eigen::LLT<EigenMatrix> llt(K);
        EigenMatrix P = llt.solve(EigenMatrix::Identity(n, n));

        // Compute block norms for thresholding
        double block_threshold = 1e-4;
        double max_block_norm = 0;
        std::vector<std::vector<double>> block_norms(n_blocks, std::vector<double>(n_blocks));
        for (int bi = 0; bi < n_blocks; ++bi)
            for (int bj = 0; bj < n_blocks; ++bj) {
                double ns = 0;
                for (int di = 0; di < block_size; ++di)
                    for (int dj = 0; dj < block_size; ++dj) {
                        double v = P(bi*block_size+di, bj*block_size+dj);
                        ns += v*v;
                    }
                block_norms[bi][bj] = std::sqrt(ns);
                max_block_norm = std::max(max_block_norm, block_norms[bi][bj]);
            }

        int nnz_blocks = 0;
        for (int bi = 0; bi < n_blocks; ++bi)
            for (int bj = 0; bj < n_blocks; ++bj)
                if (block_norms[bi][bj] > block_threshold * max_block_norm)
                    ++nnz_blocks;
        double block_fill = 100.0 * nnz_blocks / (n_blocks * n_blocks);

        // Generate symmetric DK
        rng.seed(123 + n_blocks);
        EigenMatrix DK(n, n);
        for (int i = 0; i < n; ++i)
            for (int j = i; j < n; ++j) {
                double v = std::normal_distribution<>(0, 1.0)(rng);
                DK(i,j) = v; DK(j,i) = v;
            }

        // --- Dense Eigen: trace(P * DK) = sum(P .* DK) ---
        double trace_dense = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int rep = 0; rep < n_repeats; ++rep)
            trace_dense = (P.array() * DK.array()).sum();
        auto t1 = std::chrono::high_resolution_clock::now();
        double dense_us = std::chrono::duration_cast<std::chrono::microseconds>(t1-t0).count()
                          / static_cast<double>(n_repeats);

        // --- DBCSR: c_dbcsr_dot(P_sparse, DK) ---
        // Distribution: blocks assigned round-robin to processes
        std::vector<int> row_dist(n_blocks), col_dist(n_blocks);
        for (int i = 0; i < n_blocks; ++i) {
            row_dist[i] = i % grid_dims[0];
            col_dist[i] = i % grid_dims[1];
        }
        dbcsr_distribution dist;
        c_dbcsr_distribution_new(&dist, cart_comm, row_dist.data(), n_blocks,
                                 col_dist.data(), n_blocks);

        std::vector<int> blk_sizes(n_blocks, block_size);
        int dtype = dbcsr_type_real_8;

        // P: sparse (only nonzero blocks)
        dbcsr_matrix dbcsr_P;
        c_dbcsr_create_new(&dbcsr_P, "P", dist, dbcsr_type_symmetric,
                           blk_sizes.data(), n_blocks, blk_sizes.data(), n_blocks,
                           nullptr, &dtype, nullptr, nullptr, nullptr, nullptr);

        std::vector<double> buf(block_size * block_size);
        int blocks_stored = 0;
        int my_coords[2];
        MPI_Cart_coords(cart_comm, rank, 2, my_coords);

        for (int bi = 0; bi < n_blocks; ++bi) {
            for (int bj = bi; bj < n_blocks; ++bj) {  // symmetric: upper triangle
                // Only store if this block belongs to this process
                if (row_dist[bi] != my_coords[0] || col_dist[bj] != my_coords[1])
                    continue;
                if (block_norms[bi][bj] <= block_threshold * max_block_norm)
                    continue;
                for (int dj = 0; dj < block_size; ++dj)
                    for (int di = 0; di < block_size; ++di)
                        buf[di + dj*block_size] = P(bi*block_size+di, bj*block_size+dj);
                c_dbcsr_put_block2d_d(dbcsr_P, bi, bj, buf.data(),
                                      block_size, block_size, nullptr, nullptr);
                ++blocks_stored;
            }
        }
        c_dbcsr_finalize(dbcsr_P);

        // DK: dense (all blocks)
        dbcsr_matrix dbcsr_DK;
        c_dbcsr_create_new(&dbcsr_DK, "DK", dist, dbcsr_type_symmetric,
                           blk_sizes.data(), n_blocks, blk_sizes.data(), n_blocks,
                           nullptr, &dtype, nullptr, nullptr, nullptr, nullptr);
        for (int bi = 0; bi < n_blocks; ++bi) {
            for (int bj = bi; bj < n_blocks; ++bj) {
                if (row_dist[bi] != my_coords[0] || col_dist[bj] != my_coords[1])
                    continue;
                for (int dj = 0; dj < block_size; ++dj)
                    for (int di = 0; di < block_size; ++di)
                        buf[di + dj*block_size] = DK(bi*block_size+di, bj*block_size+dj);
                c_dbcsr_put_block2d_d(dbcsr_DK, bi, bj, buf.data(),
                                      block_size, block_size, nullptr, nullptr);
            }
        }
        c_dbcsr_finalize(dbcsr_DK);

        // Benchmark: c_dbcsr_dot (trace of element-wise product)
        double trace_dbcsr = 0;
        MPI_Barrier(cart_comm);
        t0 = std::chrono::high_resolution_clock::now();
        for (int rep = 0; rep < n_repeats; ++rep)
            c_dbcsr_dot_d(dbcsr_P, dbcsr_DK, &trace_dbcsr);
        MPI_Barrier(cart_comm);
        t1 = std::chrono::high_resolution_clock::now();
        double dbcsr_us = std::chrono::duration_cast<std::chrono::microseconds>(t1-t0).count()
                          / static_cast<double>(n_repeats);

        c_dbcsr_release(&dbcsr_DK);
        c_dbcsr_release(&dbcsr_P);
        c_dbcsr_distribution_release(&dist);

        if (rank == 0) {
            double err = std::abs(trace_dense - trace_dbcsr) / (std::abs(trace_dense) + 1e-30);
            double speedup = dense_us / dbcsr_us;
            std::cout << "nblk=" << std::setw(4) << n_blocks
                      << "  n=" << std::setw(5) << n
                      << "  decay=" << std::fixed << std::setprecision(2) << decay_rate
                      << "  fill=" << std::setprecision(1) << std::setw(5) << block_fill << "%"
                      << "  dense=" << std::setw(9) << std::setprecision(1) << dense_us << "us"
                      << "  dbcsr=" << std::setw(9) << dbcsr_us << "us"
                      << "  speedup=" << std::setprecision(2) << std::setw(6) << speedup << "x"
                      << "  err=" << std::scientific << err
                      << std::endl;
        }
    }

    c_dbcsr_finalize_lib();
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}
