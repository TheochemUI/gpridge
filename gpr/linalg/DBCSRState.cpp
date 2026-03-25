// SPDX-License-Identifier: MIT
#include "DBCSRState.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace gpr {
namespace linalg {

DBCSRState& DBCSRState::instance()
{
    static DBCSRState inst;
    return inst;
}

DBCSRState::DBCSRState()
{
    initMPI();
    initDBCSR();
    initCHOLMOD();
}

DBCSRState::~DBCSRState()
{
    if (has_cached_P_) {
        c_dbcsr_release(&cached_P_);
    }
    if (dist_) {
        c_dbcsr_distribution_release(&dist_);
    }
    if (dbcsr_initialized_) {
        c_dbcsr_finalize_lib();
    }
    if (cholmod_initialized_) {
        cholmod_finish(&cholmod_c_);
    }
    if (cart_comm_ != MPI_COMM_NULL) {
        MPI_Comm_free(&cart_comm_);
    }
    if (mpi_initialized_) {
        MPI_Finalize();
    }
}

void DBCSRState::initMPI()
{
    int already_init = 0;
    MPI_Initialized(&already_init);
    if (!already_init) {
        MPI_Init(nullptr, nullptr);
        mpi_initialized_ = true;
    }

    int dims[2] = {0, 0};
    int nprocs;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Dims_create(nprocs, 2, dims);
    int periods[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm_);
}

void DBCSRState::initDBCSR()
{
    int io_unit = -1;  // suppress DBCSR output
    c_dbcsr_init_lib(cart_comm_, &io_unit);
    dbcsr_initialized_ = true;
}

void DBCSRState::initCHOLMOD()
{
    cholmod_start(&cholmod_c_);
    cholmod_initialized_ = true;
}

void DBCSRState::setBlockStructure(int n_blocks, int block_size)
{
    n_blocks_ = n_blocks;
    block_size_ = block_size;

    blk_sizes_.assign(n_blocks, block_size);

    // Round-robin distribution across MPI processes
    int nprocs;
    MPI_Comm_size(cart_comm_, &nprocs);
    int grid_dims[2];
    int grid_periods[2], grid_coords[2];
    MPI_Cart_get(cart_comm_, 2, grid_dims, grid_periods, grid_coords);

    row_dist_.resize(n_blocks);
    col_dist_.resize(n_blocks);
    for (int i = 0; i < n_blocks; ++i) {
        row_dist_[i] = i % grid_dims[0];
        col_dist_[i] = i % grid_dims[1];
    }

    if (dist_) c_dbcsr_distribution_release(&dist_);
    c_dbcsr_distribution_new(&dist_, cart_comm_,
                             row_dist_.data(), n_blocks,
                             col_dist_.data(), n_blocks);
}

cholmod_sparse* DBCSRState::eigenToCholmod(const EigenMatrix& A)
{
    int n = static_cast<int>(A.rows());
    assert(A.rows() == A.cols());

    // Count nonzeros (for dense matrix, all n^2)
    int nnz = n * n;

    // Allocate triplet
    cholmod_triplet* T = cholmod_allocate_triplet(
        n, n, nnz, 0 /* unsymmetric */, CHOLMOD_REAL, &cholmod_c_);

    int* Ti = static_cast<int*>(T->i);
    int* Tj = static_cast<int*>(T->j);
    double* Tx = static_cast<double*>(T->x);

    int k = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            Ti[k] = i;
            Tj[k] = j;
            Tx[k] = A(i, j);
            ++k;
        }
    }
    T->nnz = k;

    cholmod_sparse* S = cholmod_triplet_to_sparse(T, nnz, &cholmod_c_);
    cholmod_free_triplet(&T, &cholmod_c_);
    return S;
}

dbcsr_matrix DBCSRState::eigenToDBCSR(const EigenMatrix& A, const char* name,
                                       bool threshold)
{
    int n = static_cast<int>(A.rows());
    int nb = n_blocks_;
    int bs = block_size_;
    assert(n == nb * bs);

    int dtype = dbcsr_type_real_8;
    dbcsr_matrix m;
    c_dbcsr_create_new(&m, name, dist_, dbcsr_type_no_symmetry,
                       blk_sizes_.data(), nb, blk_sizes_.data(), nb,
                       nullptr, &dtype, nullptr, nullptr, nullptr, nullptr);

    // Compute block norms if thresholding
    double max_bnorm = 0;
    std::vector<double> bnorms;
    if (threshold) {
        bnorms.resize(nb * nb, 0);
        for (int bi = 0; bi < nb; ++bi) {
            for (int bj = 0; bj < nb; ++bj) {
                double ns = 0;
                for (int di = 0; di < bs; ++di)
                    for (int dj = 0; dj < bs; ++dj) {
                        double v = A(bi*bs+di, bj*bs+dj);
                        ns += v * v;
                    }
                double bn = std::sqrt(ns);
                bnorms[bi * nb + bj] = bn;
                if (bn > max_bnorm) max_bnorm = bn;
            }
        }
    }

    int rank;
    MPI_Comm_rank(cart_comm_, &rank);
    int grid_dims[2], grid_periods[2], grid_coords[2];
    MPI_Cart_get(cart_comm_, 2, grid_dims, grid_periods, grid_coords);

    std::vector<double> buf(bs * bs);
    for (int bi = 0; bi < nb; ++bi) {
        for (int bj = 0; bj < nb; ++bj) {
            if (row_dist_[bi] != grid_coords[0] || col_dist_[bj] != grid_coords[1])
                continue;

            if (threshold && bnorms[bi * nb + bj] <= block_threshold_ * max_bnorm)
                continue;

            for (int dj = 0; dj < bs; ++dj)
                for (int di = 0; di < bs; ++di)
                    buf[di + dj * bs] = A(bi*bs+di, bj*bs+dj);

            c_dbcsr_put_block2d_d(m, bi, bj, buf.data(), bs, bs, nullptr, nullptr);
        }
    }
    c_dbcsr_finalize(m);
    return m;
}

EigenMatrix DBCSRState::dbcsrToEigen(dbcsr_matrix m, int n)
{
    EigenMatrix result = EigenMatrix::Zero(n, n);
    int nb = n_blocks_;
    int bs = block_size_;

    // Iterate over blocks using 2D block API
    dbcsr_iterator iter;
    c_dbcsr_iterator_start(&iter, m, nullptr, nullptr, nullptr, nullptr, nullptr);

    int row, col, row_size, col_size;
    bool transposed;
    double* block_data;
    while (c_dbcsr_iterator_blocks_left(iter)) {
        c_dbcsr_iterator_next_2d_block_d(iter, &row, &col, &block_data,
                                          &transposed, nullptr, &row_size, &col_size,
                                          nullptr, nullptr);
        for (int dj = 0; dj < col_size; ++dj)
            for (int di = 0; di < row_size; ++di)
                result(row * bs + di, col * bs + dj) = block_data[di + dj * row_size];
    }
    c_dbcsr_iterator_stop(&iter);

    // Allreduce across MPI (each process has a subset of blocks)
    EigenMatrix global = EigenMatrix::Zero(n, n);
    MPI_Allreduce(result.data(), global.data(), n * n, MPI_DOUBLE, MPI_SUM, cart_comm_);
    return global;
}

Eigen::VectorXd DBCSRState::cholmodToEigenVec(cholmod_dense* x, int n)
{
    Eigen::VectorXd result(n);
    double* xdata = static_cast<double*>(x->x);
    for (int i = 0; i < n; ++i) result(i) = xdata[i];
    return result;
}

void DBCSRState::freeCholmod(cholmod_sparse* A)
{
    cholmod_free_sparse(&A, &cholmod_c_);
}

void DBCSRState::cacheCholmodFactor(cholmod_factor* f)
{
    if (cached_factor_) {
        cholmod_free_factor(&cached_factor_, &cholmod_c_);
    }
    cached_factor_ = f;
}

void DBCSRState::cachePrecisionDBCSR(dbcsr_matrix P)
{
    if (has_cached_P_) {
        c_dbcsr_release(&cached_P_);
    }
    cached_P_ = P;
    has_cached_P_ = true;
}

}  // namespace linalg
}  // namespace gpr
