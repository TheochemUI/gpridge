// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file TileCholesky.h
 * @brief From-scratch tile-DAG Cholesky for distributed SPD factorisation.
 *        No Chameleon / DPLASMA / StarPU dependency -- pure C++ + MPI.
 *
 * The matrix is decomposed into B*B tiles. Tiles are distributed across
 * MPI ranks in a 1D row-cyclic pattern: tile (i, j) is owned by rank
 * (i mod nprocs). The factorisation runs the standard Cholesky DAG:
 *
 *     for j = 0 .. n_tiles - 1:
 *         (1) owner of (j, j) factors L_jj = chol(A_jj) and broadcasts it
 *         (2) for each i > j: owner of (i, j) computes
 *                 L_ij = A_ij @ L_jj^{-T}
 *             then broadcasts the panel column to ranks owning rows i..
 *         (3) for each (i, k) with j < k <= i: owner of (i, k) updates
 *                 A_ik -= L_ij @ L_kj^T
 *
 * Bit-deterministic across rank counts because (a) tile ownership is a
 * fixed function of (i, j, nprocs), (b) each tile-level kernel runs on
 * exactly one rank with deterministic Eigen LLT / dgemm calls, (c)
 * cross-rank communication is point-to-point Bcast, never SUM-reduction.
 *
 * Reference: Buttari et al., "A class of parallel tiled linear algebra
 * algorithms for multicore architectures", PARCO 2009; Kurzak et al.,
 * "Scheduling dense linear algebra operations on multicore processors",
 * CCPE 22, 2010. The DAG-scheduling layer here is static (left-looking
 * panel-by-panel), not dynamic; that suffices for determinism and
 * matches the algorithm Ballard-Demmel-Holtz-Schwartz 2010 prove
 * communication-optimal for SPD factorisation.
 */

#ifndef GPR_LINALG_TILE_CHOLESKY_H_
#define GPR_LINALG_TILE_CHOLESKY_H_

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <cassert>
#include <stdexcept>
#include <vector>

#include "../../backend/Macros.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

namespace gpr {
namespace linalg {

class TileCholesky {
public:
    TileCholesky(int n, int tile_size, int nprocs, int rank)
        : n_(n),
          mb_(tile_size > 0 ? tile_size : 64),
          nprocs_(nprocs > 0 ? nprocs : 1),
          rank_(rank)
    {
        if (rank_ < 0 || rank_ >= nprocs_)
            throw std::invalid_argument(
                "tile Cholesky rank is outside the process group");
#ifndef GPR_HAVE_MPI
        // Panel broadcasts are compiled out, so a second rank would factor
        // only the rows it owns and report success.
        if (nprocs_ > 1)
            throw std::invalid_argument(
                "tile Cholesky across ranks requires MPI");
#endif
        n_tiles_ = (n_ + mb_ - 1) / mb_;
        tiles_.assign(static_cast<size_t>(n_tiles_) * n_tiles_, EigenMatrix());
    }

    /// Tile owner is a deterministic function of (i, nprocs).
    [[nodiscard]] int owner_of(int i_tile) const noexcept
    {
        return i_tile % nprocs_;
    }

    /// Linear index into the tiles_ vector.
    [[nodiscard]] size_t index(int i, int j) const noexcept
    {
        return static_cast<size_t>(i) * n_tiles_ + j;
    }

    /// Tile size at (i, j) accounting for the trailing remainder.
    [[nodiscard]] int rows_of(int i_tile) const noexcept
    {
        return (i_tile == n_tiles_ - 1) ? n_ - i_tile * mb_ : mb_;
    }

    /// Load the input symmetric matrix C (replicated on every rank) into
    /// the tile array. Each rank stores only the tiles it owns; remaining
    /// tiles stay empty. The caller passes C in dense ColMajor form.
    void load(const EigenMatrix& C)
    {
        assert(C.rows() == n_ && C.cols() == n_);
        for (int i = 0; i < n_tiles_; ++i) {
            const int owner = owner_of(i);
            if (owner != rank_) continue;
            for (int j = 0; j <= i; ++j) {
                const int br = rows_of(i);
                const int bc = rows_of(j);
                tiles_[index(i, j)] = C.block(i * mb_, j * mb_, br, bc);
            }
        }
    }

    /// Factor the SPD matrix in place. Returns true on success, false on
    /// non-PD diagonal tile (caller can retry with extra jitter).
    [[nodiscard]] bool factor()
    {
        for (int j = 0; j < n_tiles_; ++j) {
            // Step 1: owner of (j,j) factors the diagonal tile in place.
            const int diag_owner = owner_of(j);
            const int bj = rows_of(j);
            EigenMatrix L_jj(bj, bj);
            int ok = 1;
            if (diag_owner == rank_) {
                EigenMatrix& A_jj = tiles_[index(j, j)];
                Eigen::LLT<EigenMatrix> llt(A_jj);
                if (llt.info() == Eigen::NumericalIssue) ok = 0;
                if (ok) {
                    A_jj = llt.matrixL();
                    L_jj = A_jj;
                }
            }
#ifdef GPR_HAVE_MPI
            if (nprocs_ > 1) {
                // Every rank enters this broadcast, including when the
                // diagonal tile is not positive definite.
                MPI_Bcast(&ok, 1, MPI_INT, diag_owner, MPI_COMM_WORLD);
                if (ok) {
                    MPI_Bcast(L_jj.data(), bj * bj, MPI_DOUBLE, diag_owner,
                              MPI_COMM_WORLD);
                }
            }
#endif
            if (!ok) return false;

            // Step 2: panel-column solve. Owner of each (i, j) for i > j
            // computes L_ij = A_ij @ L_jj^{-T}.
            for (int i = j + 1; i < n_tiles_; ++i) {
                const int panel_owner = owner_of(i);
                if (panel_owner != rank_) continue;
                const int bi = rows_of(i);
                EigenMatrix& A_ij = tiles_[index(i, j)];
                // Solve A_ij L_jj^T = L_ij  <=>  L_jj X^T = A_ij^T
                A_ij = L_jj.template triangularView<Eigen::Lower>()
                           .transpose()
                           .template solve<Eigen::OnTheRight>(A_ij);
                (void)bi;
            }

            // Step 3: trailing update. For each (i, k) with j < k <= i:
            // A_ik -= L_ij @ L_kj^T. Each rank performs the update for the
            // tiles it owns; the panel-column tiles needed (L_ij, L_kj) for
            // the current j may live on other ranks, so broadcast the
            // panel column from each row-owner.
            std::vector<EigenMatrix> panel_col(n_tiles_);
            for (int i = j + 1; i < n_tiles_; ++i) {
                const int panel_owner = owner_of(i);
                const int bi = rows_of(i);
                panel_col[i].resize(bi, bj);
                if (panel_owner == rank_) {
                    panel_col[i] = tiles_[index(i, j)];
                }
#ifdef GPR_HAVE_MPI
                if (nprocs_ > 1) {
                    MPI_Bcast(panel_col[i].data(), bi * bj, MPI_DOUBLE,
                              panel_owner, MPI_COMM_WORLD);
                }
#endif
            }

            for (int i = j + 1; i < n_tiles_; ++i) {
                const int row_owner = owner_of(i);
                if (row_owner != rank_) continue;
                for (int k = j + 1; k <= i; ++k) {
                    EigenMatrix& A_ik = tiles_[index(i, k)];
                    A_ik.noalias() -= panel_col[i] * panel_col[k].transpose();
                }
            }
        }
        return true;
    }

    /// Gather the factor L (lower triangle) into a replicated dense matrix
    /// on every rank. Used by callers that downstream consume L densely;
    /// avoid in tight inner loops.
    [[nodiscard]] EigenMatrix gather_L() const
    {
        EigenMatrix L = EigenMatrix::Zero(n_, n_);
        for (int i = 0; i < n_tiles_; ++i) {
            for (int j = 0; j <= i; ++j) {
                const int owner = owner_of(i);
                const int br = rows_of(i);
                const int bc = rows_of(j);
                EigenMatrix tile(br, bc);
                if (owner == rank_) {
                    tile = tiles_[index(i, j)];
                }
#ifdef GPR_HAVE_MPI
                if (nprocs_ > 1) {
                    MPI_Bcast(tile.data(), br * bc, MPI_DOUBLE, owner,
                              MPI_COMM_WORLD);
                }
#endif
                L.block(i * mb_, j * mb_, br, bc) = tile;
            }
        }
        return L;
    }

    /// Triangular solve L x = b. b is replicated; result is replicated.
    /// Iterates tiles in row order; intra-row contributions are computed
    /// by row owner, broadcast, then applied. Bit-deterministic.
    [[nodiscard]] Eigen::VectorXd solve_lower(const Eigen::VectorXd& b) const
    {
        Eigen::VectorXd x = b;
        for (int i = 0; i < n_tiles_; ++i) {
            const int br = rows_of(i);
            const int row_start = i * mb_;
            const int owner = owner_of(i);
            Eigen::VectorXd x_i(br);
            if (owner == rank_) {
                Eigen::VectorXd rhs = x.segment(row_start, br);
                for (int j = 0; j < i; ++j) {
                    const int bc = rows_of(j);
                    const int col_start = j * mb_;
                    rhs.noalias() -=
                        tiles_[index(i, j)] * x.segment(col_start, bc);
                }
                x_i = tiles_[index(i, i)]
                          .template triangularView<Eigen::Lower>()
                          .solve(rhs);
            }
#ifdef GPR_HAVE_MPI
            if (nprocs_ > 1) {
                MPI_Bcast(x_i.data(), br, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            }
#endif
            x.segment(row_start, br) = x_i;
        }
        return x;
    }

    /// Triangular solve L^T x = b.
    [[nodiscard]] Eigen::VectorXd solve_upper(const Eigen::VectorXd& b) const
    {
        Eigen::VectorXd x = b;
        for (int i = n_tiles_ - 1; i >= 0; --i) {
            const int br = rows_of(i);
            const int row_start = i * mb_;
            const int owner = owner_of(i);
            Eigen::VectorXd x_i(br);
            Eigen::VectorXd rhs;
            if (owner == rank_) rhs = x.segment(row_start, br);
            for (int j = i + 1; j < n_tiles_; ++j) {
                const int bc = rows_of(j);
                const int col_start = j * mb_;
                // L^T_ij = L_ji^T. Row j owns that tile, so every rank
                // enters the broadcast, not only the owner of row i.
                EigenMatrix L_ji_T(br, bc);
                if (owner_of(j) == rank_) {
                    L_ji_T = tiles_[index(j, i)].transpose();
                }
#ifdef GPR_HAVE_MPI
                if (nprocs_ > 1) {
                    MPI_Bcast(L_ji_T.data(), br * bc, MPI_DOUBLE, owner_of(j),
                              MPI_COMM_WORLD);
                }
#endif
                if (owner == rank_)
                    rhs.noalias() -= L_ji_T * x.segment(col_start, bc);
            }
            if (owner == rank_) {
                x_i = tiles_[index(i, i)]
                          .template triangularView<Eigen::Lower>()
                          .transpose()
                          .solve(rhs);
            }
#ifdef GPR_HAVE_MPI
            if (nprocs_ > 1) {
                MPI_Bcast(x_i.data(), br, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            }
#endif
            x.segment(row_start, br) = x_i;
        }
        return x;
    }

    [[nodiscard]] int n() const noexcept
    {
        return n_;
    }
    [[nodiscard]] int tile_size() const noexcept
    {
        return mb_;
    }
    [[nodiscard]] int n_tiles() const noexcept
    {
        return n_tiles_;
    }

private:
    int n_;
    int mb_;
    int nprocs_;
    int rank_;
    int n_tiles_;
    std::vector<EigenMatrix> tiles_;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_TILE_CHOLESKY_H_
