// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file CanonicalTriangular.h
 * @brief Triangular solves and Cholesky inverse whose floating-point result
 *        does not depend on the process grid.
 *
 * ScaLAPACK's pdtrsm and pdpotri choose their update and combine order from
 * the process grid, so the same factor yields different low-order bits at
 * different rank counts. The routines here fix the arithmetic instead:
 *
 *  - The matrices stay in the ScaLAPACK block-cyclic layout; tiles are the
 *    nb x nb blocks of that layout (nb is the descriptor block size, which
 *    does not depend on the rank count for a training matrix).
 *  - Every tile update runs on exactly one rank as a single dense kernel on
 *    a tile-shaped operand, so its rounding is a function of the tile
 *    contents and shape only.
 *  - A tile receives its updates one panel at a time in a fixed order
 *    (ascending panel index for forward substitution, descending for back
 *    substitution), never as a partial sum combined across ranks.
 *  - Communication moves whole tiles by broadcast along process rows and
 *    columns; no floating-point reduction crosses a rank boundary.
 *
 * The result is bit-identical for every process grid and rank count that
 * shares the block size.
 */

#ifndef GPR_LINALG_CANONICAL_TRIANGULAR_H_
#define GPR_LINALG_CANONICAL_TRIANGULAR_H_

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <utility>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include <mpi.h>

#include "DistributedState.h"

namespace gpr {
namespace linalg {
namespace canonical {

/// Tile geometry of an n x m block-cyclic matrix whose first block sits on
/// process (0, 0).
struct TileGeometry {
    int nb = 0, nprow = 1, npcol = 1, myrow = 0, mycol = 0;
    int tiles(int extent) const
    {
        return (extent + nb - 1) / nb;
    }
    int span(int tile, int extent) const
    {
        return std::min(nb, extent - tile * nb);
    }
    int ownerRow(int tile) const
    {
        return tile % nprow;
    }
    int ownerCol(int tile) const
    {
        return tile % npcol;
    }
};

inline TileGeometry geometryOf(DistributedState& st, const int* desc)
{
    if (desc[4] != desc[5] || desc[6] != 0 || desc[7] != 0)
        throw std::logic_error(
            "canonical triangular kernels need square blocks anchored at "
            "process (0, 0)");
    TileGeometry g;
    g.nb = desc[4];
    g.nprow = st.nprow();
    g.npcol = st.npcol();
    g.myrow = st.myrow();
    g.mycol = st.mycol();
    return g;
}

using TileMap = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;

inline TileMap tileAt(double* base, int lld, const TileGeometry& g, int row_tile,
                      int col_tile, int rows, int cols)
{
    return TileMap(base +
                       static_cast<std::size_t>(row_tile / g.nprow) * g.nb +
                       static_cast<std::size_t>(col_tile / g.npcol) * g.nb *
                           static_cast<std::size_t>(lld),
                   rows, cols, Eigen::OuterStride<>(lld));
}

enum class Triangle { Lower, Upper };

/**
 * Solves T X = B in place (X overwrites B) for a tiled triangular T.
 *
 * T is read on its stored triangle only. For Triangle::Lower the tile rows
 * are visited in ascending order (forward substitution) and for
 * Triangle::Upper in descending order (back substitution). When lower_rhs
 * is true, B holds a matrix whose tiles above the tile diagonal are zero
 * and only tiles on or below the diagonal of X are computed; this halves the
 * work for the inverse.
 *
 * Collective over the grid. T and B share the block size of their
 * descriptors; B has n rows and ncols columns.
 */
inline void trsm(DistributedState& st, Triangle triangle, const double* T,
                 const int* desc_t, double* B, const int* desc_b, int n,
                 int ncols, bool lower_rhs)
{
    if (n <= 0 || ncols <= 0) return;
    const TileGeometry g = geometryOf(st, desc_t);
    if (desc_b[4] != g.nb || desc_b[5] != g.nb)
        throw std::logic_error("canonical trsm needs matching block sizes");
    DistributedState::TileCommunicators comms = st.tile_communicators();
    const int lld_t = desc_t[8];
    const int lld_b = desc_b[8];
    const int row_tiles = g.tiles(n);
    const int col_tiles = g.tiles(ncols);
    const bool forward = triangle == Triangle::Lower;

    std::vector<int> my_col_tiles;
    for (int j = g.mycol; j < col_tiles; j += g.npcol) my_col_tiles.push_back(j);

    std::vector<double> diagonal, solved, panel;
    std::vector<int> active_cols, active_rows;
    std::vector<std::size_t> col_offset, row_offset;
    Eigen::MatrixXd scratch;

    for (int step = 0; step < row_tiles; ++step) {
        const int k = forward ? step : row_tiles - 1 - step;
        const int kr = g.ownerRow(k);
        const int kc = g.ownerCol(k);
        const int bk = g.span(k, n);

        // Right-hand-side tile columns of this process column that take part.
        active_cols.clear();
        col_offset.clear();
        std::size_t solved_size = 0;
        for (int j: my_col_tiles) {
            if (lower_rhs && j > k) continue;
            active_cols.push_back(j);
            col_offset.push_back(solved_size);
            solved_size +=
                static_cast<std::size_t>(bk) * g.span(j, ncols);
        }
        solved.assign(solved_size, 0.0);

        // Row k of the solution: the diagonal tile is shared along the
        // process row that owns the block row, each owner solves its tiles.
        if (g.myrow == kr) {
            diagonal.assign(static_cast<std::size_t>(bk) * bk, 0.0);
            if (g.mycol == kc) {
                TileMap source = tileAt(const_cast<double*>(T), lld_t, g, k, k,
                                        bk, bk);
                Eigen::Map<Eigen::MatrixXd>(diagonal.data(), bk, bk) = source;
            }
            MPI_Bcast(diagonal.data(), bk * bk, MPI_DOUBLE, kc, comms.row);
            Eigen::Map<const Eigen::MatrixXd> d(diagonal.data(), bk, bk);
            for (std::size_t q = 0; q < active_cols.size(); ++q) {
                const int j = active_cols[q];
                const int bj = g.span(j, ncols);
                TileMap target = tileAt(B, lld_b, g, k, j, bk, bj);
                scratch = target;
                if (forward)
                    d.triangularView<Eigen::Lower>().solveInPlace(scratch);
                else
                    d.triangularView<Eigen::Upper>().solveInPlace(scratch);
                target = scratch;
                Eigen::Map<Eigen::MatrixXd>(solved.data() + col_offset[q], bk,
                                            bj) = scratch;
            }
        }
        if (solved_size > 0)
            MPI_Bcast(solved.data(), static_cast<int>(solved_size), MPI_DOUBLE,
                      kr, comms.col);

        // Panel of T below (forward) or above (backward) the diagonal tile,
        // restricted to the tile rows of this process row.
        active_rows.clear();
        row_offset.clear();
        std::size_t panel_size = 0;
        const int first = forward ? k + 1 : 0;
        const int last = forward ? row_tiles : k;
        int start = first + ((g.myrow - first % g.nprow) + g.nprow) % g.nprow;
        for (int i = start; i < last; i += g.nprow) {
            active_rows.push_back(i);
            row_offset.push_back(panel_size);
            panel_size += static_cast<std::size_t>(g.span(i, n)) * bk;
        }
        if (active_rows.empty() || active_cols.empty()) {
            // Still participate in the row broadcast so that the process
            // row's collective counts agree.
        }
        panel.assign(panel_size, 0.0);
        if (g.mycol == kc) {
            for (std::size_t q = 0; q < active_rows.size(); ++q) {
                const int i = active_rows[q];
                const int bi = g.span(i, n);
                TileMap source =
                    tileAt(const_cast<double*>(T), lld_t, g, i, k, bi, bk);
                Eigen::Map<Eigen::MatrixXd>(panel.data() + row_offset[q], bi,
                                            bk) = source;
            }
        }
        if (panel_size > 0)
            MPI_Bcast(panel.data(), static_cast<int>(panel_size), MPI_DOUBLE,
                      kc, comms.row);

        // Update: B_ij -= T_ik X_kj. One dense kernel per output tile.
        const long updates = static_cast<long>(active_rows.size()) *
                             static_cast<long>(active_cols.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for (long u = 0; u < updates; ++u) {
            const std::size_t qi = static_cast<std::size_t>(u) / active_cols.size();
            const std::size_t qj = static_cast<std::size_t>(u) % active_cols.size();
            const int i = active_rows[qi];
            const int j = active_cols[qj];
            if (lower_rhs && j > i) continue;
            const int bi = g.span(i, n);
            const int bj = g.span(j, ncols);
            Eigen::Map<const Eigen::MatrixXd> p(panel.data() + row_offset[qi],
                                                bi, bk);
            Eigen::Map<const Eigen::MatrixXd> x(solved.data() + col_offset[qj],
                                                bk, bj);
            TileMap target = tileAt(B, lld_b, g, i, j, bi, bj);
            target.noalias() -= p * x;
        }
    }
}

/**
 * Returns U = L^T in the tile layout of L: tile (i, k) of U is the transpose
 * of tile (k, i) of L. Only the lower triangle of L is read. Collective.
 */
inline std::vector<double> transposeFactor(DistributedState& st, const double* L,
                                           const int* desc, int n)
{
    const TileGeometry g = geometryOf(st, desc);
    DistributedState::TileCommunicators comms = st.tile_communicators();
    const int lld = desc[8];
    const int tiles = g.tiles(n);
    const int np = st.nprocs();
    const std::size_t local_size =
        static_cast<std::size_t>(lld) * st.local_cols(n);
    std::vector<double> U(local_size, 0.0);
    if (np == 1) {
        for (int k = 0; k < tiles; ++k)
            for (int i = 0; i <= k; ++i) {
                // U tile (i, k) = L tile (k, i)^T.
                const int bi = g.span(i, n), bk = g.span(k, n);
                TileMap src = tileAt(const_cast<double*>(L), lld, g, k, i, bk, bi);
                TileMap dst = tileAt(U.data(), lld, g, i, k, bi, bk);
                if (i == k)
                    dst = Eigen::MatrixXd(
                              Eigen::MatrixXd(src).triangularView<Eigen::Lower>())
                              .transpose();
                else
                    dst = src.transpose();
            }
        return U;
    }

    // Destination enumeration is identical on sender and receiver: tiles of
    // U ordered by (row tile i, column tile k >= i).
    std::vector<int> send_counts(np, 0), recv_counts(np, 0);
    std::vector<int> send_displs(np, 0), recv_displs(np, 0);
    const auto world_rank = [&](int row, int col) {
        return comms.rank_of[static_cast<std::size_t>(row) * g.npcol + col];
    };
    for (int i = 0; i < tiles; ++i)
        for (int k = i; k < tiles; ++k) {
            const int size = g.span(i, n) * g.span(k, n);
            const int src = world_rank(g.ownerRow(k), g.ownerCol(i));
            const int dst = world_rank(g.ownerRow(i), g.ownerCol(k));
            if (src == st.myrank()) send_counts[dst] += size;
            if (dst == st.myrank()) recv_counts[src] += size;
        }
    int send_total = 0, recv_total = 0;
    for (int r = 0; r < np; ++r) {
        send_displs[r] = send_total;
        recv_displs[r] = recv_total;
        send_total += send_counts[r];
        recv_total += recv_counts[r];
    }
    std::vector<double> send(static_cast<std::size_t>(send_total)),
        recv(static_cast<std::size_t>(recv_total));
    std::vector<int> send_fill(send_displs), recv_fill(recv_displs);
    for (int i = 0; i < tiles; ++i)
        for (int k = i; k < tiles; ++k) {
            const int bi = g.span(i, n), bk = g.span(k, n);
            const int src = world_rank(g.ownerRow(k), g.ownerCol(i));
            const int dst = world_rank(g.ownerRow(i), g.ownerCol(k));
            if (src == st.myrank()) {
                TileMap tile = tileAt(const_cast<double*>(L), lld, g, k, i, bk, bi);
                Eigen::Map<Eigen::MatrixXd> out(send.data() + send_fill[dst], bi, bk);
                if (i == k)
                    out = Eigen::MatrixXd(
                              Eigen::MatrixXd(tile).triangularView<Eigen::Lower>())
                              .transpose();
                else
                    out = tile.transpose();
                send_fill[dst] += bi * bk;
            }
        }
    MPI_Alltoallv(send.data(), send_counts.data(), send_displs.data(),
                  MPI_DOUBLE, recv.data(), recv_counts.data(),
                  recv_displs.data(), MPI_DOUBLE, st.world_comm());
    for (int i = 0; i < tiles; ++i)
        for (int k = i; k < tiles; ++k) {
            const int bi = g.span(i, n), bk = g.span(k, n);
            const int src = world_rank(g.ownerRow(k), g.ownerCol(i));
            const int dst = world_rank(g.ownerRow(i), g.ownerCol(k));
            if (dst == st.myrank()) {
                Eigen::Map<const Eigen::MatrixXd> in(recv.data() + recv_fill[src],
                                                     bi, bk);
                tileAt(U.data(), lld, g, i, k, bi, bk) = in;
                recv_fill[src] += bi * bk;
            }
        }
    return U;
}

/// Solves L X = B (transpose == false) or L^T X = B (transpose == true) in
/// place for the lower Cholesky factor L in the block-cyclic layout.
inline void trsmLowerFactor(DistributedState& st, const double* L,
                            const int* desc_l, double* B, const int* desc_b,
                            int n, int ncols, bool transpose)
{
    if (!transpose) {
        trsm(st, Triangle::Lower, L, desc_l, B, desc_b, n, ncols, false);
        return;
    }
    const std::vector<double> U = transposeFactor(st, L, desc_l, n);
    trsm(st, Triangle::Upper, U.data(), desc_l, B, desc_b, n, ncols, false);
}

/// Same as trsmLowerFactor for the factor cached in st: the transposed
/// factor is built once per factorization and reused by every back
/// substitution.
inline void trsmCachedLowerFactor(DistributedState& st, double* B,
                                  const int* desc_b, int n, int ncols,
                                  bool transpose)
{
    if (!transpose) {
        trsm(st, Triangle::Lower, st.cached_L(), st.cached_L_desc(), B, desc_b,
             n, ncols, false);
        return;
    }
    if (!st.has_cached_U())
        st.cache_U(transposeFactor(st, st.cached_L(), st.cached_L_desc(), n));
    trsm(st, Triangle::Upper, st.cached_U(), st.cached_L_desc(), B, desc_b, n,
         ncols, false);
}

/// Gram matrix X^T X of a replicated matrix, accumulated over row tiles in
/// ascending order with one dense product per (column tile, column tile,
/// row tile). Every rank evaluates it from identical data in the same order,
/// so the bits do not depend on the process grid that produced X.
inline Eigen::MatrixXd gramTiles(const Eigen::MatrixXd& x, int nb)
{
    const int rows = static_cast<int>(x.rows());
    const int cols = static_cast<int>(x.cols());
    Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(cols, cols);
    const int row_tiles = (rows + nb - 1) / nb;
    const int col_tiles = (cols + nb - 1) / nb;
    for (int k = 0; k < row_tiles; ++k) {
        const int bk = std::min(nb, rows - k * nb);
        const Eigen::MatrixXd slab = x.middleRows(k * nb, bk);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for (int pair = 0; pair < col_tiles * (col_tiles + 1) / 2; ++pair) {
            int i = 0;
            while ((i + 1) * (i + 2) / 2 <= pair) ++i;
            const int j = pair - i * (i + 1) / 2;
            const int bi = std::min(nb, cols - i * nb);
            const int bj = std::min(nb, cols - j * nb);
            gram.block(i * nb, j * nb, bi, bj).noalias() +=
                slab.middleCols(i * nb, bi).transpose() *
                slab.middleCols(j * nb, bj);
        }
    }
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < j; ++i) gram(i, j) = gram(j, i);
    return gram;
}

/// Solves L L^T X = B in place: forward substitution with L, then back
/// substitution with the transposed factor, which is built once.
inline void solveLowerFactor(DistributedState& st, const double* L,
                             const int* desc_l, double* B, const int* desc_b,
                             int n, int ncols)
{
    trsm(st, Triangle::Lower, L, desc_l, B, desc_b, n, ncols, false);
    const std::vector<double> U = transposeFactor(st, L, desc_l, n);
    trsm(st, Triangle::Upper, U.data(), desc_l, B, desc_b, n, ncols, false);
}

/**
 * Overwrites inverse with K^{-1} = L^{-T} L^{-1} on and below the tile
 * diagonal (tiles above the diagonal hold zero), in the layout of desc.
 * L is the lower Cholesky factor in the same layout.
 */
inline void choleskyInverseLower(DistributedState& st, const double* L,
                                 const int* desc, int n,
                                 std::vector<double>& inverse)
{
    const TileGeometry g = geometryOf(st, desc);
    const std::size_t local_size =
        static_cast<std::size_t>(desc[8]) * st.local_cols(n);
    inverse.assign(local_size, 0.0);
    // Identity right-hand side, tile by tile on the diagonal.
    for (int k = 0; k < g.tiles(n); ++k) {
        if (g.ownerRow(k) != g.myrow || g.ownerCol(k) != g.mycol) continue;
        const int bk = g.span(k, n);
        TileMap tile = tileAt(inverse.data(), desc[8], g, k, k, bk, bk);
        tile.setIdentity();
    }
    // X = L^{-1} (lower triangular), then Y = L^{-T} X.
    trsm(st, Triangle::Lower, L, desc, inverse.data(), desc, n, n, true);
    const std::vector<double> U = transposeFactor(st, L, desc, n);
    trsm(st, Triangle::Upper, U.data(), desc, inverse.data(), desc, n, n, true);
}


/**
 * Cholesky factorization of the lower triangle of the tiled symmetric
 * positive definite matrix A, in place: on success the lower triangle holds
 * L with A = L L^T. Right-looking tile algorithm: the diagonal tile is
 * factored by one rank, the panel is solved tile by tile, and each trailing
 * tile receives its updates in ascending panel order from whole-tile
 * products. Collective. Returns false, on every rank, when a diagonal tile
 * is not positive definite.
 *
 * When n_factored > 0 (a multiple of the block size) the leading
 * n_factored x n_factored block already holds its factor, and the rows
 * below it hold the unfactored border; the call extends the factor to order
 * n. Every tile then receives the same updates in the same order as in a
 * factorization of the whole matrix.
 */
inline bool potrfLower(DistributedState& st, double* A, const int* desc, int n,
                       int n_factored = 0)
{
    if (n <= 0) return true;
    const TileGeometry g = geometryOf(st, desc);
    DistributedState::TileCommunicators comms = st.tile_communicators();
    const int lld = desc[8];
    const int tiles = g.tiles(n);
    if (n_factored % g.nb != 0 || n_factored < 0 || n_factored > n) return false;
    const int first_new = n_factored / g.nb;
    int healthy = 1;

    std::vector<double> diagonal, row_panel, col_panel;
    std::vector<int> panel_rows, panel_cols, owned_by_root;
    std::vector<std::size_t> row_offset, col_offset;
    Eigen::MatrixXd scratch;

    for (int k = 0; k < tiles; ++k) {
        const int kr = g.ownerRow(k);
        const int kc = g.ownerCol(k);
        const int bk = g.span(k, n);

        // Diagonal tile: factor on its owner, share down its process column.
        if (g.mycol == kc) {
            diagonal.assign(static_cast<std::size_t>(bk) * bk, 0.0);
            if (g.myrow == kr) {
                TileMap tile = tileAt(A, lld, g, k, k, bk, bk);
                scratch = tile;
                if (k >= first_new) {
                    Eigen::LLT<Eigen::MatrixXd> llt(scratch);
                    if (llt.info() == Eigen::Success) {
                        scratch = llt.matrixL();
                    } else {
                        healthy = 0;
                        scratch.setIdentity(bk, bk);
                    }
                } else {
                    scratch = Eigen::MatrixXd(scratch.triangularView<Eigen::Lower>());
                }
                tile = scratch;
                Eigen::Map<Eigen::MatrixXd>(diagonal.data(), bk, bk) = scratch;
            }
            MPI_Bcast(diagonal.data(), bk * bk, MPI_DOUBLE, kr, comms.col);
        }

        // Panel tiles below the diagonal tile in this process row.
        panel_rows.clear();
        row_offset.clear();
        std::size_t row_size = 0;
        for (int i = k + 1 + ((g.myrow - (k + 1) % g.nprow) + g.nprow) % g.nprow;
             i < tiles; i += g.nprow) {
            panel_rows.push_back(i);
            row_offset.push_back(row_size);
            row_size += static_cast<std::size_t>(g.span(i, n)) * bk;
        }
        row_panel.assign(row_size, 0.0);
        if (g.mycol == kc) {
            const Eigen::MatrixXd upper =
                Eigen::Map<const Eigen::MatrixXd>(diagonal.data(), bk, bk)
                    .transpose();
            for (std::size_t q = 0; q < panel_rows.size(); ++q) {
                const int i = panel_rows[q];
                const int bi = g.span(i, n);
                TileMap tile = tileAt(A, lld, g, i, k, bi, bk);
                scratch = tile;
                if (i < first_new) {
                    // Tile of the factored block: already final.
                    Eigen::Map<Eigen::MatrixXd>(row_panel.data() + row_offset[q],
                                                bi, bk) = scratch;
                    continue;
                }
                // X L^T = A_ik with L^T as an explicit upper factor.
                const Eigen::MatrixXd solved_tile =
                    upper.triangularView<Eigen::Upper>()
                        .solve<Eigen::OnTheRight>(scratch);
                scratch = solved_tile;
                tile = scratch;
                Eigen::Map<Eigen::MatrixXd>(row_panel.data() + row_offset[q],
                                            bi, bk) = scratch;
            }
        }
        if (row_size > 0)
            MPI_Bcast(row_panel.data(), static_cast<int>(row_size), MPI_DOUBLE,
                      kc, comms.row);

        // The tiles of the panel needed as the transposed operand: the
        // process column that owns tile column j needs panel tile j, which
        // the row broadcast delivered to process (j mod nprow, any column).
        panel_cols.clear();
        col_offset.clear();
        std::size_t col_size = 0;
        std::vector<std::size_t> col_slot(static_cast<std::size_t>(tiles), 0);
        for (int r = 0; r < g.nprow; ++r) {
            std::size_t chunk = 0;
            std::vector<int> chunk_tiles;
            for (int j = k + 1 + ((g.mycol - (k + 1) % g.npcol) + g.npcol) % g.npcol;
                 j < tiles; j += g.npcol) {
                if (g.ownerRow(j) != r) continue;
                chunk_tiles.push_back(j);
                chunk += static_cast<std::size_t>(g.span(j, n)) * bk;
            }
            if (chunk == 0) continue;
            std::vector<double> buffer(chunk, 0.0);
            std::size_t at = 0;
            for (int j: chunk_tiles) {
                const std::size_t bj = static_cast<std::size_t>(g.span(j, n));
                if (g.myrow == r) {
                    // Position of tile j in this process row's panel.
                    const std::size_t q =
                        static_cast<std::size_t>((j - (k + 1)) / g.nprow);
                    const std::size_t first_row =
                        static_cast<std::size_t>(k + 1 +
                            ((g.myrow - (k + 1) % g.nprow) + g.nprow) % g.nprow);
                    (void)first_row;
                    // Locate tile j by search; the panel list is ascending.
                    std::size_t found = 0;
                    for (; found < panel_rows.size(); ++found)
                        if (panel_rows[found] == j) break;
                    (void)q;
                    std::copy_n(row_panel.data() + row_offset[found], bj * bk,
                                buffer.data() + at);
                }
                at += bj * bk;
            }
            MPI_Bcast(buffer.data(), static_cast<int>(chunk), MPI_DOUBLE, r,
                      comms.col);
            at = 0;
            for (int j: chunk_tiles) {
                col_slot[static_cast<std::size_t>(j)] = col_size;
                const std::size_t bj = static_cast<std::size_t>(g.span(j, n));
                col_panel.resize(col_size + bj * bk);
                std::copy_n(buffer.data() + at, bj * bk,
                            col_panel.data() + col_size);
                col_size += bj * bk;
                at += bj * bk;
                panel_cols.push_back(j);
            }
        }

        // Trailing update of the lower tiles: A_ij -= L_ik L_jk^T.
        std::vector<std::pair<int, int>> pairs;
        for (std::size_t q = 0; q < panel_rows.size(); ++q)
            for (int j: panel_cols)
                if (j <= panel_rows[q] && panel_rows[q] >= first_new)
                    pairs.emplace_back(static_cast<int>(q), j);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
        for (long u = 0; u < static_cast<long>(pairs.size()); ++u) {
            const std::size_t q = static_cast<std::size_t>(pairs[u].first);
            const int i = panel_rows[q];
            const int j = pairs[u].second;
            const int bi = g.span(i, n);
            const int bj = g.span(j, n);
            Eigen::Map<const Eigen::MatrixXd> li(row_panel.data() + row_offset[q],
                                                 bi, bk);
            Eigen::Map<const Eigen::MatrixXd> lj(
                col_panel.data() + col_slot[static_cast<std::size_t>(j)], bj, bk);
            TileMap target = tileAt(A, lld, g, i, j, bi, bj);
            target.noalias() -= li * lj.transpose();
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &healthy, 1, MPI_INT, MPI_MIN, st.world_comm());
    return healthy != 0;
}

}  // namespace canonical
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_CANONICAL_TRIANGULAR_H_
