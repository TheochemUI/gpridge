// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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

#include <mpi.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "CanonicalTileKernels.h"
#include "DistributedState.h"
#include "FixedOrderKernels.h"
#include "MemoryBudget.h"
#include "TeamFactor.h"
#include "TileParallel.h"
#include "TrainingProduct.h"
#include "schemeii/SchemeII.h"

namespace gpr {
namespace linalg {
namespace canonical {

/// Panels the tile Cholesky factors before it applies them, together, to
/// the trailing tiles. Every tile still receives the updates of the panels
/// one at a time in ascending order, so the factor does not depend on this
/// count; a trailing tile is loaded and stored once per group instead of
/// once per panel. Substitution uses the same group count to amortize its
/// tile copies while preserving the order of every update.
inline std::atomic<int>& choleskyPanelGroup() noexcept
{
    static std::atomic<int> group{4};
    return group;
}

/// Tile geometry of an n x m block-cyclic matrix whose first block sits on
/// process (0, 0).
struct TileGeometry {
    int nb = 0, nprow = 1, npcol = 1, myrow = 0, mycol = 0;
    int tiles(int extent) const
    {
        return static_cast<int>((static_cast<long long>(extent) + nb - 1) / nb);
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
    int localColumns(int extent) const
    {
        const int zero = 0;
        return numroc_(&extent, &nb, &mycol, &zero, &npcol);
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
    if (desc[1] == st.lin_context()) {
        g.nprow = st.nprocs();
        g.npcol = 1;
        g.myrow = st.lin_myrow();
        g.mycol = st.lin_mycol();
    } else if (desc[1] == st.context()) {
        g.nprow = st.nprow();
        g.npcol = st.npcol();
        g.myrow = st.myrow();
        g.mycol = st.mycol();
    } else {
        throw std::invalid_argument("canonical tiles need an active grid");
    }
    return g;
}

using TileMap = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;

/// 64-byte aligned blocks reused by the tile kernels of one thread. A tile
/// copy is taken at every kernel call, and allocating each one costs about
/// as much as the arithmetic of a small tile, so released blocks return here
/// and the next copy of at most that size reuses one.
class AlignedBlockCache {
public:
    static double* acquire(std::size_t bytes)
    {
        auto& blocks = instance().blocks_;
        auto best = blocks.end();
        for (auto it = blocks.begin(); it != blocks.end(); ++it)
            if (it->first >= bytes &&
                (best == blocks.end() || it->first < best->first))
                best = it;
        if (best != blocks.end()) {
            double* storage = best->second;
            blocks.erase(best);
            return storage;
        }
        return static_cast<double*>(std::aligned_alloc(64, bytes));
    }
    static void release(double* storage, std::size_t bytes) noexcept
    {
        if (storage == nullptr) return;
        auto& blocks = instance().blocks_;
        if (blocks.size() >= max_blocks) {
            // Keep the larger blocks: they serve every smaller request.
            auto smallest = blocks.begin();
            for (auto it = blocks.begin(); it != blocks.end(); ++it)
                if (it->first < smallest->first) smallest = it;
            if (smallest->first >= bytes) {
                std::free(storage);
                return;
            }
            std::free(smallest->second);
            blocks.erase(smallest);
        }
        blocks.emplace_back(bytes, storage);
    }

private:
    static constexpr std::size_t max_blocks = 16;
    ~AlignedBlockCache()
    {
        for (auto& block: blocks_)
            std::free(block.second);
    }
    static AlignedBlockCache& instance()
    {
        thread_local AlignedBlockCache cache;
        return cache;
    }
    std::vector<std::pair<std::size_t, double*>> blocks_;
};

/// A tile copied into storage aligned to 64 bytes. The vector kernels of
/// Eigen and of the BLAS split a product or a reduction at the first
/// aligned address of an operand, so the order of the additions follows the
/// operand's address modulo the vector width; heap blocks from the system
/// allocator are aligned to 16 bytes, which leaves that order to address
/// randomisation. Copying every operand of a tile kernel to a 64-byte
/// boundary (the widest vector, AVX-512) with a fixed leading dimension
/// fixes the order, so a run repeats its rounding bit for bit.
class AlignedTile {
public:
    template <typename Derived>
    explicit AlignedTile(const Eigen::MatrixBase<Derived>& source)
        : rows_(source.rows()),
          cols_(source.cols()),
          bytes_(padded(static_cast<std::size_t>(source.rows()) *
                        static_cast<std::size_t>(source.cols()))),
          storage_(AlignedBlockCache::acquire(bytes_))
    {
        if (storage_ == nullptr) throw std::bad_alloc();
        map() = source;
        const std::size_t used = static_cast<std::size_t>(rows_) *
                                 static_cast<std::size_t>(cols_) *
                                 sizeof(double);
        if (bytes_ > used)
            std::memset(reinterpret_cast<char*>(storage_) + used, 0,
                        bytes_ - used);
    }
    AlignedTile(const AlignedTile&) = delete;
    AlignedTile& operator=(const AlignedTile&) = delete;
    ~AlignedTile()
    {
        AlignedBlockCache::release(storage_, bytes_);
    }
    [[nodiscard]] Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64> map() noexcept
    {
        return Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64>(storage_, rows_,
                                                             cols_);
    }

private:
    static std::size_t padded(std::size_t count) noexcept
    {
        const std::size_t bytes =
            std::max<std::size_t>(count, 1) * sizeof(double);
        return (bytes + 63) / 64 * 64;
    }
    Eigen::Index rows_ = 0, cols_ = 0;
    std::size_t bytes_ = 0;
    double* storage_ = nullptr;
};

/// Growable 64-byte aligned storage for packed tiles. A tile packed at an
/// offset that is a multiple of eight doubles, with its row count as leading
/// dimension, has the address alignment and layout of an AlignedTile, so a
/// tile kernel reads it in place and rounds as it would on a copy.
class AlignedBuffer {
public:
    /// Doubles a packed tile of count entries occupies.
    static std::size_t padded(std::size_t count) noexcept
    {
        return (count + 7) / 8 * 8;
    }
    [[nodiscard]] const double* data() const noexcept
    {
        return storage_.get();
    }

    /// Storage for at least count doubles; contents are not preserved when
    /// the buffer grows.
    double* reserve(std::size_t count)
    {
        if (count > capacity_ || !storage_) {
            const std::size_t doubles = padded(std::max<std::size_t>(count, 1));
            storage_.reset(static_cast<double*>(
                std::aligned_alloc(64, doubles * sizeof(double))));
            if (!storage_) throw std::bad_alloc();
            capacity_ = doubles;
            std::memset(storage_.get(), 0, doubles * sizeof(double));
        }
        return storage_.get();
    }

private:
    struct Free {
        void operator()(double* p) const noexcept
        {
            std::free(p);
        }
    };
    std::unique_ptr<double, Free> storage_;
    std::size_t capacity_ = 0;
};

/// A packed tile of an AlignedBuffer, typed as AlignedTile::map().
using AlignedMap = Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64>;

inline TileMap tileAt(double* base, int lld, const TileGeometry& g,
                      int row_tile, int col_tile, int rows, int cols)
{
    return TileMap(base + static_cast<std::size_t>(row_tile / g.nprow) * g.nb +
                       static_cast<std::size_t>(col_tile / g.npcol) * g.nb *
                           static_cast<std::size_t>(lld),
                   rows, cols, Eigen::OuterStride<>(lld));
}

inline void copyStoredTriangle(double* dest, int ld, const TileMap& src,
                               bool lower)
{
    const int n = static_cast<int>(src.rows());
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
            const bool stored = lower ? (r >= c) : (r <= c);
            dest[static_cast<std::size_t>(c) * static_cast<std::size_t>(ld) +
                 static_cast<std::size_t>(r)] = stored ? src(r, c) : 0.0;
        }
    }
}

/// Finite stored triangle with a positive diagonal. NaN fails the range
/// test because it does not compare less than or equal to the limit.
inline bool storedLowerOk(const double* tile, int ld, int n)
{
    const double limit = std::numeric_limits<double>::max();
    for (int c = 0; c < n; ++c) {
        for (int r = c; r < n; ++r) {
            const double v = tile[static_cast<std::size_t>(c) *
                                      static_cast<std::size_t>(ld) +
                                  static_cast<std::size_t>(r)];
            if (!(v <= limit && v >= -limit)) return false;
            if (r == c && !(v > 0.0)) return false;
        }
    }
    return true;
}

inline void broadcastDoubles(double* data, std::int64_t count, int root,
                             MPI_Comm comm)
{
    const std::int64_t limit = std::numeric_limits<int>::max();
    for (std::int64_t offset = 0; offset < count;) {
        const std::int64_t chunk =
            std::min<std::int64_t>(count - offset, limit);
        MPI_Bcast(data + static_cast<std::size_t>(offset),
                  static_cast<int>(chunk), MPI_DOUBLE, root, comm);
        offset += chunk;
    }
}

inline void sendDoubles(const double* data, std::int64_t count, int dest,
                        int tag, MPI_Comm comm)
{
    const std::int64_t limit = std::numeric_limits<int>::max();
    for (std::int64_t offset = 0; offset < count;) {
        const std::int64_t chunk =
            std::min<std::int64_t>(count - offset, limit);
        MPI_Send(data + static_cast<std::size_t>(offset),
                 static_cast<int>(chunk), MPI_DOUBLE, dest, tag, comm);
        offset += chunk;
    }
}

inline void recvDoubles(double* data, std::int64_t count, int source, int tag,
                        MPI_Comm comm)
{
    const std::int64_t limit = std::numeric_limits<int>::max();
    for (std::int64_t offset = 0; offset < count;) {
        const std::int64_t chunk =
            std::min<std::int64_t>(count - offset, limit);
        MPI_Recv(data + static_cast<std::size_t>(offset),
                 static_cast<int>(chunk), MPI_DOUBLE, source, tag, comm,
                 MPI_STATUS_IGNORE);
        offset += chunk;
    }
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
/// Right-hand sides from which a substitution step takes its update from one
/// Scheme II product; narrower solves use the fixed-order kernel. Compared
/// with the global column count, so the choice does not follow the grid.
inline constexpr int kExactMinColumns = 32;

inline void requireWorkspaceBudget(DistributedState& st, const char* what,
                                   std::int64_t needed,
                                   AvailableMemory available);

inline void trsm(DistributedState& st, Triangle triangle, const double* T,
                 const int* desc_t, double* B, const int* desc_b, int n,
                 int ncols, bool lower_rhs)
{
    KernelWall wall(KernelWall::Kind::Solve);
    if (n <= 0 || ncols <= 0) return;
    const TileGeometry g = geometryOf(st, desc_t);
    if (desc_b[4] != g.nb || desc_b[5] != g.nb)
        throw std::logic_error("canonical trsm needs matching block sizes");
    DistributedState::TileCommunicators comms =
        st.tile_communicators(desc_t[1]);
    const int lld_t = desc_t[8];
    const int lld_b = desc_b[8];
    const int row_tiles = g.tiles(n);
    const int col_tiles = g.tiles(ncols);
    const bool forward = triangle == Triangle::Lower;
    // A right-hand side of one tile column lives on process column 0 alone;
    // the factor tiles then go from their owning column to column 0 only,
    // in place of a broadcast to the whole process row.
    const bool single = col_tiles == 1;

    std::vector<int> my_col_tiles;
    for (int j = g.mycol; j < col_tiles; j += g.npcol)
        my_col_tiles.push_back(j);

    // The solved block row and the broadcast panel are packed aligned, so
    // the update products read them in place.
    std::vector<double> diagonal;
    std::vector<double> left_stack;
    const auto exact = schemeIIContext();
    // group == 1, including a single right-hand-side column and Scheme II,
    // keeps one panel and updates every trailing row before the next step.
    // A wider group updates the next group's rows, then applies later rows
    // while that next group is solved into the other panel set. Each tile
    // still receives the panels one at a time, in solution order.
    const auto local_rows =
        (static_cast<long long>(row_tiles) + g.nprow - 1) / g.nprow;
    const int requested_group =
        std::clamp(choleskyPanelGroup().load(), 1, row_tiles);
    const long double max_prefetch =
        static_cast<long double>(requested_group) * (local_rows + 1) *
        ((static_cast<std::int64_t>(g.nb) * g.nb + 7) / 8 * 8);
    const int group =
        exact || single || max_prefetch > std::numeric_limits<int>::max()
            ? 1
            : requested_group;
    // Overlap needs a worker while the caller solves the next group. A
    // single-threaded rank updates all trailing rows before reusing panels.
    const bool lookahead = group > 1 && tileThreadCount().load() > 1;
    const auto panelIndex = [group, lookahead](int update_step) {
        const int set = lookahead ? (update_step / group) % 2 : 0;
        return static_cast<std::size_t>(set * group + update_step % group);
    };
    struct Panel {
        AlignedBuffer solved_store, panel_store;
        double* panel = nullptr;
        std::vector<int> active_cols, active_rows;
        std::vector<std::size_t> col_offset, row_offset;
        std::size_t diagonal_offset = 0;
        int k = 0;
    };
    std::vector<Panel> panels(
        static_cast<std::size_t>(lookahead ? 2 * group : group));
    std::vector<AlignedBuffer> prefetch_store(lookahead ? 2U : 1U);
    std::vector<int> counts(g.npcol), displacements(g.npcol);
    std::vector<std::size_t> factor_offsets(static_cast<std::size_t>(group));
    if (group > 1) {
        const auto local_cols =
            (static_cast<long long>(col_tiles) + g.npcol - 1) / g.npcol;
        const long double bytes =
            (lookahead ? 2.0L : 1.0L) * static_cast<long double>(group) *
            (local_rows + 1 + local_cols) *
            ((static_cast<std::int64_t>(g.nb) * g.nb + 7) / 8 * 8) *
            sizeof(double);
        if (bytes > std::numeric_limits<std::int64_t>::max())
            throw std::length_error(
                "canonical substitution panels exceed addressable storage");
        requireWorkspaceBudget(st, "canonical substitution panels",
                               static_cast<std::int64_t>(bytes),
                               availableHostBudget());
    }
    // Tiles are packed at aligned offsets for the tile kernels; the Scheme
    // II products read the solved block row as one dense matrix.
    const auto pad = [&](std::size_t count) {
        return exact ? count : AlignedBuffer::padded(count);
    };
    // A selected row takes every panel in the group whose solved row contains
    // its column. A missing factor row or solved column is a broken schedule.
    const char* missing_panel =
        "canonical substitution is missing a panel for a selected row";
    const auto panelRow = [&](const Panel& p, int i) {
        if (p.panel == nullptr || p.active_rows.empty() ||
            p.row_offset.size() != p.active_rows.size() || g.nprow <= 0)
            throw std::logic_error(missing_panel);
        const int delta = i - p.active_rows.front();
        if (delta < 0 || delta % g.nprow != 0)
            throw std::logic_error(missing_panel);
        const auto row_slot = static_cast<std::size_t>(delta / g.nprow);
        if (row_slot >= p.active_rows.size() || p.active_rows[row_slot] != i)
            throw std::logic_error(missing_panel);
        return row_slot;
    };
    const bool in_place_full_tiles =
        g.nb == 64 && portable_tiles::fullTileInPlaceAvailable();
    const auto updateTile = [&](int i, int j, int begin_step, int last_step) {
        if (lower_rhs && j > i) return;
        const int bi = g.span(i, n);
        const int bj = g.span(j, ncols);
        TileMap target = tileAt(B, lld_b, g, i, j, bi, bj);
        const auto apply = [&](auto&& result) {
            for (int update_step = begin_step; update_step <= last_step;
                 ++update_step) {
                const Panel& p = panels[panelIndex(update_step)];
                if (lower_rhs && j > p.k) continue;
                const auto row_slot = panelRow(p, i);
                const auto col_slot = static_cast<std::size_t>(j / g.npcol);
                if (col_slot >= p.col_offset.size())
                    throw std::logic_error(missing_panel);
                const int width = g.span(p.k, n);
                const Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> left(
                    p.panel + p.row_offset[row_slot], bi, width);
                const Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> right(
                    p.solved_store.data() + p.col_offset[col_slot], width, bj);
                portable_tiles::subtractProduct(result, left, right);
            }
        };
        const int last_panel = std::max(panels[panelIndex(begin_step)].k,
                                        panels[panelIndex(last_step)].k);
        if (in_place_full_tiles && bi == 64 && bj == 64 &&
            g.span(last_panel, n) == 64) {
            apply(target);
        } else {
            AlignedTile result(target);
            apply(result.map());
            target = result.map();
        }
    };
    const auto applyRows = [&](const std::vector<int>& rows,
                               const std::vector<int>& cols, int begin_step,
                               int last_step) {
        if (rows.empty() || cols.empty()) return;
        const long count =
            static_cast<long>(rows.size()) * static_cast<long>(cols.size());
        parallelFor(count, [&](long u) {
            const std::size_t qi = static_cast<std::size_t>(u) / cols.size();
            const std::size_t qj = static_cast<std::size_t>(u) % cols.size();
            updateTile(rows[qi], cols[qj], begin_step, last_step);
        });
    };
    std::unique_ptr<TileBackground> trailing;
    const auto joinTrailing = [&] {
        auto job = std::move(trailing);
        if (job) job->finish();
    };

    for (int step = 0; step < row_tiles; ++step) {
        if (group > 1 && step % group == 0) {
            // T is immutable throughout substitution. Each process row
            // collects its factor panels and their diagonal tiles together;
            // only the solved right-hand sides depend on preceding steps.
            // Rank-ordered packing makes every sender's segment contiguous.
            const int end = std::min(row_tiles, step + group);
            std::size_t total = 0;
            for (int owner = 0; owner < g.npcol; ++owner) {
                displacements[owner] = static_cast<int>(total);
                for (int next = step; next < end; ++next) {
                    const int k = forward ? next : row_tiles - 1 - next;
                    if (g.ownerCol(k) != owner) continue;
                    const auto slot = static_cast<std::size_t>(next % group);
                    Panel& p = panels[panelIndex(next)];
                    p.k = k;
                    p.active_rows.clear();
                    p.row_offset.clear();
                    factor_offsets[slot] = total;
                    std::size_t size = 0;
                    const int first = forward ? k + 1 : 0;
                    const int last = forward ? row_tiles : k;
                    const int start =
                        first +
                        ((g.myrow - first % g.nprow) + g.nprow) % g.nprow;
                    const int bk = g.span(k, n);
                    for (int i = start; i < last; i += g.nprow) {
                        p.active_rows.push_back(i);
                        p.row_offset.push_back(size);
                        size +=
                            pad(static_cast<std::size_t>(g.span(i, n)) * bk);
                    }
                    p.diagonal_offset = size;
                    if (g.myrow == g.ownerRow(k))
                        size += pad(static_cast<std::size_t>(bk) * bk);
                    total += size;
                }
                counts[owner] = static_cast<int>(total) - displacements[owner];
            }
            const int prefetch_set = lookahead ? (step / group) % 2 : 0;
            double* const data = prefetch_store[prefetch_set].reserve(total);
            for (int next = step; next < end; ++next) {
                Panel& p = panels[panelIndex(next)];
                p.panel = total > 0
                              ? data + factor_offsets[static_cast<std::size_t>(
                                           next % group)]
                              : nullptr;
                if (g.mycol != g.ownerCol(p.k)) continue;
                const int bk = g.span(p.k, n);
                for (std::size_t q = 0; q < p.active_rows.size(); ++q) {
                    const int i = p.active_rows[q];
                    const int bi = g.span(i, n);
                    Eigen::Map<Eigen::MatrixXd>(p.panel + p.row_offset[q], bi,
                                                bk) =
                        tileAt(const_cast<double*>(T), lld_t, g, i, p.k, bi,
                               bk);
                }
                if (g.myrow == g.ownerRow(p.k)) {
                    TileMap source = tileAt(const_cast<double*>(T), lld_t, g,
                                            p.k, p.k, bk, bk);
                    copyStoredTriangle(p.panel + p.diagonal_offset, bk, source,
                                       forward);
                }
            }
            if (total > 0)
                MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, data, counts.data(),
                               displacements.data(), MPI_DOUBLE, comms.row);
        }
        const int k = forward ? step : row_tiles - 1 - step;
        Panel& current = panels[panelIndex(step)];
        current.k = k;
        auto& solved_store = current.solved_store;
        auto& panel_store = current.panel_store;
        auto& active_cols = current.active_cols;
        auto& active_rows = current.active_rows;
        auto& col_offset = current.col_offset;
        auto& row_offset = current.row_offset;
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
            solved_size += pad(static_cast<std::size_t>(bk) * g.span(j, ncols));
        }
        double* const solved = solved_store.reserve(solved_size);

        // Row k of the solution: the diagonal tile is shared along the
        // process row that owns the block row, each owner solves its tiles.
        const bool sends_diagonal = single && kc != 0 && g.mycol == kc;
        if (g.myrow == kr &&
            (!active_cols.empty() || !single || sends_diagonal)) {
            diagonal.assign(static_cast<std::size_t>(bk) * bk, 0.0);
            if (group > 1) {
                Eigen::Map<Eigen::MatrixXd>(diagonal.data(), bk, bk) =
                    Eigen::Map<const Eigen::MatrixXd>(
                        current.panel + current.diagonal_offset, bk, bk);
            } else {
                if (g.mycol == kc) {
                    TileMap source =
                        tileAt(const_cast<double*>(T), lld_t, g, k, k, bk, bk);
                    copyStoredTriangle(diagonal.data(), bk, source, forward);
                }
                const std::int64_t diag_count =
                    static_cast<std::int64_t>(bk) * bk;
                if (!single)
                    broadcastDoubles(diagonal.data(), diag_count, kc,
                                     comms.row);
                else if (sends_diagonal)
                    sendDoubles(diagonal.data(), diag_count, 0, 0, comms.row);
                else if (kc != 0)
                    recvDoubles(diagonal.data(), diag_count, kc, 0, comms.row);
            }
            Eigen::Map<const Eigen::MatrixXd> d(diagonal.data(), bk, bk);
            // One aligned copy of the diagonal tile serves every column.
            AlignedTile factor(d);
            // Columns are independent; each solve runs on one thread.
            parallelFor(static_cast<long>(active_cols.size()), [&](long c) {
                const std::size_t q = static_cast<std::size_t>(c);
                const int j = active_cols[q];
                const int bj = g.span(j, ncols);
                TileMap target = tileAt(B, lld_b, g, k, j, bk, bj);
                if (exact) {
                    fixed::solveLeftTriangular(diagonal.data(), bk, bk, forward,
                                               target.data(), lld_b, bj);
                    Eigen::Map<Eigen::MatrixXd>(solved + col_offset[q], bk,
                                                bj) = target;
                    return;
                }
                AlignedMap rhs(solved + col_offset[q], bk, bj);
                rhs = target;
                portable_tiles::solveLeft(factor.map().data(), rhs.data(), bk,
                                          bj, forward);
                target = rhs;
            });
        }
        if (solved_size > 0)
            broadcastDoubles(solved, static_cast<std::int64_t>(solved_size), kr,
                             comms.col);

        // Panel of T below (forward) or above (backward) the diagonal tile,
        // restricted to the tile rows of this process row.
        if (group == 1) {
            active_rows.clear();
            row_offset.clear();
            std::size_t panel_size = 0;
            const int first = forward ? k + 1 : 0;
            const int last = forward ? row_tiles : k;
            int start =
                first + ((g.myrow - first % g.nprow) + g.nprow) % g.nprow;
            for (int i = start; i < last; i += g.nprow) {
                active_rows.push_back(i);
                row_offset.push_back(panel_size);
                panel_size += pad(static_cast<std::size_t>(g.span(i, n)) * bk);
            }
            current.panel = panel_store.reserve(panel_size);
            double* const panel = current.panel;
            {
                if (g.mycol == kc) {
                    for (std::size_t q = 0; q < active_rows.size(); ++q) {
                        const int i = active_rows[q];
                        const int bi = g.span(i, n);
                        TileMap source = tileAt(const_cast<double*>(T), lld_t,
                                                g, i, k, bi, bk);
                        Eigen::Map<Eigen::MatrixXd>(panel + row_offset[q], bi,
                                                    bk) = source;
                    }
                }
                if (panel_size > 0) {
                    const std::int64_t panel_count =
                        static_cast<std::int64_t>(panel_size);
                    if (!single)
                        broadcastDoubles(panel, panel_count, kc, comms.row);
                    else if (kc != 0 && g.mycol == kc)
                        sendDoubles(panel, panel_count, 0, 1, comms.row);
                    else if (kc != 0 && g.mycol == 0)
                        recvDoubles(panel, panel_count, kc, 1, comms.row);
                }
            }
        }
        const double* const panel = current.panel;

        // Update: B_ij -= T_ik X_kj. With a Scheme II engine: one exact
        // product per step for wide right-hand sides, a fixed-order kernel
        // for narrow ones. Otherwise one dense kernel per output tile.
        if (exact) {
            if (active_rows.empty() || active_cols.empty()) continue;
            std::size_t total_rows = 0;
            std::vector<std::size_t> stacked(active_rows.size());
            for (std::size_t q = 0; q < active_rows.size(); ++q) {
                stacked[q] = total_rows;
                total_rows +=
                    static_cast<std::size_t>(g.span(active_rows[q], n));
            }
            left_stack.assign(total_rows * bk, 0.0);
            for (std::size_t q = 0; q < active_rows.size(); ++q) {
                const int i = active_rows[q];
                const int bi = g.span(i, n);
                Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> out(
                    left_stack.data() + stacked[q], bi, bk,
                    Eigen::OuterStride<>(
                        static_cast<Eigen::Index>(total_rows)));
                out = Eigen::Map<const Eigen::MatrixXd>(panel + row_offset[q],
                                                        bi, bk);
            }
            // Rows of the output for active column q: all active rows, or
            // with a lower right-hand side the rows i >= j.
            const auto first_row = [&](int j) {
                std::size_t q = 0;
                while (q < active_rows.size() && lower_rhs &&
                       active_rows[q] < j)
                    ++q;
                return q;
            };
            const auto target_of = [&](std::size_t qi, int j) {
                return B +
                       static_cast<std::size_t>(active_rows[qi] / g.nprow) *
                           g.nb +
                       static_cast<std::size_t>(j / g.npcol) * g.nb *
                           static_cast<std::size_t>(lld_b);
            };
            if (ncols >= kExactMinColumns) {
                const schemeii::Plan plan = exact->plan(bk);
                const schemeii::Operand left = exact->prepareRows(
                    left_stack.data(), static_cast<std::int64_t>(total_rows),
                    false, static_cast<std::int64_t>(total_rows), bk, plan);
                const schemeii::Operand right = exact->prepareColumns(
                    solved, bk, false, bk,
                    static_cast<std::int64_t>(solved_size / bk), plan);
                std::vector<schemeii::Task> tasks;
                for (std::size_t qj = 0; qj < active_cols.size(); ++qj) {
                    const int j = active_cols[qj];
                    const std::size_t qi = first_row(j);
                    if (qi == active_rows.size()) continue;
                    tasks.push_back(
                        {&left, static_cast<std::int64_t>(stacked[qi]),
                         static_cast<std::int64_t>(total_rows - stacked[qi]),
                         &right, static_cast<std::int64_t>(col_offset[qj] / bk),
                         g.span(j, ncols), -1.0, 1.0, target_of(qi, j), lld_b});
                }
                exact->run(tasks);
            } else {
                parallelFor(static_cast<long>(active_cols.size()), [&](long u) {
                    const std::size_t qj = static_cast<std::size_t>(u);
                    const int j = active_cols[qj];
                    const std::size_t qi = first_row(j);
                    if (qi == active_rows.size()) return;
                    fixed::subtractProduct(
                        left_stack.data() + stacked[qi],
                        static_cast<std::int64_t>(total_rows), false,
                        solved + col_offset[qj], bk, target_of(qi, j), lld_b,
                        static_cast<std::int64_t>(total_rows - stacked[qi]),
                        g.span(j, ncols), bk);
                });
            }
            continue;
        }
        if (group == 1) {
            applyRows(active_rows, active_cols, step, step);
            continue;
        }
        const int group_first = step - step % group;
        const int group_end = std::min(row_tiles, group_first + group);
        const bool group_complete = step + 1 == group_end;
        const auto rowStep = [&](int row) {
            return forward ? row : row_tiles - 1 - row;
        };
        if (!group_complete) {
            // Rows solved later in this group need this panel before their
            // diagonal solve. Rows outside the group wait for the whole group.
            const long updates = static_cast<long>(active_rows.size()) *
                                 static_cast<long>(active_cols.size());
            parallelFor(updates, [&](long u) {
                const std::size_t qi =
                    static_cast<std::size_t>(u) / active_cols.size();
                const std::size_t qj =
                    static_cast<std::size_t>(u) % active_cols.size();
                const int i = active_rows[qi];
                const int j = active_cols[qj];
                if (rowStep(i) >= group_end) return;
                updateTile(i, j, step, step);
            });
            continue;
        }
        if (!lookahead) {
            applyRows(active_rows, active_cols, group_first, step);
            continue;
        }
        // Far rows of the previous group must hold that group's panels before
        // this group's products land on the same tiles.
        joinTrailing();
        const int next_end = std::min(row_tiles, group_end + group);
        std::vector<int> next_rows, rest_rows;
        for (int row: active_rows) {
            const int row_step = rowStep(row);
            if (row_step < next_end)
                next_rows.push_back(row);
            else
                rest_rows.push_back(row);
        }
        const std::vector<int> columns(active_cols.begin(), active_cols.end());
        applyRows(next_rows, columns, group_first, step);
        if (rest_rows.empty() || columns.empty()) continue;
        const long rest_pairs = static_cast<long>(rest_rows.size()) *
                                static_cast<long>(columns.size());
        // Local: a rank with few trailing tiles updates them before the next
        // collective, and a rank with many updates them while that collective
        // runs. Both ranks post the same collectives afterwards.
        if (rest_pairs < 2L * tileThreadCount().load()) {
            applyRows(rest_rows, columns, group_first, step);
            continue;
        }
        const int begin_step = group_first;
        const int last_step = step;
        trailing = std::make_unique<TileBackground>(
            rest_pairs, [&, rest_rows, columns, begin_step, last_step](long u) {
                const std::size_t qi =
                    static_cast<std::size_t>(u) / columns.size();
                const std::size_t qj =
                    static_cast<std::size_t>(u) % columns.size();
                updateTile(rest_rows[qi], columns[qj], begin_step, last_step);
            });
    }
    joinTrailing();
}

/// All ranks refuse a workspace when any rank lacks its local share. No
/// peer can enter the following data exchange after another rank throws.
inline void requireWorkspaceBudget(DistributedState& st, const char* what,
                                   std::int64_t needed,
                                   AvailableMemory available)
{
    const int local_shortfall =
        !fitsRankShare(needed, available, st.node_ranks());
    int any_shortfall = local_shortfall;
    if (st.nprocs() > 1 &&
        MPI_Allreduce(&local_shortfall, &any_shortfall, 1, MPI_INT, MPI_MAX,
                      st.world_comm()) != MPI_SUCCESS)
        throw std::runtime_error("cannot collect workspace memory limits");
    if (!any_shortfall) return;
    requireRankShare(what, needed, available, st.node_ranks());
    throw std::runtime_error(std::string(what) +
                             " exceeds another rank's memory share");
}

/// Entries of one message batch of the factor transpose: 2^24 doubles
/// (128 MiB), at least one tile.
inline constexpr std::int64_t kTransposeBatchEntries = std::int64_t{1} << 24;

/// Bytes transposeFactor claims beyond the factor: the transposed factor
/// (the local array of desc) and one send and one receive batch.
inline std::int64_t transposeWorkspaceBytes(const int* desc, int local_cols,
                                            std::int64_t batch_entries)
{
    return (static_cast<std::int64_t>(desc[8]) * local_cols +
            2 * batch_entries) *
           static_cast<std::int64_t>(sizeof(double));
}

/**
 * Returns U = L^T in the tile layout of L: tile (i, k) of U is the transpose
 * of tile (k, i) of L. Only the lower triangle of L is read. Collective.
 *
 * Tiles move between each pair of ranks in batches of at most batch_entries
 * (kTransposeBatchEntries when zero), so the workspace beyond U is two
 * batches rather than a copy of every tile sent and received. Before U is
 * allocated, U and the batches are compared with this rank's share of the
 * node's available memory; a shortfall throws std::runtime_error naming
 * both, in place of an allocation the OOM killer ends mid-run.
 */
inline std::vector<double> transposeFactor(DistributedState& st,
                                           const double* L, const int* desc,
                                           int n,
                                           std::int64_t batch_entries = 0)
{
    const TileGeometry g = geometryOf(st, desc);
    DistributedState::TileCommunicators comms = st.tile_communicators(desc[1]);
    const int lld = desc[8];
    const int tiles = g.tiles(n);
    const int np = st.nprocs();
    const int local_cols = g.localColumns(n);
    const std::size_t local_size = static_cast<std::size_t>(lld) * local_cols;
    const std::int64_t tile_entries = static_cast<std::int64_t>(g.nb) * g.nb;
    const bool auto_batch = batch_entries <= 0;
    if (auto_batch) {
        batch_entries = std::min(
            kTransposeBatchEntries,
            std::max(tile_entries, static_cast<std::int64_t>(local_size)));
    }
    batch_entries = std::max<std::int64_t>(batch_entries, tile_entries);
    // One message carries at most one full tile. Refuse a tile that cannot
    // fit in an int MPI count, and cap a larger batch to that count.
    if (np > 1 && tile_entries > std::numeric_limits<int>::max())
        throw std::length_error(
            "canonical transpose tile exceeds MPI count range");
    if (np > 1 && batch_entries > std::numeric_limits<int>::max())
        batch_entries = std::numeric_limits<int>::max();
    const AvailableMemory available = availableHostBudget();
    if (np > 1 && auto_batch) {
        std::int64_t local_batch = batch_entries;
        if (available) {
            const std::int64_t share =
                *available / std::max(1, st.node_ranks());
            const std::int64_t u_bytes =
                static_cast<std::int64_t>(local_size) *
                static_cast<std::int64_t>(sizeof(double));
            if (share > u_bytes) {
                const std::int64_t max_entries =
                    (share - u_bytes) /
                    (2 * static_cast<std::int64_t>(sizeof(double)));
                local_batch =
                    std::max(tile_entries, std::min(local_batch, max_entries));
            } else {
                local_batch = tile_entries;
            }
        }
        if (MPI_Allreduce(&local_batch, &batch_entries, 1, MPI_INT64_T, MPI_MIN,
                          st.world_comm()) != MPI_SUCCESS)
            throw std::runtime_error(
                "cannot synchronize canonical transpose batch size");
    }
    requireWorkspaceBudget(
        st, "the transposed Cholesky factor",
        transposeWorkspaceBytes(desc, local_cols, np > 1 ? batch_entries : 0),
        available);
    std::vector<double> U(local_size, 0.0);
    // Tile (k, i) of L, i <= k, transposed into tile (i, k) of U; only the
    // lower triangle of a diagonal tile is read.
    const auto transposeTile = [&](int i, int k, double* out, int ld) {
        const int bi = g.span(i, n), bk = g.span(k, n);
        TileMap src = tileAt(const_cast<double*>(L), lld, g, k, i, bk, bi);
        for (int c = 0; c < bk; ++c)
            for (int r = 0; r < bi; ++r)
                out[r + static_cast<std::size_t>(c) * ld] =
                    (i == k && c < r) ? 0.0 : src(c, r);
    };
    if (np == 1) {
        parallelFor(static_cast<long>(tiles), [&](long kk) {
            const int k = static_cast<int>(kk);
            for (int i = 0; i <= k; ++i) {
                TileMap dst =
                    tileAt(U.data(), lld, g, i, k, g.span(i, n), g.span(k, n));
                transposeTile(i, k, dst.data(), lld);
            }
        });
        return U;
    }

    // The tiles of U each pair of ranks exchanges, in the (row tile i,
    // column tile k >= i) order that sender and receiver both enumerate, so
    // both cut the list into the same batches. Tiles this rank both owns in
    // L and in U are transposed in place.
    const auto world_rank = [&](int row, int col) {
        return comms.rank_of[static_cast<std::size_t>(row) * g.npcol + col];
    };
    const int me = st.myrank();
    std::vector<std::vector<std::pair<int, int>>> to(np), from(np);
    for (int i = 0; i < tiles; ++i)
        for (int k = i; k < tiles; ++k) {
            const int src = world_rank(g.ownerRow(k), g.ownerCol(i));
            const int dst = world_rank(g.ownerRow(i), g.ownerCol(k));
            if (src == me) to[static_cast<std::size_t>(dst)].emplace_back(i, k);
            if (dst == me && src != me)
                from[static_cast<std::size_t>(src)].emplace_back(i, k);
        }
    const auto entries = [&](const std::pair<int, int>& tile) {
        return static_cast<std::int64_t>(g.span(tile.first, n)) *
               g.span(tile.second, n);
    };
    const auto& local = to[static_cast<std::size_t>(me)];
    parallelFor(static_cast<long>(local.size()), [&](long q) {
        const auto [i, k] = local[static_cast<std::size_t>(q)];
        TileMap dst =
            tileAt(U.data(), lld, g, i, k, g.span(i, n), g.span(k, n));
        transposeTile(i, k, dst.data(), lld);
    });
    // Batch boundaries of a tile list: [first, end) spans of at most
    // batch_entries entries (or one tile), with their buffer offsets.
    struct Batch {
        std::size_t first = 0, end = 0;
        std::vector<std::int64_t> offset;
        std::int64_t size = 0;
    };
    const auto batches = [&](const std::vector<std::pair<int, int>>& list) {
        std::vector<Batch> out;
        for (std::size_t t = 0; t < list.size();) {
            Batch b;
            b.first = t;
            while (
                t < list.size() &&
                (t == b.first || b.size + entries(list[t]) <= batch_entries)) {
                b.offset.push_back(b.size);
                b.size += entries(list[t++]);
            }
            b.end = t;
            out.push_back(std::move(b));
        }
        return out;
    };
    // Tags apart from the tile kernels' point-to-point messages (tag 0);
    // the round and batch index keep consecutive messages of a pair apart.
    constexpr int tag_base = 0x4000;
    std::vector<double> send_buffer, recv_buffer;
    for (int round = 1; round < np; ++round) {
        const int dst = (me + round) % np;
        const int src = (me - round + np) % np;
        const auto& out_list = to[static_cast<std::size_t>(dst)];
        const auto& in_list = from[static_cast<std::size_t>(src)];
        const std::vector<Batch> out_batches = batches(out_list);
        const std::vector<Batch> in_batches = batches(in_list);
        const std::size_t steps =
            std::max(out_batches.size(), in_batches.size());
        for (std::size_t s = 0; s < steps; ++s) {
            MPI_Request requests[2];
            int pending = 0;
            const int tag = tag_base + static_cast<int>(s % 0x3fff);
            if (s < in_batches.size()) {
                recv_buffer.resize(
                    static_cast<std::size_t>(in_batches[s].size));
                MPI_Irecv(recv_buffer.data(),
                          static_cast<int>(in_batches[s].size), MPI_DOUBLE, src,
                          tag, st.world_comm(), &requests[pending++]);
            }
            if (s < out_batches.size()) {
                const Batch& b = out_batches[s];
                send_buffer.resize(static_cast<std::size_t>(b.size));
                parallelFor(static_cast<long>(b.end - b.first), [&](long q) {
                    const auto [i, k] =
                        out_list[b.first + static_cast<std::size_t>(q)];
                    transposeTile(i, k,
                                  send_buffer.data() +
                                      b.offset[static_cast<std::size_t>(q)],
                                  g.span(i, n));
                });
                MPI_Isend(send_buffer.data(), static_cast<int>(b.size),
                          MPI_DOUBLE, dst, tag, st.world_comm(),
                          &requests[pending++]);
            }
            MPI_Waitall(pending, requests, MPI_STATUSES_IGNORE);
            if (s < in_batches.size()) {
                const Batch& b = in_batches[s];
                parallelFor(static_cast<long>(b.end - b.first), [&](long q) {
                    const auto [i, k] =
                        in_list[b.first + static_cast<std::size_t>(q)];
                    const int bi = g.span(i, n), bk = g.span(k, n);
                    tileAt(U.data(), lld, g, i, k, bi, bk) =
                        Eigen::Map<const Eigen::MatrixXd>(
                            recv_buffer.data() +
                                b.offset[static_cast<std::size_t>(q)],
                            bi, bk);
                });
            }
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
    if (transpose && !st.has_cached_U())
        st.cache_U(transposeFactor(st, st.cached_L(), st.cached_L_desc(), n));
    const double* factor = transpose ? st.cached_U() : st.cached_L();
    trsm(st, transpose ? Triangle::Upper : Triangle::Lower, factor,
         st.cached_L_desc(), B, desc_b, n, ncols, false);
}

/// Transposed factor of a factor owned by one object, built on first use
/// and dropped when the factor changes.
struct SubstitutionCache {
    std::vector<double> upper;
    bool has_upper = false;
    void reset()
    {
        upper.clear();
        has_upper = false;
    }
};

/// Solves L X = B (transpose == false) or L^T X = B in place for a factor
/// that outlives the call, reusing the transposed factor kept in cache.
inline void trsmLowerFactorCached(DistributedState& st,
                                  SubstitutionCache& cache, const double* L,
                                  const int* desc_l, double* B,
                                  const int* desc_b, int n, int ncols,
                                  bool transpose)
{
    if (transpose && !cache.has_upper) {
        cache.upper = transposeFactor(st, L, desc_l, n);
        cache.has_upper = true;
    }
    const double* factor = transpose ? cache.upper.data() : L;
    trsm(st, transpose ? Triangle::Upper : Triangle::Lower, factor, desc_l, B,
         desc_b, n, ncols, false);
}

/// Solves L L^T X = B in place against a cached factor.
inline void solveLowerFactorCached(DistributedState& st,
                                   SubstitutionCache& cache, const double* L,
                                   const int* desc_l, double* B,
                                   const int* desc_b, int n, int ncols)
{
    trsmLowerFactorCached(st, cache, L, desc_l, B, desc_b, n, ncols, false);
    trsmLowerFactorCached(st, cache, L, desc_l, B, desc_b, n, ncols, true);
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
    if (const auto exact = schemeIIContext(); exact && rows > 0 && cols > 0) {
        // One exact product: every entry is a function of two columns of x.
        exact->gemm(true, false, cols, cols, rows, 1.0, x.data(), rows,
                    x.data(), rows, 0.0, gram.data(), cols);
        for (int j = 0; j < cols; ++j)
            for (int i = 0; i < j; ++i)
                gram(i, j) = gram(j, i);
        return gram;
    }
    const int row_tiles =
        static_cast<int>((static_cast<long long>(rows) + nb - 1) / nb);
    const int col_tiles =
        static_cast<int>((static_cast<long long>(cols) + nb - 1) / nb);
    for (int k = 0; k < row_tiles; ++k) {
        const int bk = std::min(nb, rows - k * nb);
        const Eigen::MatrixXd slab = x.middleRows(k * nb, bk);
        const long long tile_pairs = static_cast<long long>(col_tiles) *
                                     (static_cast<long long>(col_tiles) + 1) /
                                     2;
        parallelFor(static_cast<long>(tile_pairs), [&](long pair) {
            int i = 0;
            while ((static_cast<long long>(i) + 1) *
                       (static_cast<long long>(i) + 2) / 2 <=
                   pair)
                ++i;
            const int j = static_cast<int>(
                pair - static_cast<long long>(i) *
                           (static_cast<long long>(i) + 1) / 2);
            const int bi = std::min(nb, cols - i * nb);
            const int bj = std::min(nb, cols - j * nb);
            AlignedTile left(slab.middleCols(i * nb, bi)),
                right(slab.middleCols(j * nb, bj)),
                sum(gram.block(i * nb, j * nb, bi, bj));
            portable_tiles::addTransposeProduct(sum.map().data(),
                                                left.map().data(),
                                                right.map().data(), bi, bj, bk);
            gram.block(i * nb, j * nb, bi, bj) = sum.map();
        });
    }
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < j; ++i)
            gram(i, j) = gram(j, i);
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
 * L is the lower Cholesky factor in the same layout; upper, when given, is
 * its transpose from transposeFactor, which is otherwise built and dropped.
 * Cache presence is independent of the local pointer: a rank with no matrix
 * columns has an empty cached transpose and can pass an engaged null pointer.
 */
inline void choleskyInverseLower(
    DistributedState& st, const double* L, const int* desc, int n,
    std::vector<double>& inverse,
    std::optional<const double*> upper = std::nullopt)
{
    KernelWall wall(KernelWall::Kind::Solve);
    const TileGeometry g = geometryOf(st, desc);
    const std::size_t local_size =
        static_cast<std::size_t>(desc[8]) * g.localColumns(n);
    // The inverse takes a local array; without a cached transpose it is
    // followed by transposeFactor's, which that call checks itself.
    requireWorkspaceBudget(st, "the Cholesky inverse",
                           static_cast<std::int64_t>(local_size) *
                               static_cast<std::int64_t>(sizeof(double)),
                           availableHostBudget());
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
    if (upper.has_value()) {
        trsm(st, Triangle::Upper, *upper, desc, inverse.data(), desc, n, n,
             true);
        return;
    }
    const std::vector<double> U = transposeFactor(st, L, desc, n);
    trsm(st, Triangle::Upper, U.data(), desc, inverse.data(), desc, n, n, true);
}

/**
 * Brings the border tiles (tile rows from first_new on) of a partly factored
 * matrix to the state they have in a right-looking factorization after the
 * panel steps 0 .. first_new - 1: every border tile (i, j) with j < first_new
 * holds L_ij, and every border tile (i1, i2) with i2 >= first_new has received
 * the updates of those panels, in ascending panel order. The tiles of the
 * factored block move once, to the process rows that own border tiles, in
 * place of a broadcast of every panel to every rank. Collective.
 */
inline void extendBorder(DistributedState& st,
                         const DistributedState::TileCommunicators& comms,
                         const TileGeometry& g, double* A, int lld, int n,
                         int first_new, int tiles)
{
    const int nb = g.nb;
    const int np = st.nprocs();
    std::vector<char> row_has_border(static_cast<std::size_t>(g.nprow), 0);
    std::vector<int> mine;  // border tile rows of this process row
    for (int i = first_new; i < tiles; ++i) {
        row_has_border[static_cast<std::size_t>(g.ownerRow(i))] = 1;
        if (g.ownerRow(i) == g.myrow) mine.push_back(i);
    }
    const auto world_rank = [&](int row, int col) {
        return comms.rank_of[static_cast<std::size_t>(row) * g.npcol + col];
    };
    // L_ik for k < j, replicated along the process row, one block row per
    // border tile of this process row.
    std::vector<Eigen::MatrixXd> xrow;
    for (const int i: mine)
        xrow.emplace_back(g.span(i, n),
                          static_cast<Eigen::Index>(first_new) * nb);

    std::vector<int> send_counts(np), recv_counts(np), send_displs(np),
        recv_displs(np);
    std::vector<double> send, recv;
    std::vector<double> row_buffer;
    for (int j = 0; j < first_new; ++j) {
        const int jr = g.ownerRow(j), jc = g.ownerCol(j);
        const auto tiles_in_column = [&](int column) {
            int count = 0;
            for (int k = column; k <= j; k += g.npcol)
                ++count;
            return count;
        };
        // Tile row j of the factor goes from its owners (jr, column) to the
        // border-owning ranks of process column jc.
        std::int64_t column_bytes_sum = 0;
        std::int64_t column_bytes_max = 0;
        for (int column = 0; column < g.npcol; ++column) {
            const int count = tiles_in_column(column);
            if (count == 0) continue;
            const std::int64_t elems =
                static_cast<std::int64_t>(count) * nb * nb;
            column_bytes_sum += elems;
            if (elems > column_bytes_max) column_bytes_max = elems;
        }
        if (column_bytes_max > std::numeric_limits<int>::max() ||
            column_bytes_sum > std::numeric_limits<int>::max())
            throw std::length_error(
                "canonical border exchange exceeds MPI count range");
        std::fill(send_counts.begin(), send_counts.end(), 0);
        std::fill(recv_counts.begin(), recv_counts.end(), 0);
        for (int column = 0; column < g.npcol; ++column) {
            const int count = tiles_in_column(column);
            if (count == 0) continue;
            const int source = world_rank(jr, column);
            for (int row = 0; row < g.nprow; ++row) {
                if (!row_has_border[static_cast<std::size_t>(row)]) continue;
                const int target = world_rank(row, jc);
                const int size = static_cast<int>(
                    static_cast<std::int64_t>(count) * nb * nb);
                if (source == st.myrank()) send_counts[target] = size;
                if (target == st.myrank()) recv_counts[source] = size;
            }
        }
        int send_total = 0, recv_total = 0;
        for (int r = 0; r < np; ++r) {
            send_displs[r] = 0;  // every target receives the same payload
            recv_displs[r] = recv_total;
            recv_total += recv_counts[r];
            send_total = std::max(send_total, send_counts[r]);
        }
        send.assign(static_cast<std::size_t>(send_total), 0.0);
        if (send_total > 0) {
            std::size_t at = 0;
            for (int k = g.mycol; k <= j; k += g.npcol) {
                TileMap tile = tileAt(A, lld, g, j, k, nb, nb);
                Eigen::Map<Eigen::MatrixXd> out(send.data() + at, nb, nb);
                if (k == j)
                    copyStoredTriangle(out.data(), nb, tile, true);
                else
                    out = tile;
                at += static_cast<std::size_t>(nb) * nb;
            }
        }
        recv.assign(static_cast<std::size_t>(recv_total), 0.0);
        MPI_Alltoallv(send.data(), send_counts.data(), send_displs.data(),
                      MPI_DOUBLE, recv.data(), recv_counts.data(),
                      recv_displs.data(), MPI_DOUBLE, st.world_comm());

        if (!mine.empty() && g.mycol == jc) {
            const auto factor_tile = [&](int k) {
                const int source = world_rank(jr, g.ownerCol(k));
                const int position = (k - g.ownerCol(k)) / g.npcol;
                return Eigen::Map<const Eigen::MatrixXd>(
                    recv.data() + recv_displs[source] +
                        static_cast<std::size_t>(position) * nb * nb,
                    nb, nb);
            };
            const Eigen::MatrixXd upper = factor_tile(j).transpose();
            parallelFor(static_cast<long>(mine.size()), [&](long q) {
                const int i = mine[static_cast<std::size_t>(q)];
                const int bi = g.span(i, n);
                TileMap tile = tileAt(A, lld, g, i, j, bi, nb);
                AlignedTile pending(tile);
                for (int k = 0; k < j; ++k) {
                    AlignedTile left(
                        xrow[static_cast<std::size_t>(q)].middleCols(
                            static_cast<Eigen::Index>(k) * nb, nb)),
                        right(factor_tile(k));
                    portable_tiles::subtractProduct<true>(
                        pending.map(), left.map(), right.map());
                }
                AlignedTile factor(upper);
                portable_tiles::solveRightUpper(factor.map().data(),
                                                pending.map().data(), bi, nb);
                const Eigen::MatrixXd solved = pending.map();
                tile = solved;
                xrow[static_cast<std::size_t>(q)].middleCols(
                    static_cast<Eigen::Index>(j) * nb, nb) = solved;
            });
        }
        // The solved tiles of column j reach the whole process row.
        if (!mine.empty()) {
            std::size_t size = 0;
            for (const int i: mine)
                size += static_cast<std::size_t>(g.span(i, n)) * nb;
            row_buffer.assign(size, 0.0);
            if (g.mycol == jc) {
                std::size_t at = 0;
                for (std::size_t q = 0; q < mine.size(); ++q) {
                    const int bi = g.span(mine[q], n);
                    Eigen::Map<Eigen::MatrixXd>(row_buffer.data() + at, bi,
                                                nb) =
                        xrow[q].middleCols(static_cast<Eigen::Index>(j) * nb,
                                           nb);
                    at += static_cast<std::size_t>(bi) * nb;
                }
            }
            broadcastDoubles(row_buffer.data(), static_cast<std::int64_t>(size),
                             jc, comms.row);
            if (g.mycol != jc) {
                std::size_t at = 0;
                for (std::size_t q = 0; q < mine.size(); ++q) {
                    const int bi = g.span(mine[q], n);
                    xrow[q].middleCols(static_cast<Eigen::Index>(j) * nb, nb) =
                        Eigen::Map<const Eigen::MatrixXd>(
                            row_buffer.data() + at, bi, nb);
                    at += static_cast<std::size_t>(bi) * nb;
                }
            }
        }
    }

    // Updates among the border tiles from the panels 0 .. first_new - 1, in
    // ascending panel order. Tile (i1, i2) lives on (ownerRow(i1),
    // ownerCol(i2)); it needs the block row of i2 from the process row that
    // owns i2.
    std::vector<Eigen::MatrixXd> column_rows(static_cast<std::size_t>(tiles));
    for (int i2 = first_new; i2 < tiles; ++i2) {
        if (g.ownerCol(i2) != g.mycol) continue;
        Eigen::MatrixXd& block = column_rows[static_cast<std::size_t>(i2)];
        block.resize(g.span(i2, n), static_cast<Eigen::Index>(first_new) * nb);
        if (g.ownerRow(i2) == g.myrow) {
            for (std::size_t q = 0; q < mine.size(); ++q)
                if (mine[q] == i2) block = xrow[q];
        }
        broadcastDoubles(block.data(), static_cast<std::int64_t>(block.size()),
                         g.ownerRow(i2), comms.col);
    }
    std::vector<std::pair<int, int>> pairs;
    for (std::size_t q = 0; q < mine.size(); ++q)
        for (int i2 = first_new; i2 <= mine[q]; ++i2)
            if (g.ownerCol(i2) == g.mycol)
                pairs.emplace_back(static_cast<int>(q), i2);
    parallelFor(static_cast<long>(pairs.size()), [&](long u) {
        const std::size_t q =
            static_cast<std::size_t>(pairs[static_cast<std::size_t>(u)].first);
        const int i1 = mine[q];
        const int i2 = pairs[static_cast<std::size_t>(u)].second;
        const int b1 = g.span(i1, n), b2 = g.span(i2, n);
        TileMap target = tileAt(A, lld, g, i1, i2, b1, b2);
        const Eigen::MatrixXd& other =
            column_rows[static_cast<std::size_t>(i2)];
        AlignedTile sum(target);
        for (int j = 0; j < first_new; ++j) {
            AlignedTile left(
                xrow[q].middleCols(static_cast<Eigen::Index>(j) * nb, nb)),
                right(other.middleCols(static_cast<Eigen::Index>(j) * nb, nb));
            portable_tiles::subtractProduct<true>(sum.map(), left.map(),
                                                  right.map());
        }
        target = sum.map();
    });
}

/// Width, in matrix rows, of the outer blocks of the exact factorization.
/// The trailing update of one outer block is one Scheme II product with
/// this inner dimension, which amortizes the residue reconstruction. The
/// value depends on nothing but the environment, never on the grid.
inline int exactOuterWidth()
{
    static const int width = [] {
        const char* text = std::getenv("GPR_SCHEME2_OUTER_WIDTH");
        const int value = text && *text ? std::atoi(text) : 512;
        return std::max(1, value);
    }();
    return width;
}

/**
 * potrfLower with exact Scheme II trailing products and fixed-order panel
 * kernels. Outer blocks of exactOuterWidth() / nb tiles: inside an outer
 * block the panel is factored right-looking tile by tile (fixed-order
 * diagonal Cholesky, panel solve and inner updates); the rest of the
 * trailing matrix receives one exact product A_ij -= L_iB L_jB^T per outer
 * block B. Every tile receives the same operations in the same order on
 * every grid that shares nb, and with n_factored > 0 the border rows
 * receive exactly the operations of a factorization of the whole matrix.
 */
inline bool potrfLowerExact(DistributedState& st, const schemeii::Context& ctx,
                            double* A, const int* desc, int n, int n_factored)
{
    const TileGeometry g = geometryOf(st, desc);
    DistributedState::TileCommunicators comms = st.tile_communicators(desc[1]);
    const int lld = desc[8];
    const int nb = g.nb;
    const int tiles = g.tiles(n);
    if (n_factored % nb != 0 || n_factored < 0 || n_factored > n) return false;
    const int first_new = n_factored / nb;
    if (first_new >= tiles) return true;
    const int outer = std::max(1, exactOuterWidth() / nb);
    int healthy = 1;
    const auto local_row = [&](int i) {
        return static_cast<std::size_t>(i / g.nprow) * nb;
    };
    const auto local_col = [&](int j) {
        return static_cast<std::size_t>(j / g.npcol) * nb;
    };
    // First tile at or after `from` in my process row (column).
    const auto first_row_tile = [&](int from) {
        return from + ((g.myrow - from % g.nprow) + g.nprow) % g.nprow;
    };
    const auto first_col_tile = [&](int from) {
        return from + ((g.mycol - from % g.npcol) + g.npcol) % g.npcol;
    };
    // Rows of the tiles of my process row from tile `from` on.
    const auto rows_from = [&](int from) {
        std::size_t rows = 0;
        for (int i = first_row_tile(from); i < tiles; i += g.nprow)
            rows += static_cast<std::size_t>(g.span(i, n));
        return rows;
    };
    const auto cols_from = [&](int from) {
        std::size_t cols = 0;
        for (int j = first_col_tile(from); j < tiles; j += g.npcol)
            cols += static_cast<std::size_t>(g.span(j, n));
        return cols;
    };

    std::vector<double> diagonal, row_panel, col_panel, chunk, outer_rows,
        outer_cols;
    for (int t0 = 0; t0 < tiles; t0 += outer) {
        const int t1 = std::min(tiles, t0 + outer);
        const int width = (t1 - 1) * nb + g.span(t1 - 1, n) - t0 * nb;
        // Outer panel rows of my row tiles >= t1 and my column tiles >= t1.
        const std::size_t after_rows = rows_from(t1),
                          after_cols = cols_from(t1);
        outer_rows.assign(after_rows * width, 0.0);
        outer_cols.assign(after_cols * width, 0.0);

        for (int k = t0; k < t1; ++k) {
            const int kr = g.ownerRow(k), kc = g.ownerCol(k);
            const int bk = g.span(k, n);
            const bool final_diagonal = k < first_new;

            // Diagonal tile: factored by its owner unless already final;
            // shared down its process column for the panel solve.
            if (g.mycol == kc) {
                diagonal.assign(static_cast<std::size_t>(bk) * bk, 0.0);
                if (g.myrow == kr) {
                    double* tile = A + local_row(k) + local_col(k) * lld;
                    if (!final_diagonal) {
                        for (int c = 1; c < bk; ++c)
                            for (int r = 0; r < c; ++r)
                                tile[r + static_cast<std::size_t>(c) * lld] =
                                    0.0;
                        if (!storedLowerOk(tile, lld, bk) ||
                            !fixed::choleskyLower(tile, lld, bk)) {
                            healthy = 0;
                            for (int c = 0; c < bk; ++c)
                                for (int r = 0; r < bk; ++r)
                                    tile[r + static_cast<std::size_t>(c) *
                                                 lld] = r == c ? 1.0 : 0.0;
                        }
                        // The stored factor tile is lower triangular.
                        for (int c = 1; c < bk; ++c)
                            for (int r = 0; r < c; ++r)
                                tile[r + static_cast<std::size_t>(c) * lld] =
                                    0.0;
                    }
                    if (!storedLowerOk(tile, lld, bk)) {
                        healthy = 0;
                        for (int c = 0; c < bk; ++c)
                            for (int r = 0; r < bk; ++r)
                                tile[r + static_cast<std::size_t>(c) * lld] =
                                    r == c ? 1.0 : 0.0;
                    }
                    for (int c = 0; c < bk; ++c)
                        for (int r = c; r < bk; ++r)
                            diagonal[r + static_cast<std::size_t>(c) * bk] =
                                tile[r + static_cast<std::size_t>(c) * lld];
                }
                broadcastDoubles(diagonal.data(),
                                 static_cast<std::int64_t>(bk) * bk, kr,
                                 comms.col);
            }

            // Panel tiles below the diagonal in my process row: rows from
            // first_new on are solved (X L^T = A_ik); earlier rows are final.
            const int panel_first = first_row_tile(k + 1);
            const std::size_t panel_rows = rows_from(k + 1);
            row_panel.assign(panel_rows * bk, 0.0);
            if (g.mycol == kc && panel_rows > 0) {
                double* column =
                    A + local_row(panel_first) + local_col(k) * lld;
                const int solve_first =
                    first_row_tile(std::max(k + 1, first_new));
                if (solve_first < tiles) {
                    const std::size_t skip =
                        static_cast<std::size_t>((solve_first - panel_first) /
                                                 g.nprow) *
                        nb;
                    const std::size_t solve_rows = panel_rows - skip;
                    const long pieces =
                        static_cast<long>((solve_rows + 255) / 256);
                    parallelFor(pieces, [&](long p) {
                        const std::size_t r0 =
                            static_cast<std::size_t>(p) * 256;
                        const std::size_t count =
                            std::min<std::size_t>(256, solve_rows - r0);
                        fixed::solveRightLowerTranspose(
                            diagonal.data(), bk, bk, column + skip + r0, lld,
                            static_cast<std::int64_t>(count));
                    });
                }
                for (int c = 0; c < bk; ++c)
                    std::copy_n(column + static_cast<std::size_t>(c) * lld,
                                panel_rows,
                                row_panel.data() +
                                    static_cast<std::size_t>(c) * panel_rows);
            }
            if (panel_rows > 0)
                broadcastDoubles(row_panel.data(),
                                 static_cast<std::int64_t>(panel_rows) * bk, kc,
                                 comms.row);

            // Column panel: L_jk for my column tiles j > k, stacked by
            // ascending j. Process row r holds the tiles it owns in its row
            // panel and sends them down this process column.
            const int col_first = first_col_tile(k + 1);
            const std::size_t panel_cols = cols_from(k + 1);
            col_panel.assign(panel_cols * bk, 0.0);
            for (int r = 0; r < g.nprow; ++r) {
                std::vector<int> mine;
                std::size_t rows = 0;
                for (int j = col_first; j < tiles; j += g.npcol)
                    if (g.ownerRow(j) == r) {
                        mine.push_back(j);
                        rows += static_cast<std::size_t>(g.span(j, n));
                    }
                if (rows == 0) continue;
                chunk.assign(rows * bk, 0.0);
                if (g.myrow == r) {
                    std::size_t at = 0;
                    for (const int j: mine) {
                        const std::size_t offset =
                            static_cast<std::size_t>((j - panel_first) /
                                                     g.nprow) *
                            nb;
                        const int bj = g.span(j, n);
                        for (int c = 0; c < bk; ++c)
                            std::copy_n(
                                row_panel.data() + offset +
                                    static_cast<std::size_t>(c) * panel_rows,
                                bj,
                                chunk.data() + at +
                                    static_cast<std::size_t>(c) * rows);
                        at += static_cast<std::size_t>(bj);
                    }
                }
                broadcastDoubles(chunk.data(),
                                 static_cast<std::int64_t>(rows) * bk, r,
                                 comms.col);
                std::size_t at = 0;
                for (const int j: mine) {
                    const std::size_t offset =
                        static_cast<std::size_t>((j - col_first) / g.npcol) *
                        nb;
                    const int bj = g.span(j, n);
                    for (int c = 0; c < bk; ++c)
                        std::copy_n(
                            chunk.data() + at +
                                static_cast<std::size_t>(c) * rows,
                            bj,
                            col_panel.data() + offset +
                                static_cast<std::size_t>(c) * panel_cols);
                    at += static_cast<std::size_t>(bj);
                }
            }

            // Inner updates inside the outer panel, fixed order:
            // A_ij -= L_ik L_jk^T for my tiles k < j < t1, i >= j, i >=
            // first_new. Work items of at most 512 rows of one column tile.
            std::vector<std::pair<int, std::size_t>> inner;
            for (int j = col_first; j < t1; j += g.npcol) {
                const int i0 = first_row_tile(std::max(j, first_new));
                if (i0 >= tiles) continue;
                const std::size_t row_offset =
                    static_cast<std::size_t>((i0 - panel_first) / g.nprow) * nb;
                for (std::size_t r = row_offset; r < panel_rows; r += 512)
                    inner.emplace_back(j, r);
            }
            parallelFor(static_cast<long>(inner.size()), [&](long q) {
                const auto [j, r] = inner[static_cast<std::size_t>(q)];
                const std::size_t col_offset =
                    static_cast<std::size_t>((j - col_first) / g.npcol) * nb;
                const std::size_t rows =
                    std::min<std::size_t>(512, panel_rows - r);
                // Row r of the panel is local row local_row(panel_first) + r.
                fixed::subtractProductTransposed(
                    row_panel.data() + r, static_cast<std::int64_t>(panel_rows),
                    col_panel.data() + col_offset,
                    static_cast<std::int64_t>(panel_cols),
                    A + local_row(panel_first) + r + local_col(j) * lld, lld,
                    static_cast<std::int64_t>(rows), g.span(j, n), bk);
            });

            // Keep the panel rows and columns past the outer panel.
            if (t1 < tiles) {
                const std::size_t column =
                    static_cast<std::size_t>(k - t0) * nb;
                const std::size_t row_skip = panel_rows - after_rows;
                const std::size_t col_skip = panel_cols - after_cols;
                for (int c = 0; c < bk; ++c) {
                    std::copy_n(row_panel.data() + row_skip +
                                    static_cast<std::size_t>(c) * panel_rows,
                                after_rows,
                                outer_rows.data() + (column + c) * after_rows);
                    std::copy_n(col_panel.data() + col_skip +
                                    static_cast<std::size_t>(c) * panel_cols,
                                after_cols,
                                outer_cols.data() + (column + c) * after_cols);
                }
            }
        }

        // Exact trailing update of the outer block.
        if (t1 >= tiles || after_rows == 0 || after_cols == 0) continue;
        const int row_first = first_row_tile(t1),
                  col_first = first_col_tile(t1);
        const schemeii::Plan plan = ctx.plan(width);
        const schemeii::Operand left = ctx.prepareRows(
            outer_rows.data(), static_cast<std::int64_t>(after_rows), false,
            static_cast<std::int64_t>(after_rows), width, plan);
        const schemeii::Operand right = ctx.prepareColumns(
            outer_cols.data(), static_cast<std::int64_t>(after_cols), true,
            width, static_cast<std::int64_t>(after_cols), plan);
        std::vector<schemeii::Task> tasks;
        for (int j = col_first; j < tiles; j += g.npcol) {
            const int i0 = first_row_tile(std::max({j, first_new, t1}));
            if (i0 >= tiles) continue;
            const std::size_t row_offset =
                static_cast<std::size_t>((i0 - row_first) / g.nprow) * nb;
            const std::size_t col_offset =
                static_cast<std::size_t>((j - col_first) / g.npcol) * nb;
            tasks.push_back({&left, static_cast<std::int64_t>(row_offset),
                             static_cast<std::int64_t>(after_rows - row_offset),
                             &right, static_cast<std::int64_t>(col_offset),
                             g.span(j, n), -1.0, 1.0,
                             A + local_row(i0) + local_col(j) * lld, lld});
        }
        ctx.run(tasks);
    }
    MPI_Allreduce(MPI_IN_PLACE, &healthy, 1, MPI_INT, MPI_MIN, st.world_comm());
    return healthy != 0;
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
    KernelWall wall(KernelWall::Kind::Factor);
    if (n <= 0) return true;
    if (const auto exact = schemeIIContext())
        return potrfLowerExact(st, *exact, A, desc, n, n_factored);
    const TileGeometry g = geometryOf(st, desc);
    DistributedState::TileCommunicators comms = st.tile_communicators(desc[1]);
    const int lld = desc[8];
    const int tiles = g.tiles(n);
    if (n_factored % g.nb != 0 || n_factored < 0 || n_factored > n)
        return false;
    const int first_new = n_factored / g.nb;
    int healthy = 1;

    // Factored panel k: the solved tiles (i, k) of this process row, and
    // the tiles (j, k) that the tile columns j of this process column take
    // as the transposed operand, both packed aligned so the solve and the
    // trailing products read them in place. Two panels alternate so that
    // panel k + 1 is factored and sent while panel k still updates.
    struct Panel {
        AlignedBuffer row_store, col_store;
        double* row = nullptr;
        double* col = nullptr;
        std::vector<int> rows, cols;
        std::vector<std::size_t> row_offset, col_slot, chunk_offset;
    };
    const int group = std::max(1, choleskyPanelGroup().load());
    // Two sets of `group` panels: the set of one group is read by its
    // trailing update while the next group factors into the other set.
    std::vector<Panel> panels(2 * static_cast<std::size_t>(group));
    for (Panel& p: panels)
        p.col_slot.assign(static_cast<std::size_t>(tiles), 0);
    const auto panelOf = [&](int k) -> Panel& {
        const int offset = k - first_new;
        return panels[static_cast<std::size_t>((offset / group) % 2 * group +
                                               offset % group)];
    };
    std::vector<double> diagonal;
    Eigen::MatrixXd scratch;

    // Diagonal factor, panel solve and the row and column broadcasts of
    // panel k. Expects every tile of column k to hold all updates of the
    // panels before k.
    const auto factorPanel = [&](int k, Panel& p) {
        const int kr = g.ownerRow(k);
        const int kc = g.ownerCol(k);
        const int bk = g.span(k, n);

        // Diagonal tile: factor on its owner, share down its process column.
        if (g.mycol == kc) {
            diagonal.assign(static_cast<std::size_t>(bk) * bk, 0.0);
            if (g.myrow == kr) {
                TileMap tile = tileAt(A, lld, g, k, k, bk, bk);
                scratch.resize(bk, bk);
                copyStoredTriangle(scratch.data(), bk, tile, true);
                AlignedTile block(scratch);
                if (!storedLowerOk(scratch.data(), bk, bk) ||
                    !portable_tiles::factorLower(block.map().data(), bk)) {
                    healthy = 0;
                    scratch.setIdentity(bk, bk);
                } else {
                    TileMap factored(block.map().data(), bk, bk,
                                     Eigen::OuterStride<>(bk));
                    copyStoredTriangle(scratch.data(), bk, factored, true);
                    if (!storedLowerOk(scratch.data(), bk, bk)) {
                        healthy = 0;
                        scratch.setIdentity(bk, bk);
                    }
                }
                tile = scratch;
                Eigen::Map<Eigen::MatrixXd>(diagonal.data(), bk, bk) = scratch;
            }
            broadcastDoubles(diagonal.data(),
                             static_cast<std::int64_t>(bk) * bk, kr, comms.col);
        }

        // Panel tiles below the diagonal tile in this process row.
        p.rows.clear();
        p.row_offset.clear();
        std::size_t row_size = 0;
        for (int i =
                 k + 1 + ((g.myrow - (k + 1) % g.nprow) + g.nprow) % g.nprow;
             i < tiles; i += g.nprow) {
            p.rows.push_back(i);
            p.row_offset.push_back(row_size);
            row_size += AlignedBuffer::padded(
                static_cast<std::size_t>(g.span(i, n)) * bk);
        }
        p.row = p.row_store.reserve(row_size);
        if (g.mycol == kc) {
            const Eigen::MatrixXd upper =
                Eigen::Map<const Eigen::MatrixXd>(diagonal.data(), bk, bk)
                    .transpose();
            // One aligned copy of the factor serves every tile of the panel.
            AlignedTile factor(upper);
            parallelFor(static_cast<long>(p.rows.size()), [&](long q) {
                const int i = p.rows[static_cast<std::size_t>(q)];
                const int bi = g.span(i, n);
                TileMap tile = tileAt(A, lld, g, i, k, bi, bk);
                // X L^T = A_ik with L^T as an explicit upper factor.
                AlignedMap rhs(
                    p.row + p.row_offset[static_cast<std::size_t>(q)], bi, bk);
                rhs = tile;
                portable_tiles::solveRightUpper(factor.map().data(), rhs.data(),
                                                bi, bk);
                tile = rhs;
            });
        }
        if (row_size > 0)
            broadcastDoubles(p.row, static_cast<std::int64_t>(row_size), kc,
                             comms.row);

        // The process column that owns tile column j needs panel tile j,
        // which the row broadcast delivered to process (j mod nprow, any
        // column). Each process row r sends its share straight into the
        // packed column panel.
        p.cols.clear();
        std::size_t col_size = 0;
        p.chunk_offset.assign(static_cast<std::size_t>(g.nprow) + 1, 0);
        const int first_col =
            k + 1 + ((g.mycol - (k + 1) % g.npcol) + g.npcol) % g.npcol;
        for (int r = 0; r < g.nprow; ++r) {
            p.chunk_offset[static_cast<std::size_t>(r)] = col_size;
            for (int j = first_col; j < tiles; j += g.npcol) {
                if (g.ownerRow(j) != r) continue;
                p.col_slot[static_cast<std::size_t>(j)] = col_size;
                col_size += AlignedBuffer::padded(
                    static_cast<std::size_t>(g.span(j, n)) * bk);
                p.cols.push_back(j);
            }
        }
        p.chunk_offset[static_cast<std::size_t>(g.nprow)] = col_size;
        p.col = p.col_store.reserve(col_size);
        for (int r = 0; r < g.nprow; ++r) {
            const std::size_t begin =
                p.chunk_offset[static_cast<std::size_t>(r)];
            const std::size_t chunk =
                p.chunk_offset[static_cast<std::size_t>(r) + 1] - begin;
            if (chunk == 0) continue;
            if (g.myrow == r) {
                for (int j = first_col; j < tiles; j += g.npcol) {
                    if (g.ownerRow(j) != r) continue;
                    // Panel rows of this process row ascend in steps of
                    // nprow from rows[0].
                    const std::size_t q = static_cast<std::size_t>(
                        (j - p.rows.front()) / g.nprow);
                    std::copy_n(
                        p.row + p.row_offset[q],
                        static_cast<std::size_t>(g.span(j, n)) * bk,
                        p.col + p.col_slot[static_cast<std::size_t>(j)]);
                }
            }
            broadcastDoubles(p.col + begin, static_cast<std::int64_t>(chunk), r,
                             comms.col);
        }
    };

    // Tiles (i, j) this rank owns with i >= j and j in [j_first, j_last],
    // listed as (position of i in the rows of p, j).
    const auto collect = [&](const Panel& p, int j_first, int j_last,
                             std::vector<std::pair<int, int>>& pairs) {
        pairs.clear();
        for (std::size_t q = 0; q < p.rows.size(); ++q)
            for (int j: p.cols)
                if (j >= j_first && j <= j_last && j <= p.rows[q])
                    pairs.emplace_back(static_cast<int>(q), j);
    };
    // A_ij -= L_ik L_jk^T for the panels k in [k_first, k_last], ascending,
    // one whole-tile product per panel on one aligned copy of the tile.
    // `rows` is the panel whose row list `pairs` indexes.
    const bool in_place_full_tiles =
        g.nb == 64 && portable_tiles::fullTileInPlaceAvailable();
    const auto update = [&](int k_first, int k_last, const Panel& rows,
                            const std::vector<std::pair<int, int>>& pairs,
                            long u) {
        const auto& pair = pairs[static_cast<std::size_t>(u)];
        const int i = rows.rows[static_cast<std::size_t>(pair.first)];
        const int j = pair.second;
        const int bi = g.span(i, n);
        const int bj = g.span(j, n);
        TileMap target = tileAt(A, lld, g, i, j, bi, bj);
        const auto apply = [&](auto&& sum) {
            for (int k = k_first; k <= k_last; ++k) {
                const Panel& p = panelOf(k);
                const int bk = g.span(k, n);
                const std::size_t q =
                    static_cast<std::size_t>((i - p.rows.front()) / g.nprow);
                const AlignedMap left(p.row + p.row_offset[q], bi, bk);
                const AlignedMap right(
                    p.col + p.col_slot[static_cast<std::size_t>(j)], bj, bk);
                portable_tiles::subtractProduct<true>(sum, left, right);
            }
        };
        if (in_place_full_tiles && bi == 64 && bj == 64 &&
            g.span(k_last, n) == 64) {
            apply(target);
        } else {
            AlignedTile sum(target);
            apply(sum.map());
            target = sum.map();
        }
    };
    // Factors the panels [k0, k_end) of a group whose columns hold every
    // update of the earlier groups. Each panel updates the later columns of
    // its own group before the next panel factors.
    std::vector<std::pair<int, int>> group_pairs;
    const auto factorGroup = [&](int k0, int k_end) {
        for (int k = k0; k < k_end; ++k) {
            factorPanel(k, panelOf(k));
            if (k + 1 >= k_end) break;
            collect(panelOf(k), k + 1, k_end - 1, group_pairs);
            parallelFor(static_cast<long>(group_pairs.size()), [&](long u) {
                update(k, k, panelOf(k), group_pairs, u);
            });
        }
    };

    if (first_new > 0 && first_new < tiles)
        extendBorder(st, comms, g, A, lld, n, first_new, tiles);
    if (first_new < tiles)
        factorGroup(first_new, std::min(tiles, first_new + group));
    // Every tile receives the updates of the panels in ascending order, as in
    // the plain right-looking loop; only the schedule changes. The columns
    // of the next group take the updates of the current group first, and the
    // next group is factored and broadcast on the calling thread while the
    // workers apply the current group to the columns beyond it, which no
    // step of the next group reads or writes.
    std::vector<std::pair<int, int>> next_pairs, rest_pairs;
    for (int k0 = first_new;; k0 += group) {
        const int k_end = std::min(tiles, k0 + group);
        if (k_end >= tiles) break;
        const int next_end = std::min(tiles, k_end + group);
        const Panel& last = panelOf(k_end - 1);
        collect(last, k_end, next_end - 1, next_pairs);
        collect(last, next_end, tiles - 1, rest_pairs);
        parallelFor(static_cast<long>(next_pairs.size()), [&](long u) {
            update(k0, k_end - 1, last, next_pairs, u);
        });
        const auto rest = [&](long u) {
            update(k0, k_end - 1, last, rest_pairs, u);
        };
        if (static_cast<long>(rest_pairs.size()) <
            2L * tileThreadCount().load()) {
            // Too few tiles to cover the next group: its panel solves gain
            // more from the threads than from the overlap.
            parallelFor(static_cast<long>(rest_pairs.size()), rest);
            factorGroup(k_end, next_end);
            continue;
        }
        TileBackground background(static_cast<long>(rest_pairs.size()), rest);
        factorGroup(k_end, next_end);
        background.finish();
    }
    MPI_Allreduce(MPI_IN_PLACE, &healthy, 1, MPI_INT, MPI_MIN, st.world_comm());
    return healthy != 0;
}

/**
 * Single-rank local counterpart of potrfLowerExact: same outer block width,
 * fixed-order panel kernels, and Scheme II trailing updates, with no MPI.
 */
inline bool potrfLowerExactLocal(const schemeii::Context& ctx, double* A,
                                 int lld, int n, int nb)
{
    if (n <= 0) return true;
    if (nb <= 0 || lld < n) return false;
    const int tiles =
        static_cast<int>((static_cast<long long>(n) + nb - 1) / nb);
    const auto span = [&](int tile) { return std::min(nb, n - tile * nb); };
    const int outer = std::max(1, exactOuterWidth() / nb);
    std::vector<double> diagonal;

    for (int t0 = 0; t0 < tiles; t0 += outer) {
        const int t1 = std::min(tiles, t0 + outer);
        const int width = (t1 - 1) * nb + span(t1 - 1) - t0 * nb;

        for (int k = t0; k < t1; ++k) {
            const int bk = span(k);
            const std::size_t col_k = static_cast<std::size_t>(k) * nb;
            double* diag = A + col_k + col_k * static_cast<std::size_t>(lld);
            for (int c = 1; c < bk; ++c)
                for (int r = 0; r < c; ++r)
                    diag[r + static_cast<std::size_t>(c) * lld] = 0.0;
            if (!storedLowerOk(diag, lld, bk) ||
                !fixed::choleskyLower(diag, lld, bk))
                return false;
            for (int c = 1; c < bk; ++c)
                for (int r = 0; r < c; ++r)
                    diag[r + static_cast<std::size_t>(c) * lld] = 0.0;
            if (!storedLowerOk(diag, lld, bk)) return false;

            diagonal.assign(static_cast<std::size_t>(bk) * bk, 0.0);
            for (int c = 0; c < bk; ++c)
                for (int r = c; r < bk; ++r)
                    diagonal[r + static_cast<std::size_t>(c) * bk] =
                        diag[r + static_cast<std::size_t>(c) * lld];

            const int panel_start = (k + 1) * nb;
            if (panel_start >= n) continue;
            const std::size_t panel_rows =
                static_cast<std::size_t>(n - panel_start);
            double* column = A + static_cast<std::size_t>(panel_start) +
                             col_k * static_cast<std::size_t>(lld);
            const long pieces = static_cast<long>((panel_rows + 255) / 256);
            parallelFor(pieces, [&](long p) {
                const std::size_t r0 = static_cast<std::size_t>(p) * 256;
                const std::size_t count =
                    std::min<std::size_t>(256, panel_rows - r0);
                fixed::solveRightLowerTranspose(
                    diagonal.data(), bk, bk, column + r0, lld,
                    static_cast<std::int64_t>(count));
            });

            std::vector<std::pair<int, std::size_t>> inner;
            for (int j = k + 1; j < t1; ++j) {
                const std::size_t row_offset =
                    static_cast<std::size_t>(j - (k + 1)) * nb;
                for (std::size_t r = row_offset; r < panel_rows; r += 512)
                    inner.emplace_back(j, r);
            }
            parallelFor(static_cast<long>(inner.size()), [&](long q) {
                const auto [j, r] = inner[static_cast<std::size_t>(q)];
                const std::size_t col_offset =
                    static_cast<std::size_t>(j - (k + 1)) * nb;
                const std::size_t rows =
                    std::min<std::size_t>(512, panel_rows - r);
                fixed::subtractProductTransposed(
                    column + r, lld, column + col_offset, lld,
                    A + static_cast<std::size_t>(panel_start) + r +
                        static_cast<std::size_t>(j) * nb *
                            static_cast<std::size_t>(lld),
                    lld, static_cast<std::int64_t>(rows), span(j), bk);
            });
        }

        if (t1 >= tiles) continue;
        const std::size_t after_start = static_cast<std::size_t>(t1) * nb;
        const std::size_t after_rows = static_cast<std::size_t>(n) - after_start;
        if (after_rows == 0) continue;
        const double* outer_panel =
            A + after_start +
            static_cast<std::size_t>(t0) * nb * static_cast<std::size_t>(lld);
        const schemeii::Plan plan = ctx.plan(width);
        const schemeii::Operand left = ctx.prepareRows(
            outer_panel, lld, false, static_cast<std::int64_t>(after_rows),
            width, plan);
        const schemeii::Operand right = ctx.prepareColumns(
            outer_panel, lld, true, width,
            static_cast<std::int64_t>(after_rows), plan);
        std::vector<schemeii::Task> tasks;
        for (int j = t1; j < tiles; ++j) {
            const std::size_t offset = static_cast<std::size_t>(j - t1) * nb;
            const std::size_t index = after_start + offset;
            tasks.push_back({&left, static_cast<std::int64_t>(offset),
                             static_cast<std::int64_t>(after_rows - offset),
                             &right, static_cast<std::int64_t>(offset), span(j),
                             -1.0, 1.0,
                             A + index + index * static_cast<std::size_t>(lld),
                             lld});
        }
        ctx.run(tasks);
    }
    return true;
}

/**
 * Single-rank local counterpart of potrfLower: applies the exact same nb x nb
 * tile Cholesky, panel solves, and ascending-panel trailing updates on a
 * column-major matrix without entering MPI, so rank-local and collective
 * factorizations match bit-for-bit.
 */
inline bool potrfLowerLocal(double* A, int lld, int n, int nb)
{
    KernelWall wall(KernelWall::Kind::Factor);
    if (n <= 0) return true;
    if (nb <= 0 || lld < n) return false;
    if (const auto exact = schemeIIContext())
        return potrfLowerExactLocal(*exact, A, lld, n, nb);

    const int tiles =
        static_cast<int>((static_cast<long long>(n) + nb - 1) / nb);
    const auto span = [&](int tile) { return std::min(nb, n - tile * nb); };
    const auto tileAtLocal = [&](int row_tile, int col_tile, int rows,
                                 int cols) {
        return TileMap(A + static_cast<std::size_t>(row_tile) * nb +
                           static_cast<std::size_t>(col_tile) * nb *
                               static_cast<std::size_t>(lld),
                       rows, cols, Eigen::OuterStride<>(lld));
    };
    const bool in_place_full_tiles =
        nb == 64 && portable_tiles::fullTileInPlaceAvailable();

    Eigen::MatrixXd scratch;
    AlignedBuffer panel_store;
    std::vector<std::size_t> panel_offset;
    std::vector<std::pair<int, int>> pairs;

    for (int k = 0; k < tiles; ++k) {
        const int bk = span(k);
        TileMap diag = tileAtLocal(k, k, bk, bk);
        scratch.resize(bk, bk);
        copyStoredTriangle(scratch.data(), bk, diag, true);
        AlignedTile block(scratch);
        if (!storedLowerOk(scratch.data(), bk, bk) ||
            !portable_tiles::factorLower(block.map().data(), bk))
            return false;
        TileMap factored(block.map().data(), bk, bk, Eigen::OuterStride<>(bk));
        copyStoredTriangle(scratch.data(), bk, factored, true);
        if (!storedLowerOk(scratch.data(), bk, bk)) return false;
        diag = scratch;

        if (k + 1 >= tiles) break;
        const int panel_tiles = tiles - (k + 1);
        panel_offset.resize(static_cast<std::size_t>(panel_tiles));
        std::size_t panel_size = 0;
        for (int q = 0; q < panel_tiles; ++q) {
            panel_offset[static_cast<std::size_t>(q)] = panel_size;
            panel_size += AlignedBuffer::padded(
                static_cast<std::size_t>(span(k + 1 + q)) * bk);
        }
        double* panel = panel_store.reserve(panel_size);
        const Eigen::MatrixXd upper = scratch.transpose();
        AlignedTile factor(upper);
        parallelFor(static_cast<long>(panel_tiles), [&](long q) {
            const int i = k + 1 + static_cast<int>(q);
            const int bi = span(i);
            TileMap tile = tileAtLocal(i, k, bi, bk);
            AlignedMap rhs(panel + panel_offset[static_cast<std::size_t>(q)],
                           bi, bk);
            rhs = tile;
            portable_tiles::solveRightUpper(factor.map().data(), rhs.data(), bi,
                                            bk);
            tile = rhs;
        });

        pairs.clear();
        for (int i = k + 1; i < tiles; ++i)
            for (int j = k + 1; j <= i; ++j)
                pairs.emplace_back(i, j);
        parallelFor(static_cast<long>(pairs.size()), [&](long u) {
            const auto [i, j] = pairs[static_cast<std::size_t>(u)];
            const int bi = span(i);
            const int bj = span(j);
            TileMap target = tileAtLocal(i, j, bi, bj);
            const AlignedMap left(
                panel + panel_offset[static_cast<std::size_t>(i - (k + 1))], bi,
                bk);
            const AlignedMap right(
                panel + panel_offset[static_cast<std::size_t>(j - (k + 1))], bj,
                bk);
            if (in_place_full_tiles && bi == 64 && bj == 64 && bk == 64) {
                portable_tiles::subtractProduct<true>(target, left, right);
            } else {
                AlignedTile sum(target);
                portable_tiles::subtractProduct<true>(sum.map(), left, right);
                target = sum.map();
            }
        });
    }
    return true;
}

}  // namespace canonical
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_CANONICAL_TRIANGULAR_H_
