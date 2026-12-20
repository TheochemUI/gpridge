// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// BLACS process grids and ScaLAPACK descriptor/buffer utilities.

#ifndef GPR_LINALG_DISTRIBUTEDSTATE_H_
#define GPR_LINALG_DISTRIBUTEDSTATE_H_

#include <mpi.h>
#ifdef __linux__
#include <sched.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../backend/Macros.h"
// ScaLAPACK / BLACS / PBLAS symbols are loaded at runtime (dlopen + dlsym); the
// loader provides global forwarders preserving the original symbol names so the
// calls below are unchanged. Conda-forge scalapack 2.1.0 bundles BLACS into
// libscalapack.so. See ScalapackLib.h for the runtime-vs-Eigen rationale.
#include "LinalgThreads.h"
#include "Lp64Limits.h"
#include "MpiCommunicator.h"
#include "MpiThreading.h"
#include "ScalapackLib.h"
#include "TileParallel.h"

namespace gpr {
namespace linalg {

enum class DistributedBackendKind { None, Scalapack, Slate };

constexpr DistributedBackendKind compiled_distributed_backend() noexcept
{
#if defined(GPR_LINALG_SLATE)
    return DistributedBackendKind::Slate;
#elif defined(GPR_LINALG_SCALAPACK)
    return DistributedBackendKind::Scalapack;
#else
    return DistributedBackendKind::None;
#endif
}

constexpr const char* distributed_backend_name(
    DistributedBackendKind backend) noexcept
{
    switch (backend) {
        case DistributedBackendKind::Slate:
            return "slate";
        case DistributedBackendKind::Scalapack:
            return "scalapack";
        case DistributedBackendKind::None:
            return "eigen";
    }
    return "eigen";
}

class DistributedState {
public:
    struct CholeskyFactorSnapshot {
        std::vector<double> values;
        std::array<int, 9> descriptor{};
        int order = 0;
        // Generations this factor was computed under. restore_cached_L
        // rejects a snapshot whose generations differ from this state.
        std::uint64_t factorization_generation = 0;
        std::uint64_t grid_generation = 0;

        [[nodiscard]] bool valid() const noexcept
        {
            // A global factor can have no entries on an idle rank.
            return order > 0 && descriptor[2] == order &&
                   descriptor[3] == order && descriptor[8] > 0;
        }

        void clear() noexcept
        {
            values.clear();
            descriptor.fill(0);
            order = 0;
            factorization_generation = 0;
            grid_generation = 0;
        }
    };

    static DistributedState& instance()
    {
        static DistributedState inst;
        return inst;
    }

    /// Construct independent factor storage on a shared process group.
    /// Grid initialization and destruction are collective on that group.
    explicit DistributedState(
        std::shared_ptr<const MpiCommunicator> communication)
        : communication_(std::move(communication))
    {
        if (!communication_)
            throw std::invalid_argument(
                "distributed state requires communication");
    }

    ~DistributedState()
    {
        int mpi_up = 0;
        int mpi_fin = 0;
        MPI_Initialized(&mpi_up);
        MPI_Finalized(&mpi_fin);
        if (!mpi_up || mpi_fin) return;
        release_grids();
        communication_.reset();
        if (owns_mpi_) MPI_Finalize();
    }

    [[nodiscard]] const std::shared_ptr<const MpiCommunicator>& communication()
        const noexcept
    {
        return communication_;
    }

    [[nodiscard]] std::uint64_t grid_generation() const noexcept
    {
        return grid_generation_;
    }

    /// Distributed factorization the solves of this state use. The
    /// selection is process-wide; see configureDistributedFactorization.
    [[nodiscard]] DistributedFactorization factorization() const noexcept
    {
        return distributedFactorization();
    }

    [[nodiscard]] bool reproducible() const noexcept
    {
        return factorization() == DistributedFactorization::Reproducible;
    }

    /// True when an LP64 ScaLAPACK routine cannot index the local arrays of
    /// desc on its process grid (Lp64Limits.h). The answer depends on the
    /// descriptor fields only, so every process of the grid agrees.
    [[nodiscard]] bool exceeds_lp64(const int* desc) const
    {
        int rows = 0, cols = 0;
        descriptor_grid(desc, rows, cols);
        return exceedsLp64(desc, rows, cols);
    }

    /// True when a factorization, substitution or inverse on desc (and on
    /// the second operand other, when given) runs on the tile kernels:
    /// always under the reproducible selection, and under the library
    /// selection when the LP64 ScaLAPACK routine would overflow its element
    /// offsets on either operand. The tile kernels index in 64 bits. The
    /// first rerouted call of a process prints one line on the root rank.
    [[nodiscard]] bool tile_kernels(const int* desc, const char* routine,
                                    const int* other = nullptr) const
    {
        if (reproducible()) return true;
        if (other != nullptr && !exceeds_lp64(desc) && exceeds_lp64(other))
            desc = other;
        if (!exceeds_lp64(desc)) return false;
        static std::atomic<bool> reported{false};
        if (is_root() && !reported.exchange(true)) {
            int rows = 0, cols = 0;
            descriptor_grid(desc, rows, cols);
            std::fprintf(
                stderr,
                "[gpr::linalg] library factorization: %s on order %d needs "
                "%lld local entries on a %d x %d grid, past the %lld an "
                "LP64 ScaLAPACK indexes; operations on this order run on "
                "the tile kernels\n",
                routine, desc[2],
                static_cast<long long>(largestLocalEntries(desc, rows, cols)),
                rows, cols, static_cast<long long>(lp64IndexLimit()));
        }
        return true;
    }

    /// Throws std::length_error, on every process alike, when routine has no
    /// tile counterpart and its LP64 offsets on desc would overflow.
    void require_lp64(const int* desc, const char* routine) const
    {
        if (!exceeds_lp64(desc)) return;
        int rows = 0, cols = 0;
        descriptor_grid(desc, rows, cols);
        throw std::length_error(
            std::string(routine) + ": a " + std::to_string(desc[2]) + " x " +
            std::to_string(desc[3]) + " matrix on a " + std::to_string(rows) +
            " x " + std::to_string(cols) + " grid needs " +
            std::to_string(largestLocalEntries(desc, rows, cols)) +
            " local entries, past the " + std::to_string(lp64IndexLimit()) +
            " an LP64 ScaLAPACK indexes; run on more processes");
    }

    /// Select the factorization and drop every cached factor, transpose,
    /// replica and inverse. Caches of other states compare the generation
    /// they were computed under and read as absent after the change.
    void set_factorization(DistributedFactorization mode)
    {
        if (mode == factorization()) return;
        configureDistributedFactorization(mode);
        invalidate_L();
        invalidate_inv();
    }

    /// Generation of the factorization selection; a factor held outside
    /// this state records it and is not reused under another selection.
    [[nodiscard]] static std::uint64_t factorization_generation() noexcept
    {
        return distributedFactorizationGeneration();
    }

    static constexpr DistributedBackendKind compiled_backend() noexcept
    {
        return compiled_distributed_backend();
    }

    [[nodiscard]] DistributedBackendKind backend_kind() const noexcept
    {
        return compiled_backend();
    }

    [[nodiscard]] const char* backend_name() const noexcept
    {
        return distributed_backend_name(backend_kind());
    }

    static int recommended_block_size(int requested_block, int nprocs)
    {
        (void)nprocs;
        if (requested_block <= 0) return 64;
        return requested_block;
    }

    static int recommended_nprow(int nprocs, int block_size)
    {
        (void)block_size;
        if (nprocs <= 1) return 1;
        int nprow = static_cast<int>(std::sqrt(static_cast<double>(nprocs)));
        if (nprow < 1) nprow = 1;
        while (nprocs % nprow != 0)
            --nprow;
        return nprow;
    }

    /// Fix the grid that initialize builds. A positive block_size or nprow
    /// overrides what callers request. With computation_tile, a
    /// non-positive block_size selects the automatic computation tile
    /// (recommended_block_size) wherever the block also sets the
    /// arithmetic: in SLATE builds and under the reproducible
    /// factorization. Block sizes callers pass to initialize then describe
    /// a data layout, such as an observation stride, and do not choose the
    /// tile. The choice follows the factorization selected when initialize
    /// runs.
    void configure(int block_size, int nprow,
                   bool computation_tile = false) noexcept
    {
        configured_block_size_ = block_size > 0 ? block_size : 0;
        configured_nprow_ = nprow > 0 ? nprow : 0;
        computation_tile_ = computation_tile;
    }

    [[nodiscard]] int configured_block_size() const noexcept
    {
        return configured_block_size_;
    }

    /// Block size initialize takes over the caller's request; zero when
    /// the caller's request stands.
    [[nodiscard]] int effective_configured_block_size() const noexcept
    {
        if (configured_block_size_ > 0) return configured_block_size_;
        const bool tile_sets_arithmetic =
            compiled_backend() == DistributedBackendKind::Slate ||
            reproducible();
        if (computation_tile_ && tile_sets_arithmetic)
            return recommended_block_size(0, nprocs_);
        return 0;
    }

    [[nodiscard]] int configured_nprow() const noexcept
    {
        return configured_nprow_;
    }

    // Idempotent initialization. Call before any ScaLAPACK operation.
    void initialize(int block_size = 0, int nprow = 0)
    {
        const int configured_block = effective_configured_block_size();
        const int requested_block_size =
            configured_block > 0 ? configured_block : block_size;
        const int requested_nprow =
            configured_nprow_ > 0 ? configured_nprow_ : nprow;
        // Hot-path fast exit: when callers pass block_size=0 (the no-override
        // default used by every per-iter site such as
        // applyCrossCovarianceFunction and
        // accumulateCrossCovarianceMatVecLocal), and we are already
        // initialized, the requested grid cannot change. Skip all of
        // MPI_Initialized + MPI_Comm_size + MPI_Comm_rank + the
        // recommended-block / recommended-nprow math.
        if (initialized_ &&
            (requested_block_size <= 0 || requested_block_size == mb_) &&
            (requested_nprow <= 0 || requested_nprow == nprow_)) {
            return;
        }

        // Ensure MPI is up (BLACS piggybacks on MPI)
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        int provided = MPI_THREAD_SINGLE;
        if (!mpi_up) {
            if (MPI_Init_thread(nullptr, nullptr, requiredMpiThreadSupport(),
                                &provided) != MPI_SUCCESS)
                throw std::runtime_error("could not initialize MPI");
            owns_mpi_ = true;
        } else if (MPI_Query_thread(&provided) != MPI_SUCCESS) {
            throw std::runtime_error("could not inspect MPI thread support");
        }
        if (provided < requiredMpiThreadSupport()) {
            if (owns_mpi_) {
                MPI_Finalize();
                owns_mpi_ = false;
            }
            throw std::runtime_error(mpiThreadSupportError());
        }

        if (!communication_)
            communication_ = std::make_shared<MpiCommunicator>(MPI_COMM_WORLD);
        const MpiContext process_group = communication_->view();
        const int next_nprocs = process_group.nprocs;
        const int next_myrank = process_group.rank;

        if (requested_block_size > 0) {
            block_size =
                recommended_block_size(requested_block_size, next_nprocs);
        } else if (block_size <= 0) {
            block_size =
                initialized_ ? mb_ : recommended_block_size(64, next_nprocs);
        } else {
            block_size = recommended_block_size(block_size, next_nprocs);
        }

        // Create BLACS process grid (as close to square as possible)
        int next_nprow = recommended_nprow(next_nprocs, block_size);
        if (requested_nprow > 0 && next_nprocs % requested_nprow == 0) {
            next_nprow = requested_nprow;
        }
        const int next_npcol = next_nprocs / next_nprow;

        if (initialized_) {
            const bool same_grid = mb_ == block_size &&
                                   nprocs_ == next_nprocs &&
                                   myrank_ == next_myrank &&
                                   nprow_ == next_nprow && npcol_ == next_npcol;
            if (same_grid) return;

            {
                std::lock_guard<std::mutex> guard(desc_cache_mutex_);
                desc_cache_.clear();
                initialized_ = false;
            }
            release_grids();
            has_L_ = false;
            L_owner_ = nullptr;
            has_inv_ = false;
            L_cache_.clear();
            U_cache_.clear();
            has_U_ = false;
            Inv_cache_.clear();
            L_n_ = 0;
            Inv_n_ = 0;
            L_lin_cache_.clear();
            L_lin_n_ = 0;
            has_L_lin_ = false;
        }

        // A previous attempt may have published BLACS handles and then
        // thrown before initialized_ was set. Drop those before creating
        // new ones.
        if (ictxt_ >= 0 || lin_ictxt_ >= 0 || col_ictxt_ >= 0 ||
            system_handle_ >= 0 || blacs_communication_) {
            {
                std::lock_guard<std::mutex> guard(desc_cache_mutex_);
                desc_cache_.clear();
            }
            release_grids();
        }

        nprocs_ = next_nprocs;
        myrank_ = next_myrank;
        mb_ = block_size;
        nprow_ = next_nprow;
        npcol_ = next_npcol;

        gpr_comm_ = process_group.comm;
        // BLACS interns system handles by MPI handle identity. A private
        // duplicate gives this grid sole ownership of its system-table entry.
        blacs_communication_ = std::make_unique<MpiCommunicator>(gpr_comm_);
        system_handle_ = Csys2blacs_handle(blacs_communication_->view().comm);

        ictxt_ = system_handle_;
        Cblacs_gridinit(&ictxt_, "Row-major", nprow_, npcol_);
        Cblacs_gridinfo(ictxt_, &nprow_, &npcol_, &myrow_, &mycol_);

        // Linear (nprocs x 1) sub-context for deterministic distributed
        // factorisations. With a single process column, pdpotrf / pdtrsm
        // partition matrix rows across ranks in numerical order; column-wise
        // sums stay local to one rank, and cross-rank reductions traverse
        // ranks 0..nprocs-1 in fixed order. The dense factor / solve output
        // is bit-stable across primary-grid topology choices, satisfying
        // the ELPA-style invariant.
        lin_ictxt_ = system_handle_;
        Cblacs_gridinit(&lin_ictxt_, "Row-major", nprocs_, 1);
        int lin_nprow = 0, lin_npcol = 0;
        Cblacs_gridinfo(lin_ictxt_, &lin_nprow, &lin_npcol, &lin_myrow_,
                        &lin_mycol_);

        // Column-block (1 x nprocs) grid: process j owns the j-th contiguous
        // block of mode columns for the mode-distributed HS-SVD design build.
        col_ictxt_ = system_handle_;
        Cblacs_gridinit(&col_ictxt_, "Row-major", 1, nprocs_);
        int col_nprow = 0, col_npcol = 0;
        Cblacs_gridinfo(col_ictxt_, &col_nprow, &col_npcol, &col_myrow_,
                        &col_mycol_);

        // Ranks sharing this node's memory, for the per-rank memory budget
        // of large workspaces (MemoryBudget.h). Free the split communicator
        // on every exit, including an exception from the affinity gather.
        struct NodeComm {
            MPI_Comm comm = MPI_COMM_NULL;
            void reset()
            {
                if (comm != MPI_COMM_NULL) MPI_Comm_free(&comm);
            }
            ~NodeComm()
            {
                reset();
            }
            NodeComm() = default;
            NodeComm(const NodeComm&) = delete;
            NodeComm& operator=(const NodeComm&) = delete;
        } node;
        MPI_Comm_split_type(gpr_comm_, MPI_COMM_TYPE_SHARED, myrank_,
                            MPI_INFO_NULL, &node.comm);
        MPI_Comm_size(node.comm, &node_ranks_);
        cpu_share_ = node_cpu_share(node.comm);
        node.reset();

        {
            std::lock_guard<std::mutex> guard(desc_cache_mutex_);
            initialized_ = true;
            ++grid_generation_;
        }
    }

    /// Ranks of this process group on this node (one before initialize).
    [[nodiscard]] int node_ranks() const noexcept
    {
        return node_ranks_;
    }

    /// CPUs of this process's affinity mask divided among the ranks of the
    /// group on this node whose masks overlap it, at least one; zero before
    /// initialize or where affinity is unknown. Unbound ranks launched on
    /// one node all see the whole mask and share it; ranks bound to
    /// disjoint CPUs keep their own.
    [[nodiscard]] int cpu_share() const noexcept
    {
        return cpu_share_;
    }

    // Linear-grid descriptor (nprocs x 1 distribution). Used for
    // deterministic Cholesky / triangular solve.
    void make_lin_desc(int m, int n, int* desc) const
    {
        int lld = std::max(1, lin_local_rows(m));
        int info = 0;
        int zero = 0;
        descinit_(desc, &m, &n, &mb_, &mb_, &zero, &zero, &lin_ictxt_, &lld,
                  &info);
        assert(info == 0);
    }

    int lin_local_rows(int m) const
    {
        int zero = 0;
        return numroc_(&m, &mb_, &lin_myrow_, &zero, &nprocs_);
    }

    // Block width for the contiguous 1 x nprocs column distribution: with
    // nb = ceil(n/np), process j owns exactly the columns [j*nb, (j+1)*nb),
    // one contiguous block per rank (the last possibly short, later ranks
    // empty). This is the column ownership the mode-distributed design build
    // must match so each rank computes only its own modes.
    int col_block_nb(int n) const
    {
        // ceil(n / nprocs) without signed overflow when n is near INT_MAX.
        if (nprocs_ <= 1) return n;
        const long long span =
            static_cast<long long>(n) + static_cast<long long>(nprocs_) - 1;
        return static_cast<int>(span / nprocs_);
    }

    // This rank's contiguous global column range [start, start+count) on the
    // 1 x nprocs column-block grid. count == 0 for ranks past the last block.
    void col_block_range(int n, int& start, int& count) const
    {
        const int nb = col_block_nb(n);
        const long long start64 =
            static_cast<long long>(col_mycol_) * static_cast<long long>(nb);
        if (start64 >= n) {
            start = n;
            count = 0;
        } else {
            start = static_cast<int>(start64);
            const long long count64 =
                std::min(static_cast<long long>(nb),
                         static_cast<long long>(n) - start64);
            count = static_cast<int>(count64);
        }
    }

    // Source descriptor for the col-block layout on col_ictxt_: a single row
    // block (mb = m) and nb = ceil(n/np), so each rank's local array is the
    // contiguous m x count column slice it built. Feed to Cpdgemr2d to
    // redistribute into the block-cyclic compute grid for pdgesvd.
    void make_col_desc(int m, int n, int* desc) const
    {
        const int nb = col_block_nb(n);
        int lld = std::max(1, m);
        int info = 0;
        int zero = 0;
        descinit_(desc, &m, &n, &m, &nb, &zero, &zero, &col_ictxt_, &lld,
                  &info);
        assert(info == 0);
    }

    int compute_ictxt() const
    {
        return ictxt_;
    }

    int lin_local_cols(int n) const
    {
        // Single column on the linear grid: every rank owns all n columns.
        (void)n;
        return n;
    }

    // Scatter a global ColMajor matrix (root-only) onto the linear
    // (nprocs x 1) grid. Returns the local block-cyclic buffer and fills
    // desc. nprocs == 1 collapses to a Cpdgemr2d 1x1 -> 1x1 redistribution
    // which is a memcpy on root with the same descriptor on both sides.
    std::vector<double> scatter_lin(const EigenMatrix& global, int m, int n,
                                    int* desc) const
    {
        make_lin_desc(m, n, desc);
        const int lr = lin_local_rows(m);
        const int lc = lin_local_cols(n);
        std::vector<double> local(static_cast<size_t>(lr) * lc, 0.0);

        int desc_g[9];
        int lld_g = std::max(1, m);
        int zero = 0;
        int info = 0;
        descinit_(desc_g, &m, &n, &m, &n, &zero, &zero, &lin_ictxt_, &lld_g,
                  &info);
        assert(info == 0);

        double dummy = 0.0;
        const bool root_has_data =
            lin_myrow_ == 0 && lin_mycol_ == 0 &&
            global.size() == static_cast<Eigen::Index>(m) * n;
        if (exceeds_lp64(desc_g) || exceeds_lp64(desc)) {
            // Grid process (0, 0) of the linear grid is world rank 0.
            scatter_by_panels(root_has_data ? global.data() : nullptr, m, n,
                              desc, local.data(), lin_myrow_, 0, nprocs_, 1);
            return local;
        }
        const double* global_data = root_has_data ? global.data() : &dummy;
        Cpdgemr2d(m, n, global_data, 1, 1, desc_g, local.data(), 1, 1, desc,
                  lin_ictxt_);
        return local;
    }

    // Scatter a (m x 1) column vector replicated on rank 0 onto the linear
    // (nprocs x 1) grid. The single column lives on every rank's mycol=0;
    // rows are partitioned across ranks by myrow. nprocs == 1 collapses
    // to a single rank owning all m rows -- the same code path runs
    // without special casing.
    std::vector<double> scatter_lin_colvector_root(
        const Eigen::VectorXd& global, int m, int* desc) const
    {
        make_lin_desc(m, 1, desc);
        const int lr = lin_local_rows(m);
        std::vector<double> local(static_cast<size_t>(lr), 0.0);

        Eigen::VectorXd replicated =
            is_root() ? global : Eigen::VectorXd::Zero(m);
        if (replicated.size() != m) replicated.resize(m);
        if (nprocs_ > 1) {
            MPI_Bcast(replicated.data(), m, MPI_DOUBLE, 0, gpr_comm_);
        }

        for (int i = 0; i < m; ++i) {
            const int owner_row = (i / mb_) % nprocs_;
            if (owner_row != lin_myrow_) continue;
            const int local_i =
                local_index_for_global(i, mb_, lin_myrow_, nprocs_);
            local[static_cast<size_t>(local_i)] = replicated(i);
        }
        return local;
    }

    // Gather a (m x 1) result on the linear grid back to a replicated
    // VectorXd on every rank. With (nprocs x 1) layout, ranks own disjoint
    // row slices; sum-reduce over disjoint one-hot contributions
    // reconstitutes the full vector. The FP sum is bit-trivial because at
    // each index exactly one rank holds a non-zero value -- reduction
    // order does not matter.
    Eigen::VectorXd gather_lin_colvector_root(const double* local,
                                              const int* desc, int m) const
    {
        (void)desc;
        Eigen::VectorXd result = Eigen::VectorXd::Zero(m);
        for (int i = 0; i < m; ++i) {
            const int owner_row = (i / mb_) % nprocs_;
            if (owner_row != lin_myrow_) continue;
            const int local_i =
                local_index_for_global(i, mb_, lin_myrow_, nprocs_);
            result(i) = local[static_cast<size_t>(local_i)];
        }
        if (nprocs_ > 1) {
            MPI_Allreduce(MPI_IN_PLACE, result.data(), m, MPI_DOUBLE, MPI_SUM,
                          gpr_comm_);
        }
        return result;
    }

    // Fill a 9-element ScaLAPACK descriptor for an (m x n) distributed matrix.
    // The descriptor depends only on (m, n, mb_, ictxt_); since mb_ and ictxt_
    // are stable between initialize() reconfigurations and a small number of
    // distinct (m, n) shapes are reused per gradient call (training NxN cov,
    // Nx1 RHS, derivative blocks), cache the BLACS descinit_ output so repeat
    // shapes skip the Fortran call. The cache invalidates whenever
    // initialize() actually reconfigures the grid (see desc_cache_.clear()
    // call there).
    void make_desc(int m, int n, int* desc) const
    {
        // desc_cache_ is mutable and shared across threads on this
        // singleton state. Today's call sites are all outside any
        // OpenMP region, but since the kernel-assembly hot path could
        // legitimately be wrapped in #pragma omp parallel for in the
        // future (per the day-1 par_unseq target), guard the cache
        // read/write with a mutex so the latent hazard cannot
        // silently corrupt the descriptor vector. The lock is
        // uncontended on the serial path (one acquire per descinit_
        // call, ~10 ns); under multi-threaded callers it serialises
        // cache access without affecting the cached descinit_ output.
        std::lock_guard<std::mutex> guard(desc_cache_mutex_);
        if (initialized_) {
            for (const auto& entry: desc_cache_) {
                if (entry.m == m && entry.n == n) {
                    std::copy_n(entry.desc, 9, desc);
                    return;
                }
            }
        }
        int lld = std::max(1, local_rows(m));
        int info = 0;
        int zero = 0;
        descinit_(desc, &m, &n, &mb_, &mb_, &zero, &zero, &ictxt_, &lld, &info);
        assert(info == 0);
        // A failed or pre-init descriptor must not stick in the cache.
        if (info != 0 || !initialized_) return;
        DescCacheEntry entry;
        entry.m = m;
        entry.n = n;
        std::copy_n(desc, 9, entry.desc);
        desc_cache_.push_back(entry);
    }

    // Local row count for global dimension m on this rank.
    int local_rows(int m) const
    {
        int zero = 0;
        return numroc_(&m, &mb_, &myrow_, &zero, &nprow_);
    }

    // Local column count for global dimension n on this rank.
    int local_cols(int n) const
    {
        int zero = 0;
        return numroc_(&n, &mb_, &mycol_, &zero, &npcol_);
    }

    int local_index_for_global(int global_index, int block_size, int proc_coord,
                               int nprocs_dim) const
    {
        const int block = global_index / block_size;
        const int intra = global_index % block_size;
#ifndef NDEBUG
        const int owner = block % nprocs_dim;
        assert(owner == proc_coord);
#else
        (void)proc_coord;
#endif
        const int local_block = block / nprocs_dim;
        return local_block * block_size + intra;
    }

    int global_index_for_local(int local_index, int block_size, int proc_coord,
                               int nprocs_dim) const
    {
        const int local_block = local_index / block_size;
        const int intra = local_index % block_size;
        const int global_block = local_block * nprocs_dim + proc_coord;
        return global_block * block_size + intra;
    }

    // Scatter a global ColMajor matrix (meaningful on rank 0) into a
    // block-cyclic distributed buffer. Returns local buffer; fills desc.
    //
    std::vector<double> scatter(const EigenMatrix& global, int m, int n,
                                int* desc) const
    {
        make_desc(m, n, desc);
        int lr = local_rows(m);
        int lc = local_cols(n);
        std::vector<double> local(static_cast<size_t>(lr) * lc, 0.0);

        if (nprocs_ == 1) {
            // Single rank: just copy (no redistribution overhead)
            assert(lr == m && lc == n);
            if (global.size() > 0)
                std::copy_n(global.data(), static_cast<size_t>(m) * n,
                            local.data());
            return local;
        }

        // Build a single-process descriptor covering the full matrix on rank 0
        int desc_g[9];
        int lld_g = std::max(1, m);
        int zero = 0;
        int info = 0;
        descinit_(desc_g, &m, &n, &m, &n, &zero, &zero, &ictxt_, &lld_g, &info);
        assert(info == 0);

        // Redistribute: rank-0 global -> distributed block-cyclic. Non-root
        // ranks may keep the dense matrix empty when the caller only
        // materializes the assembled covariance on the root rank.
        double dummy = 0.0;
        const bool root_has_data =
            is_root() && global.size() == static_cast<Eigen::Index>(m) * n;
        if (exceeds_lp64(desc_g) || exceeds_lp64(desc)) {
            scatter_by_panels(root_has_data ? global.data() : nullptr, m, n,
                              desc, local.data(), myrow_, mycol_, nprow_,
                              npcol_);
            return local;
        }
        const double* global_data = root_has_data ? global.data() : &dummy;
        Cpdgemr2d(m, n, global_data, 1, 1, desc_g, local.data(), 1, 1, desc,
                  ictxt_);
        return local;
    }

    // Scatter from rank 0 without Cpdgemr2d, whose LP64 offsets cannot reach
    // a root matrix or local array past 2^31 - 1 entries. Root broadcasts
    // bounded column panels and every rank copies the entries it owns in
    // the layout of desc on the (row, col) coordinate of an nprow x npcol
    // grid, with every offset in std::size_t. global is read on rank 0
    // only; null there scatters zeros. Collective.
    void scatter_by_panels(const double* global, int m, int n, const int* desc,
                           double* local, int row, int col, int nprow,
                           int npcol) const
    {
        constexpr int transfer_elements = 1024 * 1024;
        const int panel_columns =
            std::max(1, transfer_elements / std::max(1, m));
        const int local_rows_here =
            numroc_(&m, &desc[4], &row, &desc[6], &nprow);
        std::vector<int> owned_rows(static_cast<std::size_t>(local_rows_here));
        for (int il = 0; il < local_rows_here; ++il)
            owned_rows[static_cast<std::size_t>(il)] =
                ((il / desc[4]) * nprow + (row - desc[6] + nprow) % nprow) *
                    desc[4] +
                il % desc[4];
        std::vector<double> panel;
        for (int first = 0; first < n; first += panel_columns) {
            const int columns = std::min(panel_columns, n - first);
            panel.assign(static_cast<std::size_t>(m) * columns, 0.0);
            if (is_root() && global != nullptr)
                std::copy_n(global + static_cast<std::size_t>(first) * m,
                            panel.size(), panel.data());
            MPI_Bcast(panel.data(), static_cast<int>(panel.size()), MPI_DOUBLE,
                      0, gpr_comm_);
            for (int j = first; j < first + columns; ++j) {
                if ((j / desc[5] + desc[7]) % npcol != col) continue;
                const int jl = (j / desc[5] / npcol) * desc[5] + j % desc[5];
                double* target = local + static_cast<std::size_t>(jl) * desc[8];
                const double* source =
                    panel.data() + static_cast<std::size_t>(j - first) * m;
                for (int il = 0; il < local_rows_here; ++il)
                    target[il] =
                        source[owned_rows[static_cast<std::size_t>(il)]];
            }
        }
    }

    // Allocate a zero-filled block-cyclic local buffer for an m x n distributed
    // matrix and fill its descriptor. Used for SVD output factors (U, VT) that
    // pdgesvd writes but the caller does not pre-populate.
    std::vector<double> alloc_local(int m, int n, int* desc) const
    {
        make_desc(m, n, desc);
        return std::vector<double>(
            static_cast<size_t>(local_rows(m)) * local_cols(n), 0.0);
    }

    // Broadcast a replicated root vector and pack the owned entries directly
    // into the distributed (m x 1) ScaLAPACK layout. This avoids Cpdgemr2d's
    // datatype/communicator churn on the hot vector-solve path.
    std::vector<double> scatter_colvector_root(const Eigen::VectorXd& global,
                                               int m, int* desc) const
    {
        make_desc(m, 1, desc);
        const int lr = local_rows(m);
        const int lc = local_cols(1);
        std::vector<double> local(static_cast<size_t>(lr) * lc, 0.0);

        if (nprocs_ == 1) {
            assert(lr == m && lc == 1);
            if (global.size() > 0)
                std::copy_n(global.data(), static_cast<size_t>(m),
                            local.data());
            return local;
        }

        Eigen::VectorXd replicated =
            is_root() ? global : Eigen::VectorXd::Zero(m);
        if (replicated.size() != m) replicated.resize(m);
        MPI_Bcast(replicated.data(), m, MPI_DOUBLE, 0, gpr_comm_);

        if (lc == 0 || mycol_ != 0) return local;

        for (int i = 0; i < m; ++i) {
            const int owner_row = (i / mb_) % nprow_;
            if (owner_row != myrow_) continue;
            const int local_i = local_index_for_global(i, mb_, myrow_, nprow_);
            local[static_cast<size_t>(local_i)] = replicated(i);
        }
        return local;
    }

    // Gather a distributed buffer back into a global EigenMatrix.
    // By default the gathered matrix is broadcast to all ranks for callers
    // that still need replicated results; large square intermediates can stay
    // root-local by passing broadcast_result=false.
    EigenMatrix gather(const double* local, const int* desc, int m, int n,
                       bool broadcast_result = true) const
    {
        return gather_block(local, desc, 0, 0, m, n, broadcast_result);
    }

    // Gather the m x n block whose first entry is global (row0, col0) of a
    // distributed buffer. Owned entries are packed by hand in bounded column
    // panels, with every local offset formed in std::size_t, so the block
    // is reachable at any local array size (Cpdgemr2d forms LP64 offsets).
    EigenMatrix gather_block(const double* local, const int* desc, int row0,
                             int col0, int m, int n,
                             bool broadcast_result = true) const
    {
        EigenMatrix global;

        if (nprocs_ == 1) {
            global.resize(m, n);
            for (int j = 0; j < n; ++j)
                std::copy_n(
                    local + static_cast<std::size_t>(col0 + j) * desc[8] + row0,
                    m, global.data() + static_cast<std::size_t>(j) * m);
            return global;
        }

        if (broadcast_result || is_root()) {
            global.resize(m, n);
        } else {
            global = EigenMatrix::Zero(1, 1);
        }

        // Pack owned entries into bounded panels. Redistribution through a
        // block descriptor can reserve an entire source block even when the
        // requested panel contains only a few columns of that block.
        int grid_rows = 0, grid_columns = 0, row = 0, column = 0;
        Cblacs_gridinfo(desc[1], &grid_rows, &grid_columns, &row, &column);
        if (n == 1) {
            // A vector has one owner for each bit pattern. Integer OR moves
            // those patterns in one collective, preserving signed zeros and
            // non-finite payloads without floating-point arithmetic.
            std::vector<std::uint64_t> bits(static_cast<std::size_t>(m), 0);
            if ((col0 / desc[5] + desc[7]) % grid_columns == column) {
                const std::size_t local_column =
                    (col0 / desc[5] / grid_columns) * desc[5] + col0 % desc[5];
                for (int i = 0; i < m; ++i) {
                    const int global_row = row0 + i;
                    if ((global_row / desc[4] + desc[6]) % grid_rows != row)
                        continue;
                    const std::size_t local_row =
                        (global_row / desc[4] / grid_rows) * desc[4] +
                        global_row % desc[4];
                    bits[static_cast<std::size_t>(i)] =
                        std::bit_cast<std::uint64_t>(
                            local[local_column * desc[8] + local_row]);
                }
            }
            if (broadcast_result) {
                MPI_Allreduce(MPI_IN_PLACE, bits.data(), m, MPI_UINT64_T,
                              MPI_BOR, gpr_comm_);
            } else if (is_root()) {
                MPI_Reduce(MPI_IN_PLACE, bits.data(), m, MPI_UINT64_T, MPI_BOR,
                           0, gpr_comm_);
            } else {
                MPI_Reduce(bits.data(), nullptr, m, MPI_UINT64_T, MPI_BOR, 0,
                           gpr_comm_);
                return EigenMatrix();
            }
            for (int i = 0; i < m; ++i)
                global(i, 0) =
                    std::bit_cast<double>(bits[static_cast<std::size_t>(i)]);
            return global;
        }
        const int coordinates[2] = {row, column};
        std::vector<int> owners(2 * nprocs_);
        MPI_Gather(coordinates, 2, MPI_INT, owners.data(), 2, MPI_INT, 0,
                   gpr_comm_);
        // Local rows ascend with global rows, so the owned rows of the block
        // are the contiguous local range [local_first, local_first + count).
        const int row_end = row0 + m;
        const int local_first =
            numroc_(&row0, &desc[4], &row, &desc[6], &grid_rows);
        const int local_count =
            numroc_(&row_end, &desc[4], &row, &desc[6], &grid_rows) -
            local_first;
        std::vector<std::vector<int>> global_rows;
        if (is_root()) {
            global_rows.resize(grid_rows);
            for (int i = row0; i < row_end; ++i)
                global_rows[(i / desc[4] + desc[6]) % grid_rows].push_back(
                    i - row0);
        }
        constexpr int transfer_elements = 1024 * 1024;
        const int panel_columns =
            std::max(1, transfer_elements / std::max(1, m));
        std::vector<double> send, receive;
        std::vector<int> counts(nprocs_), offsets(nprocs_);
        std::vector<int> column_counts(grid_columns);
        double dummy = 0.0;
        for (int first = 0; first < n;) {
            const int columns = std::min(panel_columns, n - first);
            std::fill(column_counts.begin(), column_counts.end(), 0);
            for (int j = col0 + first; j < col0 + first + columns; ++j)
                ++column_counts[(j / desc[5] + desc[7]) % grid_columns];
            const int send_count = local_count * column_counts[column];
            send.resize(send_count);
            int at = 0;
            for (int j = col0 + first; j < col0 + first + columns; ++j) {
                if ((j / desc[5] + desc[7]) % grid_columns != column) continue;
                const int local_column =
                    (j / desc[5] / grid_columns) * desc[5] + j % desc[5];
                if (local_count > 0) {
                    std::copy_n(
                        local +
                            static_cast<std::size_t>(local_column) * desc[8] +
                            local_first,
                        local_count, send.data() + at);
                    at += local_count;
                }
            }
            if (is_root()) {
                int offset = 0;
                for (int rank = 0; rank < nprocs_; ++rank) {
                    counts[rank] =
                        static_cast<int>(global_rows[owners[2 * rank]].size()) *
                        column_counts[owners[2 * rank + 1]];
                    offsets[rank] = offset;
                    offset += counts[rank];
                }
                assert(offset == m * columns);
                receive.resize(offset);
            }
            MPI_Gatherv(send.empty() ? &dummy : send.data(), send_count,
                        MPI_DOUBLE, receive.empty() ? &dummy : receive.data(),
                        counts.data(), offsets.data(), MPI_DOUBLE, 0,
                        gpr_comm_);
            if (is_root()) {
                for (int rank = 0; rank < nprocs_; ++rank) {
                    int cursor = offsets[rank];
                    const auto& rows = global_rows[owners[2 * rank]];
                    const int owner_column = owners[2 * rank + 1];
                    for (int j = first; j < first + columns; ++j) {
                        if (((col0 + j) / desc[5] + desc[7]) % grid_columns !=
                            owner_column)
                            continue;
                        for (const int i: rows)
                            global(i, j) = receive[cursor++];
                    }
                }
            }
            if (broadcast_result)
                MPI_Bcast(global.data() + static_cast<std::size_t>(first) * m,
                          m * columns, MPI_DOUBLE, 0, gpr_comm_);
            first += columns;
        }
        if (!broadcast_result && !is_root()) {
            global.resize(0, 0);
        }
        return global;
    }

    // Gather a distributed (m x 1) ScaLAPACK vector back to root using a
    // scalar reduction on the replicated global vector. This is cheaper than
    // a general matrix redistribution for the frequent training RHS solves.
    // The local buffer may be null on ranks that own no vector entries.
    Eigen::VectorXd gather_colvector_root(const double* local, const int* desc,
                                          int m,
                                          bool broadcast_result = true) const
    {
        (void)desc;
        if (m < 0)
            throw std::invalid_argument(
                "distributed column-vector gather requires a nonnegative size");
        if (m == 0) return Eigen::VectorXd();
        if (nprocs_ == 1) {
            if (!local)
                throw std::invalid_argument(
                    "distributed column-vector gather requires a source "
                    "buffer");
            Eigen::VectorXd global(m);
            for (int i = 0; i < m; ++i)
                global(i) = local[i];
            return global;
        }

        const bool owns_entries =
            mycol_ == 0 && local_cols(1) > 0 && local_rows(m) > 0;
        int missing_source = owns_entries && !local ? 1 : 0;
        int any_missing_source = 0;
        MPI_Allreduce(&missing_source, &any_missing_source, 1, MPI_INT, MPI_MAX,
                      gpr_comm_);
        if (any_missing_source)
            throw std::invalid_argument(
                "distributed column-vector gather requires source buffers on "
                "ranks that own vector entries");

        Eigen::VectorXd local_full = Eigen::VectorXd::Zero(m);
        if (mycol_ == 0 && local_cols(1) > 0) {
            for (int i = 0; i < m; ++i) {
                const int owner_row = (i / mb_) % nprow_;
                if (owner_row != myrow_) continue;
                const int local_i =
                    local_index_for_global(i, mb_, myrow_, nprow_);
                local_full(i) = local[static_cast<size_t>(local_i)];
            }
        }

        // Every entry has one owner; all other contributions are positive
        // zero. The reduction preserves each finite value independently of
        // its tree and needs no root buffer proportional to the rank count.
        if (broadcast_result) {
            MPI_Allreduce(MPI_IN_PLACE, local_full.data(), m, MPI_DOUBLE,
                          MPI_SUM, gpr_comm_);
            return local_full;
        }
        if (is_root()) {
            MPI_Reduce(MPI_IN_PLACE, local_full.data(), m, MPI_DOUBLE, MPI_SUM,
                       0, gpr_comm_);
            return local_full;
        }
        MPI_Reduce(local_full.data(), nullptr, m, MPI_DOUBLE, MPI_SUM, 0,
                   gpr_comm_);
        return Eigen::VectorXd();
    }

    // Cache the distributed L buffer after cholesky() for reuse in solves.
    void cache_L(std::vector<double> L_dist, const int* desc, int n)
    {
        L_cache_ = std::move(L_dist);
        std::copy_n(desc, 9, L_desc_);
        L_n_ = n;
        has_L_ = true;
        L_generation_ = factorization_generation();
        L_owner_ = nullptr;
        has_inv_ = false;
        has_L_lin_ = false;
        has_U_ = false;
    }

    void claim_cached_L(const void* owner) noexcept
    {
        if (L_current()) L_owner_ = owner;
    }

    [[nodiscard]] bool cached_L_owned_by(const void* owner) const noexcept
    {
        return L_current() && owner != nullptr && L_owner_ == owner;
    }

    [[nodiscard]] bool cached_L_is_unowned() const noexcept
    {
        return L_current() && L_owner_ == nullptr;
    }

    [[nodiscard]] CholeskyFactorSnapshot take_cached_L(const void* owner)
    {
        CholeskyFactorSnapshot snapshot;
        if (!cached_L_owned_by(owner)) return snapshot;
        snapshot.values = std::move(L_cache_);
        std::copy_n(L_desc_, 9, snapshot.descriptor.begin());
        snapshot.order = L_n_;
        snapshot.factorization_generation = L_generation_;
        snapshot.grid_generation = grid_generation_;
        has_L_ = false;
        L_owner_ = nullptr;
        L_n_ = 0;
        has_inv_ = false;
        has_L_lin_ = false;
        has_U_ = false;
        return snapshot;
    }

    bool restore_cached_L(CholeskyFactorSnapshot snapshot, const void* owner)
    {
        if (!snapshot.valid() || owner == nullptr) return false;
        if (snapshot.factorization_generation != factorization_generation() ||
            snapshot.grid_generation != grid_generation_)
            return false;
        cache_L(std::move(snapshot.values), snapshot.descriptor.data(),
                snapshot.order);
        L_owner_ = owner;
        return true;
    }

    bool has_cached_L() const
    {
        return L_current();
    }
    const double* cached_L() const
    {
        return L_cache_.data();
    }
    double* cached_L_mut()
    {
        // The caller may write the factor, so every derived cache is stale.
        has_U_ = false;
        release(U_cache_);
        invalidate_derived_cholesky();
        return L_cache_.data();
    }
    // Transpose of the cached factor in the tile layout of L, built on
    // first use after the factor changes and shared by every back
    // substitution until then.
    [[nodiscard]] bool has_cached_U() const noexcept
    {
        return L_current() && has_U_;
    }
    void cache_U(std::vector<double> U)
    {
        U_cache_ = std::move(U);
        has_U_ = true;
    }
    const double* cached_U() const
    {
        return U_cache_.data();
    }
    const int* cached_L_desc() const
    {
        return L_desc_;
    }
    int cached_n() const
    {
        return L_n_;
    }
    void invalidate_L()
    {
        has_L_ = false;
        has_U_ = false;
        has_L_lin_ = false;
        L_owner_ = nullptr;
        // Each buffer is a share of an n x n matrix; held after invalidation
        // it sits beside the next factorization's covariance and factor.
        release(L_cache_);
        release(U_cache_);
        release(L_lin_cache_);
    }

    // Row-distributed (nprocs x 1) replica of the cached factor.
    void cache_L_lin(std::vector<double> L_dist, const int* desc, int n)
    {
        L_lin_cache_ = std::move(L_dist);
        std::copy_n(desc, 9, L_lin_desc_);
        L_lin_n_ = n;
        has_L_lin_ = true;
        L_lin_generation_ = factorization_generation();
    }

    bool has_cached_L_lin() const
    {
        return has_L_lin_ && L_lin_generation_ == factorization_generation();
    }
    const double* cached_L_lin() const
    {
        return L_lin_cache_.data();
    }
    double* cached_L_lin_mut()
    {
        return L_lin_cache_.data();
    }
    const int* cached_L_lin_desc() const
    {
        return L_lin_desc_;
    }
    int cached_lin_n() const
    {
        return L_lin_n_;
    }

    void cache_inv(std::vector<double> inv_dist, const int* desc, int n)
    {
        ++inverse_builds_;
        Inv_cache_ = std::move(inv_dist);
        std::copy_n(desc, 9, Inv_desc_);
        Inv_n_ = n;
        has_inv_ = true;
        Inv_generation_ = factorization_generation();
    }

    [[nodiscard]] std::size_t inverse_builds() const noexcept
    {
        return inverse_builds_;
    }

    bool has_cached_inv() const
    {
        return has_inv_ && Inv_generation_ == factorization_generation();
    }
    const double* cached_inv() const
    {
        return Inv_cache_.data();
    }
    const int* cached_inv_desc() const
    {
        return Inv_desc_;
    }
    int cached_inv_n() const
    {
        return Inv_n_;
    }
    void invalidate_inv()
    {
        has_inv_ = false;
        release(Inv_cache_);
    }

    void invalidate_derived_cholesky()
    {
        has_inv_ = false;
        has_L_lin_ = false;
        release(Inv_cache_);
        release(L_lin_cache_);
    }

    /// Returns the storage of buffer to the allocator.
    static void release(std::vector<double>& buffer) noexcept
    {
        std::vector<double>().swap(buffer);
    }

    bool owns_global_entry(int global_row, int global_col) const
    {
        const int owner_row = (global_row / mb_) % nprow_;
        const int owner_col = (global_col / mb_) % npcol_;
        return owner_row == myrow_ && owner_col == mycol_;
    }

    // Row owner on the nprocs x 1 grid. Every rank has column coordinate 0,
    // so a rank that owns the row owns every column of that row.
    bool owns_lin_entry(int global_row, int global_col) const
    {
        (void)global_col;
        return (global_row / mb_) % nprocs_ == lin_myrow_;
    }

    /// Local storage of the cached inverse at a global entry this rank
    /// owns, with the leading dimension of the local buffer; entries of the
    /// same block-cyclic block follow at unit row and leading-dimension
    /// column offsets.
    const double* cached_inv_block(int global_row, int global_col,
                                   int& leading_dimension) const
    {
        assert(has_inv_);
        assert(owns_global_entry(global_row, global_col));
        const int local_i =
            local_index_for_global(global_row, mb_, myrow_, nprow_);
        const int local_j =
            local_index_for_global(global_col, mb_, mycol_, npcol_);
        leading_dimension = Inv_desc_[8];
        return Inv_cache_.data() + static_cast<size_t>(local_i) +
               static_cast<size_t>(local_j) * leading_dimension;
    }

    double cached_inv_local_entry(int global_row, int global_col) const
    {
        assert(has_inv_);
        assert(owns_global_entry(global_row, global_col));

        const int local_i =
            local_index_for_global(global_row, mb_, myrow_, nprow_);
        const int local_j =
            local_index_for_global(global_col, mb_, mycol_, npcol_);
        // The descriptor's leading dimension includes any storage padding.
        const int leading_dimension = Inv_desc_[8];
        return Inv_cache_[static_cast<size_t>(local_i) +
                          static_cast<size_t>(local_j) * leading_dimension];
    }

    // Accessors
    int context() const
    {
        return ictxt_;
    }
    int lin_context() const
    {
        return lin_ictxt_;
    }
    MPI_Comm world_comm() const
    {
        return gpr_comm_;
    }
    int lin_myrow() const
    {
        return lin_myrow_;
    }
    int lin_mycol() const
    {
        return lin_mycol_;
    }
    int nprocs() const
    {
        return nprocs_;
    }
    int myrank() const
    {
        return myrank_;
    }
    int myrow() const
    {
        return myrow_;
    }
    int mycol() const
    {
        return mycol_;
    }
    int nprow() const
    {
        return nprow_;
    }
    int npcol() const
    {
        return npcol_;
    }
    int block_size() const
    {
        return mb_;
    }
    bool is_root() const
    {
        return myrank_ == 0;
    }

    /// Communicators over the process rows and columns of the grid and the
    /// world rank of every grid coordinate, created on first use and released
    /// with the grid. Collective on first use.
    struct TileCommunicators {
        MPI_Comm row;
        MPI_Comm col;
        const std::vector<int>& rank_of;  ///< indexed by row * npcol + col
    };
    TileCommunicators tile_communicators(int context = -1)
    {
        const bool linear = context == lin_ictxt_;
        if (context >= 0 && context != ictxt_ && !linear)
            throw std::invalid_argument(
                "tile communicator needs an active grid");
        auto& row_comm = linear ? lin_tile_row_comm_ : tile_row_comm_;
        auto& col_comm = linear ? lin_tile_col_comm_ : tile_col_comm_;
        auto& rank_of = linear ? lin_tile_rank_of_ : tile_rank_of_;
        const int row = linear ? lin_myrow_ : myrow_;
        const int col = linear ? lin_mycol_ : mycol_;
        const int columns = linear ? 1 : npcol_;
        if (row_comm == MPI_COMM_NULL) {
            MPI_Comm_split(gpr_comm_, row, col, &row_comm);
            MPI_Comm_split(gpr_comm_, col, row, &col_comm);
            std::vector<int> coordinates(2 * static_cast<std::size_t>(nprocs_));
            const int mine[2] = {row, col};
            MPI_Allgather(mine, 2, MPI_INT, coordinates.data(), 2, MPI_INT,
                          gpr_comm_);
            rank_of.assign(static_cast<std::size_t>(nprocs_), -1);
            for (int r = 0; r < nprocs_; ++r)
                rank_of[static_cast<std::size_t>(coordinates[2 * r]) * columns +
                        coordinates[2 * r + 1]] = r;
        }
        return {row_comm, col_comm, rank_of};
    }

private:
    DistributedState() = default;

    /// cpu_share for the ranks of node, a communicator of this node's ranks
    /// of the group. Collective over node.
    static int node_cpu_share(MPI_Comm node)
    {
#ifdef __linux__
        cpu_set_t mine;
        CPU_ZERO(&mine);
        const int known = sched_getaffinity(0, sizeof(mine), &mine) == 0;
        int all_known = known;
        MPI_Allreduce(MPI_IN_PLACE, &all_known, 1, MPI_INT, MPI_MIN, node);
        int ranks = 1;
        MPI_Comm_size(node, &ranks);
        std::vector<cpu_set_t> masks(static_cast<std::size_t>(ranks));
        MPI_Allgather(&mine, static_cast<int>(sizeof(mine)), MPI_BYTE,
                      masks.data(), static_cast<int>(sizeof(mine)), MPI_BYTE,
                      node);
        if (!all_known || CPU_COUNT(&mine) <= 0) return 0;
        int sharers = 0;
        for (cpu_set_t& other: masks) {
            cpu_set_t common;
            CPU_AND(&common, &mine, &other);
            if (CPU_COUNT(&common) > 0) ++sharers;
        }
        return std::max(1, CPU_COUNT(&mine) / std::max(1, sharers));
#else
        (void)node;
        return 0;
#endif
    }

    /// Process grid of the BLACS context in desc; the primary grid when the
    /// context is not one this process belongs to.
    void descriptor_grid(const int* desc, int& rows, int& cols) const
    {
        int row = 0, col = 0;
        rows = cols = 0;
        if (initialized_) Cblacs_gridinfo(desc[1], &rows, &cols, &row, &col);
        if (rows <= 0 || cols <= 0) {
            rows = nprow_;
            cols = npcol_;
        }
    }

    [[nodiscard]] bool L_current() const noexcept
    {
        return has_L_ && L_generation_ == factorization_generation();
    }

    void release_grids() noexcept
    {
        if (tile_row_comm_ != MPI_COMM_NULL) MPI_Comm_free(&tile_row_comm_);
        if (tile_col_comm_ != MPI_COMM_NULL) MPI_Comm_free(&tile_col_comm_);
        if (lin_tile_row_comm_ != MPI_COMM_NULL)
            MPI_Comm_free(&lin_tile_row_comm_);
        if (lin_tile_col_comm_ != MPI_COMM_NULL)
            MPI_Comm_free(&lin_tile_col_comm_);
        tile_rank_of_.clear();
        lin_tile_rank_of_.clear();
        for (int* context: {&ictxt_, &lin_ictxt_, &col_ictxt_}) {
            if (*context >= 0) Cblacs_gridexit(*context);
            *context = -1;
        }
        if (system_handle_ >= 0) Cfree_blacs_system_handle(system_handle_);
        system_handle_ = -1;
        blacs_communication_.reset();
    }
    DistributedState(const DistributedState&) = delete;
    DistributedState& operator=(const DistributedState&) = delete;

    int ictxt_ = -1;
    int nprow_ = 1, npcol_ = 1;
    int myrow_ = 0, mycol_ = 0;
    int nprocs_ = 1, myrank_ = 0;
    int node_ranks_ = 1;
    int cpu_share_ = 0;
    int mb_ = 64;
    int configured_block_size_ = 0;
    int configured_nprow_ = 0;
    bool computation_tile_ = false;
    bool initialized_ = false;
    bool owns_mpi_ = false;
    std::shared_ptr<const MpiCommunicator> communication_;
    std::unique_ptr<MpiCommunicator> blacs_communication_;
    int system_handle_ = -1;
    std::uint64_t grid_generation_ = 0;

    // Linear (nprocs x 1) sub-context for row-distributed factorisations.
    int lin_ictxt_ = -1;
    int lin_myrow_ = 0;
    int lin_mycol_ = 0;

    // Column-block (1 x nprocs) context for the mode-distributed HS-SVD design
    // build. Each rank owns a contiguous block of ceil(n/np) mode columns, so
    // the per-rank design build computes exactly its column slice; one
    // Cpdgemr2d redistributes into the block-cyclic compute grid before
    // pdgesvd. Distinct from lin_ictxt_ (nprocs x 1, row-distributed).
    int col_ictxt_ = -1;
    int col_myrow_ = 0;
    int col_mycol_ = 0;

    std::vector<double> L_lin_cache_;
    int L_lin_desc_[9] = {};
    int L_lin_n_ = 0;
    bool has_L_lin_ = false;
    std::uint64_t L_lin_generation_ = 0;

    // Pre-dup'd communicator reused for every collective.
    MPI_Comm gpr_comm_ = MPI_COMM_NULL;

    // Row and column communicators of the grid (see tile_communicators()).
    MPI_Comm tile_row_comm_ = MPI_COMM_NULL;
    MPI_Comm tile_col_comm_ = MPI_COMM_NULL;
    std::vector<int> tile_rank_of_;
    MPI_Comm lin_tile_row_comm_ = MPI_COMM_NULL;
    MPI_Comm lin_tile_col_comm_ = MPI_COMM_NULL;
    std::vector<int> lin_tile_rank_of_;

    // Cached Cholesky factor (distributed layout)
    std::vector<double> L_cache_;
    std::vector<double> U_cache_;
    bool has_U_ = false;
    int L_desc_[9] = {};
    int L_n_ = 0;
    bool has_L_ = false;
    std::uint64_t L_generation_ = 0;
    const void* L_owner_ = nullptr;

    std::vector<double> Inv_cache_;
    int Inv_desc_[9] = {};
    int Inv_n_ = 0;
    bool has_inv_ = false;
    std::uint64_t Inv_generation_ = 0;
    std::size_t inverse_builds_ = 0;

    // Cached BLACS descriptors keyed on (m, n). descinit_ depends only on
    // (m, n, mb_, ictxt_) which are stable between initialize()
    // reconfigurations, so a few-entry linear-search cache eliminates the
    // per-call descinit_ overhead for the small set of repeat shapes
    // (training NxN cov, Nx1 RHS, derivative NxN, etc.).
    struct DescCacheEntry {
        int m;
        int n;
        int desc[9];
    };
    mutable std::vector<DescCacheEntry> desc_cache_;
    mutable std::mutex desc_cache_mutex_;
};

/**
 * Thread split for a library-mode call that DistributedState::tile_kernels
 * sends to the tile kernels. The library selection runs tiles on the
 * calling thread and threads inside BLAS; for the duration of the scope the
 * configured threads go to independent tiles and each product runs on one
 * thread, the split of the reproducible selection. The tile pool count is
 * the inline copy of the translation unit that runs the kernels, so the
 * scope lives in a header. No effect under the reproducible selection.
 */
class ScopedTileKernelThreads {
public:
    explicit ScopedTileKernelThreads(const DistributedState& st)
        : active_(!st.reproducible() && configuredLinalgThreads() > 1),
          previous_(tileThreadCount().load())
    {
        if (!active_) return;
        configureProductThreads(1);
        setTileThreads(configuredLinalgThreads());
    }
    ~ScopedTileKernelThreads()
    {
        if (!active_) return;
        setTileThreads(previous_);
        configureProductThreads(1);
    }
    ScopedTileKernelThreads(const ScopedTileKernelThreads&) = delete;
    ScopedTileKernelThreads& operator=(const ScopedTileKernelThreads&) = delete;

private:
    bool active_;
    int previous_;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_DISTRIBUTEDSTATE_H_
