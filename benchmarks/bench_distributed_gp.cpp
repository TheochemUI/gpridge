// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Strong- and weak-scaling benchmark of the distributed Gaussian-process
// linear algebra. A squared-exponential covariance on random points in d
// dimensions, with noise on the diagonal, is assembled directly in the
// block-cyclic layout (no rank holds the whole matrix) and passed through
// the entry points the fit uses: the equilibrated Cholesky factorization,
// forward and back substitution against the cached factor for k right-hand
// sides, the log-determinant, and the solve-based trace tr(C^{-1} B).
//
// Each worker count in --threads runs on the same grid and matrix.
// Compare the solution, factor, log determinant and traces with the first
// run, including their bit patterns. The trace identity uses the bound
// n u kappa with kappa <= tr(C) / sigma^2. Hashes mix each global index
// with its entry bits before XOR reduction, so layouts can be compared
// without gathering a matrix on a single rank.
//
// Rank zero prints one JSON object per worker count and appends it to
// --json when given.

#include <mpi.h>
#include <unistd.h>

#include <Eigen/Core>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/auxiliary/MlflowFileStore.h"
#include "gpr/linalg/DistributedState.h"
#include "gpr/linalg/ExactSum.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/SafeMath.h"
#include "gpr/linalg/ScalapackBackend.h"
#include "gpr/linalg/TileParallel.h"
#include "gpr/linalg/TrainingProduct.h"

namespace {

using gpr::linalg::DistributedState;

struct Options {
    int n = 4096;
    int dim = 3;
    int nb = 64;
    int nprow = 0;
    std::vector<int> workers{1};
    std::string product;
    int rhs = 16;
    long trace_cols = 0;
    int reps = 3;
    int panel_group = 0;
    double lengthscale = 0.2;
    double signal = 1.0;
    double noise = 1e-2;
    std::uint64_t seed = 1;
    std::string json;
    std::string label;
};

[[noreturn]] void usage(const std::string& message)
{
    throw std::invalid_argument(
        message +
        "\nusage: bench_distributed_gp --n N [--dim D] [--nb NB] [--nprow R]"
        " [--threads T[,T...]]"
        " [--training-product LIB] [--rhs K] [--trace-cols M|-1]"
        " [--reps R] [--panel-group G] [--lengthscale L] [--signal S]"
        " [--noise S2] [--seed N]"
        " [--json FILE] [--label TEXT]");
}

template<class T>
T number(const std::string& key, const std::string& text)
{
    T value{};
    const auto* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        usage("invalid value for " + key + ": " + text);
    return value;
}

std::vector<int> workerCounts(const std::string& text)
{
    if (text.empty() || text.back() == ',') usage("missing worker count");
    std::vector<int> out;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        const int count = number<int>("--threads", item);
        if (count < 1) usage("worker count must be positive");
        out.push_back(count);
    }
    return out;
}

Options parse(int argc, char** argv)
{
    Options o;
    for (int a = 1; a < argc; ++a) {
        const std::string key = argv[a];
        if (a + 1 >= argc) usage("missing value for " + key);
        const std::string value = argv[++a];
        if (key == "--n")
            o.n = number<int>(key, value);
        else if (key == "--dim")
            o.dim = number<int>(key, value);
        else if (key == "--nb")
            o.nb = number<int>(key, value);
        else if (key == "--nprow")
            o.nprow = number<int>(key, value);
        else if (key == "--threads")
            o.workers = workerCounts(value);
        else if (key == "--training-product")
            o.product = value;
        else if (key == "--rhs")
            o.rhs = number<int>(key, value);
        else if (key == "--trace-cols")
            o.trace_cols = number<long>(key, value);
        else if (key == "--panel-group") {
            o.panel_group = number<int>(key, value);
            if (o.panel_group < 1) usage("--panel-group must be positive");
        } else if (key == "--reps")
            o.reps = number<int>(key, value);
        else if (key == "--lengthscale")
            o.lengthscale = number<double>(key, value);
        else if (key == "--signal")
            o.signal = number<double>(key, value);
        else if (key == "--noise")
            o.noise = number<double>(key, value);
        else if (key == "--seed")
            o.seed = number<std::uint64_t>(key, value);
        else if (key == "--json")
            o.json = value;
        else if (key == "--label")
            o.label = value;
        else
            usage("unknown option " + key);
    }
    if (o.n < 1 || o.dim < 1 || o.nb < 1 || o.rhs < 0 || o.reps < 1 ||
        o.nprow < 0 || o.trace_cols < -1 ||
        !(o.noise > 0.0) || !(o.lengthscale > 0.0) ||
        !std::isfinite(o.lengthscale) || !std::isfinite(o.noise) ||
        !std::isfinite(o.signal) || o.signal < 0.0)
        usage("invalid option value");
    if (o.trace_cols == -1) o.trace_cols = o.n;
    o.trace_cols = std::min<long>(o.trace_cols, o.n);
    return o;
}

/// SplitMix64 finaliser: a bijection on 64-bit words with full avalanche.
std::uint64_t mix(std::uint64_t x) noexcept
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/// Uniform double in [0, 1) that depends only on the key.
double uniform(std::uint64_t key) noexcept
{
    return static_cast<double>(mix(key) >> 11) * 0x1.0p-53;
}

std::uint64_t bitsOf(double x) noexcept
{
    std::uint64_t b;
    std::memcpy(&b, &x, sizeof b);
    return b;
}

/// Global index of a local row or column of the block-cyclic layout.
int globalIndex(int local, int nb, int coord, int nprocs_dim) noexcept
{
    return ((local / nb) * nprocs_dim + coord) * nb + local % nb;
}

/// XOR over the owned entries (lower triangle only when lower) of a mix of
/// the global position and the bits. XOR is associative and commutative, so
/// the reduced value depends on the matrix entries and not on the grid.
std::uint64_t entryHash(const DistributedState& st, const double* data, int lld,
                        int rows, int cols, bool lower, bool& finite)
{
    const int lr = st.local_rows(rows), lc = st.local_cols(cols);
    const int nb = st.block_size();
    std::uint64_t h = 0;
    int local_finite = 1;
    for (int jl = 0; jl < lc; ++jl) {
        const int j = globalIndex(jl, nb, st.mycol(), st.npcol());
        for (int il = 0; il < lr; ++il) {
            const int i = globalIndex(il, nb, st.myrow(), st.nprow());
            if (lower && i < j) continue;
            const std::uint64_t position =
                static_cast<std::uint64_t>(i) *
                    static_cast<std::uint64_t>(cols) +
                static_cast<std::uint64_t>(j);
            const double value = data[static_cast<std::size_t>(il) +
                                      static_cast<std::size_t>(jl) * lld];
            local_finite = local_finite && std::isfinite(value);
            h ^= mix(position * 0x100000001b3ULL ^ bitsOf(value));
        }
    }
    std::uint64_t total = 0;
    MPI_Allreduce(&h, &total, 1, MPI_UINT64_T, MPI_BXOR, st.world_comm());
    int all_finite = 0;
    MPI_Allreduce(&local_finite, &all_finite, 1, MPI_INT, MPI_MIN,
                  st.world_comm());
    finite = all_finite != 0;
    return total;
}

double maxOver(double value, MPI_Comm comm)
{
    double out = 0.0;
    MPI_Allreduce(&value, &out, 1, MPI_DOUBLE, MPI_MAX, comm);
    return out;
}

/// Wall time of fn on the slowest rank; every rank enters together.
template <class F>
double timed(MPI_Comm comm, F&& fn)
{
    MPI_Barrier(comm);
    const double start = MPI_Wtime();
    fn();
    return maxOver(MPI_Wtime() - start, comm);
}

int countNodes(MPI_Comm comm)
{
    MPI_Comm local;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
    int local_rank = 0;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_free(&local);
    int leader = local_rank == 0 ? 1 : 0, nodes = 0;
    MPI_Allreduce(&leader, &nodes, 1, MPI_INT, MPI_SUM, comm);
    return nodes;
}

/// Peak resident set of this process in bytes (VmHWM), or 0 when unknown.
double peakResidentBytes()
{
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status >> key) {
        if (key == "VmHWM:") {
            double kib = 0.0;
            status >> kib;
            return kib * 1024.0;
        }
        std::getline(status, key);
    }
    return 0.0;
}

std::string hex(std::uint64_t value)
{
    char text[19];
    std::snprintf(text, sizeof text, "%016llx",
                  static_cast<unsigned long long>(value));
    return text;
}

/// Lower triangle (and diagonal) of the covariance in the block-cyclic
/// layout. Entries above the diagonal stay zero; no routine reads them.
std::vector<double> assemble(DistributedState& st, const Options& o,
                             const Eigen::MatrixXd& points, int* desc)
{
    const int n = o.n;
    std::vector<double> local = st.alloc_local(n, n, desc);
    const int lr = st.local_rows(n), lc = st.local_cols(n);
    const int lld = desc[8];
    const int nb = st.block_size();
    const double scale = -0.5 / (o.lengthscale * o.lengthscale);
    const long column_blocks = (lc + nb - 1) / nb;
    // Each block of local columns is written by one thread.
    gpr::linalg::parallelFor(column_blocks, [&](long block) {
        const int j0 = static_cast<int>(block) * nb;
        const int j1 = std::min(lc, j0 + nb);
        for (int jl = j0; jl < j1; ++jl) {
            const int j = globalIndex(jl, nb, st.mycol(), st.npcol());
            const auto xj = points.col(j);
            double* column = local.data() + static_cast<std::size_t>(jl) * lld;
            for (int il = 0; il < lr; ++il) {
                const int i = globalIndex(il, nb, st.myrow(), st.nprow());
                if (i < j) continue;
                const double r2 = (points.col(i) - xj).squaredNorm();
                column[il] = o.signal * gpr::safemath::expCertified(scale * r2) +
                             (i == j ? o.noise : 0.0);
            }
        }
    });
    return local;
}

/// Block-cyclic n x cols matrix whose entries depend only on (i, j, seed).
std::vector<double> rightHandSides(DistributedState& st, int n, int cols,
                                   std::uint64_t seed, bool identity, int* desc)
{
    std::vector<double> local = st.alloc_local(n, cols, desc);
    const int lr = st.local_rows(n), lc = st.local_cols(cols);
    const int nb = st.block_size();
    for (int jl = 0; jl < lc; ++jl) {
        const int j = globalIndex(jl, nb, st.mycol(), st.npcol());
        for (int il = 0; il < lr; ++il) {
            const int i = globalIndex(il, nb, st.myrow(), st.nprow());
            local[static_cast<std::size_t>(il) +
                  static_cast<std::size_t>(jl) * desc[8]] =
                identity ? (i == j ? 1.0 : 0.0)
                         : uniform(seed ^ mix(static_cast<std::uint64_t>(i) *
                                                  0x9e3779b1ULL +
                                              static_cast<std::uint64_t>(j))) -
                               0.5;
        }
    }
    return local;
}

struct Reference {
    bool set = false;
    int threads = 0;
    std::uint64_t factor_hash = 0;
    std::uint64_t solution_hash = 0;
    std::vector<double> solution;
    double logdet = 0.0;
    double trace = 0.0;
    double trace_inverse = 0.0;
};

}  // namespace

int main(int argc, char** argv)
{
    int world_rank = 0;
    int status = 0;
    try {
        const Options o = parse(argc, argv);
        // The state initializes MPI with the thread support the backend
        // needs and finalizes it on exit.
        DistributedState& st = DistributedState::instance();
        st.configure(o.nb, o.nprow);
        st.initialize(o.nb, o.nprow);
        MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
        if (o.nprow > 0 && o.nprow != st.nprow())
            usage("--nprow must divide the number of ranks");
        const int nodes = countNodes(MPI_COMM_WORLD);
        char host[256] = {0};
        gethostname(host, sizeof host - 1);

        // Points are replicated: n x d doubles, a function of the seed only.
        Eigen::MatrixXd points(o.dim, o.n);
        // Keep each point's counter range disjoint beyond 64 dimensions.
        const std::uint64_t stride = std::max(64, o.dim);
        for (int i = 0; i < o.n; ++i)
            for (int k = 0; k < o.dim; ++k)
                points(k, i) = uniform(mix(o.seed) ^ (i * stride + k));

        if (o.panel_group > 0)
            gpr::linalg::canonical::choleskyPanelGroup().store(o.panel_group);
        if (!o.product.empty())
            gpr::linalg::configureTrainingProductLibrary(o.product);

        const double n = o.n;
        const double u = std::numeric_limits<double>::epsilon() / 2;
        // lambda_max <= tr(C) for a positive semidefinite C, and
        // lambda_min >= sigma^2.
        const double kappa_bound = n * (o.signal + o.noise) / o.noise;
        const double tolerance = n * u * kappa_bound;

        Reference ref;
        for (const int threads: o.workers) {
            gpr::linalg::configureLinalgThreads(threads);
            gpr::linalg::configureTileThreads(threads);
            // Inlined kernels read the tile budget of this executable.
            gpr::linalg::setTileThreads(threads);
            st.invalidate_L();
            st.invalidate_inv();
            MPI_Comm comm = st.world_comm();

            int desc[9];
            std::vector<double> covariance;
            const double t_assemble = timed(
                comm, [&] { covariance = assemble(st, o, points, desc); });

            bool finite_covariance = false;
            const std::uint64_t hash_covariance =
                entryHash(st, covariance.data(), desc[8], o.n, o.n, true,
                          finite_covariance);
            if (!finite_covariance)
                throw std::runtime_error(
                    "covariance contains nonfinite entries");

            bool ok = true;
            gpr::EigenMatrix L;
            const double t_cholesky = timed(comm, [&] {
                ok = gpr::linalg::cholesky_distributed(std::move(covariance),
                                                       desc, o.n, L, st);
            });
            if (!ok) throw std::runtime_error("Cholesky failed");
            bool finite_factor = false;
            const std::uint64_t hash_l =
                entryHash(st, st.cached_L(), st.cached_L_desc()[8], o.n, o.n,
                          true, finite_factor);

            double logdet = 0.0;
            const double t_logdet = timed(comm, [&] {
                logdet = gpr::linalg::log_det_cholesky(gpr::EigenMatrix(), st);
            });

            // Time the one-time transpose used by the back substitution.
            double t_transpose = 0.0;
            if (o.rhs > 0 || o.trace_cols > 0)
                t_transpose = timed(comm, [&] {
                    st.cache_U(gpr::linalg::canonical::transposeFactor(
                        st, st.cached_L(), st.cached_L_desc(), o.n));
                });

            int desc_b[9];
            const std::vector<double> rhs =
                rightHandSides(st, o.n, o.rhs, o.seed + 17, false, desc_b);
            bool finite_rhs = true;
            const std::uint64_t hash_rhs =
                o.rhs > 0 ? entryHash(st, rhs.data(), desc_b[8], o.n, o.rhs,
                                      false, finite_rhs)
                          : 0;
            if (!finite_rhs)
                throw std::runtime_error(
                    "right-hand side contains nonfinite entries");
            std::vector<double> work;
            std::vector<double> solve_times;
            // --rhs 0 skips the solves: the back substitution keeps a
            // transposed copy of the factor, which a large order may not fit.
            for (int rep = 0; o.rhs > 0 && rep < o.reps; ++rep) {
                work = rhs;
                solve_times.push_back(timed(comm, [&] {
                    gpr::linalg::cached_trsm_left_lower(
                        o.n, o.rhs, work.data(), desc_b, false, "bench", st);
                    gpr::linalg::cached_trsm_left_lower(
                        o.n, o.rhs, work.data(), desc_b, true, "bench", st);
                }));
            }
            const double t_solve_first =
                solve_times.empty() ? std::numeric_limits<double>::quiet_NaN()
                                    : solve_times.front();
            const double t_solve =
                solve_times.size() > 1
                    ? *std::min_element(solve_times.begin() + 1,
                                        solve_times.end())
                    : t_solve_first;
            bool finite_solution = true;
            const std::uint64_t hash_x =
                o.rhs > 0 ? entryHash(st, work.data(), desc_b[8], o.n, o.rhs,
                                      false, finite_solution)
                          : 0;

            double trace = std::numeric_limits<double>::quiet_NaN();
            double t_trace = 0.0;
            if (o.trace_cols > 0) {
                int desc_t[9];
                const int m = static_cast<int>(o.trace_cols);
                const std::vector<double> basis =
                    rightHandSides(st, o.n, m, 0, true, desc_t);
                t_trace = timed(comm, [&] {
                    trace =
                        gpr::linalg::trace_cholesky_solve_scalapack_distributed(
                            gpr::EigenMatrix(), basis.data(), desc_t, o.n, m,
                            st);
                });
            }

            // tr(C^{-1}) from one inverse of the factor, the path the fit's
            // traces take; equal to the solve trace when trace_cols == n.
            double trace_inverse = std::numeric_limits<double>::quiet_NaN();
            double t_trace_inverse = 0.0;
            if (o.trace_cols > 0)
                t_trace_inverse = timed(comm, [&] {
                    trace_inverse = gpr::linalg::trace_inverse_times_symmetric(
                        gpr::EigenMatrix(), nullptr, o.n, st);
                });

            // Compare against the first worker count on this grid.
            double diff_solution = std::numeric_limits<double>::quiet_NaN();
            double diff_logdet = diff_solution, diff_trace = diff_solution;
            double diff_trace_inverse = diff_solution;
            const bool first = !ref.set;
            if (first) {
                ref.set = true;
                ref.threads = threads;
                ref.factor_hash = hash_l;
                ref.solution_hash = hash_x;
                ref.solution = work;
                ref.logdet = logdet;
                ref.trace = trace;
                ref.trace_inverse = trace_inverse;
            } else {
                double local_diff = 0.0, local_max = 0.0;
                for (std::size_t q = 0; q < work.size(); ++q) {
                    local_diff = std::max(local_diff,
                                          std::abs(work[q] - ref.solution[q]));
                    local_max = std::max(local_max, std::abs(ref.solution[q]));
                }
                if (o.rhs > 0)
                    diff_solution = maxOver(local_diff, comm) /
                                    std::max(1.0, maxOver(local_max, comm));
                diff_logdet = std::abs(logdet - ref.logdet) /
                              std::max(1.0, std::abs(ref.logdet));
                if (o.trace_cols > 0) {
                    diff_trace = std::abs(trace - ref.trace) /
                                 std::max(1.0, std::abs(ref.trace));
                    diff_trace_inverse =
                        std::abs(trace_inverse - ref.trace_inverse) /
                        std::max(1.0, std::abs(ref.trace_inverse));
                }
            }

            const double trace_identity_difference =
                o.trace_cols == o.n ? std::abs(trace - trace_inverse) /
                                          std::max(1.0, std::abs(trace_inverse))
                                    : std::numeric_limits<double>::quiet_NaN();
            const bool finite_results =
                finite_factor && finite_solution && std::isfinite(logdet) &&
                (o.trace_cols == 0 ||
                 (std::isfinite(trace) && std::isfinite(trace_inverse)));
            const bool trace_identity_ok =
                o.trace_cols != o.n ||
                (std::isfinite(trace_identity_difference) &&
                 trace_identity_difference <= tolerance);
            const bool bits_match =
                hash_l == ref.factor_hash && hash_x == ref.solution_hash &&
                bitsOf(logdet) == bitsOf(ref.logdet) &&
                (o.trace_cols == 0 ||
                 (bitsOf(trace) == bitsOf(ref.trace) &&
                  bitsOf(trace_inverse) == bitsOf(ref.trace_inverse)));
            const bool comparison_ok =
                first ||
                (std::isfinite(diff_logdet) && diff_logdet <= tolerance &&
                 (o.rhs == 0 || (std::isfinite(diff_solution) &&
                                 diff_solution <= tolerance)) &&
                 (o.trace_cols == 0 ||
                  (std::isfinite(diff_trace) && diff_trace <= tolerance &&
                   std::isfinite(diff_trace_inverse) &&
                   diff_trace_inverse <= tolerance)));
            const bool numerical_ok = finite_results && trace_identity_ok &&
                                      comparison_ok && bits_match;
            if (!numerical_ok) status = 2;

            // Peak resident memory over ranks, in units of this rank's
            // share of the n x n matrix: a value that grows with the rank
            // count marks replication.
            const double peak_rss = maxOver(peakResidentBytes(), comm);
            const double share = 8.0 * n * n / st.nprocs();
            const double flop_cholesky = n * n * n / 3.0;
            const double flop_solve = 2.0 * n * n * o.rhs;
            const double flop_trace = 2.0 * n * n * o.trace_cols;
            if (world_rank == 0) {
                gpr::track::JsonRecord row;
                row.add("label", o.label)
                    .add("host", host)
                    .add("n", o.n)
                    .add("dim", o.dim)
                    .add("seed_hex", hex(o.seed))
                    .add("lengthscale", o.lengthscale)
                    .add("signal", o.signal)
                    .add("noise", o.noise)
                    .add("reps", o.reps)
                    .add("nb", st.block_size())
                    .add("nprocs", st.nprocs())
                    .add("nodes", nodes)
                    .add("nprow", st.nprow())
                    .add("npcol", st.npcol())
                    .add("threads", threads)
                    .add("panel_group",
                         gpr::linalg::canonical::choleskyPanelGroup().load())
                    .add("arithmetic", "rgsafemath")
                    .add("product", o.product)
                    .add("rhs", o.rhs)
                    .add("trace_cols", o.trace_cols)
                    .add("t_assemble", t_assemble)
                    .add("t_cholesky", t_cholesky)
                    .add("t_logdet", t_logdet)
                    .add("t_transpose", t_transpose)
                    .add("t_solve_first", t_solve_first)
                    .add("t_solve", t_solve)
                    .add("t_trace", t_trace)
                    .add("t_trace_inverse", t_trace_inverse)
                    .add("trace_inverse", trace_inverse)
                    .add("trace_inverse_bits", hex(bitsOf(trace_inverse)))
                    .add("gflops_cholesky_per_node",
                         flop_cholesky / t_cholesky / 1e9 / nodes)
                    .add("gflops_solve_per_node",
                         flop_solve / t_solve / 1e9 / nodes)
                    .add("gflops_trace_per_node",
                         o.trace_cols > 0
                             ? flop_trace / t_trace / 1e9 / nodes
                             : std::numeric_limits<double>::quiet_NaN())
                    .add("peak_rss_bytes", peak_rss)
                    .add("peak_rss_per_share", peak_rss / share)
                    .add("logdet", logdet)
                    .add("logdet_bits", hex(bitsOf(logdet)))
                    .add("trace", trace)
                    .add("trace_bits", hex(bitsOf(trace)))
                    .add("hash_L", hex(hash_l))
                    .add("hash_X", hex(hash_x))
                    .add("hash_covariance", hex(hash_covariance))
                    .add("hash_rhs", hex(hash_rhs))
                    .add("reference_threads", ref.threads)
                    .add("bits_match", bits_match)
                    .add("rel_diff_solution", diff_solution)
                    .add("rel_diff_logdet", diff_logdet)
                    .add("rel_diff_trace", diff_trace)
                    .add("tolerance", tolerance)
                    .add("finite_results", finite_results)
                    .add("rel_diff_trace_inverse", diff_trace_inverse)
                    .add("trace_identity_relative_difference",
                         trace_identity_difference);
                if (first && numerical_ok)
                    row.addRaw("within_tolerance", "null");
                else
                    row.add("within_tolerance", numerical_ok);
                const auto line = row.str();
                std::cout << line << std::endl;
                if (!o.json.empty()) {
                    std::ofstream out(o.json, std::ios::app);
                    out << line << "\n";
                    out.close();
                    if (!out)
                        throw std::runtime_error("cannot write measurements to " +
                                                 o.json);
                }
            }
        }
    } catch (const std::exception& error) {
        // Any rank may fail alone (a per-rank memory budget, say); its peers
        // would wait in the next collective, so the job ends here.
        std::cerr << "bench_distributed_gp (rank " << world_rank
                  << "): " << error.what() << std::endl;
        int initialized = 0, finalized = 0, size = 1;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        if (initialized && !finalized) {
            MPI_Comm_size(MPI_COMM_WORLD, &size);
            if (size > 1) MPI_Abort(MPI_COMM_WORLD, 1);
        }
        status = 1;
    }
    return status;
}
