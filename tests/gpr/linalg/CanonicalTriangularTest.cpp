// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// The tile-ordered Cholesky, triangular solves and inverse must return the
// same bits on every process grid. Each routine is compared bit for bit with a
// serial evaluation of the same tile algorithm, on every grid shape the
// launched rank count allows and on several block sizes and orders.

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "gpr/linalg/CanonicalTriangular.h"
#include "gpr/linalg/CompensatedSum.h"
#include "gpr/linalg/DistributedState.h"
#include "gpr/linalg/ExactSum.h"
#include "gpr/linalg/FixedOrderKernels.h"
#include "gpr/linalg/ScalapackBackend.h"
#include "gpr/linalg/TrainingProduct.h"
#include "gpr/linalg/schemeii/SchemeII.h"

namespace {

using gpr::linalg::DistributedState;
using Mat = Eigen::MatrixXd;
namespace canonical = gpr::linalg::canonical;

int g_failures = 0;
int g_rank = 0;

void check(bool ok, const std::string& what)
{
    if (ok) return;
    ++g_failures;
    if (g_rank == 0) std::cerr << "FAIL: " << what << "\n";
}

bool sameBits(const Mat& a, const Mat& b, int nb, bool lower_tiles_only)
{
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    for (Eigen::Index j = 0; j < a.cols(); ++j)
        for (Eigen::Index i = 0; i < a.rows(); ++i) {
            if (lower_tiles_only && i / nb < j / nb) continue;
            std::uint64_t x, y;
            std::memcpy(&x, &a(i, j), 8);
            std::memcpy(&y, &b(i, j), 8);
            if (x != y) return false;
        }
    return true;
}

// Deterministic symmetric positive definite matrix with a moderate spread of
// eigenvalues.
Mat makeSpd(int n, std::uint64_t seed)
{
    std::uint64_t state =
        seed * 6364136223846793005ULL + 1442695040888963407ULL;
    Mat m(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            m(i, j) = static_cast<double>(state >> 11) /
                          static_cast<double>(1ULL << 53) -
                      0.5;
        }
    Mat a = m * m.transpose();
    a.diagonal().array() += 0.05 * n;
    return a;
}

int tilesOf(int n, int nb)
{
    return (n + nb - 1) / nb;
}
int span(int t, int n, int nb)
{
    return std::min(nb, n - t * nb);
}

// Serial evaluation of the tile Cholesky (same operations, same order).
Mat refPotrfTiles(Mat a, int nb)
{
    const int n = static_cast<int>(a.rows());
    const int nt = tilesOf(n, nb);
    for (int k = 0; k < nt; ++k) {
        const int bk = span(k, n, nb);
        Mat kk = a.block(k * nb, k * nb, bk, bk);
        Eigen::LLT<Mat> llt(kk);
        kk = llt.matrixL();
        a.block(k * nb, k * nb, bk, bk) = kk;
        const Mat upper = kk.transpose();
        for (int i = k + 1; i < nt; ++i) {
            const int bi = span(i, n, nb);
            Mat t = a.block(i * nb, k * nb, bi, bk);
            const Mat s =
                upper.triangularView<Eigen::Upper>().solve<Eigen::OnTheRight>(
                    t);
            a.block(i * nb, k * nb, bi, bk) = s;
        }
        for (int i = k + 1; i < nt; ++i)
            for (int j = k + 1; j <= i; ++j) {
                const int bi = span(i, n, nb), bj = span(j, n, nb);
                const Mat li = a.block(i * nb, k * nb, bi, bk);
                const Mat lj = a.block(j * nb, k * nb, bj, bk);
                Mat target = a.block(i * nb, j * nb, bi, bj);
                target.noalias() -= li * lj.transpose();
                a.block(i * nb, j * nb, bi, bj) = target;
            }
    }
    return a;
}

// Serial tile triangular solve T X = B; T lower (forward) or upper.
Mat refTrsmTiles(const Mat& t, Mat b, int nb, bool forward, bool lower_rhs)
{
    const int n = static_cast<int>(t.rows());
    const int ncols = static_cast<int>(b.cols());
    const int nt = tilesOf(n, nb), nc = tilesOf(ncols, nb);
    for (int s = 0; s < nt; ++s) {
        const int k = forward ? s : nt - 1 - s;
        const int bk = span(k, n, nb);
        const Mat d = t.block(k * nb, k * nb, bk, bk);
        for (int j = 0; j < nc; ++j) {
            if (lower_rhs && j > k) continue;
            const int bj = span(j, ncols, nb);
            Mat x = b.block(k * nb, j * nb, bk, bj);
            if (forward)
                d.triangularView<Eigen::Lower>().solveInPlace(x);
            else
                d.triangularView<Eigen::Upper>().solveInPlace(x);
            b.block(k * nb, j * nb, bk, bj) = x;
        }
        const int first = forward ? k + 1 : 0;
        const int last = forward ? nt : k;
        for (int i = first; i < last; ++i)
            for (int j = 0; j < nc; ++j) {
                if (lower_rhs && j > k) continue;
                if (lower_rhs && j > i) continue;
                const int bi = span(i, n, nb), bj = span(j, ncols, nb);
                const Mat p = t.block(i * nb, k * nb, bi, bk);
                const Mat x = b.block(k * nb, j * nb, bk, bj);
                Mat target = b.block(i * nb, j * nb, bi, bj);
                target.noalias() -= p * x;
                b.block(i * nb, j * nb, bi, bj) = target;
            }
    }
    return b;
}

// With a Scheme II engine configured the kernels run the exact algorithm:
// fixed-order diagonal and panel work, fixed-order updates inside an outer
// block of exactOuterWidth() rows, one exact product per outer block for the
// rest of the trailing matrix. The serial references below evaluate the
// same operations on whole matrices; an exact product does not depend on
// how its rows and columns are partitioned.
std::shared_ptr<const gpr::linalg::schemeii::Context> g_exact;

Mat refPotrfExact(Mat a, int nb)
{
    namespace fixed = gpr::linalg::fixed;
    const int n = static_cast<int>(a.rows());
    const int nt = tilesOf(n, nb);
    const int outer = std::max(1, canonical::exactOuterWidth() / nb);
    for (int t0 = 0; t0 < nt; t0 += outer) {
        const int t1 = std::min(nt, t0 + outer);
        for (int k = t0; k < t1; ++k) {
            const int bk = span(k, n, nb);
            double* diag =
                a.data() + k * nb + static_cast<Eigen::Index>(k) * nb * n;
            if (!fixed::choleskyLower(diag, n, bk)) return a;
            for (int c = 1; c < bk; ++c)
                for (int r = 0; r < c; ++r)
                    diag[r + static_cast<Eigen::Index>(c) * n] = 0.0;
            const int below = n - (k * nb + bk);
            if (below > 0)
                fixed::solveRightLowerTranspose(diag, n, bk, diag + bk, n,
                                                below);
            for (int j = k + 1; j < t1; ++j)
                for (int i = j; i < nt; ++i) {
                    const int bi = span(i, n, nb), bj = span(j, n, nb);
                    fixed::subtractProductTransposed(
                        a.data() + i * nb +
                            static_cast<Eigen::Index>(k) * nb * n,
                        n,
                        a.data() + j * nb +
                            static_cast<Eigen::Index>(k) * nb * n,
                        n,
                        a.data() + i * nb +
                            static_cast<Eigen::Index>(j) * nb * n,
                        n, bi, bj, bk);
                }
        }
        if (t1 >= nt) continue;
        const int r0 = t1 * nb, width = t1 * nb - t0 * nb, rest = n - r0;
        const Mat panel = a.block(r0, t0 * nb, rest, width);
        Mat update = a.block(r0, r0, rest, rest);
        g_exact->gemm(false, true, rest, rest, width, -1.0, panel.data(), rest,
                      panel.data(), rest, 1.0, update.data(), rest);
        for (int j = t1; j < nt; ++j)
            for (int i = j; i < nt; ++i)
                a.block(i * nb, j * nb, span(i, n, nb), span(j, n, nb)) =
                    update.block((i - t1) * nb, (j - t1) * nb, span(i, n, nb),
                                 span(j, n, nb));
    }
    return a;
}

Mat refTrsmExact(const Mat& t, Mat b, int nb, bool forward, bool lower_rhs)
{
    namespace fixed = gpr::linalg::fixed;
    const int n = static_cast<int>(t.rows());
    const int ncols = static_cast<int>(b.cols());
    const int nt = tilesOf(n, nb), nc = tilesOf(ncols, nb);
    for (int s = 0; s < nt; ++s) {
        const int k = forward ? s : nt - 1 - s;
        const int bk = span(k, n, nb);
        const Mat d = t.block(k * nb, k * nb, bk, bk);
        for (int j = 0; j < nc; ++j) {
            if (lower_rhs && j > k) continue;
            const int bj = span(j, ncols, nb);
            Mat x = b.block(k * nb, j * nb, bk, bj);
            fixed::solveLeftTriangular(d.data(), bk, bk, forward, x.data(), bk,
                                       bj);
            b.block(k * nb, j * nb, bk, bj) = x;
        }
        const int first = forward ? k + 1 : 0;
        const int last = forward ? nt : k;
        if (first >= last) continue;
        const int r0 = first * nb;
        const int rows = (last - 1) * nb + span(last - 1, n, nb) - r0;
        const int active = lower_rhs ? std::min(nc, k + 1) : nc;
        const int width = (active - 1) * nb + span(active - 1, ncols, nb);
        const Mat p = t.block(r0, k * nb, rows, bk);
        const Mat x = b.block(k * nb, 0, bk, width);
        Mat update = b.block(r0, 0, rows, width);
        if (ncols >= canonical::kExactMinColumns)
            g_exact->gemm(false, false, rows, width, bk, -1.0, p.data(), rows,
                          x.data(), bk, 1.0, update.data(), rows);
        else
            fixed::subtractProduct(p.data(), rows, false, x.data(), bk,
                                   update.data(), rows, rows, width, bk);
        for (int i = first; i < last; ++i)
            for (int j = 0; j < active; ++j) {
                if (lower_rhs && j > i) continue;
                b.block(i * nb, j * nb, span(i, n, nb), span(j, ncols, nb)) =
                    update.block((i - first) * nb, j * nb, span(i, n, nb),
                                 span(j, ncols, nb));
            }
    }
    return b;
}

Mat refPotrf(Mat a, int nb)
{
    return g_exact ? refPotrfExact(std::move(a), nb)
                   : refPotrfTiles(std::move(a), nb);
}

Mat refTrsm(const Mat& t, Mat b, int nb, bool forward, bool lower_rhs)
{
    return g_exact ? refTrsmExact(t, std::move(b), nb, forward, lower_rhs)
                   : refTrsmTiles(t, std::move(b), nb, forward, lower_rhs);
}

Mat tileUpper(const Mat& l, int nb)
{
    const int n = static_cast<int>(l.rows());
    Mat u = Mat::Zero(n, n);
    const int nt = tilesOf(n, nb);
    for (int i = 0; i < nt; ++i)
        for (int k = i; k < nt; ++k) {
            const int bi = span(i, n, nb), bk = span(k, n, nb);
            Mat tile = l.block(k * nb, i * nb, bk, bi);
            if (i == k) tile = Mat(tile.triangularView<Eigen::Lower>());
            u.block(i * nb, k * nb, bi, bk) = tile.transpose();
        }
    return u;
}

void exerciseSubstitutionGroups(DistributedState& st, int nb)
{
    const int n = 17 * nb + 1;
    const Mat a = makeSpd(n, 29);
    int desc[9];
    std::vector<double> factor = st.scatter(a, n, n, desc);
    const int original = canonical::choleskyPanelGroup().load();
    check(canonical::potrfLower(st, factor.data(), desc, n),
          "factor for grouped substitution succeeds");
    const Mat lower = st.gather(factor.data(), desc, n, n);
    const int ncols = 2 * nb + 3;
    const Mat rhs = makeSpd(n, 73).leftCols(ncols);
    const Mat expected =
        refTrsm(tileUpper(lower, nb), refTrsm(lower, rhs, nb, true, false), nb,
                false, false);
    const Mat inverse = refTrsm(
        tileUpper(lower, nb),
        refTrsm(lower, Mat::Identity(n, n), nb, true, true), nb, false, true);
    const int original_threads = gpr::linalg::tileThreadCount().load();
    for (int threads: {1, 2, 3}) {
        gpr::linalg::setTileThreads(threads);
        for (int group: {1, 3, 8, 16}) {
            canonical::choleskyPanelGroup().store(group);
            int rhs_desc[9];
            std::vector<double> work = st.scatter(rhs, n, ncols, rhs_desc);
            canonical::solveLowerFactor(st, factor.data(), desc, work.data(),
                                        rhs_desc, n, ncols);
            check(sameBits(st.gather(work.data(), rhs_desc, n, ncols), expected,
                           nb, false),
                  "grouped substitution preserves every result bit, group=" +
                      std::to_string(group) +
                      " threads=" + std::to_string(threads));
            canonical::choleskyInverseLower(st, factor.data(), desc, n, work);
            check(
                sameBits(st.gather(work.data(), desc, n, n), inverse, nb, true),
                "grouped inverse preserves every result bit, group=" +
                    std::to_string(group) +
                    " threads=" + std::to_string(threads));
        }
    }
    gpr::linalg::setTileThreads(original_threads);
    canonical::choleskyPanelGroup().store(original);
}

void exerciseGrid(DistributedState& st, int n, int nb)
{
    const Mat a = makeSpd(n, static_cast<std::uint64_t>(n) * 31 + nb);
    int desc[9];
    std::vector<double> buffer = st.scatter(a, n, n, desc);

    // Cholesky.
    std::vector<double> factor = buffer;
    const bool ok = canonical::potrfLower(st, factor.data(), desc, n);
    check(ok, "potrfLower succeeds");
    const Mat l_dist = st.gather(factor.data(), desc, n, n);
    const Mat l_ref = refPotrf(a, nb);
    const std::string tag = " (n=" + std::to_string(n) +
                            " nb=" + std::to_string(nb) +
                            " grid=" + std::to_string(st.nprow()) + "x" +
                            std::to_string(st.npcol()) + ")";
    check(sameBits(l_dist, l_ref, nb, true),
          "Cholesky matches serial tiles" + tag);
    // The number of panels applied together to a trailing tile changes the
    // schedule only.
    const int default_group = canonical::choleskyPanelGroup().load();
    for (int group: {1, 2, 3, 5}) {
        canonical::choleskyPanelGroup().store(group);
        std::vector<double> grouped = buffer;
        check(canonical::potrfLower(st, grouped.data(), desc, n),
              "potrfLower succeeds with panel group " + std::to_string(group));
        check(sameBits(st.gather(grouped.data(), desc, n, n), l_ref, nb, true),
              "Cholesky matches serial tiles with panel group " +
                  std::to_string(group) + tag);
    }
    canonical::choleskyPanelGroup().store(default_group);
    // Entries on and below the diagonal of the factor; the rest of the
    // reference matrix still holds the original upper triangle.
    const Mat tiled_lower = [&] {
        Mat out = Mat::Zero(n, n);
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i)
                out(i, j) = l_ref(i, j);
        return out;
    }();
    check((tiled_lower * tiled_lower.transpose() - a).cwiseAbs().maxCoeff() <=
              1e-11 * a.cwiseAbs().maxCoeff(),
          "Cholesky reconstructs the matrix" + tag);

    // Solves with one and several right-hand sides.
    for (int ncols: {1, 5, nb + 3, 2 * nb + 9}) {
        Mat rhs = makeSpd(std::max(n, ncols), 77).topLeftCorner(n, ncols);
        int desc_b[9];
        std::vector<double> work = st.scatter(rhs, n, ncols, desc_b);
        canonical::solveLowerFactor(st, factor.data(), desc, work.data(),
                                    desc_b, n, ncols);
        const Mat x_dist = st.gather(work.data(), desc_b, n, ncols);
        const Mat forward = refTrsm(tiled_lower, rhs, nb, true, false);
        const Mat x_ref =
            refTrsm(tileUpper(tiled_lower, nb), forward, nb, false, false);
        check(
            sameBits(x_dist, x_ref, nb, false),
            "solve matches serial tiles, ncols=" + std::to_string(ncols) + tag);
        check((a * x_dist - rhs).cwiseAbs().maxCoeff() <=
                  1e-9 * rhs.cwiseAbs().maxCoeff(),
              "solve residual, ncols=" + std::to_string(ncols) + tag);

        // The cached factor, its transpose and their row replicas give the
        // same bits.
        if (!st.has_cached_L() || st.cached_n() != n)
            st.cache_L(factor, desc, n);
        int desc_c[9];
        std::vector<double> cached = st.scatter(rhs, n, ncols, desc_c);
        canonical::trsmCachedLowerFactor(st, cached.data(), desc_c, n, ncols,
                                         false);
        canonical::trsmCachedLowerFactor(st, cached.data(), desc_c, n, ncols,
                                         true);
        const Mat x_cached = st.gather(cached.data(), desc_c, n, ncols);
        check(sameBits(x_cached, x_ref, nb, false),
              "cached replica solve matches serial tiles, ncols=" +
                  std::to_string(ncols) + tag);

        // A factor owned by an object keeps its own substitution cache.
        canonical::SubstitutionCache owned;
        for (int pass = 0; pass < 2; ++pass) {
            int desc_o[9];
            std::vector<double> again = st.scatter(rhs, n, ncols, desc_o);
            canonical::solveLowerFactorCached(st, owned, factor.data(), desc,
                                              again.data(), desc_o, n, ncols);
            check(sameBits(st.gather(again.data(), desc_o, n, ncols), x_ref, nb,
                           false),
                  "owned cache solve matches serial tiles, pass " +
                      std::to_string(pass) + tag);
        }
    }
    st.invalidate_L();

    // Transposed factor: one tile per message batch gives the same local
    // array as the default batches, and its upper tiles are L^T exactly.
    {
        const std::vector<double> batched =
            canonical::transposeFactor(st, factor.data(), desc, n);
        const std::vector<double> per_tile =
            canonical::transposeFactor(st, factor.data(), desc, n, 1);
        check(batched.size() == per_tile.size() &&
                  std::memcmp(batched.data(), per_tile.data(),
                              batched.size() * sizeof(double)) == 0,
              "transpose batches of one tile match the default batches" + tag);
        const Mat u_dist = st.gather(batched.data(), desc, n, n);
        bool exact = true;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i <= j; ++i)
                exact = exact && std::memcmp(&u_dist(i, j), &l_dist(j, i),
                                             sizeof(double)) == 0;
        check(exact, "transposed factor is L^T bit for bit" + tag);
    }

    // Inverse.
    std::vector<double> inverse;
    canonical::choleskyInverseLower(st, factor.data(), desc, n, inverse);
    const Mat inv_dist = st.gather(inverse.data(), desc, n, n);
    Mat identity = Mat::Identity(n, n);
    const Mat linv = refTrsm(tiled_lower, identity, nb, true, true);
    const Mat inv_ref =
        refTrsm(tileUpper(tiled_lower, nb), linv, nb, false, true);
    check(sameBits(inv_dist, inv_ref, nb, true),
          "inverse matches serial tiles" + tag);
    Mat full = Mat(inv_ref.triangularView<Eigen::Lower>());
    full = full.selfadjointView<Eigen::Lower>();
    check((a * full - Mat::Identity(n, n)).cwiseAbs().maxCoeff() <= 1e-9,
          "inverse residual" + tag);

    // Extension of a factored leading block by a border.
    for (int lead_tiles = 1; lead_tiles < tilesOf(n, nb); ++lead_tiles) {
        const int lead = lead_tiles * nb;
        std::vector<double> extended = buffer;
        // Factor the leading block with the reference, install it, extend.
        Mat start = a;
        start.topLeftCorner(lead, lead) =
            Mat(refPotrf(Mat(a.topLeftCorner(lead, lead)), nb)
                    .triangularView<Eigen::Lower>());
        int desc_start[9];
        extended = st.scatter(start, n, n, desc_start);
        check(canonical::potrfLower(st, extended.data(), desc_start, n, lead),
              "border extension succeeds");
        const Mat extended_dist = st.gather(extended.data(), desc_start, n, n);
        check(sameBits(extended_dist, l_ref, nb, true),
              "border extension matches the whole factorization" + tag);
    }
}

// The scalar and vector reductions of the distributed backend must give the
// correctly rounded sum of their deterministic terms, whatever rank owns a
// term. Each is compared bit for bit with an exact serial accumulation over
// the gathered factor, solution and inverse, which the tile kernels make
// identical on every grid.
void exerciseReductions(DistributedState& st, int n, int nb)
{
    using gpr::linalg::CompensatedSum;
    using gpr::linalg::ExactSum;
    const std::string tag = " (n=" + std::to_string(n) +
                            " nb=" + std::to_string(nb) +
                            " grid=" + std::to_string(st.nprow()) + "x" +
                            std::to_string(st.npcol()) + ")";
    const Mat a = makeSpd(n, static_cast<std::uint64_t>(n) * 17 + nb);
    const Mat l_full = refPotrf(a, nb);
    Mat l_ref = Mat::Zero(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = j; i < n; ++i)
            l_ref(i, j) = l_full(i, j);
    int desc[9];
    std::vector<double> factor = st.scatter(l_ref, n, n, desc);
    st.invalidate_L();
    st.cache_L(factor, desc, n);
    const Mat empty;

    // Log-determinant: sum of the logarithms of the diagonal.
    {
        ExactSum reference;
        for (int i = 0; i < n; ++i)
            reference.add(std::log(l_ref(i, i)));
        const double value = gpr::linalg::log_det_cholesky(empty, st);
        check(value == reference.value(), "log-determinant is exact" + tag);
    }

    // Trace of K^-1 B from the diagonal of the solved block.
    {
        const int ncols = std::min(n, nb + 2);
        const Mat b = makeSpd(std::max(n, ncols), 91).topLeftCorner(n, ncols);
        const Mat forward = refTrsm(l_ref, b, nb, true, false);
        const Mat x_ref =
            refTrsm(tileUpper(l_ref, nb), forward, nb, false, false);
        ExactSum reference;
        for (int i = 0; i < std::min(n, ncols); ++i)
            reference.add(x_ref(i, i));
        const double value =
            gpr::linalg::trace_cholesky_solve_scalapack(empty, b, st);
        check(value == reference.value(), "solve trace is exact" + tag);
    }

    // Diagonal of K^-1: column norms of L^-1 summed exactly over the tiles.
    {
        const Mat identity = Mat::Identity(n, n);
        const Mat linv = refTrsm(l_ref, identity, nb, true, true);
        Eigen::VectorXd reference(n);
        for (int j = 0; j < n; ++j) {
            ExactSum total;
            for (int t = 0; t < tilesOf(n, nb); ++t) {
                CompensatedSum partial;
                for (int r = 0; r < span(t, n, nb); ++r) {
                    const double v = linv(t * nb + r, j);
                    partial.addProduct(v, v);
                }
                total.add(partial.sum);
                total.add(partial.corr);
            }
            reference(j) = total.value();
        }
        const Eigen::VectorXd value =
            gpr::linalg::cholesky_inverse_diagonal_distributed(empty, n, st);
        check(value.size() == n && sameBits(value, reference, nb, false),
              "inverse diagonal is exact" + tag);
    }

    // Trace of K^-1 B for a symmetric B against the cached inverse.
    {
        gpr::linalg::cache_cholesky_inverse(empty, st);
        check(st.has_cached_inv() && st.cached_inv_n() == n,
              "inverse is cached" + tag);
        const Mat identity = Mat::Identity(n, n);
        const Mat linv = refTrsm(l_ref, identity, nb, true, true);
        const Mat inv_ref =
            refTrsm(tileUpper(l_ref, nb), linv, nb, false, true);
        const Mat b = makeSpd(n, 53);
        int desc_b[9];
        std::vector<double> b_dist = st.scatter(b, n, n, desc_b);
        ExactSum reference;
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i)
                reference.addTripleProduct(i == j ? 1.0 : 2.0, inv_ref(i, j),
                                           b(i, j));
        const double value =
            gpr::linalg::trace_cached_inverse_times_symmetric_distributed(
                b_dist.data(), desc_b, n, st);
        check(value == reference.value(),
              "cached inverse trace is exact" + tag);
        st.invalidate_inv();

        // The same traces from an inverse that is formed and dropped, for a
        // replicated B and for the identity; nothing is left cached.
        ExactSum diagonal;
        for (int i = 0; i < n; ++i)
            diagonal.add(inv_ref(i, i));
        const double with_b =
            gpr::linalg::trace_inverse_times_symmetric(empty, &b, n, st);
        const double with_identity =
            gpr::linalg::trace_inverse_times_symmetric(empty, nullptr, n, st);
        check(with_b == reference.value(), "inverse trace is exact" + tag);
        check(with_identity == diagonal.value(),
              "inverse diagonal trace is exact" + tag);
        check(!st.has_cached_inv(), "inverse trace caches nothing" + tag);
    }
    st.invalidate_L();
}

void collectiveMemoryRefusal(DistributedState& st)
{
    canonical::requireWorkspaceBudget(st, "unknown workspace", 1024,
                                      std::nullopt);
    canonical::requireWorkspaceBudget(
        st, "small workspace", 1024,
        gpr::linalg::AvailableMemory{2048LL * st.node_ranks()});
    for (int exhausted_rank = 0; exhausted_rank < st.nprocs();
         ++exhausted_rank) {
        const gpr::linalg::AvailableMemory available =
            st.myrank() == exhausted_rank ? 0 : 2048LL * st.node_ranks();
        bool refused = false;
        try {
            canonical::requireWorkspaceBudget(st, "limited workspace", 1024,
                                              available);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        check(refused,
              "every rank refuses a workspace when one rank has no memory");
    }
}

void exactSumProperties()
{
    using gpr::linalg::ExactSum;
    ExactSum a;
    a.add(1e30);
    a.add(1.0);
    a.add(-1e30);
    check(a.value() == 1.0, "exact sum keeps a small term between huge ones");
    std::vector<double> values;
    std::uint64_t state = 12345;
    for (int i = 0; i < 4000; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double mantissa =
            static_cast<double>(state >> 11) / static_cast<double>(1ULL << 53) -
            0.5;
        values.push_back(
            std::ldexp(mantissa, static_cast<int>(state % 120) - 60));
    }
    ExactSum forward, backward, split_a, split_b, merged;
    for (double v: values)
        forward.add(v);
    for (auto it = values.rbegin(); it != values.rend(); ++it)
        backward.add(*it);
    for (std::size_t i = 0; i < values.size(); ++i)
        (i % 3 ? split_a : split_b).add(values[i]);
    merged.merge(split_a);
    merged.merge(split_b);
    check(forward.value() == backward.value() &&
              forward.value() == merged.value(),
          "exact sum independent of order and grouping");
    // a * b enters as the rounded product plus its exact residual, so
    // subtracting both leaves exactly zero.
    ExactSum product;
    const double p = 0.1 * 0.1;
    product.addProduct(0.1, 0.1);
    product.add(-p);
    product.add(-std::fma(0.1, 0.1, -p));
    check(product.value() == 0.0, "exact product keeps the residual");
}

}  // namespace

int main(int argc, char** argv)
{
    (void)argc;
    (void)argv;
    // GPR_TRAINING_PRODUCT_LIB=scheme2:... runs the exact kernels.
    if (const char* spec = std::getenv("GPR_TRAINING_PRODUCT_LIB");
        spec && *spec) {
        gpr::linalg::configureTrainingProductLibrary(spec);
        g_exact = gpr::linalg::schemeIIContext();
    }
    DistributedState& st = DistributedState::instance();
    st.initialize();
    g_rank = st.myrank();
    const int np = st.nprocs();
    collectiveMemoryRefusal(st);
    exactSumProperties();
    for (int nb: {13, 16}) {
        for (int nprow = 1; nprow <= np; ++nprow) {
            if (np % nprow != 0) continue;
            st.configure(nb, nprow);
            st.initialize();
            exerciseSubstitutionGroups(st, nb);
            for (int n: {1, 7, 13, 26, 40, 61, 100, 133}) {
                exerciseGrid(st, n, nb);
                exerciseReductions(st, n, nb);
            }
        }
    }
    int failures = g_failures;
    MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (g_rank == 0)
        std::cout << (failures == 0 ? "canonical triangular kernels: ok\n"
                                    : "canonical triangular kernels: FAILED\n");
    return failures == 0 ? 0 : 1;
}
