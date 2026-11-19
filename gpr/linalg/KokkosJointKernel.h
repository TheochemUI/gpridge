// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Kokkos_Core.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace gpr::linalg::kokkos_joint {

using index_type = std::int64_t;

template <class ExecSpace>
struct Views {
    using memory_space = typename ExecSpace::memory_space;
    using matrix = Kokkos::View<double**, Kokkos::LayoutLeft, memory_space>;
    using const_matrix =
        Kokkos::View<const double**, Kokkos::LayoutLeft, memory_space>;
    using vector = Kokkos::View<double*, memory_space>;
    using const_vector = Kokkos::View<const double*, memory_space>;
    using ivector = Kokkos::View<int*, memory_space>;
    using const_ivector = Kokkos::View<const int*, memory_space>;
};

// One set of observation rows (training set, test set, ...).
template <class ExecSpace>
struct JointRows {
    typename Views<ExecSpace>::const_matrix q;         // n x P
    typename Views<ExecSpace>::const_matrix J;         // n x P
    typename Views<ExecSpace>::const_ivector channel;  // n

    // Compact molecular rows share one value and three Cartesian slopes per
    // geometry/pair; observation channels select a signed slope on demand.
    typename Views<ExecSpace>::const_ivector geometry, first, second;
    Kokkos::View<const double***, Kokkos::LayoutLeft,
                 typename Views<ExecSpace>::memory_space>
        spatial;

    KOKKOS_INLINE_FUNCTION double value(index_type row, int pair) const
    {
        return q(geometry.extent(0) ? geometry(row) : row, pair);
    }
    KOKKOS_INLINE_FUNCTION double derivative(index_type row, int pair) const
    {
        if (!geometry.extent(0)) return J(row, pair);
        const int coordinate = channel(row) - 1;
        if (coordinate < 0) return 0.0;
        const int atom = coordinate / 3;
        const double sign = atom == first(pair)    ? 1.0
                            : atom == second(pair) ? -1.0
                                                   : 0.0;
        return sign * spatial(geometry(row), pair, coordinate % 3);
    }
    index_type rows() const
    {
        return static_cast<index_type>(channel.extent(0));
    }
    index_type features() const
    {
        return static_cast<index_type>(q.extent(1));
    }
};

// Kernel hyperparameters in their natural (not log) form.
template <class ExecSpace>
struct JointHyper {
    typename Views<ExecSpace>::const_vector inverse_squared_lengths;  // G
    double magnitude = 1.0;                                           // m > 0
    double energy_constant = 0.0;                                     // c >= 0

    int types() const
    {
        return static_cast<int>(inverse_squared_lengths.extent(0));
    }
};

// Features grouped by length-scale type: features of type g are
// perm(offsets(g)) ... perm(offsets(g+1) - 1), in increasing feature order.
template <class ExecSpace>
struct PairTypeIndex {
    typename Views<ExecSpace>::const_ivector offsets;  // G + 1
    typename Views<ExecSpace>::const_ivector perm;     // <= P
    int n_types = 0;
    index_type n_features = 0;
};

struct ValidationReport {
    index_type nonfinite_features = 0;
    index_type nonfinite_jacobian = 0;
    index_type negative_channels = 0;
    index_type bad_pair_types = 0;
    index_type bad_lengths = 0;
    index_type nonfinite_weights = 0;
    index_type bad_noise = 0;
    index_type nonfinite_noise_derivatives = 0;
    bool bad_scalars = false;

    bool ok() const
    {
        return nonfinite_features == 0 && nonfinite_jacobian == 0 &&
               negative_channels == 0 && bad_pair_types == 0 &&
               bad_lengths == 0 && nonfinite_weights == 0 && bad_noise == 0 &&
               nonfinite_noise_derivatives == 0 && !bad_scalars;
    }
};

namespace detail {

inline void require(bool condition, const char* what)
{
    if (!condition)
        throw std::invalid_argument(std::string("gpr::linalg::kokkos_joint: ") +
                                    what);
}

inline index_type checked_product(index_type a, index_type b)
{
    require(a >= 0 && b >= 0, "negative extent");
    require(b == 0 || a <= std::numeric_limits<index_type>::max() / b,
            "index space overflows int64");
    return a * b;
}

template <class ExecSpace>
void check_rows(const JointRows<ExecSpace>& r)
{
    if (r.geometry.extent(0)) {
        require(r.geometry.extent(0) == r.channel.extent(0) &&
                    r.first.extent(0) == r.q.extent(1) &&
                    r.second.extent(0) == r.q.extent(1) &&
                    r.spatial.extent(0) == r.q.extent(0) &&
                    r.spatial.extent(1) == r.q.extent(1) &&
                    r.spatial.extent(2) == 3,
                "compact descriptor extents do not match");
    } else {
        require(
            r.J.extent(0) == r.q.extent(0) && r.J.extent(1) == r.q.extent(1),
            "J extents must equal q extents");
        require(r.channel.extent(0) == r.q.extent(0),
                "channel extent must equal number of rows");
    }
    require(r.q.extent(1) <=
                static_cast<std::size_t>(std::numeric_limits<int>::max()),
            "feature count exceeds int range");
}

template <class ExecSpace>
void check_index(const PairTypeIndex<ExecSpace>& idx, index_type n_features,
                 int n_types)
{
    require(idx.n_types == n_types &&
                idx.offsets.extent(0) == static_cast<std::size_t>(n_types) + 1,
            "PairTypeIndex type count does not match inverse_squared_lengths");
    require(idx.n_features == n_features &&
                idx.perm.extent(0) == static_cast<std::size_t>(n_features),
            "PairTypeIndex feature count does not match rows");
}

KOKKOS_INLINE_FUNCTION bool finite(double x)
{
    return Kokkos::isfinite(x);
}

struct Sums {
    double t, A, B, C;
};

template <class Rows, class IVector, class Vector>
KOKKOS_INLINE_FUNCTION Sums type_sums(const Rows& left, index_type i,
                                      const Rows& right, index_type j,
                                      const IVector& offsets,
                                      const IVector& perm, const Vector& s,
                                      int g)
{
    Sums r{0.0, 0.0, 0.0, 0.0};
    for (int k = offsets(g); k < offsets(g + 1); ++k) {
        const int p = perm(k);
        const double d = left.value(i, p) - right.value(j, p);
        const double ji = left.derivative(i, p), jj = right.derivative(j, p);
        r.t += d * d;
        r.A += d * ji;
        r.B += d * jj;
        r.C += ji * jj;
    }
    const double sg = s(g);
    r.t *= sg;
    r.A *= sg;
    r.B *= sg;
    r.C *= sg;
    return r;
}

template <class Rows, class IVector, class Vector>
KOKKOS_INLINE_FUNCTION Sums total_sums(const Rows& left, index_type i,
                                       const Rows& right, index_type j,
                                       const IVector& offsets,
                                       const IVector& perm, const Vector& s,
                                       int n_types)
{
    Sums r{0.0, 0.0, 0.0, 0.0};
    for (int g = 0; g < n_types; ++g) {
        const Sums sg = type_sums(left, i, right, j, offsets, perm, s, g);
        r.t += sg.t;
        r.A += sg.A;
        r.B += sg.B;
        r.C += sg.C;
    }
    return r;
}

// Kernel part (without c) of block (ci, cj) from k and the total sums.
KOKKOS_INLINE_FUNCTION double block(bool di, bool dj, double k, const Sums& u)
{
    if (!di && !dj) return k;
    if (di && !dj) return -2.0 * k * u.A;
    if (!di && dj) return 2.0 * k * u.B;
    return k * (2.0 * u.C - 4.0 * u.A * u.B);
}

// Derivative of block() for perturbations (dk, dA, dB, dC) of its inputs.
KOKKOS_INLINE_FUNCTION double block_derivative(bool di, bool dj, double k,
                                               const Sums& u, double dk,
                                               const Sums& du)
{
    if (!di && !dj) return dk;
    if (di && !dj) return -2.0 * (dk * u.A + k * du.A);
    if (!di && dj) return 2.0 * (dk * u.B + k * du.B);
    return dk * (2.0 * u.C - 4.0 * u.A * u.B) +
           k * (2.0 * du.C - 4.0 * (du.A * u.B + u.A * du.B));
}

template <class ExecSpace>
struct BuildIndexFunctor {
    typename Views<ExecSpace>::const_ivector pair_type;
    typename Views<ExecSpace>::ivector offsets;
    typename Views<ExecSpace>::ivector perm;
    int n_types;
    int n_features;

    KOKKOS_INLINE_FUNCTION void operator()(const int) const
    {
        int pos = 0;
        for (int g = 0; g < n_types; ++g) {
            offsets(g) = pos;
            for (int p = 0; p < n_features; ++p)
                if (pair_type(p) == g) perm(pos++) = p;
        }
        offsets(n_types) = pos;
        // Features with an out-of-range type are not indexed; fill the tail
        // with valid indices so perm never holds uninitialized values.
        for (int k = pos; k < n_features; ++k)
            perm(k) = 0;
    }
};

template <class ExecSpace>
struct AssembleFunctor {
    using V = Views<ExecSpace>;
    JointRows<ExecSpace> left, right;
    typename V::const_ivector offsets, perm;
    typename V::const_vector s;
    typename V::const_vector noise;  // empty unless training diagonal
    typename V::matrix K;
    double m, c, eta;
    index_type n1;
    int n_types;
    bool training;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type idx) const
    {
        const index_type i = idx % n1;
        const index_type j = idx / n1;
        const Sums u = total_sums(left, i, right, j, offsets, perm, s, n_types);
        const bool di = left.channel(i) > 0;
        const bool dj = right.channel(j) > 0;
        double v = block(di, dj, m * Kokkos::exp(-u.t), u);
        if (!di && !dj) v += c;
        if (training && i == j) {
            v *= 1.0 + eta;
            if (noise.extent(0) != 0) v += noise(i);
        }
        K(i, j) = v;
    }
};

template <class ExecSpace>
struct DiagonalFunctor {
    using V = Views<ExecSpace>;
    JointRows<ExecSpace> rows;
    typename V::const_ivector offsets, perm;
    typename V::const_vector s;
    typename V::const_vector noise;
    typename V::vector diag;
    double m, c, eta;
    int n_types;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type i) const
    {
        double v;
        if (rows.channel(i) > 0) {
            // d = 0 on the diagonal: t = A = B = 0, k = m, K_ii = 2 m C.
            double C = 0.0;
            for (int g = 0; g < n_types; ++g) {
                double cg = 0.0;
                for (int k = offsets(g); k < offsets(g + 1); ++k) {
                    const double ji = rows.derivative(i, perm(k));
                    cg += ji * ji;
                }
                C += cg * s(g);
            }
            v = 2.0 * m * C;
        } else {
            v = m + c;
        }
        v *= 1.0 + eta;
        if (noise.extent(0) != 0) v += noise(i);
        diag(i) = v;
    }
};

inline constexpr index_type kContractTile = 256;

KOKKOS_INLINE_FUNCTION void compensated_add(double& sum, double& corr,
                                            double term)
{
    const double next = sum + term;
    corr += Kokkos::abs(sum) >= Kokkos::abs(term) ? (sum - next) + term
                                                  : (term - next) + sum;
    sum = next;
}

template <class ExecSpace>
struct ContractTileFunctor {
    using V = Views<ExecSpace>;

    std::size_t value_count;
    JointRows<ExecSpace> rows;
    typename V::const_matrix W;
    typename V::const_ivector offsets, perm;
    typename V::const_vector s;
    typename V::matrix tile_work;
    double m, c, eta;
    index_type n, total;
    int n_types;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type tile) const
    {
        for (std::size_t r = 0; r < 2 * value_count; ++r)
            tile_work(tile, r) = 0.0;
        const index_type begin = tile * kContractTile;
        const index_type end =
            (begin + kContractTile < total) ? (begin + kContractTile) : total;
        for (index_type idx = begin; idx < end; ++idx) {
            const index_type i = idx % n;
            const index_type j = idx / n;
            double w = W(i, j);
            if (i == j) w *= 1.0 + eta;

            const Sums u =
                total_sums(rows, i, rows, j, offsets, perm, s, n_types);
            const double k = m * Kokkos::exp(-u.t);
            const bool di = rows.channel(i) > 0;
            const bool dj = rows.channel(j) > 0;

            compensated_add(tile_work(tile, 0), tile_work(tile, value_count),
                            w * block(di, dj, k, u));
            if (!di && !dj) {
                compensated_add(tile_work(tile, 1),
                                tile_work(tile, value_count + 1), w * c);
            }
            for (int g = 0; g < n_types; ++g) {
                const Sums ug =
                    type_sums(rows, i, rows, j, offsets, perm, s, g);
                const Sums du{-2.0 * ug.t, -2.0 * ug.A, -2.0 * ug.B,
                              -2.0 * ug.C};
                const double dk = 2.0 * ug.t * k;
                const std::size_t slot = static_cast<std::size_t>(2 + g);
                compensated_add(tile_work(tile, slot),
                                tile_work(tile, value_count + slot),
                                w * block_derivative(di, dj, k, u, dk, du));
            }
        }
        for (std::size_t r = 0; r < value_count; ++r)
            tile_work(tile, r) += tile_work(tile, value_count + r);
    }
};

template <class ExecSpace>
struct NoiseContractTileFunctor {
    using V = Views<ExecSpace>;

    std::size_t value_count;
    typename V::const_matrix W, dnoise;
    typename V::matrix tile_work;
    index_type total;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type tile) const
    {
        for (std::size_t r = 0; r < 2 * value_count; ++r)
            tile_work(tile, r) = 0.0;
        const index_type begin = tile * kContractTile;
        const index_type end =
            (begin + kContractTile < total) ? (begin + kContractTile) : total;
        for (index_type i = begin; i < end; ++i) {
            const double w = W(i, i);
            for (std::size_t r = 0; r < value_count; ++r) {
                compensated_add(tile_work(tile, r),
                                tile_work(tile, value_count + r),
                                w * dnoise(i, r));
            }
        }
        for (std::size_t r = 0; r < value_count; ++r)
            tile_work(tile, r) += tile_work(tile, value_count + r);
    }
};

template <class ExecSpace>
struct FoldTileColumnsFunctor {
    using V = Views<ExecSpace>;
    typename V::matrix tile_work;
    typename V::vector out;
    index_type n_tiles;

    KOKKOS_INLINE_FUNCTION void operator()(const std::size_t r) const
    {
        double sum = 0.0, corr = 0.0;
        for (index_type t = 0; t < n_tiles; ++t)
            compensated_add(sum, corr, tile_work(t, r));
        out(r) = sum + corr;
    }
};

struct Counts {
    index_type v[8];
};

}  // namespace detail
}  // namespace gpr::linalg::kokkos_joint

// Sum reduction identity for detail::Counts.
template <>
struct Kokkos::reduction_identity<gpr::linalg::kokkos_joint::detail::Counts> {
    KOKKOS_FORCEINLINE_FUNCTION static gpr::linalg::kokkos_joint::detail::Counts
    sum()
    {
        return gpr::linalg::kokkos_joint::detail::Counts{
            {0, 0, 0, 0, 0, 0, 0, 0}};
    }
};

namespace gpr::linalg::kokkos_joint {
namespace detail {

KOKKOS_INLINE_FUNCTION Counts& operator+=(Counts& a, const Counts& b)
{
    for (int r = 0; r < 8; ++r)
        a.v[r] += b.v[r];
    return a;
}

// Flattened index space over several arrays; one reduction, one fence.
template <class ExecSpace>
struct ValidateFunctor {
    using V = Views<ExecSpace>;
    JointRows<ExecSpace> rows;
    typename V::const_ivector channel, pair_type;
    typename V::const_vector s;
    typename V::const_matrix W;
    typename V::const_vector noise;
    typename V::const_matrix dnoise;
    index_type e_feat, e_chan, e_type, e_len, e_w, e_noise, e_dnoise;
    index_type n;
    int n_types;

    KOKKOS_INLINE_FUNCTION void operator()(index_type idx, Counts& acc) const
    {
        if (idx < e_feat) {
            const index_type i = idx % n, p = idx / n;
            if (rows.geometry.extent(0) &&
                (rows.geometry(i) < 0 ||
                 rows.geometry(i) >= rows.q.extent(0))) {
                ++acc.v[0];
                return;
            }
            if (!finite(rows.value(i, p))) ++acc.v[0];
            if (!finite(rows.derivative(i, p))) ++acc.v[1];
            return;
        }
        idx -= e_feat;
        if (idx < e_chan) {
            if (channel(idx) < 0) ++acc.v[2];
            return;
        }
        idx -= e_chan;
        if (idx < e_type) {
            const int g = pair_type(idx);
            if (g < 0 || g >= n_types) ++acc.v[3];
            return;
        }
        idx -= e_type;
        if (idx < e_len) {
            const double x = s(idx);
            if (!finite(x) || !(x > 0.0)) ++acc.v[4];
            return;
        }
        idx -= e_len;
        if (idx < e_w) {
            if (!finite(W(idx % n, idx / n))) ++acc.v[5];
            return;
        }
        idx -= e_w;
        if (idx < e_noise) {
            const double x = noise(idx);
            if (!finite(x) || x < 0.0) ++acc.v[6];
            return;
        }
        idx -= e_noise;
        if (idx < e_dnoise) {
            if (!finite(dnoise(idx % n, idx / n))) ++acc.v[7];
        }
    }
};

inline bool scalars_ok(double m, double c, double eta)
{
    return Kokkos::isfinite(m) && m > 0.0 && Kokkos::isfinite(c) && c >= 0.0 &&
           Kokkos::isfinite(eta) && eta >= 0.0;
}

template <class ExecSpace>
ValidationReport run_validation(const ExecSpace& exec,
                                ValidateFunctor<ExecSpace> f)
{
    const index_type total = f.e_feat + f.e_chan + f.e_type + f.e_len + f.e_w +
                             f.e_noise + f.e_dnoise;
    Counts c{};
    Kokkos::parallel_reduce(
        "gpr::linalg::kokkos_joint::validate",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>(exec, 0,
                                                                      total),
        f, Kokkos::Sum<Counts, Kokkos::HostSpace>(c));
    exec.fence("gpr::linalg::kokkos_joint::validate");
    ValidationReport r;
    r.nonfinite_features = c.v[0];
    r.nonfinite_jacobian = c.v[1];
    r.negative_channels = c.v[2];
    r.bad_pair_types = c.v[3];
    r.bad_lengths = c.v[4];
    r.nonfinite_weights = c.v[5];
    r.bad_noise = c.v[6];
    r.nonfinite_noise_derivatives = c.v[7];
    return r;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

// Groups features by type on the device (one O(G P) work item; setup cost).
// Features whose type is outside [0, n_types) are excluded and are reported by
// validate_joint_inputs.
template <class ExecSpace>
PairTypeIndex<ExecSpace> build_pair_type_index(
    const ExecSpace& exec,
    const typename Views<ExecSpace>::const_ivector& pair_type, int n_types)
{
    detail::require(n_types >= 0, "negative type count");
    detail::require(pair_type.extent(0) <= static_cast<std::size_t>(
                                               std::numeric_limits<int>::max()),
                    "feature count exceeds int range");
    const int P = static_cast<int>(pair_type.extent(0));
    typename Views<ExecSpace>::ivector offsets(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "gpr::linalg::kokkos_joint::offsets"),
        static_cast<std::size_t>(n_types) + 1);
    typename Views<ExecSpace>::ivector perm(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "gpr::linalg::kokkos_joint::perm"),
        P);
    Kokkos::parallel_for("gpr::linalg::kokkos_joint::build_pair_type_index",
                         Kokkos::RangePolicy<ExecSpace>(exec, 0, 1),
                         detail::BuildIndexFunctor<ExecSpace>{
                             pair_type, offsets, perm, n_types, P});
    return PairTypeIndex<ExecSpace>{offsets, perm, n_types, P};
}

// ---------------------------------------------------------------------------
// Validation boundary (the only functions that synchronize; they fence `exec`)
// ---------------------------------------------------------------------------

template <class ExecSpace>
ValidationReport validate_joint_inputs(
    const ExecSpace& exec, const JointRows<ExecSpace>& rows,
    const typename Views<ExecSpace>::const_ivector& pair_type,
    const JointHyper<ExecSpace>& hyper)
{
    detail::check_rows(rows);
    detail::require(pair_type.extent(0) == rows.q.extent(1),
                    "pair_type extent must equal feature count");
    detail::ValidateFunctor<ExecSpace> f{};
    f.rows = rows;
    f.channel = rows.channel;
    f.pair_type = pair_type;
    f.s = hyper.inverse_squared_lengths;
    f.n = rows.rows();
    f.n_types = hyper.types();
    f.e_feat = detail::checked_product(rows.rows(), rows.features());
    f.e_chan = rows.rows();
    f.e_type = rows.features();
    f.e_len = hyper.types();
    ValidationReport r = detail::run_validation(exec, f);
    r.bad_scalars =
        !detail::scalars_ok(hyper.magnitude, hyper.energy_constant, 0.0);
    return r;
}

// Validates W (n x n), eta, optional noise (n or empty) and optional noise
// derivatives (n x R or empty).
template <class ExecSpace>
ValidationReport validate_contraction_inputs(
    const ExecSpace& exec, const typename Views<ExecSpace>::const_matrix& W,
    double eta, const typename Views<ExecSpace>::const_vector& noise,
    const typename Views<ExecSpace>::const_matrix& dnoise)
{
    const index_type n = static_cast<index_type>(W.extent(0));
    detail::require(W.extent(1) == W.extent(0), "W must be square");
    detail::require(noise.extent(0) == 0 || noise.extent(0) == W.extent(0),
                    "noise extent must be 0 or n");
    detail::require(dnoise.extent(0) == 0 || dnoise.extent(0) == W.extent(0),
                    "noise derivative rows must be 0 or n");
    detail::ValidateFunctor<ExecSpace> f{};
    f.W = W;
    f.noise = noise;
    f.dnoise = dnoise;
    f.n = n;
    f.e_w = detail::checked_product(n, n);
    f.e_noise = static_cast<index_type>(noise.extent(0));
    f.e_dnoise = dnoise.extent(0) == 0
                     ? 0
                     : detail::checked_product(
                           n, static_cast<index_type>(dnoise.extent(1)));
    ValidationReport r = detail::run_validation(exec, f);
    r.bad_scalars = !detail::scalars_ok(1.0, 0.0, eta);
    return r;
}

// ---------------------------------------------------------------------------
// Assembly (asynchronous on `exec`)
// ---------------------------------------------------------------------------

// K(i,j) = covariance between rows1 row i and rows2 row j; K is n1 x n2.
template <class ExecSpace>
void assemble_rectangular(const ExecSpace& exec,
                          const JointRows<ExecSpace>& rows1,
                          const JointRows<ExecSpace>& rows2,
                          const PairTypeIndex<ExecSpace>& index,
                          const JointHyper<ExecSpace>& hyper,
                          const typename Views<ExecSpace>::matrix& K)
{
    detail::check_rows(rows1);
    detail::check_rows(rows2);
    detail::require(rows1.features() == rows2.features(),
                    "row sets must have the same feature count");
    detail::check_index(index, rows1.features(), hyper.types());
    detail::require(K.extent(0) == rows1.rows() && K.extent(1) == rows2.rows(),
                    "K must be n1 x n2");
    const index_type total =
        detail::checked_product(rows1.rows(), rows2.rows());
    if (total == 0) return;
    detail::AssembleFunctor<ExecSpace> f{rows1,
                                         rows2,
                                         index.offsets,
                                         index.perm,
                                         hyper.inverse_squared_lengths,
                                         {},
                                         K,
                                         hyper.magnitude,
                                         hyper.energy_constant,
                                         0.0,
                                         rows1.rows(),
                                         hyper.types(),
                                         false};
    Kokkos::parallel_for(
        "gpr::linalg::kokkos_joint::assemble_rectangular",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>(exec, 0,
                                                                      total),
        f);
}

// K_train = K(X,X) + diag(eta K_ii + noise_i); noise may be empty.
template <class ExecSpace>
void assemble_training(const ExecSpace& exec, const JointRows<ExecSpace>& rows,
                       const PairTypeIndex<ExecSpace>& index,
                       const JointHyper<ExecSpace>& hyper, double eta,
                       const typename Views<ExecSpace>::const_vector& noise,
                       const typename Views<ExecSpace>::matrix& K)
{
    detail::check_rows(rows);
    detail::check_index(index, rows.features(), hyper.types());
    detail::require(K.extent(0) == rows.rows() && K.extent(1) == rows.rows(),
                    "K must be n x n");
    detail::require(noise.extent(0) == 0 || noise.extent(0) == rows.rows(),
                    "noise extent must be 0 or n");
    const index_type total = detail::checked_product(rows.rows(), rows.rows());
    if (total == 0) return;
    detail::AssembleFunctor<ExecSpace> f{rows,
                                         rows,
                                         index.offsets,
                                         index.perm,
                                         hyper.inverse_squared_lengths,
                                         noise,
                                         K,
                                         hyper.magnitude,
                                         hyper.energy_constant,
                                         eta,
                                         rows.rows(),
                                         hyper.types(),
                                         true};
    Kokkos::parallel_for(
        "gpr::linalg::kokkos_joint::assemble_training",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>(exec, 0,
                                                                      total),
        f);
}

// diag(i) = (1 + eta) K_ii + noise_i (pass eta = 0 and empty noise for the
// prior variance). O(n P), no n x n storage.
template <class ExecSpace>
void assemble_diagonal(const ExecSpace& exec, const JointRows<ExecSpace>& rows,
                       const PairTypeIndex<ExecSpace>& index,
                       const JointHyper<ExecSpace>& hyper, double eta,
                       const typename Views<ExecSpace>::const_vector& noise,
                       const typename Views<ExecSpace>::vector& diag)
{
    detail::check_rows(rows);
    detail::check_index(index, rows.features(), hyper.types());
    detail::require(diag.extent(0) == rows.rows(), "diag must have n entries");
    detail::require(noise.extent(0) == 0 || noise.extent(0) == rows.rows(),
                    "noise extent must be 0 or n");
    if (rows.rows() == 0) return;
    detail::DiagonalFunctor<ExecSpace> f{
        rows,  index.offsets, index.perm,      hyper.inverse_squared_lengths,
        noise, diag,          hyper.magnitude, hyper.energy_constant,
        eta,   hyper.types()};
    Kokkos::parallel_for(
        "gpr::linalg::kokkos_joint::assemble_diagonal",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>(
            exec, 0, rows.rows()),
        f);
}

// ---------------------------------------------------------------------------
// Weighted derivative contractions (asynchronous on `exec`, no atomics)
// ---------------------------------------------------------------------------

// out(r) = sum_ij W(i,j) dK_train(i,j)/dtheta_r for
// theta = (log m, log c, log l_0, ..., log l_{G-1}); out has 2 + G entries.
// The relative nugget contributes eta dK_ii/dtheta_r on the diagonal; the
// independent noise is excluded (see contract_noise_derivatives).
// The negative log likelihood uses W = (K^{-1} - alpha alpha^T) / 2.
template <class ExecSpace>
void contract_kernel_derivatives(
    const ExecSpace& exec, const JointRows<ExecSpace>& rows,
    const PairTypeIndex<ExecSpace>& index, const JointHyper<ExecSpace>& hyper,
    double eta, const typename Views<ExecSpace>::const_matrix& W,
    const typename Views<ExecSpace>::vector& out)
{
    detail::check_rows(rows);
    detail::check_index(index, rows.features(), hyper.types());
    detail::require(W.extent(0) == rows.rows() && W.extent(1) == rows.rows(),
                    "W must be n x n");
    const std::size_t count = 2 + static_cast<std::size_t>(hyper.types());
    detail::require(out.extent(0) == count, "out must have 2 + G entries");
    const index_type total = detail::checked_product(rows.rows(), rows.rows());
    if (total == 0) {
        Kokkos::deep_copy(exec, out, 0.0);
        return;
    }
    const index_type n_tiles =
        (total + detail::kContractTile - 1) / detail::kContractTile;
    typename Views<ExecSpace>::matrix tile_work(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "gpr::linalg::kokkos_joint::contract_tiles"),
        static_cast<std::size_t>(n_tiles), 2 * count);
    detail::ContractTileFunctor<ExecSpace> f{count,
                                             rows,
                                             W,
                                             index.offsets,
                                             index.perm,
                                             hyper.inverse_squared_lengths,
                                             tile_work,
                                             hyper.magnitude,
                                             hyper.energy_constant,
                                             eta,
                                             rows.rows(),
                                             total,
                                             hyper.types()};
    Kokkos::parallel_for(
        "gpr::linalg::kokkos_joint::contract_kernel_derivatives_tiles",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>(exec, 0,
                                                                      n_tiles),
        f);
    Kokkos::parallel_for(
        "gpr::linalg::kokkos_joint::contract_kernel_derivatives_fold",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, count),
        detail::FoldTileColumnsFunctor<ExecSpace>{tile_work, out, n_tiles});
}

// out(r) = sum_i W(i,i) dnoise(i,r): the independent diagonal noise gradient.
template <class ExecSpace>
void contract_noise_derivatives(
    const ExecSpace& exec, const typename Views<ExecSpace>::const_matrix& W,
    const typename Views<ExecSpace>::const_matrix& dnoise,
    const typename Views<ExecSpace>::vector& out)
{
    detail::require(W.extent(0) == W.extent(1), "W must be square");
    detail::require(dnoise.extent(0) == W.extent(0), "dnoise must have n rows");
    detail::require(out.extent(0) == dnoise.extent(1),
                    "out must have R entries");
    const std::size_t count = out.extent(0);
    if (count == 0) return;
    const index_type total = static_cast<index_type>(W.extent(0));
    if (total == 0) {
        Kokkos::deep_copy(exec, out, 0.0);
        return;
    }
    const index_type n_tiles =
        (total + detail::kContractTile - 1) / detail::kContractTile;
    typename Views<ExecSpace>::matrix tile_work(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "gpr::linalg::kokkos_joint::noise_tiles"),
        static_cast<std::size_t>(n_tiles), 2 * count);
    detail::NoiseContractTileFunctor<ExecSpace> f{count, W, dnoise, tile_work,
                                                  total};
    Kokkos::parallel_for(
        "gpr::linalg::kokkos_joint::contract_noise_derivatives_tiles",
        Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>(exec, 0,
                                                                      n_tiles),
        f);
    Kokkos::parallel_for(
        "gpr::linalg::kokkos_joint::contract_noise_derivatives_fold",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, count),
        detail::FoldTileColumnsFunctor<ExecSpace>{tile_work, out, n_tiles});
}

}  // namespace gpr::linalg::kokkos_joint
