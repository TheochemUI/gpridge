// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Kokkos_Core.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "KokkosAuditedCopy.h"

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
    // Squared feature distance per (left geometry, right geometry, type).
    using table = Kokkos::View<double***, Kokkos::LayoutLeft, memory_space>;
    using const_table =
        Kokkos::View<const double***, Kokkos::LayoutLeft, memory_space>;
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

    // Pair topology of compact molecular rows. A Cartesian slope is nonzero
    // only for the pairs of its own atom, so an entry need not visit every
    // pair. atom_pairs lists the pairs of each moving atom between
    // atom_offsets(a) and atom_offsets(a + 1), ordered by pair type and then
    // by pair; shared_pair is the pair of two moving atoms, or -1;
    // pair_types is the type of a pair. In that order the indexed sums add
    // their terms as the sums over all pairs do; any other order gives the
    // same sums with different rounding. Empty views select the sums over
    // all pairs.
    typename Views<ExecSpace>::const_ivector atom_offsets, atom_pairs,
        shared_pair, pair_types;

    KOKKOS_INLINE_FUNCTION bool indexed() const
    {
        return atom_offsets.extent(0) != 0;
    }
    KOKKOS_INLINE_FUNCTION int atoms() const
    {
        return static_cast<int>(atom_offsets.extent(0)) - 1;
    }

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

// The same sums for rows that carry a pair topology. Every omitted term of
// type_sums is a product with a zero slope, and the kept terms are added in
// the same order, so the two functions return the same bits.
// `total_t(a, b)` is the squared feature distance of left geometry a and
// right geometry b, `total_a(i, b)` the A sum of left row i against right
// geometry b and `total_b(j, a)` the B sum of right row j against left
// geometry a, each already summed over the pair types with their inverse
// squared lengths (total_table). An entry reads the three and adds the C
// terms of the pairs its two coordinates share, so its cost does not grow
// with the number of pairs or of pair types.
template <class Rows, class Vector, class Matrix>
KOKKOS_INLINE_FUNCTION Sums indexed_total_sums(const Rows& left, index_type i,
                                               const Rows& right, index_type j,
                                               const Vector& s,
                                               const Matrix& total_t,
                                               const Matrix& total_a,
                                               const Matrix& total_b)
{
    const int ci = left.channel(i) - 1, cj = right.channel(j) - 1;
    Sums r{total_t(left.geometry(i), right.geometry(j)),
           ci >= 0 ? total_a(i, right.geometry(j)) : 0.0,
           cj >= 0 ? total_b(j, left.geometry(i)) : 0.0, 0.0};
    if (ci >= 0 && cj >= 0) {
        const int a = ci / 3, b = cj / 3;
        if (a == b) {
            // One partial sum per run of a pair type, scaled as it closes.
            int current = -1;
            double part = 0.0;
            for (int k = left.atom_offsets(a); k < left.atom_offsets(a + 1);
                 ++k) {
                const int p = left.atom_pairs(k);
                const int g = left.pair_types(p);
                if (g != current) {
                    if (current >= 0) r.C += part * s(current);
                    current = g;
                    part = 0.0;
                }
                part += left.derivative(i, p) * right.derivative(j, p);
            }
            if (current >= 0) r.C += part * s(current);
        } else {
            // Two different atoms share at most one pair.
            const int p =
                left.shared_pair(static_cast<index_type>(a) * left.atoms() + b);
            if (p >= 0)
                r.C = left.derivative(i, p) * right.derivative(j, p) *
                      s(left.pair_types(p));
        }
    }
    return r;
}

// The group of a pair type: the type itself unless a map is given. A map
// sends the types that share one length scale to one group, and a table
// indexed by group holds the sum of the tables of its types.
template <class IVector>
KOKKOS_INLINE_FUNCTION int group_of(const IVector& type_group, int g)
{
    return type_group.extent(0) != 0 ? type_group(g) : g;
}

// table(a, b, group) = sum over the pairs of the group's types, type by
// type and in ascending pair order, of the squared feature difference of
// left geometry a and right geometry b.
template <class ExecSpace>
struct DistanceTableFunctor {
    using V = Views<ExecSpace>;
    typename V::const_matrix left, right;
    typename V::const_ivector offsets, perm, type_group;
    typename V::table table;
    index_type n_left;
    int n_types;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type idx) const
    {
        const index_type a = idx % n_left;
        const index_type b = idx / n_left;
        for (std::size_t g = 0; g < table.extent(2); ++g)
            table(a, b, g) = 0.0;
        for (int g = 0; g < n_types; ++g) {
            double t = 0.0;
            for (int k = offsets(g); k < offsets(g + 1); ++k) {
                const int p = perm(k);
                const double d = left(a, p) - right(b, p);
                t += d * d;
            }
            table(a, b, group_of(type_group, g)) += t;
        }
    }
};

// table(i, b, g) = sum over the pairs of row i's atom that have type g, in
// ascending pair order, of (difference of the feature between the row's
// geometry and geometry b of the other row set) times the row's slope. With
// `row_is_left` the difference is row minus other, the A sum of type_sums;
// without it other minus row, the B sum. Energy rows have no slope.
template <class ExecSpace>
struct SlopeTableFunctor {
    using V = Views<ExecSpace>;
    JointRows<ExecSpace> rows;
    typename V::const_matrix other;
    typename V::const_ivector type_group;
    typename V::table table;
    index_type n_rows;
    bool row_is_left;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type idx) const
    {
        const index_type i = idx % n_rows;
        const index_type b = idx / n_rows;
        const int c = rows.channel(i) - 1;
        for (std::size_t g = 0; g < table.extent(2); ++g)
            table(i, b, g) = 0.0;
        if (c < 0) return;
        const int atom = c / 3;
        // One partial sum per run of a pair type, stored as it closes.
        int current = -1;
        double sum = 0.0;
        for (int k = rows.atom_offsets(atom); k < rows.atom_offsets(atom + 1);
             ++k) {
            const int p = rows.atom_pairs(k);
            const int g = rows.pair_types(p);
            if (g != current) {
                if (current >= 0)
                    table(i, b, group_of(type_group, current)) += sum;
                current = g;
                sum = 0.0;
            }
            const double d = row_is_left ? rows.value(i, p) - other(b, p)
                                         : other(b, p) - rows.value(i, p);
            sum += d * rows.derivative(i, p);
        }
        if (current >= 0) table(i, b, group_of(type_group, current)) += sum;
    }
};

// total(a, b) = sum over the pair types g, ascending, of s(g) times the
// squared feature difference of left geometry a and right geometry b over
// the pairs of type g: the per-type distance table summed, without the
// table.
template <class ExecSpace>
struct TotalDistanceFunctor {
    using V = Views<ExecSpace>;
    typename V::const_matrix left, right;
    typename V::const_ivector offsets, perm;
    typename V::const_vector s;
    typename V::matrix total;
    index_type n_left;
    int n_types;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type idx) const
    {
        const index_type a = idx % n_left;
        const index_type b = idx / n_left;
        double sum = 0.0;
        for (int g = 0; g < n_types; ++g) {
            double t = 0.0;
            for (int k = offsets(g); k < offsets(g + 1); ++k) {
                const int p = perm(k);
                const double d = left(a, p) - right(b, p);
                t += d * d;
            }
            sum += t * s(g);
        }
        total(a, b) = sum;
    }
};

// total(i, b) = the slope sums of row i against geometry b summed over the
// pair types with their inverse squared lengths: one partial sum per run of
// a pair type in the atom's adjacency, scaled as it closes.
template <class ExecSpace>
struct TotalSlopeFunctor {
    using V = Views<ExecSpace>;
    JointRows<ExecSpace> rows;
    typename V::const_matrix other;
    typename V::const_vector s;
    typename V::matrix total;
    index_type n_rows;
    bool row_is_left;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type idx) const
    {
        const index_type i = idx % n_rows;
        const index_type b = idx / n_rows;
        const int c = rows.channel(i) - 1;
        double sum = 0.0;
        if (c >= 0) {
            const int atom = c / 3;
            int current = -1;
            double part = 0.0;
            for (int k = rows.atom_offsets(atom);
                 k < rows.atom_offsets(atom + 1); ++k) {
                const int p = rows.atom_pairs(k);
                const int g = rows.pair_types(p);
                if (g != current) {
                    if (current >= 0) sum += part * s(current);
                    current = g;
                    part = 0.0;
                }
                const double d = row_is_left ? rows.value(i, p) - other(b, p)
                                             : other(b, p) - rows.value(i, p);
                part += d * rows.derivative(i, p);
            }
            if (current >= 0) sum += part * s(current);
        }
        total(i, b) = sum;
    }
};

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
    // Empty unless the rows are indexed.
    typename V::const_matrix total_t, total_a, total_b;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type idx) const
    {
        const index_type i = idx % n1;
        const index_type j = idx / n1;
        const Sums u =
            total_t.extent(0) != 0
                ? indexed_total_sums(left, i, right, j, s, total_t, total_a,
                                     total_b)
                : total_sums(left, i, right, j, offsets, perm, s, n_types);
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
            const int atom = (rows.channel(i) - 1) / 3;
            if (rows.indexed()) {
                // Only the pairs of this coordinate's atom have a slope:
                // one partial sum per run of a pair type.
                int current = -1;
                double cg = 0.0;
                for (int k = rows.atom_offsets(atom);
                     k < rows.atom_offsets(atom + 1); ++k) {
                    const int p = rows.atom_pairs(k);
                    const int g = rows.pair_types(p);
                    if (g != current) {
                        if (current >= 0) C += cg * s(current);
                        current = g;
                        cg = 0.0;
                    }
                    const double ji = rows.derivative(i, p);
                    cg += ji * ji;
                }
                if (current >= 0) C += cg * s(current);
            } else {
                for (int g = 0; g < n_types; ++g) {
                    double cg = 0.0;
                    for (int k = offsets(g); k < offsets(g + 1); ++k) {
                        const double ji = rows.derivative(i, perm(k));
                        cg += ji * ji;
                    }
                    C += cg * s(g);
                }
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

// Tiled reduction over rows without a pair topology: value r is
// sum_ij W(i,j) dK_train(i,j)/dtheta_r. Each tile sums a fixed range of
// entries in index order and the tiles are folded in tile order, so the
// result does not depend on the thread count.
// Pair types whose length derivatives one contraction pass reduces.
inline constexpr int contract_types_per_pass = 30;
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
    // One pass reduces the magnitude and constant derivatives (`head`) and
    // the length derivatives of pair types [g_begin, g_end).
    bool head;
    int g_begin, g_end;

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

            const std::size_t first = head ? 2 : 0;
            if (head) {
                compensated_add(tile_work(tile, 0),
                                tile_work(tile, value_count),
                                w * block(di, dj, k, u));
                if (!di && !dj) {
                    compensated_add(tile_work(tile, 1),
                                    tile_work(tile, value_count + 1), w * c);
                }
            }
            for (int g = g_begin; g < g_end; ++g) {
                const Sums ug =
                    type_sums(rows, i, rows, j, offsets, perm, s, g);
                const Sums du{-2.0 * ug.t, -2.0 * ug.A, -2.0 * ug.B,
                              -2.0 * ug.C};
                const double dk = 2.0 * ug.t * k;
                const std::size_t slot =
                    first + static_cast<std::size_t>(g - g_begin);
                compensated_add(tile_work(tile, slot),
                                tile_work(tile, value_count + slot),
                                w * block_derivative(di, dj, k, u, dk, du));
            }
        }
        for (std::size_t r = 0; r < value_count; ++r)
            tile_work(tile, r) += tile_work(tile, value_count + r);
    }
};

// Contraction over rows with a pair topology.
//
// The derivative of an entry with respect to the log length of pair type g
// is linear in the four sums of that type,
//   alpha t_g + beta A_g + gamma B_g + delta C_g,
// with coefficients that depend on the entry alone:
//   energy, energy:  alpha = 2k
//   slope, energy:   alpha = -4k A,              beta = 4k
//   energy, slope:   alpha = 4k B,               gamma = -4k
//   slope, slope:    alpha = 2k (2C - 4AB),      beta = 8k B,
//                    gamma = 8k A,               delta = -4k
// t_g depends on the two geometries, A_g on the row and the other geometry,
// B_g on the column and the other geometry, and C_g on the pairs the two
// coordinates share. So the weighted coefficients are summed once over the
// entries into tables of those shapes, and each type is then a product of
// the tables with the per-type sums. No entry loops over the types.

// row_index(b, c) is the row of geometry b and channel c, or -1.
template <class ExecSpace>
struct RowIndexFunctor {
    typename Views<ExecSpace>::const_ivector geometry, channel;
    Kokkos::View<index_type**, Kokkos::LayoutLeft,
                 typename Views<ExecSpace>::memory_space>
        row_index;
    KOKKOS_INLINE_FUNCTION void operator()(const index_type i) const
    {
        row_index(geometry(i), channel(i)) = i;
    }
};

// The parts every contraction functor reads.
template <class ExecSpace>
struct ContractInputs {
    using V = Views<ExecSpace>;
    JointRows<ExecSpace> rows;
    typename V::const_matrix W;
    typename V::const_vector s;
    typename V::const_matrix total_t, total_a, total_b;
    Kokkos::View<const index_type**, Kokkos::LayoutLeft,
                 typename V::memory_space>
        row_index;
    double m, c, eta;
    index_type n;

    KOKKOS_INLINE_FUNCTION double weight(index_type i, index_type j) const
    {
        return i == j ? W(i, j) * (1.0 + eta) : W(i, j);
    }
    KOKKOS_INLINE_FUNCTION Sums sums(index_type i, index_type j) const
    {
        return indexed_total_sums(rows, i, rows, j, s, total_t, total_a,
                                  total_b);
    }
};

// Row i against geometry b: sums over the rows j of that geometry of
// w alpha, w beta and of the magnitude and constant derivatives.
template <class ExecSpace>
struct ContractRowFunctor {
    using V = Views<ExecSpace>;
    ContractInputs<ExecSpace> in;
    typename V::matrix sum_alpha, sum_beta, magnitude, constant;  // n x G

    KOKKOS_INLINE_FUNCTION void operator()(const index_type idx) const
    {
        const index_type i = idx % in.n;
        const index_type b = idx / in.n;
        const bool di = in.rows.channel(i) > 0;
        double alpha = 0.0, beta = 0.0, m0 = 0.0, c0 = 0.0;
        for (std::size_t ch = 0; ch < in.row_index.extent(1); ++ch) {
            const index_type j = in.row_index(b, ch);
            if (j < 0) continue;
            const double w = in.weight(i, j);
            const Sums u = in.sums(i, j);
            const double k = in.m * Kokkos::exp(-u.t);
            const bool dj = ch > 0;
            m0 += w * block(di, dj, k, u);
            if (!di && !dj) {
                c0 += w * in.c;
                alpha += w * (2.0 * k);
            } else if (di && !dj) {
                alpha += w * (-4.0 * k * u.A);
                beta += w * (4.0 * k);
            } else if (!di && dj) {
                alpha += w * (4.0 * k * u.B);
            } else {
                alpha += w * (2.0 * k * (2.0 * u.C - 4.0 * u.A * u.B));
                beta += w * (8.0 * k * u.B);
            }
        }
        sum_alpha(i, b) = alpha;
        sum_beta(i, b) = beta;
        magnitude(i, b) = m0;
        constant(i, b) = c0;
    }
};

// Column j against geometry a: the sum over the rows i of that geometry of
// w gamma.
template <class ExecSpace>
struct ContractColumnFunctor {
    using V = Views<ExecSpace>;
    ContractInputs<ExecSpace> in;
    typename V::matrix sum_gamma;  // n x G

    KOKKOS_INLINE_FUNCTION void operator()(const index_type idx) const
    {
        const index_type j = idx % in.n;
        const index_type a = idx / in.n;
        double gamma = 0.0;
        if (in.rows.channel(j) > 0) {
            for (std::size_t ch = 0; ch < in.row_index.extent(1); ++ch) {
                const index_type i = in.row_index(a, ch);
                if (i < 0) continue;
                const Sums u = in.sums(i, j);
                const double k = in.m * Kokkos::exp(-u.t);
                gamma += in.weight(i, j) * (ch > 0 ? 8.0 * k * u.A : -4.0 * k);
            }
        }
        sum_gamma(j, a) = gamma;
    }
};

// Slope row i against moving atom y: sums of w delta slope slope over the
// coordinates of y in every geometry. For y the row's own atom the sums are
// kept per pair of that atom (own_pair), otherwise the two atoms share one
// pair (other_atom).
template <class ExecSpace>
struct ContractPairFunctor {
    using V = Views<ExecSpace>;
    ContractInputs<ExecSpace> in;
    typename V::matrix own_pair, other_atom;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type idx) const
    {
        const index_type i = idx % in.n;
        const int y = static_cast<int>(idx / in.n);
        const int ci = in.rows.channel(i) - 1;
        if (ci < 0) {
            other_atom(i, y) = 0.0;
            return;
        }
        const int x = ci / 3;
        const int begin = in.rows.atom_offsets(x);
        const int end = in.rows.atom_offsets(x + 1);
        const int shared =
            x == y ? -1
                   : in.rows.shared_pair(
                         static_cast<index_type>(x) * in.rows.atoms() + y);
        if (x == y)
            for (int q = begin; q < end; ++q)
                own_pair(i, q - begin) = 0.0;
        double other = 0.0;
        if (x == y || shared >= 0) {
            for (std::size_t b = 0; b < in.row_index.extent(0); ++b)
                for (int d = 1; d <= 3; ++d) {
                    const index_type j = in.row_index(b, 3 * y + d);
                    if (j < 0) continue;
                    const Sums u = in.sums(i, j);
                    const double wd =
                        in.weight(i, j) * (-4.0 * in.m * Kokkos::exp(-u.t));
                    if (x == y) {
                        for (int q = begin; q < end; ++q) {
                            const int p = in.rows.atom_pairs(q);
                            own_pair(i, q - begin) += wd *
                                                      in.rows.derivative(i, p) *
                                                      in.rows.derivative(j, p);
                        }
                    } else {
                        other += wd * in.rows.derivative(i, shared) *
                                 in.rows.derivative(j, shared);
                    }
                }
        }
        other_atom(i, y) = other;
    }
};

// by_geometry(a, b) = sum of sum_alpha(i, b) over the rows i of geometry a.
template <class ExecSpace>
struct ContractGeometryFunctor {
    using V = Views<ExecSpace>;
    typename V::const_ivector geometry;
    typename V::const_matrix sum_alpha;
    typename V::matrix by_geometry;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type b) const
    {
        for (std::size_t a = 0; a < by_geometry.extent(0); ++a)
            by_geometry(a, b) = 0.0;
        for (std::size_t i = 0; i < sum_alpha.extent(0); ++i)
            by_geometry(geometry(i), b) += sum_alpha(i, b);
    }
};

// by_row(i, g): the part of out(2 + g) that belongs to slope row i, its
// beta and gamma sums against the slope sums of type g and its pair sums
// for the pairs of that type.
template <class ExecSpace>
struct ContractRowTypeFunctor {
    using V = Views<ExecSpace>;
    JointRows<ExecSpace> rows;
    typename V::const_table slope_left, slope_right;
    typename V::const_matrix sum_beta, sum_gamma, own_pair, other_atom;
    typename V::const_ivector type_group;
    typename V::matrix by_row;
    index_type n;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type idx) const
    {
        const index_type i = idx % n;
        const int g = static_cast<int>(idx / n);
        double sum = 0.0;
        const int ci = rows.channel(i) - 1;
        if (ci >= 0) {
            for (std::size_t b = 0; b < sum_beta.extent(1); ++b)
                sum += sum_beta(i, b) * slope_left(i, b, g) +
                       sum_gamma(i, b) * slope_right(i, b, g);
            const int atom = ci / 3;
            const int moving = static_cast<int>(other_atom.extent(1));
            const int begin = rows.atom_offsets(atom);
            for (int q = begin; q < rows.atom_offsets(atom + 1); ++q) {
                const int p = rows.atom_pairs(q);
                if (group_of(type_group, rows.pair_types(p)) != g) continue;
                sum += own_pair(i, q - begin);
                const int other =
                    rows.first(p) == atom ? rows.second(p) : rows.first(p);
                if (other < moving) sum += other_atom(i, other);
            }
        }
        by_row(i, g) = sum;
    }
};

// out(2 + g): the geometry table against the distances of pair type g, and
// the row parts.
template <class ExecSpace>
struct ContractTypeFunctor {
    using V = Views<ExecSpace>;
    typename V::const_vector s;
    typename V::const_table distance;
    typename V::const_matrix by_geometry, by_row;
    // A type of each group, whose inverse squared length is the group's.
    typename V::const_ivector group_type;
    typename V::vector out;

    KOKKOS_INLINE_FUNCTION void operator()(const int g) const
    {
        double sum = 0.0;
        const std::size_t geometries = by_geometry.extent(0);
        for (std::size_t b = 0; b < geometries; ++b)
            for (std::size_t a = 0; a < geometries; ++a)
                sum += by_geometry(a, b) * distance(a, b, g);
        for (std::size_t i = 0; i < by_row.extent(0); ++i)
            sum += by_row(i, g);
        out(2 + g) = s(group_of(group_type, g)) * sum;
    }
};

// out(0), out(1): the magnitude and constant derivatives summed over the
// rows and geometries.
template <class ExecSpace>
struct ContractHeadTileFunctor {
    using V = Views<ExecSpace>;
    typename V::const_matrix magnitude, constant;
    typename V::matrix tile_work;
    index_type n, total;

    KOKKOS_INLINE_FUNCTION void operator()(const index_type tile) const
    {
        for (std::size_t r = 0; r < 4; ++r)
            tile_work(tile, r) = 0.0;
        const index_type begin = tile * kContractTile;
        const index_type end =
            (begin + kContractTile < total) ? (begin + kContractTile) : total;
        for (index_type idx = begin; idx < end; ++idx) {
            compensated_add(tile_work(tile, 0), tile_work(tile, 2),
                            magnitude(idx % n, idx / n));
            compensated_add(tile_work(tile, 1), tile_work(tile, 3),
                            constant(idx % n, idx / n));
        }
        tile_work(tile, 0) += tile_work(tile, 2);
        tile_work(tile, 1) += tile_work(tile, 3);
    }
};

// The largest number of pairs of one atom.
template <class ExecSpace>
struct DegreeFunctor {
    typename Views<ExecSpace>::const_ivector offsets;
    KOKKOS_INLINE_FUNCTION void operator()(const int a, int& largest) const
    {
        const int degree = offsets(a + 1) - offsets(a);
        if (degree > largest) largest = degree;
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

namespace Kokkos {

// Sum reduction identity for detail::Counts.
template <>
struct reduction_identity<gpr::linalg::kokkos_joint::detail::Counts> {
    KOKKOS_FORCEINLINE_FUNCTION static gpr::linalg::kokkos_joint::detail::Counts
    sum()
    {
        return gpr::linalg::kokkos_joint::detail::Counts{
            {0, 0, 0, 0, 0, 0, 0, 0}};
    }
};

}  // namespace Kokkos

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
            const int ch = channel(idx);
            // Indexed rows use channel as 1 + 3*atom + component.
            if (ch < 0 || (rows.indexed() &&
                           static_cast<index_type>(ch) >
                               static_cast<index_type>(3) * rows.atoms())) {
                ++acc.v[2];
            }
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
// Pair topology (asynchronous on `exec`)
// ---------------------------------------------------------------------------

// The squared feature distance of every pair of geometries, per pair type,
// for two row sets that carry a pair topology; an empty table otherwise,
// which selects the sums over all pairs. One pass of G1 G2 P terms replaces
// that sum in each of the n1 n2 matrix entries.
template <class ExecSpace>
typename Views<ExecSpace>::const_table distance_table(
    const ExecSpace& exec, const JointRows<ExecSpace>& rows1,
    const JointRows<ExecSpace>& rows2, const PairTypeIndex<ExecSpace>& index,
    const typename Views<ExecSpace>::const_ivector& type_group = {},
    int n_groups = 0)
{
    using V = Views<ExecSpace>;
    if (!rows1.indexed() || !rows2.indexed() || index.n_types == 0 ||
        rows1.geometry.extent(0) == 0 || rows2.geometry.extent(0) == 0)
        return typename V::const_table();
    detail::require(rows1.atoms() == rows2.atoms() &&
                        rows1.pair_types.extent(0) == rows1.q.extent(1) &&
                        rows1.shared_pair.extent(0) ==
                            static_cast<std::size_t>(rows1.atoms()) *
                                static_cast<std::size_t>(rows1.atoms()),
                    "pair topology does not match the rows");
    const index_type n_left = static_cast<index_type>(rows1.q.extent(0));
    const index_type n_right = static_cast<index_type>(rows2.q.extent(0));
    typename V::table table(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "gpr::linalg::kokkos_joint::distance_table"),
        rows1.q.extent(0), rows2.q.extent(0),
        static_cast<std::size_t>(type_group.extent(0) != 0 ? n_groups
                                                           : index.n_types));
    const index_type total = detail::checked_product(n_left, n_right);
    if (total != 0)
        Kokkos::parallel_for(
            "gpr::linalg::kokkos_joint::distance_table",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>(
                exec, 0, total),
            detail::DistanceTableFunctor<ExecSpace>{
                rows1.q, rows2.q, index.offsets, index.perm, type_group, table,
                n_left, index.n_types});
    return table;
}

// The A sums of `rows` against the geometries of `other` (row_is_left), or
// the B sums (otherwise), per pair type; empty when `distances` is, which
// is when the rows carry no pair topology. Each has n G' entries per type
// and costs the pairs of one atom per entry, where the matrix has n n'.
template <class ExecSpace>
typename Views<ExecSpace>::const_table slope_table(
    const ExecSpace& exec, const JointRows<ExecSpace>& rows,
    const JointRows<ExecSpace>& other,
    const typename Views<ExecSpace>::const_table& distances, bool row_is_left,
    const typename Views<ExecSpace>::const_ivector& type_group = {})
{
    using V = Views<ExecSpace>;
    if (distances.extent(0) == 0) return typename V::const_table();
    const index_type n_rows = rows.rows();
    const index_type n_other = static_cast<index_type>(other.q.extent(0));
    typename V::table table(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "gpr::linalg::kokkos_joint::slope_table"),
        static_cast<std::size_t>(n_rows), other.q.extent(0),
        distances.extent(2));
    const index_type total = detail::checked_product(n_rows, n_other);
    if (total != 0)
        Kokkos::parallel_for(
            "gpr::linalg::kokkos_joint::slope_table",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>(
                exec, 0, total),
            detail::SlopeTableFunctor<ExecSpace>{rows, other.q, type_group,
                                                 table, n_rows, row_is_left});
    return table;
}

// The three totals an assembled entry reads, without the per-type tables:
// their memory grows with the number of pair types and an assembly does not
// need them. All empty when the rows carry no pair topology.
template <class ExecSpace>
struct TotalTables {
    typename Views<ExecSpace>::const_matrix total_t, total_a, total_b;
};

template <class ExecSpace>
TotalTables<ExecSpace> total_tables(const ExecSpace& exec,
                                    const JointRows<ExecSpace>& rows1,
                                    const JointRows<ExecSpace>& rows2,
                                    const PairTypeIndex<ExecSpace>& index,
                                    const JointHyper<ExecSpace>& hyper)
{
    using V = Views<ExecSpace>;
    using Range = Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>;
    TotalTables<ExecSpace> t;
    if (!rows1.indexed() || !rows2.indexed() || index.n_types == 0 ||
        rows1.geometry.extent(0) == 0 || rows2.geometry.extent(0) == 0)
        return t;
    detail::require(rows1.atoms() == rows2.atoms() &&
                        rows1.pair_types.extent(0) == rows1.q.extent(1) &&
                        rows1.shared_pair.extent(0) ==
                            static_cast<std::size_t>(rows1.atoms()) *
                                static_cast<std::size_t>(rows1.atoms()),
                    "pair topology does not match the rows");
    const auto without = [&exec](const char* label) {
        return Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                  std::string(label));
    };
    const index_type g1 = static_cast<index_type>(rows1.q.extent(0));
    const index_type g2 = static_cast<index_type>(rows2.q.extent(0));
    const index_type n1 = rows1.rows(), n2 = rows2.rows();
    typename V::matrix distance(without("gpr total distance"),
                                rows1.q.extent(0), rows2.q.extent(0)),
        left(without("gpr total left slope"), static_cast<std::size_t>(n1),
             rows2.q.extent(0)),
        right(without("gpr total right slope"), static_cast<std::size_t>(n2),
              rows1.q.extent(0));
    if (detail::checked_product(g1, g2) != 0)
        Kokkos::parallel_for(
            "gpr::linalg::kokkos_joint::total_distance",
            Range(exec, 0, g1 * g2),
            detail::TotalDistanceFunctor<ExecSpace>{
                rows1.q, rows2.q, index.offsets, index.perm,
                hyper.inverse_squared_lengths, distance, g1, index.n_types});
    if (detail::checked_product(n1, g2) != 0)
        Kokkos::parallel_for(
            "gpr::linalg::kokkos_joint::total_left_slope",
            Range(exec, 0, n1 * g2),
            detail::TotalSlopeFunctor<ExecSpace>{
                rows1, rows2.q, hyper.inverse_squared_lengths, left, n1, true});
    if (detail::checked_product(n2, g1) != 0)
        Kokkos::parallel_for("gpr::linalg::kokkos_joint::total_right_slope",
                             Range(exec, 0, n2 * g1),
                             detail::TotalSlopeFunctor<ExecSpace>{
                                 rows2, rows1.q, hyper.inverse_squared_lengths,
                                 right, n2, false});
    t.total_t = distance;
    t.total_a = left;
    t.total_b = right;
    return t;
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
    const auto tables = total_tables(exec, rows1, rows2, index, hyper);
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
                                         false,
                                         tables.total_t,
                                         tables.total_a,
                                         tables.total_b};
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
    const auto tables = total_tables(exec, rows, rows, index, hyper);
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
                                         true,
                                         tables.total_t,
                                         tables.total_a,
                                         tables.total_b};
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
    const typename Views<ExecSpace>::vector& out,
    const typename Views<ExecSpace>::const_ivector& type_group = {},
    const typename Views<ExecSpace>::const_ivector& group_type = {})
{
    detail::check_rows(rows);
    detail::check_index(index, rows.features(), hyper.types());
    detail::require(W.extent(0) == rows.rows() && W.extent(1) == rows.rows(),
                    "W must be n x n");
    // With a group map, pair types that share one length scale are
    // contracted together: out has one length entry per group, the sum of
    // the entries of its types. The caller holds the lengths equal.
    const bool grouped = type_group.extent(0) != 0;
    detail::require(!grouped || (type_group.extent(0) ==
                                     static_cast<std::size_t>(hyper.types()) &&
                                 group_type.extent(0) != 0 && rows.indexed()),
                    "a group map needs one entry per type and indexed rows");
    const int n_out =
        grouped ? static_cast<int>(group_type.extent(0)) : hyper.types();
    const std::size_t count = 2 + static_cast<std::size_t>(n_out);
    detail::require(out.extent(0) == count,
                    "out must have 2 + G entries, G the types or groups");
    const index_type total = detail::checked_product(rows.rows(), rows.rows());
    const auto tables = total_tables(exec, rows, rows, index, hyper);
    if (tables.total_t.extent(0) != 0) {
        const auto distance =
            distance_table(exec, rows, rows, index, type_group, n_out);
        const auto slope_left =
            slope_table(exec, rows, rows, distance, true, type_group);
        const auto slope_right =
            slope_table(exec, rows, rows, distance, false, type_group);
        using V = Views<ExecSpace>;
        using Range =
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>;
        const index_type n = rows.rows();
        const std::size_t geometries = rows.q.extent(0);
        int degree = 0;
        // An empty Max reduction writes INT_MIN, not the initial 0.
        // Zero moving atoms is a valid energy-only topology.
        if (rows.atoms() > 0) {
            Kokkos::parallel_reduce(
                "gpr::linalg::kokkos_joint::contract_degree",
                Kokkos::RangePolicy<ExecSpace>(exec, 0, rows.atoms()),
                detail::DegreeFunctor<ExecSpace>{rows.atom_offsets},
                Kokkos::Max<int>(degree));
        }
        detail::require(degree >= 0, "negative atom degree");
        const auto without = [&exec](const char* label) {
            return Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                      std::string(label));
        };
        const std::size_t rows_n = static_cast<std::size_t>(n);
        const std::size_t channels =
            3 * static_cast<std::size_t>(rows.atoms()) + 1;
        Kokkos::View<index_type**, Kokkos::LayoutLeft, typename V::memory_space>
            row_index(without("gpr contract row index"), geometries, channels);
        ::gpr::linalg::detail::audited_deep_copy(exec, row_index,
                                                 index_type(-1));
        Kokkos::parallel_for("gpr::linalg::kokkos_joint::contract_row_index",
                             Range(exec, 0, n),
                             detail::RowIndexFunctor<ExecSpace>{
                                 rows.geometry, rows.channel, row_index});
        typename V::matrix sum_alpha(without("gpr contract alpha"), rows_n,
                                     geometries),
            sum_beta(without("gpr contract beta"), rows_n, geometries),
            sum_gamma(without("gpr contract gamma"), rows_n, geometries),
            magnitude(without("gpr contract magnitude"), rows_n, geometries),
            constant(without("gpr contract constant"), rows_n, geometries),
            own_pair(without("gpr contract own pair"), rows_n,
                     static_cast<std::size_t>(degree)),
            other_atom(without("gpr contract other atom"), rows_n,
                       static_cast<std::size_t>(rows.atoms())),
            by_geometry(without("gpr contract geometry"), geometries,
                        geometries);
        const detail::ContractInputs<ExecSpace> in{
            rows,
            W,
            hyper.inverse_squared_lengths,
            tables.total_t,
            tables.total_a,
            tables.total_b,
            row_index,
            hyper.magnitude,
            hyper.energy_constant,
            eta,
            n};
        const index_type by_row =
            detail::checked_product(n, static_cast<index_type>(geometries));
        Kokkos::parallel_for("gpr::linalg::kokkos_joint::contract_rows",
                             Range(exec, 0, by_row),
                             detail::ContractRowFunctor<ExecSpace>{
                                 in, sum_alpha, sum_beta, magnitude, constant});
        Kokkos::parallel_for(
            "gpr::linalg::kokkos_joint::contract_columns",
            Range(exec, 0, by_row),
            detail::ContractColumnFunctor<ExecSpace>{in, sum_gamma});
        Kokkos::parallel_for(
            "gpr::linalg::kokkos_joint::contract_pairs",
            Range(exec, 0,
                  detail::checked_product(
                      n, static_cast<index_type>(rows.atoms()))),
            detail::ContractPairFunctor<ExecSpace>{in, own_pair, other_atom});
        Kokkos::parallel_for(
            "gpr::linalg::kokkos_joint::contract_geometries",
            Range(exec, 0, static_cast<index_type>(geometries)),
            detail::ContractGeometryFunctor<ExecSpace>{rows.geometry, sum_alpha,
                                                       by_geometry});
        typename V::matrix row_types(without("gpr contract row types"), rows_n,
                                     static_cast<std::size_t>(n_out));
        Kokkos::parallel_for(
            "gpr::linalg::kokkos_joint::contract_row_types",
            Range(exec, 0,
                  detail::checked_product(n, static_cast<index_type>(n_out))),
            detail::ContractRowTypeFunctor<ExecSpace>{
                rows, slope_left, slope_right, sum_beta, sum_gamma, own_pair,
                other_atom, type_group, row_types, n});
        Kokkos::parallel_for("gpr::linalg::kokkos_joint::contract_types",
                             Kokkos::RangePolicy<ExecSpace>(exec, 0, n_out),
                             detail::ContractTypeFunctor<ExecSpace>{
                                 hyper.inverse_squared_lengths, distance,
                                 by_geometry, row_types, group_type, out});
        const auto head =
            Kokkos::subview(out, std::pair<std::size_t, std::size_t>(0, 2));
        if (by_row == 0) {
            ::gpr::linalg::detail::audited_deep_copy(exec, head, 0.0);
            return;
        }
        const index_type head_tiles =
            (by_row + detail::kContractTile - 1) / detail::kContractTile;
        typename V::matrix head_work(without("gpr contract head tiles"),
                                     static_cast<std::size_t>(head_tiles), 4);
        Kokkos::parallel_for("gpr::linalg::kokkos_joint::contract_head_tiles",
                             Range(exec, 0, head_tiles),
                             detail::ContractHeadTileFunctor<ExecSpace>{
                                 magnitude, constant, head_work, n, by_row});
        Kokkos::parallel_for("gpr::linalg::kokkos_joint::contract_head_fold",
                             Kokkos::RangePolicy<ExecSpace>(exec, 0, 2),
                             detail::FoldTileColumnsFunctor<ExecSpace>{
                                 head_work, head, head_tiles});
        return;
    }
    if (total == 0) {
        ::gpr::linalg::detail::audited_deep_copy(exec, out, 0.0);
        return;
    }
    const index_type n_tiles =
        (total + detail::kContractTile - 1) / detail::kContractTile;
    const std::size_t widest =
        count < 2 + static_cast<std::size_t>(detail::contract_types_per_pass)
            ? count
            : 2 + static_cast<std::size_t>(detail::contract_types_per_pass);
    typename Views<ExecSpace>::matrix tile_work(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                           "gpr::linalg::kokkos_joint::contract_tiles"),
        static_cast<std::size_t>(n_tiles), 2 * widest);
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
                                             hyper.types(),
                                             true,
                                             0,
                                             0};
    // The types are reduced a bounded number at a time, which bounds the
    // tile workspace.
    const int types = hyper.types();
    for (int begin = 0; begin == 0 || begin < types;
         begin += detail::contract_types_per_pass) {
        const int end = types < begin + detail::contract_types_per_pass
                            ? types
                            : begin + detail::contract_types_per_pass;
        f.head = begin == 0;
        f.g_begin = begin;
        f.g_end = end;
        const std::size_t first =
            f.head ? 0 : 2 + static_cast<std::size_t>(begin);
        const std::size_t last = 2 + static_cast<std::size_t>(end);
        f.value_count = last - first;
        Kokkos::parallel_for(
            "gpr::linalg::kokkos_joint::contract_kernel_derivatives_tiles",
            Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<index_type>>(
                exec, 0, n_tiles),
            f);
        Kokkos::parallel_for(
            "gpr::linalg::kokkos_joint::contract_kernel_derivatives_fold",
            Kokkos::RangePolicy<ExecSpace>(exec, 0, f.value_count),
            detail::FoldTileColumnsFunctor<ExecSpace>{
                tile_work,
                Kokkos::subview(
                    out, std::pair<std::size_t, std::size_t>(first, last)),
                n_tiles});
    }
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
        ::gpr::linalg::detail::audited_deep_copy(exec, out, 0.0);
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
