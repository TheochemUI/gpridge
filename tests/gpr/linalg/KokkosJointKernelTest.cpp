// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../../../gpr/linalg/KokkosDeviceOps.h"
#include "../../../gpr/linalg/KokkosJointKernel.h"

namespace {

using Exec = Kokkos::DefaultExecutionSpace;
using V = gpr::linalg::kokkos_joint::Views<Exec>;
using Rows = gpr::linalg::kokkos_joint::JointRows<Exec>;
using Hyper = gpr::linalg::kokkos_joint::JointHyper<Exec>;

void report(const char* name, double err, double tol)
{
    EXPECT_TRUE(std::isfinite(err)) << name;
    EXPECT_LE(err, tol) << name;
}

// Host column-major data -> device LayoutLeft matrix (input upload only).
V::matrix upload_matrix(const Exec& exec, const char* label,
                        const std::vector<double>& col_major, int rows,
                        int cols)
{
    V::matrix d(std::string(label), rows, cols);
    auto h = Kokkos::create_mirror_view(Kokkos::HostSpace{}, d);
    for (int j = 0; j < cols; ++j)
        for (int i = 0; i < rows; ++i)
            h(i, j) = col_major[i + rows * j];
    Kokkos::deep_copy(exec, d, h);
    exec.fence();
    return d;
}

template <class T>
Kokkos::View<T*, V::memory_space> upload_vector(const Exec& exec,
                                                const char* label,
                                                const std::vector<T>& v)
{
    Kokkos::View<T*, V::memory_space> d(std::string(label), v.size());
    auto h = Kokkos::create_mirror_view(Kokkos::HostSpace{}, d);
    for (std::size_t i = 0; i < v.size(); ++i)
        h(i) = v[i];
    Kokkos::deep_copy(exec, d, h);
    exec.fence();
    return d;
}

std::vector<double> pseudo_random(int count, double lo, double hi,
                                  unsigned seed)
{
    std::vector<double> v(count);
    unsigned x = seed;
    for (auto& e: v) {
        x = 1664525u * x + 1013904223u;
        e = lo + (hi - lo) * (static_cast<double>(x >> 8) / 16777216.0);
    }
    return v;
}

struct RowData {
    V::matrix q, J;
    Kokkos::View<int*, V::memory_space> channel;
    Rows rows() const
    {
        return Rows{q, J, channel};
    }
};

RowData make_rows(const Exec& exec, int n, int P, const std::vector<int>& ch,
                  unsigned seed)
{
    auto q = pseudo_random(n * P, 0.3, 1.2, seed);
    auto J = pseudo_random(n * P, -0.8, 0.8, seed + 17);
    for (int i = 0; i < n; ++i)
        if (ch[i] == 0)
            for (int p = 0; p < P; ++p)
                J[i + n * p] = 0.0;
    return {upload_matrix(exec, "q", q, n, P),
            upload_matrix(exec, "J", J, n, P),
            upload_vector(exec, "channel", ch)};
}

// ---------------------------------------------------------------------------
// Test 1: assembly against a hand-expanded analytic reference
// (P = 3 features with types {0, 1, 0}).
// ---------------------------------------------------------------------------
struct TinyReference {
    V::const_matrix q1, J1, q2, J2;
    Kokkos::View<const int*, V::memory_space> c1, c2;
    double sa, sb, m, c;

    KOKKOS_INLINE_FUNCTION double operator()(int i, int j) const
    {
        const double d0 = q1(i, 0) - q2(j, 0);
        const double d1 = q1(i, 1) - q2(j, 1);
        const double d2 = q1(i, 2) - q2(j, 2);
        const double t = sa * d0 * d0 + sb * d1 * d1 + sa * d2 * d2;
        const double A =
            sa * d0 * J1(i, 0) + sb * d1 * J1(i, 1) + sa * d2 * J1(i, 2);
        const double B =
            sa * d0 * J2(j, 0) + sb * d1 * J2(j, 1) + sa * d2 * J2(j, 2);
        const double C = sa * J1(i, 0) * J2(j, 0) + sb * J1(i, 1) * J2(j, 1) +
                         sa * J1(i, 2) * J2(j, 2);
        const double k = m * Kokkos::exp(-t);
        if (c1(i) == 0 && c2(j) == 0) return k + c;
        if (c1(i) > 0 && c2(j) == 0) return -2.0 * k * A;
        if (c1(i) == 0 && c2(j) > 0) return 2.0 * k * B;
        return k * (2.0 * C - 4.0 * A * B);
    }
};

void test_tiny_reference(const Exec& exec)
{
    std::printf("Test 1: assembly vs analytic tiny reference\n");
    const int P = 3, n1 = 4, n2 = 3;
    RowData x1 = make_rows(exec, n1, P, {0, 1, 2, 0}, 11);
    RowData x2 = make_rows(exec, n2, P, {2, 0, 3}, 29);
    auto pair_type = upload_vector<int>(exec, "pair_type", {0, 1, 0});
    const double sa = 1.7, sb = 0.6, m = 1.3, c = 0.25, eta = 0.05;
    auto s = upload_vector<double>(exec, "s", {sa, sb});
    Hyper hyper{s, m, c};
    auto index =
        gpr::linalg::kokkos_joint::build_pair_type_index(exec, pair_type, 2);

    V::matrix K("K", n1, n2), Kt("Ktrain", n1, n1);
    V::vector diag("diag", n1);
    auto noise = upload_vector<double>(exec, "noise", {0.01, 0.02, 0.03, 0.04});
    gpr::linalg::kokkos_joint::assemble_rectangular(exec, x1.rows(), x2.rows(),
                                                    index, hyper, K);
    gpr::linalg::kokkos_joint::assemble_training(exec, x1.rows(), index, hyper,
                                                 eta, noise, Kt);
    gpr::linalg::kokkos_joint::assemble_diagonal(exec, x1.rows(), index, hyper,
                                                 eta, noise, diag);

    const TinyReference ref12{x1.q,       x1.J, x2.q, x2.J, x1.channel,
                              x2.channel, sa,   sb,   m,    c};
    const TinyReference ref11{x1.q,       x1.J, x1.q, x1.J, x1.channel,
                              x1.channel, sa,   sb,   m,    c};
    using MD = Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>;

    double e_rect = 0.0, e_train = 0.0, e_diag = 0.0;
    Kokkos::parallel_reduce(
        "t1_rect", MD(exec, {0, 0}, {n1, n2}),
        KOKKOS_LAMBDA(int i, int j, double& e) {
            e = Kokkos::max(e, Kokkos::abs(K(i, j) - ref12(i, j)));
        },
        Kokkos::Max<double>(e_rect));
    Kokkos::parallel_reduce(
        "t1_train", MD(exec, {0, 0}, {n1, n1}),
        KOKKOS_LAMBDA(int i, int j, double& e) {
            const double r =
                i == j ? (1.0 + eta) * ref11(i, i) + noise(i) : ref11(i, j);
            e = Kokkos::max(e, Kokkos::abs(Kt(i, j) - r));
        },
        Kokkos::Max<double>(e_train));
    Kokkos::parallel_reduce(
        "t1_diag", Kokkos::RangePolicy<Exec>(exec, 0, n1),
        KOKKOS_LAMBDA(int i, double& e) {
            const double r = (1.0 + eta) * ref11(i, i) + noise(i);
            e = Kokkos::max(e, Kokkos::abs(diag(i) - r));
        },
        Kokkos::Max<double>(e_diag));
    report("rectangular K(X1,X2) vs reference", e_rect, 1e-14);
    report("training K + eta diag(K) + noise vs reference", e_train, 1e-14);
    report("diagonal-only assembly vs reference", e_diag, 1e-14);
}

// ---------------------------------------------------------------------------
// Test 2: weighted derivative contractions vs central differences.
// theta = (log m, log c, log l_0, log l_1); phi = (log sigma_E, log sigma_F)
// with sigma the noise variance of energy / derivative rows.
// ---------------------------------------------------------------------------
struct Theta {
    std::array<double, 4> kernel;
    std::array<double, 2> noise;
};

void fill_noise(const Exec& exec, const RowData& x, const Theta& th,
                const V::vector& noise, const V::matrix& dnoise)
{
    const double se = std::exp(th.noise[0]), sf = std::exp(th.noise[1]);
    auto ch = x.channel;
    Kokkos::parallel_for(
        "fill_noise", Kokkos::RangePolicy<Exec>(exec, 0, noise.extent(0)),
        KOKKOS_LAMBDA(int i) {
            const bool deriv = ch(i) > 0;
            noise(i) = deriv ? sf : se;
            dnoise(i, 0) = deriv ? 0.0 : se;
            dnoise(i, 1) = deriv ? sf : 0.0;
        });
}

Hyper make_hyper(const Exec& exec, const Theta& th)
{
    auto s = upload_vector<double>(
        exec, "s",
        {std::exp(-2.0 * th.kernel[2]), std::exp(-2.0 * th.kernel[3])});
    return Hyper{s, std::exp(th.kernel[0]), std::exp(th.kernel[1])};
}

void test_gradient_contractions(const Exec& exec)
{
    std::printf(
        "Test 2: weighted derivative contractions vs central differences\n");
    const int n = 7, P = 5;
    RowData x = make_rows(exec, n, P, {0, 1, 2, 0, 3, 1, 0}, 101);
    auto pair_type = upload_vector<int>(exec, "pair_type", {0, 1, 0, 1, 1});
    auto index =
        gpr::linalg::kokkos_joint::build_pair_type_index(exec, pair_type, 2);
    const double eta = 0.02;
    const Theta theta{{0.3, -1.2, 0.1, -0.25}, {-3.0, -2.0}};

    V::matrix W("W", n, n);
    Kokkos::parallel_for(
        "fill_W",
        Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>(exec, {0, 0}, {n, n}),
        KOKKOS_LAMBDA(int i, int j) {
            W(i, j) = Kokkos::sin(1.3 * i + 0.7 * j + 0.1) +
                      0.5 * Kokkos::cos(0.4 * i * j);
        });

    V::vector noise("noise", n);
    V::matrix dnoise("dnoise", n, 2);
    fill_noise(exec, x, theta, noise, dnoise);
    const Hyper hyper = make_hyper(exec, theta);

    const auto vin = gpr::linalg::kokkos_joint::validate_joint_inputs(
        exec, x.rows(), pair_type, hyper);
    const auto vct = gpr::linalg::kokkos_joint::validate_contraction_inputs(
        exec, W, eta, noise, dnoise);
    report("validation of good inputs (0 = ok)",
           (vin.ok() && vct.ok()) ? 0.0 : 1.0, 0.0);

    V::vector analytic("analytic", 6);
    gpr::linalg::kokkos_joint::contract_kernel_derivatives(
        exec, x.rows(), index, hyper, eta, W,
        Kokkos::subview(analytic, Kokkos::make_pair(0, 4)));
    gpr::linalg::kokkos_joint::contract_noise_derivatives(
        exec, W, dnoise, Kokkos::subview(analytic, Kokkos::make_pair(4, 6)));

    V::vector fd("fd", 6);
    V::matrix Kp("Kp", n, n), Km("Km", n, n);
    V::vector np("np", n), nm("nm", n);
    V::matrix scratch("dn_scratch", n, 2);
    Kokkos::View<double, V::memory_space> slot("slot");
    const double h = 1e-5;
    for (int r = 0; r < 6; ++r) {
        Theta tp = theta, tm = theta;
        if (r < 4) {
            tp.kernel[r] += h;
            tm.kernel[r] -= h;
        } else {
            tp.noise[r - 4] += h;
            tm.noise[r - 4] -= h;
        }
        fill_noise(exec, x, tp, np, scratch);
        gpr::linalg::kokkos_joint::assemble_training(
            exec, x.rows(), index, make_hyper(exec, tp), eta, np, Kp);
        fill_noise(exec, x, tm, nm, scratch);
        gpr::linalg::kokkos_joint::assemble_training(
            exec, x.rows(), index, make_hyper(exec, tm), eta, nm, Km);
        Kokkos::parallel_reduce(
            "fd_contract",
            Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2>>(exec, {0, 0}, {n, n}),
            KOKKOS_LAMBDA(int i, int j, double& acc) {
                acc += W(i, j) * (Kp(i, j) - Km(i, j)) / (2.0 * h);
            },
            slot);
        Kokkos::deep_copy(exec, Kokkos::subview(fd, r), slot);
    }

    double err = 0.0;
    Kokkos::parallel_reduce(
        "grad_err", Kokkos::RangePolicy<Exec>(exec, 0, 6),
        KOKKOS_LAMBDA(int r, double& e) {
            const double scale = Kokkos::max(Kokkos::abs(fd(r)), 1e-3);
            e = Kokkos::max(e, Kokkos::abs(analytic(r) - fd(r)) / scale);
        },
        Kokkos::Max<double>(err));

    auto ha =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, analytic);
    auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fd);
    const char* names[6] = {"log m",   "log c",       "log l_0",
                            "log l_1", "log sigma_E", "log sigma_F"};
    for (int r = 0; r < 6; ++r)
        std::printf("    d/d%-12s analytic % .12e   central % .12e\n", names[r],
                    ha(r), hf(r));
    report("max relative gradient error (6 parameters)", err, 1e-7);
}

// ---------------------------------------------------------------------------
// Test 3: derivative blocks vs Cartesian central differences of real
// inverse-distance features (4 atoms, 6 pairs, 2 types).
// ---------------------------------------------------------------------------
constexpr int kAtoms = 4, kPairs = 6;
constexpr int kPa[kPairs] = {0, 0, 0, 1, 1, 2};
constexpr int kPb[kPairs] = {1, 2, 3, 2, 3, 3};

struct Coord {
    int atom, dim;  // atom < 0 : energy row
};

void feature_row(const std::array<double, 3 * kAtoms>& x, Coord coord, int row,
                 int n, std::vector<double>& q, std::vector<double>& J)
{
    for (int p = 0; p < kPairs; ++p) {
        const int a = kPa[p], b = kPb[p];
        double r2 = 0.0;
        for (int d = 0; d < 3; ++d)
            r2 += (x[3 * a + d] - x[3 * b + d]) * (x[3 * a + d] - x[3 * b + d]);
        const double r = std::sqrt(r2);
        q[row + n * p] = 1.0 / r;
        double jac = 0.0;
        if (coord.atom >= 0) {
            const double diff = x[3 * a + coord.dim] - x[3 * b + coord.dim];
            if (coord.atom == a) jac = -diff / (r2 * r);
            if (coord.atom == b) jac = diff / (r2 * r);
        }
        J[row + n * p] = jac;
    }
}

void test_cartesian_consistency(const Exec& exec)
{
    std::printf("Test 3: derivative blocks vs Cartesian central differences\n");
    const std::array<double, 3 * kAtoms> xa = {0.0, 0.0, 0.0, 1.1,  0.1, -0.1,
                                               0.2, 1.0, 0.1, -0.3, 0.2, 0.9};
    const std::array<double, 3 * kAtoms> xb = {
        0.05, -0.1, 0.0, 1.0, 0.2, 0.05, 0.3, 1.2, -0.1, -0.2, 0.1, 1.1};
    const Coord ca{1, 1}, cb{2, 0};
    const double h = 1e-5;
    auto shifted = [&](std::array<double, 3 * kAtoms> x, Coord c, double dx) {
        x[3 * c.atom + c.dim] += dx;
        return x;
    };
    // rows: 0 E(A), 1 D(A), 2 E(A+h), 3 E(A-h), 4 E(B), 5 D(B), 6 E(B+h), 7
    // E(B-h)
    const int n = 8;
    std::vector<double> q(n * kPairs), J(n * kPairs);
    const Coord none{-1, 0};
    feature_row(xa, none, 0, n, q, J);
    feature_row(xa, ca, 1, n, q, J);
    feature_row(shifted(xa, ca, h), none, 2, n, q, J);
    feature_row(shifted(xa, ca, -h), none, 3, n, q, J);
    feature_row(xb, none, 4, n, q, J);
    feature_row(xb, cb, 5, n, q, J);
    feature_row(shifted(xb, cb, h), none, 6, n, q, J);
    feature_row(shifted(xb, cb, -h), none, 7, n, q, J);
    RowData x{upload_matrix(exec, "q", q, n, kPairs),
              upload_matrix(exec, "J", J, n, kPairs),
              upload_vector<int>(exec, "channel", {0, 5, 0, 0, 0, 7, 0, 0})};
    auto pair_type = upload_vector<int>(exec, "pair_type", {0, 0, 0, 1, 1, 1});
    auto index =
        gpr::linalg::kokkos_joint::build_pair_type_index(exec, pair_type, 2);
    const Hyper hyper{upload_vector<double>(exec, "s", {0.8, 2.5}), 1.4, 0.3};

    V::matrix K("K", n, n);
    gpr::linalg::kokkos_joint::assemble_rectangular(exec, x.rows(), x.rows(),
                                                    index, hyper, K);
    double err = 0.0;
    Kokkos::parallel_reduce(
        "t3_err", Kokkos::RangePolicy<Exec>(exec, 0, 4),
        KOKKOS_LAMBDA(int c, double& e) {
            double a = 0.0, f = 0.0;
            if (c == 0) {
                a = K(1, 4);
                f = (K(2, 4) - K(3, 4)) / (2.0 * h);
            }  // D(A),E(B)
            if (c == 1) {
                a = K(4, 1);
                f = (K(4, 2) - K(4, 3)) / (2.0 * h);
            }  // E(B),D(A)
            if (c == 2) {
                a = K(0, 5);
                f = (K(0, 6) - K(0, 7)) / (2.0 * h);
            }  // E(A),D(B)
            if (c == 3) {
                a = K(1, 5);
                f = (K(2, 5) - K(3, 5)) / (2.0 * h);
            }  // D(A),D(B)
            e = Kokkos::max(
                e, Kokkos::abs(a - f) / Kokkos::max(Kokkos::abs(f), 1e-3));
        },
        Kokkos::Max<double>(err));
    report("DE, ED, DD blocks vs d/dx of covariance", err, 1e-7);
}

// ---------------------------------------------------------------------------
// Test 4: the validation boundary rejects invalid values.
// ---------------------------------------------------------------------------
void test_validation(const Exec& exec)
{
    std::printf("Test 4: validation boundary\n");
    const int n = 3, P = 3;
    RowData x = make_rows(exec, n, P, {0, 1, 0}, 7);
    auto q = x.q;
    auto ch = x.channel;
    Kokkos::parallel_for(
        "poison", Kokkos::RangePolicy<Exec>(exec, 0, 1), KOKKOS_LAMBDA(int) {
            q(1, 2) = Kokkos::Experimental::quiet_NaN_v<double>;
            ch(2) = -1;
        });
    auto pair_type = upload_vector<int>(exec, "pair_type", {0, 2, 1});
    const Hyper hyper{upload_vector<double>(exec, "s", {1.0, 0.0}), 1.0, 0.0};
    const auto r = gpr::linalg::kokkos_joint::validate_joint_inputs(
        exec, x.rows(), pair_type, hyper);
    const bool expected = !r.ok() && r.nonfinite_features == 1 &&
                          r.negative_channels == 1 && r.bad_pair_types == 1 &&
                          r.bad_lengths == 1 && !r.bad_scalars;
    report("NaN, bad channel, bad type, bad length detected",
           expected ? 0.0 : 1.0, 0.0);
}

// Compact molecular rows with the pair topology visit only the pairs of an
// entry's two atoms. Every term they leave out is a product with a zero
// slope, so the assembled matrices equal the sums over all pairs bit for bit.
void test_pair_topology_matches_all_pairs(const Exec& exec)
{
    namespace kj = gpr::linalg::kokkos_joint;
    const int moving = 5, frozen = 1, geometries = 3, types = 2;
    std::vector<int> first, second, type;
    for (int a = 0; a < moving; ++a)
        for (int b = a + 1; b < moving + frozen; ++b) {
            first.push_back(a);
            second.push_back(b);
            type.push_back((a + b) % types);
        }
    const int pairs = static_cast<int>(first.size());
    std::vector<std::vector<int>> of_atom(moving);
    std::vector<int> shared(moving * moving, -1);
    for (int p = 0; p < pairs; ++p) {
        of_atom[first[p]].push_back(p);
        if (second[p] < moving) {
            of_atom[second[p]].push_back(p);
            shared[first[p] * moving + second[p]] = p;
            shared[second[p] * moving + first[p]] = p;
        }
    }
    std::vector<int> offsets, adjacency;
    for (int a = 0; a < moving; ++a) {
        // By pair type, then by pair: the order of the sums over all pairs.
        std::stable_sort(of_atom[a].begin(), of_atom[a].end(),
                         [&](int l, int r) { return type[l] < type[r]; });
        offsets.push_back(static_cast<int>(adjacency.size()));
        adjacency.insert(adjacency.end(), of_atom[a].begin(), of_atom[a].end());
    }
    offsets.push_back(static_cast<int>(adjacency.size()));

    const int per_geometry = 3 * moving + 1, n = geometries * per_geometry;
    std::vector<int> channel(n), geometry(n);
    for (int g = 0; g < geometries; ++g)
        for (int c = 0; c < per_geometry; ++c) {
            // Channels interleave so that neighbouring rows differ in both.
            channel[c * geometries + g] = c;
            geometry[c * geometries + g] = g;
        }
    const auto q = upload_matrix(
        exec, "q", pseudo_random(geometries * pairs, 0.3, 1.7, 11u), geometries,
        pairs);
    const auto slopes = pseudo_random(geometries * pairs * 3, -0.8, 0.8, 23u);
    Kokkos::View<double***, Kokkos::LayoutLeft, V::memory_space> spatial(
        "spatial", geometries, pairs, 3);
    {
        auto h = Kokkos::create_mirror_view(Kokkos::HostSpace{}, spatial);
        for (int d = 0; d < 3; ++d)
            for (int p = 0; p < pairs; ++p)
                for (int g = 0; g < geometries; ++g)
                    h(g, p, d) = slopes[g + geometries * (p + pairs * d)];
        Kokkos::deep_copy(exec, spatial, h);
        exec.fence();
    }
    const auto dchannel = upload_vector<int>(exec, "channel", channel);
    const auto dgeometry = upload_vector<int>(exec, "geometry", geometry);
    const auto dfirst = upload_vector<int>(exec, "first", first);
    const auto dsecond = upload_vector<int>(exec, "second", second);
    const auto dtype = upload_vector<int>(exec, "type", type);
    const Rows all_pairs{q, {}, dchannel, dgeometry, dfirst, dsecond, spatial};
    Rows indexed = all_pairs;
    indexed.atom_offsets = upload_vector<int>(exec, "offsets", offsets);
    indexed.atom_pairs = upload_vector<int>(exec, "adjacency", adjacency);
    indexed.shared_pair = upload_vector<int>(exec, "shared", shared);
    indexed.pair_types = dtype;
    ASSERT_TRUE(indexed.indexed());
    ASSERT_FALSE(all_pairs.indexed());

    const auto index =
        kj::build_pair_type_index(exec, V::const_ivector(dtype), types);
    const Hyper hyper{upload_vector<double>(exec, "s", {1.3, 0.45}), 0.9, 0.2};
    const double eta = 1e-3;
    const auto noise =
        upload_vector<double>(exec, "noise", pseudo_random(n, 1e-4, 1e-3, 5u));
    const auto weights =
        upload_matrix(exec, "W", pseudo_random(n * n, -1.0, 1.0, 7u), n, n);

    auto assemble = [&](const Rows& rows, std::vector<double>& training,
                        std::vector<double>& cross, std::vector<double>& diag,
                        std::vector<double>& gradient) {
        V::matrix K("K", n, n), X("X", n, n);
        V::vector d("d", n), out("out", 2 + types);
        kj::assemble_training(exec, rows, index, hyper, eta, noise, K);
        kj::assemble_rectangular(exec, rows, rows, index, hyper, X);
        kj::assemble_diagonal(exec, rows, index, hyper, eta, noise, d);
        kj::contract_kernel_derivatives(exec, rows, index, hyper, eta, weights,
                                        out);
        exec.fence();
        const auto hk =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, K);
        const auto hx =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, X);
        const auto hd =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, d);
        const auto ho =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                training.push_back(hk(i, j));
                cross.push_back(hx(i, j));
            }
        for (int i = 0; i < n; ++i)
            diag.push_back(hd(i));
        for (int r = 0; r < 2 + types; ++r)
            gradient.push_back(ho(r));
    };
    std::vector<double> k0, x0, d0, g0, k1, x1, d1, g1;
    assemble(all_pairs, k0, x0, d0, g0);
    assemble(indexed, k1, x1, d1, g1);

    int different = 0;
    for (std::size_t e = 0; e < k0.size(); ++e)
        different += (k0[e] != k1[e]) + (x0[e] != x1[e]);
    for (std::size_t e = 0; e < d0.size(); ++e)
        different += d0[e] != d1[e];
    EXPECT_EQ(different, 0)
        << "pair topology changed an assembled covariance entry";
    // The indexed contraction sums the weighted coefficients of each entry
    // into tables before it meets the per-type sums, so its rounding differs
    // from the reduction over all pairs. Compare against the size of the
    // largest derivative.
    double worst = 0.0, scale = 0.0;
    for (std::size_t r = 0; r < g0.size(); ++r)
        scale = std::max(scale, std::abs(g0[r]));
    for (std::size_t r = 0; r < g0.size(); ++r)
        worst = std::max(worst, std::abs(g0[r] - g1[r]) / scale);
    report("pair topology gradient contraction", worst, 1e-11);
}

// An environment model gives every pair its own type and ties the length
// scales, so the contraction reduces more derivatives than one device
// reduction holds. With every pair a type of one shared length, the
// derivatives of the types add up to the derivative of that length, and the
// magnitude and constant derivatives do not depend on the grouping.
void test_many_pair_types_contract_in_passes(const Exec& exec)
{
    namespace kj = gpr::linalg::kokkos_joint;
    const int moving = 9, geometries = 2;
    std::vector<int> first, second, own, one;
    for (int a = 0; a < moving; ++a)
        for (int b = a + 1; b < moving; ++b) {
            own.push_back(static_cast<int>(first.size()));
            one.push_back(0);
            first.push_back(a);
            second.push_back(b);
        }
    const int pairs = static_cast<int>(first.size());
    ASSERT_GT(pairs, kj::detail::contract_types_per_pass);
    std::vector<std::vector<int>> of_atom(moving);
    std::vector<int> shared(moving * moving, -1);
    for (int p = 0; p < pairs; ++p) {
        of_atom[first[p]].push_back(p);
        of_atom[second[p]].push_back(p);
        shared[first[p] * moving + second[p]] = p;
        shared[second[p] * moving + first[p]] = p;
    }
    std::vector<int> offsets, adjacency;
    for (int a = 0; a < moving; ++a) {
        offsets.push_back(static_cast<int>(adjacency.size()));
        adjacency.insert(adjacency.end(), of_atom[a].begin(), of_atom[a].end());
    }
    offsets.push_back(static_cast<int>(adjacency.size()));
    const int per_geometry = 3 * moving + 1, n = geometries * per_geometry;
    std::vector<int> channel(n), geometry(n);
    for (int g = 0; g < geometries; ++g)
        for (int c = 0; c < per_geometry; ++c) {
            channel[c * geometries + g] = c;
            geometry[c * geometries + g] = g;
        }
    const auto q = upload_matrix(
        exec, "q", pseudo_random(geometries * pairs, 0.3, 1.7, 31u), geometries,
        pairs);
    const auto slopes = pseudo_random(geometries * pairs * 3, -0.8, 0.8, 37u);
    Kokkos::View<double***, Kokkos::LayoutLeft, V::memory_space> spatial(
        "spatial", geometries, pairs, 3);
    {
        auto h = Kokkos::create_mirror_view(Kokkos::HostSpace{}, spatial);
        for (int d = 0; d < 3; ++d)
            for (int p = 0; p < pairs; ++p)
                for (int g = 0; g < geometries; ++g)
                    h(g, p, d) = slopes[g + geometries * (p + pairs * d)];
        Kokkos::deep_copy(exec, spatial, h);
        exec.fence();
    }
    const auto weights =
        upload_matrix(exec, "W", pseudo_random(n * n, -1.0, 1.0, 41u), n, n);
    const double length = 0.7, eta = 1e-3;
    auto contract = [&](const std::vector<int>& type, int types) {
        Rows rows{q,
                  {},
                  upload_vector<int>(exec, "channel", channel),
                  upload_vector<int>(exec, "geometry", geometry),
                  upload_vector<int>(exec, "first", first),
                  upload_vector<int>(exec, "second", second),
                  spatial};
        const auto dtype = upload_vector<int>(exec, "type", type);
        rows.atom_offsets = upload_vector<int>(exec, "offsets", offsets);
        rows.atom_pairs = upload_vector<int>(exec, "adjacency", adjacency);
        rows.shared_pair = upload_vector<int>(exec, "shared", shared);
        rows.pair_types = dtype;
        const auto index =
            kj::build_pair_type_index(exec, V::const_ivector(dtype), types);
        const Hyper hyper{upload_vector<double>(
                              exec, "s", std::vector<double>(types, length)),
                          0.9, 0.2};
        V::vector out("out", 2 + types);
        kj::contract_kernel_derivatives(exec, rows, index, hyper, eta, weights,
                                        out);
        exec.fence();
        const auto h =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out);
        std::vector<double> values(2 + types);
        for (int r = 0; r < 2 + types; ++r)
            values[r] = h(r);
        return values;
    };
    const std::vector<double> many = contract(own, pairs);
    const std::vector<double> tied = contract(one, 1);
    // The same 36 types contracted as two groups of one length each: the
    // even and the odd types. Each group holds the sum of its types.
    {
        Rows rows{q,
                  {},
                  upload_vector<int>(exec, "channel", channel),
                  upload_vector<int>(exec, "geometry", geometry),
                  upload_vector<int>(exec, "first", first),
                  upload_vector<int>(exec, "second", second),
                  spatial};
        const auto dtype = upload_vector<int>(exec, "type", own);
        rows.atom_offsets = upload_vector<int>(exec, "offsets", offsets);
        rows.atom_pairs = upload_vector<int>(exec, "adjacency", adjacency);
        rows.shared_pair = upload_vector<int>(exec, "shared", shared);
        rows.pair_types = dtype;
        const auto index =
            kj::build_pair_type_index(exec, V::const_ivector(dtype), pairs);
        const Hyper hyper{upload_vector<double>(
                              exec, "s", std::vector<double>(pairs, length)),
                          0.9, 0.2};
        std::vector<int> group(pairs);
        for (int g = 0; g < pairs; ++g)
            group[g] = g % 2;
        V::vector out("out", 4);
        kj::contract_kernel_derivatives(
            exec, rows, index, hyper, eta, weights, out,
            V::const_ivector(upload_vector<int>(exec, "group", group)),
            V::const_ivector(upload_vector<int>(exec, "group type",
                                                std::vector<int>{0, 1})));
        exec.fence();
        const auto h =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out);
        double even = 0.0, odd = 0.0, size = 0.0;
        for (int g = 0; g < pairs; ++g) {
            (g % 2 ? odd : even) += many[2 + g];
            size += std::abs(many[2 + g]);
        }
        EXPECT_NEAR(h(0), many[0], 1e-12 * (1.0 + std::abs(many[0])));
        EXPECT_NEAR(h(1), many[1], 1e-12 * (1.0 + std::abs(many[1])));
        EXPECT_NEAR(h(2), even, 1e-11 * (1.0 + size));
        EXPECT_NEAR(h(3), odd, 1e-11 * (1.0 + size));
    }
    double sum = 0.0, scale = 0.0;
    for (int g = 0; g < pairs; ++g) {
        EXPECT_NE(many[2 + g], 0.0) << "pair type " << g << " was not reduced";
        sum += many[2 + g];
        scale += std::abs(many[2 + g]);
    }
    EXPECT_NEAR(many[0], tied[0], 1e-12 * (1.0 + std::abs(tied[0])));
    EXPECT_NEAR(many[1], tied[1], 1e-12 * (1.0 + std::abs(tied[1])));
    EXPECT_NEAR(sum, tied[2], 1e-11 * (1.0 + scale));
}

}  // namespace

TEST(KokkosJointKernel, AssemblyAndAnalyticDerivatives)
{
    gpr::linalg::detail::ensure_kokkos();
    const Exec exec;
    test_tiny_reference(exec);
    test_gradient_contractions(exec);
    test_cartesian_consistency(exec);
    test_validation(exec);
    exec.fence();
}

TEST(KokkosJointKernel, PairTopologyMatchesAllPairs)
{
    gpr::linalg::detail::ensure_kokkos();
    const Exec exec;
    test_pair_topology_matches_all_pairs(exec);
    exec.fence();
}

TEST(KokkosJointKernel, ManyPairTypesContractInPasses)
{
    gpr::linalg::detail::ensure_kokkos();
    const Exec exec;
    test_many_pair_types_contract_in_passes(exec);
    exec.fence();
}
