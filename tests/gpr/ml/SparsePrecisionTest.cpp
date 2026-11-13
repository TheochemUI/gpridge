// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// Measurements that keep the search on a dense Cholesky.
//
// Vecchia's block factor, a Matérn precision, and a Wendland covariance
// are built here and compared with the dense factor. The search does not
// call them. Conditioning sets of geometries are a distance-matrix kNN:
// linkcell::knearest is a 3D periodic search and does not take a 3N
// metric. Where the points do lie in a periodic cell, neighbour identity
// is checked through linkcell and minimage, not a second cell list.

#include <gtest/gtest.h>

#include <linkcell.hpp>
#include <minimage.h>

#include <Eigen/Cholesky>
#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr double kForceTolerance = 0.0514221;

Eigen::MatrixXd design(int n, int d)
{
    Eigen::MatrixXd X(n, d);
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < d; ++a)
            X(i, a) = std::sin(i * (a + 1) * 0.17) * 0.35;
    return X;
}

double lengthScale(const Eigen::MatrixXd& X)
{
    const int n = static_cast<int>(X.rows());
    std::vector<double> nearest;
    nearest.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        double best = std::numeric_limits<double>::infinity();
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            best = std::min(best, (X.row(i) - X.row(j)).norm());
        }
        nearest.push_back(best);
    }
    std::nth_element(nearest.begin(),
                     nearest.begin() + static_cast<std::ptrdiff_t>(n / 2),
                     nearest.end());
    return nearest[static_cast<std::size_t>(n / 2)] * 2.0;
}

Eigen::MatrixXd seBlock(const Eigen::VectorXd& xi, const Eigen::VectorXd& xj,
                        double length)
{
    const Eigen::VectorXd r = xi - xj;
    const double l2 = length * length;
    const double kern = std::exp(-0.5 * r.squaredNorm() / l2);
    const Eigen::Index d = r.size();
    Eigen::MatrixXd block(1 + d, 1 + d);
    block(0, 0) = kern;
    block.col(0).tail(d) = -kern * r / l2;
    block.row(0).tail(d) = (kern * r / l2).transpose();
    block.bottomRightCorner(d, d) =
        kern * (Eigen::MatrixXd::Identity(d, d) / l2 -
                (r * r.transpose()) / (l2 * l2));
    return block;
}

Eigen::MatrixXd assemble(const Eigen::MatrixXd& X, double length, double noise)
{
    const int n = static_cast<int>(X.rows());
    const int d = static_cast<int>(X.cols());
    const int m = 1 + d;
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(n * m, n * m);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            const Eigen::MatrixXd block =
                seBlock(X.row(i).transpose(), X.row(j).transpose(), length);
            K.block(i * m, j * m, m, m) = block;
            if (i != j) K.block(j * m, i * m, m, m) = block.transpose();
        }
    }
    K.diagonal().array() += noise;
    return K;
}

std::vector<int> maxMinOrder(const Eigen::MatrixXd& X)
{
    const int n = static_cast<int>(X.rows());
    std::vector<int> order(static_cast<std::size_t>(n));
    std::vector<double> mind(static_cast<std::size_t>(n),
                             std::numeric_limits<double>::infinity());
    std::vector<char> chosen(static_cast<std::size_t>(n), 0);
    order[0] = 0;
    chosen[0] = 1;
    for (int j = 1; j < n; ++j)
        mind[static_cast<std::size_t>(j)] = (X.row(0) - X.row(j)).norm();
    for (int t = 1; t < n; ++t) {
        int nxt = -1;
        double best = -1.0;
        for (int j = 0; j < n; ++j) {
            if (chosen[static_cast<std::size_t>(j)]) continue;
            if (mind[static_cast<std::size_t>(j)] > best) {
                best = mind[static_cast<std::size_t>(j)];
                nxt = j;
            }
        }
        order[static_cast<std::size_t>(t)] = nxt;
        chosen[static_cast<std::size_t>(nxt)] = 1;
        for (int j = 0; j < n; ++j) {
            if (chosen[static_cast<std::size_t>(j)]) continue;
            mind[static_cast<std::size_t>(j)] = std::min(
                mind[static_cast<std::size_t>(j)], (X.row(nxt) - X.row(j)).norm());
        }
    }
    return order;
}

std::vector<std::vector<int>> conditioningSets(const Eigen::MatrixXd& X,
                                              const std::vector<int>& order,
                                              int k)
{
    const int n = static_cast<int>(order.size());
    std::vector<std::vector<int>> sets(static_cast<std::size_t>(n));
    for (int t = 0; t < n; ++t) {
        if (t == 0 || k <= 0) continue;
        const int i = order[static_cast<std::size_t>(t)];
        std::vector<std::pair<double, int>> prev;
        prev.reserve(static_cast<std::size_t>(t));
        for (int s = 0; s < t; ++s) {
            const int j = order[static_cast<std::size_t>(s)];
            prev.emplace_back((X.row(i) - X.row(j)).squaredNorm(), j);
        }
        std::sort(prev.begin(), prev.end());
        const int take = std::min(k, t);
        auto& set = sets[static_cast<std::size_t>(t)];
        set.reserve(static_cast<std::size_t>(take));
        for (int s = 0; s < take; ++s) set.push_back(prev[static_cast<std::size_t>(s)].second);
    }
    return sets;
}

struct Factor {
    Eigen::MatrixXd U;
    std::vector<int> perm;
    double seconds = 0.0;
};

Factor vecchiaFactor(const Eigen::MatrixXd& K, const Eigen::MatrixXd& X, int k)
{
    const int n = static_cast<int>(X.rows());
    const int d = static_cast<int>(X.cols());
    const int m = 1 + d;
    const std::vector<int> order = maxMinOrder(X);
    const std::vector<std::vector<int>> sets = conditioningSets(X, order, k);
    std::vector<int> place(static_cast<std::size_t>(n));
    std::vector<int> perm(static_cast<std::size_t>(n * m));
    for (int t = 0; t < n; ++t) {
        place[static_cast<std::size_t>(order[static_cast<std::size_t>(t)])] = t;
        for (int c = 0; c < m; ++c)
            perm[static_cast<std::size_t>(t * m + c)] =
                order[static_cast<std::size_t>(t)] * m + c;
    }
    Eigen::MatrixXd Kp(n * m, n * m);
    for (int r = 0; r < n * m; ++r)
        for (int c = 0; c < n * m; ++c)
            Kp(r, c) = K(perm[static_cast<std::size_t>(r)],
                         perm[static_cast<std::size_t>(c)]);
    Eigen::MatrixXd U = Eigen::MatrixXd::Zero(n * m, n * m);
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < n; ++t) {
        const int row0 = t * m;
        const auto& geos = sets[static_cast<std::size_t>(t)];
        std::vector<int> S;
        S.reserve(geos.size() * static_cast<std::size_t>(m));
        for (int g: geos)
            for (int c = 0; c < m; ++c)
                S.push_back(place[static_cast<std::size_t>(g)] * m + c);
        Eigen::MatrixXd residual =
            Kp.block(row0, row0, m, m);
        if (!S.empty()) {
            Eigen::MatrixXd Kss(S.size(), S.size());
            Eigen::MatrixXd Ksr(S.size(), m);
            for (std::size_t a = 0; a < S.size(); ++a) {
                for (std::size_t b = 0; b < S.size(); ++b)
                    Kss(static_cast<Eigen::Index>(a),
                        static_cast<Eigen::Index>(b)) = Kp(S[a], S[b]);
                for (int b = 0; b < m; ++b)
                    Ksr(static_cast<Eigen::Index>(a), b) = Kp(S[a], row0 + b);
            }
            const Eigen::MatrixXd B = Kss.ldlt().solve(Ksr);
            Eigen::MatrixXd Krs(m, S.size());
            for (int a = 0; a < m; ++a)
                for (std::size_t b = 0; b < S.size(); ++b)
                    Krs(a, static_cast<Eigen::Index>(b)) = Kp(row0 + a, S[b]);
            residual -= Krs * B;
            residual = 0.5 * (residual + residual.transpose());
            const double scale =
                std::max(1.0, residual.trace() / static_cast<double>(m));
            residual.diagonal().array() += 1e-14 * scale;
            const Eigen::MatrixXd Ui =
                residual.llt().matrixL().solve(Eigen::MatrixXd::Identity(m, m)).transpose();
            U.block(row0, row0, m, m) = Ui;
            for (std::size_t a = 0; a < S.size(); ++a)
                U.row(S[a]).segment(row0, m) = -(B.row(static_cast<Eigen::Index>(a)) * Ui);
            continue;
        }
        const Eigen::MatrixXd Ui =
            residual.llt().matrixL().solve(Eigen::MatrixXd::Identity(m, m)).transpose();
        U.block(row0, row0, m, m) = Ui;
    }
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    return {std::move(U), std::move(perm), seconds};
}

Eigen::VectorXd applyPrecision(const Eigen::MatrixXd& U, const Eigen::VectorXd& y)
{
    return U * (U.transpose() * y);
}

void crossEnergy(const Eigen::VectorXd& z, const Eigen::MatrixXd& X,
                 double length, Eigen::VectorXd& kvec, Eigen::MatrixXd& dk)
{
    const int n = static_cast<int>(X.rows());
    const int d = static_cast<int>(X.cols());
    const int m = 1 + d;
    const double l2 = length * length;
    kvec.resize(n * m);
    dk.resize(d, n * m);
    for (int i = 0; i < n; ++i) {
        const Eigen::VectorXd r = z - X.row(i).transpose();
        const double kern = std::exp(-0.5 * r.squaredNorm() / l2);
        kvec(i * m) = kern;
        kvec.segment(i * m + 1, d) = kern * r / l2;
        dk.col(i * m) = -kern * r / l2;
        for (int c = 0; c < d; ++c) {
            dk.col(i * m + 1 + c) = -kern * r * r(c) / (l2 * l2);
            dk(c, i * m + 1 + c) += kern / l2;
        }
    }
}

Eigen::VectorXd targets(const Eigen::MatrixXd& X)
{
    const int n = static_cast<int>(X.rows());
    const int d = static_cast<int>(X.cols());
    const int m = 1 + d;
    Eigen::VectorXd y = Eigen::VectorXd::Zero(n * m);
    for (int i = 0; i < n; ++i) {
        const auto x = X.row(i);
        double extra = 0.0;
        for (int a = 1; a < d; ++a) extra += 0.15 * x(a) * x(a);
        y(i * m) = std::sin(x(0)) + extra;
        y(i * m + 1) = std::cos(x(0));
        for (int a = 1; a < d; ++a) y(i * m + 1 + a) = 0.30 * x(a);
    }
    return y;
}

Eigen::MatrixXd hessianFd(const Eigen::VectorXd& alpha, const Eigen::VectorXd& z,
                          const Eigen::MatrixXd& X, double length)
{
    const int d = static_cast<int>(z.size());
    constexpr double eps = 1e-6;
    Eigen::MatrixXd H(d, d);
    Eigen::VectorXd kvec;
    Eigen::MatrixXd dk;
    for (int a = 0; a < d; ++a) {
        Eigen::VectorXd zp = z;
        Eigen::VectorXd zm = z;
        zp(a) += eps;
        zm(a) -= eps;
        crossEnergy(zp, X, length, kvec, dk);
        const Eigen::VectorXd gp = dk * alpha;
        crossEnergy(zm, X, length, kvec, dk);
        const Eigen::VectorXd gm = dk * alpha;
        H.col(a) = (gp - gm) / (2.0 * eps);
    }
    return 0.5 * (H + H.transpose());
}

struct Errors {
    double mean = 0.0;
    double grad = 0.0;
    double hess = 0.0;
    double hess_scale = 0.0;
    double dense_seconds = 0.0;
    double vecchia_seconds = 0.0;
    int matrix = 0;
};

Eigen::MatrixXd gaussianCloud(int n, int d, unsigned seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 0.35);
    Eigen::MatrixXd X(n, d);
    for (int i = 0; i < n; ++i)
        for (int a = 0; a < d; ++a) X(i, a) = normal(rng);
    return X;
}

Errors comparePosteriorOn(const Eigen::MatrixXd& X, int k)
{
    const double length = lengthScale(X);
    const Eigen::MatrixXd K = assemble(X, length, 1e-8);
    const Eigen::VectorXd y = targets(X);
    const auto t0 = std::chrono::steady_clock::now();
    const Eigen::LLT<Eigen::MatrixXd> llt(K);
    const double dense_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    const Eigen::VectorXd alpha_d = llt.solve(y);
    const Factor factor = vecchiaFactor(K, X, k);
    Eigen::VectorXd alpha_v(y.size());
    Eigen::VectorXd yperm(y.size());
    for (int i = 0; i < y.size(); ++i)
        yperm(i) = y(factor.perm[static_cast<std::size_t>(i)]);
    const Eigen::VectorXd ap = applyPrecision(factor.U, yperm);
    for (int i = 0; i < y.size(); ++i)
        alpha_v(factor.perm[static_cast<std::size_t>(i)]) = ap(i);
    const Eigen::VectorXd z = X.colwise().mean().transpose();
    Eigen::VectorXd kvec;
    Eigen::MatrixXd dk;
    crossEnergy(z, X, length, kvec, dk);
    const double mean_d = kvec.dot(alpha_d);
    const double mean_v = kvec.dot(alpha_v);
    const Eigen::VectorXd grad_d = dk * alpha_d;
    const Eigen::VectorXd grad_v = dk * alpha_v;
    const Eigen::MatrixXd hess_d = hessianFd(alpha_d, z, X, length);
    const Eigen::MatrixXd hess_v = hessianFd(alpha_v, z, X, length);
    Errors out;
    out.mean = std::abs(mean_v - mean_d);
    out.grad = (grad_v - grad_d).lpNorm<Eigen::Infinity>();
    out.hess = (hess_v - hess_d).lpNorm<Eigen::Infinity>();
    out.hess_scale = hess_d.lpNorm<Eigen::Infinity>();
    out.dense_seconds = dense_seconds;
    out.vecchia_seconds = factor.seconds;
    out.matrix = static_cast<int>(K.rows());
    std::cout << "vecchia n=" << X.rows() << " d=" << X.cols() << " k=" << k
              << " m=" << out.matrix << " dense_s=" << out.dense_seconds
              << " vecchia_s=" << out.vecchia_seconds
              << " dmean=" << out.mean << " dgrad=" << out.grad
              << " dhess=" << out.hess << " hscale=" << out.hess_scale
              << "\n";
    return out;
}

Errors comparePosterior(int n, int d, int k)
{
    return comparePosteriorOn(design(n, d), k);
}

double wendlandC2(double r)
{
    if (r >= 1.0) return 0.0;
    const double q = 1.0 - r;
    return q * q * q * q * (4.0 * r + 1.0);
}

double matern12(double dist, double length)
{
    return std::exp(-dist / length);
}

double offBandMass(const Eigen::MatrixXd& P, int band)
{
    double off = 0.0;
    double total = 0.0;
    for (int i = 0; i < P.rows(); ++i) {
        for (int j = 0; j < P.cols(); ++j) {
            const double v = P(i, j) * P(i, j);
            total += v;
            if (std::abs(i - j) > band) off += v;
        }
    }
    return total == 0.0 ? 0.0 : off / total;
}

}  // namespace

TEST(SparsePrecision, LinkcellKnnMatchesMinimage)
{
    constexpr int n = 48;
    constexpr int k = 5;
    constexpr double lx = 12.0;
    constexpr double ly = 9.0;
    constexpr double lz = 15.0;
    std::mt19937 rng(20571);
    std::uniform_real_distribution<double> ux(0.0, lx);
    std::uniform_real_distribution<double> uy(0.0, ly);
    std::uniform_real_distribution<double> uz(0.0, lz);
    std::vector<double> xyz(static_cast<std::size_t>(n * 3));
    for (int i = 0; i < n; ++i) {
        xyz[static_cast<std::size_t>(3 * i + 0)] = ux(rng);
        xyz[static_cast<std::size_t>(3 * i + 1)] = uy(rng);
        xyz[static_cast<std::size_t>(3 * i + 2)] = uz(rng);
    }
    const mi_cell box = mi_cell_ortho(lx, ly, lz);
    const auto t0 = std::chrono::steady_clock::now();
    const linkcell::Neighbours nn = linkcell::knearest(
        xyz.data(), static_cast<std::size_t>(n),
        linkcell::Cell::ortho(lx, ly, lz), static_cast<std::size_t>(k));
    const double link_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    const auto t1 = std::chrono::steady_clock::now();
    int mismatches = 0;
    double max_abs = 0.0;
    for (int i = 0; i < n; ++i) {
        std::vector<double> d2(static_cast<std::size_t>(n));
        ASSERT_EQ(mi_dist2_many(&box, xyz.data() + 3 * i, xyz.data(),
                                static_cast<std::size_t>(n), d2.data()),
                  0);
        std::vector<std::pair<double, int>> ranked;
        ranked.reserve(static_cast<std::size_t>(n - 1));
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            ranked.emplace_back(d2[static_cast<std::size_t>(j)], j);
        }
        std::sort(ranked.begin(), ranked.end());
        for (int t = 0; t < k; ++t) {
            const int got = nn.neighbour(static_cast<std::size_t>(i),
                                         static_cast<std::size_t>(t));
            const double got_d2 =
                nn.dist2(static_cast<std::size_t>(i), static_cast<std::size_t>(t));
            ASSERT_GE(got, 0);
            double mic = 0.0;
            ASSERT_EQ(mi_dist2(&box, xyz.data() + 3 * i, xyz.data() + 3 * got,
                               &mic),
                      0);
            max_abs = std::max(max_abs, std::abs(got_d2 - mic));
            const auto same = std::find_if(
                ranked.begin(), ranked.begin() + k,
                [&](const std::pair<double, int>& row) {
                    return row.second == got;
                });
            if (same == ranked.begin() + k) ++mismatches;
        }
    }
    const double brute_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t1)
            .count();
    std::cout << "linkcell knearest n=" << n << " k=" << k
              << " link_s=" << link_s << " minimage_brute_s=" << brute_s
              << " max_abs_d2=" << max_abs << " outside_k=" << mismatches
              << " version=" << linkcell::version()
              << " minimage=" << mi_version() << "\n";
    EXPECT_EQ(mismatches, 0);
    EXPECT_LT(max_abs, 1e-8);

    // A few thousand points is where a cell walk can beat a direct scan.
    // Molecular neighbour lists are the n=48 case above.
    constexpr int n_big = 2048;
    std::vector<double> big(static_cast<std::size_t>(n_big * 3));
    for (int i = 0; i < n_big; ++i) {
        big[static_cast<std::size_t>(3 * i)] = ux(rng);
        big[static_cast<std::size_t>(3 * i + 1)] = uy(rng);
        big[static_cast<std::size_t>(3 * i + 2)] = uz(rng);
    }
    const auto tb0 = std::chrono::steady_clock::now();
    const linkcell::Neighbours big_nn = linkcell::knearest(
        big.data(), static_cast<std::size_t>(n_big),
        linkcell::Cell::ortho(lx, ly, lz), static_cast<std::size_t>(k));
    const double big_link =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0)
            .count();
    const auto tb1 = std::chrono::steady_clock::now();
    std::vector<double> scratch(static_cast<std::size_t>(n_big));
    for (int i = 0; i < n_big; ++i)
        ASSERT_EQ(mi_dist2_many(&box, big.data() + 3 * i, big.data(),
                                static_cast<std::size_t>(n_big), scratch.data()),
                  0);
    const double big_brute =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tb1)
            .count();
    EXPECT_EQ(big_nn.n(), static_cast<std::size_t>(n_big));
    std::cout << "linkcell knearest n=" << n_big << " k=" << k
              << " link_s=" << big_link << " minimage_brute_s=" << big_brute
              << "\n";
}

TEST(SparsePrecision, LinkcellPairsMatchShiftedMinimage)
{
    constexpr int n = 24;
    constexpr double cutoff = 3.5;
    constexpr double lx = 10.0;
    constexpr double ly = 8.0;
    constexpr double lz = 11.0;
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> xyz(static_cast<std::size_t>(n * 3));
    for (int i = 0; i < n; ++i) {
        xyz[static_cast<std::size_t>(3 * i)] = u(rng) * lx;
        xyz[static_cast<std::size_t>(3 * i + 1)] = u(rng) * ly;
        xyz[static_cast<std::size_t>(3 * i + 2)] = u(rng) * lz;
    }
    const linkcell::Cell cell = linkcell::Cell::ortho(lx, ly, lz);
    const std::vector<linkcell::ShiftedPair> pairs = linkcell::pairs_within(
        xyz.data(), static_cast<std::size_t>(n), cell, cutoff, nullptr, 0.0,
        false);
    const double a[3] = {lx, 0.0, 0.0};
    const double b[3] = {0.0, ly, 0.0};
    const double c[3] = {0.0, 0.0, lz};
    std::vector<std::tuple<int, int, int, int, int>> brute;
    double max_abs = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            for (int na = -2; na <= 2; ++na) {
                for (int nb = -2; nb <= 2; ++nb) {
                    for (int nc = -2; nc <= 2; ++nc) {
                        if (i == j && na == 0 && nb == 0 && nc == 0) continue;
                        const double shift[3] = {na * a[0] + nb * b[0] + nc * c[0],
                                                 na * a[1] + nb * b[1] + nc * c[1],
                                                 na * a[2] + nb * b[2] + nc * c[2]};
                        double dist2 = 0.0;
                        ASSERT_EQ(mi_dist2_shifted_many(
                                      xyz.data() + 3 * i, xyz.data() + 3 * j,
                                      shift, 1, &dist2),
                                  0);
                        if (dist2 < cutoff * cutoff)
                            brute.emplace_back(i, j, na, nb, nc);
                    }
                }
            }
        }
    }
    EXPECT_EQ(pairs.size(), brute.size());
    for (const auto& pair: pairs) {
        const double shift[3] = {pair.shift[0] * lx, pair.shift[1] * ly,
                                 pair.shift[2] * lz};
        double dist2 = 0.0;
        ASSERT_EQ(mi_dist2_shifted_many(xyz.data() + 3 * pair.i,
                                        xyz.data() + 3 * pair.j, shift, 1,
                                        &dist2),
                  0);
        max_abs = std::max(max_abs, std::abs(dist2 - pair.dist2));
        const bool found = std::any_of(
            brute.begin(), brute.end(), [&](const auto& row) {
                return std::get<0>(row) == pair.i && std::get<1>(row) == pair.j &&
                       std::get<2>(row) == pair.shift[0] &&
                       std::get<3>(row) == pair.shift[1] &&
                       std::get<4>(row) == pair.shift[2];
            });
        EXPECT_TRUE(found) << pair.i << " " << pair.j << " " << pair.shift[0]
                           << " " << pair.shift[1] << " " << pair.shift[2];
    }
    std::cout << "linkcell pairs n=" << n << " cutoff=" << cutoff
              << " rows=" << pairs.size() << " max_abs_d2=" << max_abs << "\n";
    EXPECT_LT(max_abs, 1e-8);
}

TEST(SparsePrecision, FullConditioningMatchesDensePosterior)
{
    const Errors exact = comparePosterior(12, 3, 11);
    EXPECT_LT(exact.mean, 1e-8);
    EXPECT_LT(exact.grad, 1e-8);
    EXPECT_LT(exact.hess, 1e-5);
}

TEST(SparsePrecision, SparseFactorDoesNotReplaceDenseCholesky)
{
    // k = 4 is the neighbour count whose factor can be cheaper than the
    // dense one at this size. The posterior gradient stays inside the
    // force tolerance on this design; the Hessian does not. A larger
    // conditioning set that pulls the Hessian down costs more than the
    // dense factor. Neither is a search default.
    const Errors cheap = comparePosterior(24, 21, 4);
    const Errors wider = comparePosterior(24, 21, 16);
    // Larger training sets, printed so the crossover is measured rather
    // than extrapolated. No separate pass/fail: the k=4 case is the gate.
    (void)comparePosterior(48, 21, 8);
    (void)comparePosterior(64, 21, 8);
    // Isotropic Gaussian cloud in R^21, not a curve. k = 8 is the
    // neighbour count whose factor can still be cheaper than dense.
    const Errors cloud = comparePosteriorOn(gaussianCloud(24, 21, 20571), 8);
    EXPECT_GT(cloud.grad, kForceTolerance);
    EXPECT_LT(cheap.grad, kForceTolerance);
    EXPECT_GT(cheap.hess, 0.10);
    EXPECT_GT(cheap.hess, 0.4 * cheap.hess_scale);
    EXPECT_LT(wider.grad, cheap.grad);
    EXPECT_GT(wider.hess, 0.02);
}

TEST(SparsePrecision, WendlandVanishesAtItsCutoff)
{
    EXPECT_EQ(wendlandC2(1.0), 0.0);
    EXPECT_EQ(wendlandC2(1.5), 0.0);
    EXPECT_GT(wendlandC2(0.5), 0.0);
    constexpr int n = 20;
    constexpr int d = 3;
    const Eigen::MatrixXd X = design(n, d);
    const double radius = lengthScale(X);
    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(n, n);
    int nnz = n;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const double value =
                wendlandC2((X.row(i) - X.row(j)).norm() / radius);
            G(i, j) = G(j, i) = value;
            if (value != 0.0) nnz += 2;
        }
    }
    const double min_eig = G.eigenvalues().real().minCoeff();
    std::cout << "wendland d=3 n=" << n << " radius=" << radius
              << " nnz=" << nnz << " entries=" << n * n
              << " min_eig=" << min_eig << "\n";
    EXPECT_GT(min_eig, 0.0);
}

TEST(SparsePrecision, MaternHalfOnALineIsTridiagonal)
{
    constexpr int n = 40;
    constexpr double length = 0.25;
    Eigen::MatrixXd K(n, n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const double dist = std::abs(i - j) / static_cast<double>(n - 1);
            K(i, j) = matern12(dist, length);
        }
    }
    K.diagonal().array() += 1e-12;
    const Eigen::MatrixXd precision = K.inverse();
    const double band1 = offBandMass(precision, 1);
    std::cout << "matern12 line offband1=" << band1 << "\n";
    EXPECT_LT(band1, 1e-18);
}

TEST(SparsePrecision, MaternInConfigurationSpaceIsNotBanded)
{
    constexpr int n = 20;
    constexpr int d = 21;
    const Eigen::MatrixXd X = design(n, d);
    const double length = lengthScale(X);
    Eigen::MatrixXd K(n, n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const double dist = (X.row(i) - X.row(j)).norm();
            const double scaled = std::sqrt(5.0) * dist / length;
            K(i, j) = (1.0 + scaled + 5.0 * dist * dist / (3.0 * length * length)) *
                      std::exp(-scaled);
        }
    }
    K.diagonal().array() += 1e-8;
    const std::vector<int> order = maxMinOrder(X);
    Eigen::MatrixXd P = K.inverse();
    Eigen::MatrixXd ordered(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            ordered(i, j) = P(order[static_cast<std::size_t>(i)],
                              order[static_cast<std::size_t>(j)]);
    const double band7 = offBandMass(ordered, 7);
    std::cout << "matern52 d=21 offband7=" << band7 << "\n";
    EXPECT_GT(band7, 0.05);
}
