// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "PairSplineModel.h"

#include <linkcell.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_map>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace gpr {
namespace neb {

namespace {

// Cardinal cubic B-spline on [0, 4) with its first two derivatives.
inline void cubic(double u, double& b, double& db, double& d2b)
{
    if (u < 0.0 || u >= 4.0) {
        b = db = d2b = 0.0;
        return;
    }
    if (u < 1.0) {
        b = u * u * u / 6.0;
        db = 0.5 * u * u;
        d2b = u;
    } else if (u < 2.0) {
        b = (-3.0 * u * u * u + 12.0 * u * u - 12.0 * u + 4.0) / 6.0;
        db = (-9.0 * u * u + 24.0 * u - 12.0) / 6.0;
        d2b = (-18.0 * u + 24.0) / 6.0;
    } else if (u < 3.0) {
        b = (3.0 * u * u * u - 24.0 * u * u + 60.0 * u - 44.0) / 6.0;
        db = (9.0 * u * u - 48.0 * u + 60.0) / 6.0;
        d2b = (18.0 * u - 48.0) / 6.0;
    } else {
        const double v = 4.0 - u;
        b = v * v * v / 6.0;
        db = -0.5 * v * v;
        d2b = v;
    }
}

// True when r2 is finite and lies in [rmin2, rcut2).
inline bool pairInRange(double r2, double rmin2, double rcut2)
{
    return r2 >= rmin2 && r2 < rcut2;
}

// Knot coordinate on [0, n_intervals) small enough to cast to int.
// NaN and an out-of-range t are rejected first. The cast is undefined
// for those values.
inline bool splineInterval(double t, std::size_t n_intervals, int& idx)
{
    if (!(t >= 0.0) ||
        !(t < static_cast<double>(std::numeric_limits<int>::max())) ||
        !(t < static_cast<double>(n_intervals)))
        return false;
    idx = static_cast<int>(t);
    return static_cast<std::size_t>(idx) < n_intervals;
}

}  // namespace

PairSplineModel::PairSplineModel(Eigen::Index n_moving,
                                 Eigen::VectorXd frozen_positions,
                                 const std::array<double, 9>& cell,
                                 double r_min, double r_cut, double spacing)
    : n_moving_(n_moving),
      frozen_(std::move(frozen_positions)),
      box_(cell),
      cell_(cell),
      r_min_(r_min),
      r_cut_(r_cut),
      h_(spacing > 0.0 ? spacing : 0.25)
{
    if (!(r_cut_ > r_min_)) r_cut_ = r_min_ + 4.0 * h_;
    const double span = r_cut_ - r_min_;
    switch_width_ = h_;
    if (!(span > 2.0 * switch_width_)) switch_width_ = 0.25 * span;
    n_basis_ =
        static_cast<Eigen::Index>(std::floor((r_cut_ - r_min_) / h_)) + 4;
    const Eigen::Index m = n_basis_ + 1;
    ete_.setZero(m, m);
    ety_.setZero(m);
    gtg_.setZero(n_basis_, n_basis_);
    gty_.setZero(n_basis_);
    weights_.setZero(m);
}

double PairSplineModel::minimumSeparation(const Eigen::VectorXd& x) const
{
    double best = std::numeric_limits<double>::infinity();
    if (x.size() != 3 * n_moving_) return best;
    const Eigen::Index n_frozen = frozen_.size() / 3;
    const double* xp = x.data();
    const double* fp = frozen_.data();
    auto dist2 = [&](const double* a, const double* b) {
        return box_.dist2(Eigen::Vector3d(a[0], a[1], a[2]),
                          Eigen::Vector3d(b[0], b[1], b[2]));
    };
    for (Eigen::Index i = 0; i < n_moving_; ++i) {
        for (Eigen::Index j = i + 1; j < n_moving_; ++j)
            best = std::min(best, dist2(xp + 3 * i, xp + 3 * j));
        for (Eigen::Index j = 0; j < n_frozen; ++j)
            best = std::min(best, dist2(xp + 3 * i, fp + 3 * j));
    }
    return std::sqrt(best);
}

void PairSplineModel::setNoise(double energy_sigma, double gradient_sigma)
{
    noise_energy_ = std::max(energy_sigma, 1e-8);
    noise_gradient_ = std::max(gradient_sigma, 1e-8);
}

void PairSplineModel::setPrior(double weight_sigma, double curvature_sigma)
{
    prior_weight_ = std::max(weight_sigma, 1e-8);
    prior_curvature_ = std::max(curvature_sigma, 1e-8);
}

void PairSplineModel::setTailSplit(double split, double refresh)
{
    split_ = (split > r_min_ && split + skin_ < r_cut_) ? split : 0.0;
    tail_refresh_ = std::max(refresh, 0.0);
    for (auto& list: lists_)
        list.positions.resize(0);
}

void PairSplineModel::staleTail(int slot)
{
    if (slot >= 0 && static_cast<std::size_t>(slot) < lists_.size())
        lists_[static_cast<std::size_t>(slot)].tail_fit = -1;
}

void PairSplineModel::envelope(double r, double& s, double& ds,
                               double& d2s) const
{
    s = 1.0;
    ds = d2s = 0.0;
    const double w = switch_width_;
    if (!(w > 0.0) || !(r > r_min_) || !(r < r_cut_)) {
        if (!(r > r_min_) || !(r < r_cut_)) s = 0.0;
        return;
    }
    const double inner = r_min_ + w;
    const double outer = r_cut_ - w;
    if (r >= inner && r <= outer) return;
    // u is 0 on the closed end of the shell and 1 where the shell meets
    // the flat interior. S(u) = u^3 (6 v^2 + 3 v + 1), v = 1 - u.
    const double u = r < inner ? (r - r_min_) / w : (r_cut_ - r) / w;
    const double du = r < inner ? 1.0 / w : -1.0 / w;
    const double v = 1.0 - u;
    s = u * u * u * (6.0 * v * v + 3.0 * v + 1.0);
    const double fp = 30.0 * u * u * v * v;
    const double fpp = 60.0 * u * v * (v - u);
    ds = fp * du;
    d2s = fpp * du * du;
}

void PairSplineModel::applyEnvelope(double r, double& phi, double& dphi,
                                    double& d2phi) const
{
    double s, ds, d2s;
    envelope(r, s, ds, d2s);
    const double value = phi;
    const double slope = dphi;
    phi = s * value;
    dphi = ds * value + s * slope;
    d2phi = d2s * value + 2.0 * ds * slope + s * d2phi;
}

void PairSplineModel::basis(double r, int& first, double* b, double* db,
                            double* d2b) const
{
    const double t = (r - r_min_) / h_;
    const int k0 = static_cast<int>(std::floor(t));
    first = k0;
    for (int k = 0; k < 4; ++k) {
        const int index = first + k;
        const double u = t - static_cast<double>(index) + 3.0;
        if (index < 0 || index >= n_basis_) {
            b[k] = db[k] = d2b[k] = 0.0;
            continue;
        }
        cubic(u, b[k], db[k], d2b[k]);
        db[k] /= h_;
        d2b[k] /= h_ * h_;
        applyEnvelope(r, b[k], db[k], d2b[k]);
    }
}

void PairSplineModel::tabulate()
{
    // On knot interval k the four overlapping cardinal splines sum to one
    // cubic in v = t - k: c0 + c1 v + c2 v^2 + c3 v^3.
    const Eigen::Index intervals = std::max<Eigen::Index>(n_basis_ - 3, 0);
    table_.assign(static_cast<std::size_t>(intervals), {0.0, 0.0, 0.0, 0.0});
    for (Eigen::Index k = 0; k < intervals; ++k) {
        const double w0 = weights_(1 + k), w1 = weights_(2 + k),
                     w2 = weights_(3 + k), w3 = weights_(4 + k);
        auto& c = table_[static_cast<std::size_t>(k)];
        c[0] = (w0 + 4.0 * w1 + w2) / 6.0;
        c[1] = (-3.0 * w0 + 3.0 * w2) / 6.0;
        c[2] = (3.0 * w0 - 6.0 * w1 + 3.0 * w2) / 6.0;
        c[3] = (-w0 + 3.0 * w1 - 3.0 * w2 + w3) / 6.0;
    }
}

inline bool PairSplineModel::lookup(double r, double& phi, double& dphi,
                                    double& d2phi) const
{
    const double t = (r - r_min_) / h_;
    int k = 0;
    if (!splineInterval(t, table_.size(), k)) return false;
    const double v = t - static_cast<double>(k);
    const auto& c = table_[static_cast<std::size_t>(k)];
    phi = c[0] + v * (c[1] + v * (c[2] + v * c[3]));
    dphi = (c[1] + v * (2.0 * c[2] + 3.0 * c[3] * v)) / h_;
    d2phi = (2.0 * c[2] + 6.0 * c[3] * v) / (h_ * h_);
    return true;
}

void PairSplineModel::radial(double r, double& phi, double& dphi,
                             double& d2phi) const
{
    phi = dphi = d2phi = 0.0;
    // NaN fails both open comparisons and would fall into lookup.
    if (!ready_ || !(r >= r_min_) || !(r < r_cut_)) return;
    (void)lookup(r, phi, dphi, d2phi);
    applyEnvelope(r, phi, dphi, d2phi);
}

void PairSplineModel::rebuildList(const Eigen::VectorXd& x, List& list) const
{
    const auto t0 = std::chrono::steady_clock::now();
    auto& list_ = list.pairs;
    const double reach = r_cut_ + skin_;
    const double reach2 = reach * reach;
    const Eigen::Index n_frozen = frozen_.size() / 3;
    const double* xp = x.data();
    const double* fp = frozen_.data();
    // Minimum-image separation xi - xj and the lattice shift that realises it.
    // Kept for a non-periodic cell and as the shift of each linkcell pair:
    // the stored shift is this difference, so a later xi - xj + shift is the
    // same floating-point value the direct search produced.
    auto separation = [&](const double* xi, const double* xj,
                          Eigen::Vector3d& d, Eigen::Vector3d& shift) {
        const Eigen::Vector3d pi(xi[0], xi[1], xi[2]), pj(xj[0], xj[1], xj[2]);
        d = box_.displacement(pj, pi);
        shift = d - (pi - pj);
    };
    auto direct_pairs = [&](std::vector<Pair>& out) {
        Eigen::Vector3d d, shift;
        for (Eigen::Index i = 0; i < n_moving_; ++i) {
            const double* xi = xp + 3 * i;
            for (Eigen::Index j = i + 1; j < n_moving_; ++j) {
                separation(xi, xp + 3 * j, d, shift);
                if (d.squaredNorm() > reach2) continue;
                out.push_back(
                    {static_cast<int>(i), static_cast<int>(j), false, shift});
            }
            for (Eigen::Index j = 0; j < n_frozen; ++j) {
                separation(xi, fp + 3 * j, d, shift);
                if (d.squaredNorm() > reach2) continue;
                out.push_back(
                    {static_cast<int>(i), static_cast<int>(j), true, shift});
            }
        }
    };
    auto cell_pairs = [&](std::vector<Pair>& out) -> bool {
        if (!box_.periodic() || n_moving_ + n_frozen <= 0) return false;
        const Eigen::Index n_all = n_moving_ + n_frozen;
        std::vector<double> xyz(static_cast<std::size_t>(3 * n_all));
        std::copy(xp, xp + 3 * n_moving_, xyz.begin());
        if (n_frozen > 0)
            std::copy(fp, fp + 3 * n_frozen, xyz.begin() + 3 * n_moving_);
        lc_cell raw{};
        raw.ax = cell_[0];
        raw.ay = cell_[1];
        raw.az = cell_[2];
        raw.bx = cell_[3];
        raw.by = cell_[4];
        raw.bz = cell_[5];
        raw.cx = cell_[6];
        raw.cy = cell_[7];
        raw.cz = cell_[8];
        const auto axes = box_.periodicAxes();
        const int pbc[3] = {axes[0] ? 1 : 0, axes[1] ? 1 : 0, axes[2] ? 1 : 0};
        std::size_t n_found = 0;
        // A linear buffer covers dilute lists in one call. An undersized
        // buffer reports the exact count and parks the rows for the retry.
        std::vector<lc_pair> found(
            std::max(static_cast<std::size_t>(n_all), out.capacity()));
        // closed=1 keeps dist^2 <= reach^2, the same cut as the direct loop.
        int status = lc_pairs_within_pbc(
            xyz.data(), static_cast<std::size_t>(n_all), &raw, pbc, reach,
            nullptr, reach, 1, 1, 1, found.data(), found.size(), &n_found);
        if (status != 0) {
            if (n_found <= found.size()) return false;
            found.resize(n_found);
            status = lc_pairs_within_pbc(
                xyz.data(), static_cast<std::size_t>(n_all), &raw, pbc, reach,
                nullptr, reach, 1, 1, 1, found.data(), found.size(), &n_found);
            if (status != 0) return false;
        }
        found.resize(n_found);
        struct Key {
            int i;
            int j;
            int frozen;
            double dist2;
        };
        std::vector<Key> keys;
        keys.reserve(found.size());
        const int nm = static_cast<int>(n_moving_);
        for (const auto& pair: found) {
            int i = pair.i;
            int j = pair.j;
            if (i >= nm && j >= nm) continue;
            if (i >= nm || (j < nm && i > j)) std::swap(i, j);
            const int frozen = j >= nm ? 1 : 0;
            keys.push_back({i, frozen ? j - nm : j, frozen, pair.dist2});
        }
        std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) {
            if (a.i != b.i) return a.i < b.i;
            if (a.frozen != b.frozen) return a.frozen < b.frozen;
            if (a.j != b.j) return a.j < b.j;
            return a.dist2 < b.dist2;
        });
        keys.erase(std::unique(keys.begin(), keys.end(),
                               [](const Key& a, const Key& b) {
                                   return a.i == b.i && a.j == b.j &&
                                          a.frozen == b.frozen;
                               }),
                   keys.end());
        out.reserve(keys.size());
        for (const auto& key: keys) {
            const double* xi = xyz.data() + 3 * key.i;
            const double* xj =
                xyz.data() + 3 * (key.frozen ? nm + key.j : key.j);
            Eigen::Vector3d d, shift;
            separation(xi, xj, d, shift);
            if (d.squaredNorm() > reach2) continue;
            out.push_back({key.i, key.j, key.frozen != 0, shift});
        }
        return true;
    };
    auto same_pairs = [](const std::vector<Pair>& a,
                         const std::vector<Pair>& b) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i].i != b[i].i || a[i].j != b[i].j ||
                a[i].frozen != b[i].frozen)
                return false;
            if (a[i].shift != b[i].shift) return false;
        }
        return true;
    };
    std::vector<int> changed;
    std::vector<char> moved(static_cast<std::size_t>(n_moving_), 0);
    if (list_method_ != 0 && list.positions.size() == x.size()) {
        for (Eigen::Index i = 0; i < n_moving_; ++i) {
            if (x(3 * i) != list.positions(3 * i) ||
                x(3 * i + 1) != list.positions(3 * i + 1) ||
                x(3 * i + 2) != list.positions(3 * i + 2)) {
                changed.push_back(static_cast<int>(i));
                moved[static_cast<std::size_t>(i)] = 1;
            }
        }
    }
    const bool local_update =
        list.positions.size() == x.size() && list_method_ != 0 &&
        changed.size() <= static_cast<std::size_t>(n_moving_ / 4);
    if (local_update) {
        // Pairs that miss every changed atom stay in the list. Their stored
        // shift may already have been refreshed at an intermediate geometry,
        // including one the endpoints have since left, so it is checked
        // against the minimum image at x before the flat sum is packed.
        list_.erase(
            std::remove_if(list_.begin(), list_.end(),
                           [&](const Pair& p) {
                               return moved[static_cast<std::size_t>(p.i)] ||
                                      (!p.frozen &&
                                       moved[static_cast<std::size_t>(p.j)]);
                           }),
            list_.end());
        auto append = [&](Eigen::Index i, Eigen::Index j, bool frozen) {
            Eigen::Vector3d d, shift;
            separation(xp + 3 * i, (frozen ? fp : xp) + 3 * j, d, shift);
            if (d.squaredNorm() > reach2) return;
            list_.push_back(
                {static_cast<int>(i), static_cast<int>(j), frozen, shift});
        };
        for (Eigen::Index i = 0; i < n_moving_; ++i) {
            if (moved[static_cast<std::size_t>(i)]) {
                for (Eigen::Index j = i + 1; j < n_moving_; ++j)
                    append(i, j, false);
                for (Eigen::Index j = 0; j < n_frozen; ++j)
                    append(i, j, true);
            } else {
                for (int j: changed)
                    if (j > i) append(i, j, false);
            }
        }
        std::sort(list_.begin(), list_.end(), [](const Pair& a, const Pair& b) {
            if (a.i != b.i) return a.i < b.i;
            if (a.frozen != b.frozen) return a.frozen < b.frozen;
            return a.j < b.j;
        });
        for (auto& p: list_) {
            const double* xi = xp + 3 * p.i;
            const double* xj = p.frozen ? fp + 3 * p.j : xp + 3 * p.j;
            Eigen::Vector3d d, shift;
            separation(xi, xj, d, shift);
            // A lattice image is far outside this tolerance. The same image
            // keeps the stored shift, including a round-off from the search
            // that first wrote it.
            if ((shift - p.shift).squaredNorm() > 1e-16) p.shift = shift;
        }
    } else if (list_method_ == 0 && box_.periodic()) {
        std::vector<Pair> by_cell, by_direct;
        const bool cells_ok = cell_pairs(by_cell);
        direct_pairs(by_direct);
        // A cell edge equal to the search radius bounds the neighbouring
        // bins in each direction. The cells a search visits fill a cube
        // of that edge past the cutoff on every side. The direct loop
        // visits the upper triangle, half the atom pairs, so the cell list
        // does less work when that cube is smaller than half the periodic
        // cell. A wall-clock comparison is not a property of the model: it
        // flips with the log and then keeps a list that later geometries
        // no longer match.
        const double edge = reach;
        const double side = 2.0 * reach + edge;
        const Eigen::Vector3d axis_a(cell_[0], cell_[1], cell_[2]);
        const Eigen::Vector3d axis_b(cell_[3], cell_[4], cell_[5]);
        const Eigen::Vector3d axis_c(cell_[6], cell_[7], cell_[8]);
        const double volume = std::abs(axis_a.dot(axis_b.cross(axis_c)));
        const bool cells_cheaper =
            cells_ok && volume > 0.0 && side * side * side < 0.5 * volume;
        if (cells_cheaper && same_pairs(by_cell, by_direct)) {
            list_ = std::move(by_cell);
            list_method_ = 1;
        } else {
            list_ = std::move(by_direct);
            list_method_ = 2;
        }
    } else if (list_method_ == 1) {
        list_.clear();
        if (!cell_pairs(list_)) direct_pairs(list_);
    } else {
        list_.clear();
        direct_pairs(list_);
    }
    list.positions = x;
    list.tail_fit = -1;
    packFlatPairs(x, list);
    ++list_builds_;
    list_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
}

void PairSplineModel::packFlatPairs(const Eigen::VectorXd& x, List& list) const
{
    const double* xp = x.data();
    const double* fp = frozen_.data();
    const std::size_t n_pairs = list.pairs.size();
    list.oi.resize(n_pairs);
    list.oj.resize(n_pairs);
    list.sx.resize(n_pairs);
    list.sy.resize(n_pairs);
    list.sz.resize(n_pairs);
    list.masked.clear();
    list.masked_atoms.clear();
    // Pairs that can come within the split radius before the next rebuild,
    // then the tail. Without a split every pair is a near pair.
    const double near2 = (split_ + skin_) * (split_ + skin_);
    const int nm3 = static_cast<int>(3 * n_moving_);
    std::size_t front = 0, back = n_pairs;
    for (std::size_t i = 0; i < n_pairs; ++i) {
        auto& p = list.pairs[i];
        bool near = true;
        if (split_ > 0.0) {
            const double* xi = xp + 3 * p.i;
            const double* xj = p.frozen ? fp + 3 * p.j : xp + 3 * p.j;
            const double dx = xi[0] - xj[0] + p.shift[0];
            const double dy = xi[1] - xj[1] + p.shift[1];
            const double dz = xi[2] - xj[2] + p.shift[2];
            near = dx * dx + dy * dy + dz * dz < near2;
        }
        p.near = near;
        const std::size_t k = near ? front++ : --back;
        p.flat = static_cast<int>(k);
        list.oi[k] = 3 * p.i;
        list.oj[k] = p.frozen ? nm3 + 3 * p.j : 3 * p.j;
        list.sx[k] = p.shift[0];
        list.sy[k] = p.shift[1];
        list.sz[k] = p.shift[2];
    }
    list.n_near = front;
}

bool PairSplineModel::refreshMinimumImage(const Eigen::VectorXd& x,
                                          List& list) const
{
    const double* xp = x.data();
    const double* fp = frozen_.data();
    const double near2 = (split_ + skin_) * (split_ + skin_);
    const std::size_t n = list.pairs.size();
    std::vector<Eigen::Vector3d> shifts(n);
    bool shift_changed = false;
    bool class_changed = false;
    for (std::size_t i = 0; i < n; ++i) {
        const Pair& p = list.pairs[i];
        const double* xi = xp + 3 * p.i;
        const double* xj = p.frozen ? fp + 3 * p.j : xp + 3 * p.j;
        const Eigen::Vector3d pi(xi[0], xi[1], xi[2]);
        const Eigen::Vector3d pj(xj[0], xj[1], xj[2]);
        // Same correction rebuildList stores: xi - xj + shift is the
        // minimum-image vector from xj to xi.
        const Eigen::Vector3d shift = box_.displacement(pj, pi) - (pi - pj);
        shifts[i] = shift;
        // A new image differs by a lattice vector. A round-off in the same
        // image is far smaller and must keep the stored shift, so the tail
        // linear model stays the one built for that image.
        if ((shift - p.shift).squaredNorm() > 1e-16) shift_changed = true;
        bool near = true;
        if (split_ > 0.0) {
            const double dx = xi[0] - xj[0] + shift[0];
            const double dy = xi[1] - xj[1] + shift[1];
            const double dz = xi[2] - xj[2] + shift[2];
            near = dx * dx + dy * dy + dz * dz < near2;
        }
        if (near != p.near) class_changed = true;
    }
    // split+skin was measured at the rebuild origin. Repacking at a drifted
    // geometry would put a pair into a tail model built for a different
    // set, and a later step inside the skin can bring that pair back across
    // the split while the model stands. Rebuild instead.
    if (class_changed) return false;
    if (!shift_changed) return true;
    for (std::size_t i = 0; i < n; ++i) {
        Pair& p = list.pairs[i];
        if ((shifts[i] - p.shift).squaredNorm() <= 1e-16) continue;
        p.shift = shifts[i];
        const std::size_t k = static_cast<std::size_t>(p.flat);
        list.sx[k] = p.shift[0];
        list.sy[k] = p.shift[1];
        list.sz[k] = p.shift[2];
    }
    list.tail_fit = -1;
    return true;
}

PairSplineModel::List& PairSplineModel::ensureList(const Eigen::VectorXd& x,
                                                   int slot) const
{
    if (slot < 0) slot = 0;
    if (static_cast<int>(lists_.size()) <= slot)
        lists_.resize(static_cast<std::size_t>(slot) + 1);
    List& list = lists_[static_cast<std::size_t>(slot)];
    if (list.positions.size() == x.size()) {
        double moved = 0.0;
        for (Eigen::Index i = 0; i < n_moving_; ++i)
            moved = std::max(
                moved, (x.segment<3>(3 * i) - list.positions.segment<3>(3 * i))
                           .norm());
        // Membership stays inside the skin. The image and the near/tail
        // partition do not: a shorter step can cross a cell face or the
        // split, and a later step can return to this origin with the shift
        // taken on the way still stored. moved == 0 is that return.
        if (moved < 0.5 * skin_) {
            if (!refreshMinimumImage(x, list)) rebuildList(x, list);
            return list;
        }
    }
    rebuildList(x, list);
    return list;
}

bool PairSplineModel::separation(const Pair& p, const Eigen::VectorXd& x,
                                 Eigen::Vector3d& d, double& r) const
{
    const Eigen::Vector3d xj =
        p.frozen ? Eigen::Vector3d(frozen_.segment<3>(3 * p.j))
                 : Eigen::Vector3d(x.segment<3>(3 * p.j));
    d = x.segment<3>(3 * p.i) - xj + p.shift;
    r = d.norm();
    return r >= r_min_ && r < r_cut_;
}

void PairSplineModel::features(const Eigen::VectorXd& x, Eigen::VectorXd& phi,
                               Eigen::MatrixXd& dphi, int slot) const
{
    const auto& list_ = ensureList(x, slot).pairs;
    phi.setZero(n_basis_);
    dphi.setZero(3 * n_moving_, n_basis_);
    Eigen::Vector3d d;
    double r;
    int first;
    double b[4], db[4], d2b[4];
    for (const auto& p: list_) {
        if (!separation(p, x, d, r)) continue;
        basis(r, first, b, db, d2b);
        // r == 0 has no direction. The envelope value is finite there.
        const double inv_r = r > 0.0 ? 1.0 / r : 0.0;
        const Eigen::Vector3d n = d * inv_r;
        for (int k = 0; k < 4; ++k) {
            const int index = first + k;
            if (index < 0 || index >= n_basis_) continue;
            phi(index) += b[k];
            const Eigen::Vector3d g = db[k] * n;
            dphi.block<3, 1>(3 * p.i, index) += g;
            if (!p.frozen) dphi.block<3, 1>(3 * p.j, index) -= g;
        }
    }
}

void PairSplineModel::observe(const Eigen::VectorXd& x, double energy,
                              const Eigen::VectorXd& gradient, int slot)
{
    if (x.size() != 3 * n_moving_ || gradient.size() != x.size()) return;
    if (!std::isfinite(energy) || !x.allFinite() || !gradient.allFinite())
        return;
    Eigen::VectorXd phi;
    Eigen::MatrixXd dphi;
    features(x, phi, dphi, slot);
    const Eigen::Index m = n_basis_ + 1;
    // Energy row: [1, phi].
    Eigen::VectorXd row(m);
    row(0) = 1.0;
    row.tail(n_basis_) = phi;
    ete_ += row * row.transpose();
    ety_ += energy * row;
    // Gradient rows: [0, dphi_i].
    gtg_.selfadjointView<Eigen::Lower>().rankUpdate(dphi.transpose());
    gty_ += dphi.transpose() * gradient;
    sum_g2_ += gradient.squaredNorm();
    n_gradient_rows_ += gradient.size();
    ++n_obs_;
}

bool PairSplineModel::fit()
{
    if (n_obs_ == 0) return false;
    const Eigen::Index m = n_basis_ + 1;
    const double we = 1.0 / (noise_energy_ * noise_energy_);
    const double wg = 1.0 / (noise_gradient_ * noise_gradient_);
    Eigen::MatrixXd A = we * ete_;
    const Eigen::MatrixXd gtg = gtg_.selfadjointView<Eigen::Lower>();
    A.block(1, 1, n_basis_, n_basis_) += wg * gtg;
    Eigen::VectorXd rhs = we * ety_;
    rhs.tail(n_basis_) += wg * gty_;
    // Weight prior and a second-difference curvature prior along the knots.
    const double pw = 1.0 / (prior_weight_ * prior_weight_);
    const double pc = 1.0 / (prior_curvature_ * prior_curvature_);
    for (Eigen::Index k = 1; k < m; ++k)
        A(k, k) += pw;
    for (Eigen::Index k = 1; k + 2 < m; ++k) {
        Eigen::Vector3d d(1.0, -2.0, 1.0);
        A.block<3, 3>(k, k) += pc * (d * d.transpose());
    }
    A(0, 0) += 1e-12;
    Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
    if (ldlt.info() != Eigen::Success) return false;
    const Eigen::VectorXd solved = ldlt.solve(rhs);
    if (!solved.allFinite()) return false;
    weights_ = solved;
    ready_ = true;
    ++fit_count_;
    tabulate();
    const Eigen::VectorXd w = weights_.tail(n_basis_);
    const double ss = sum_g2_ - 2.0 * w.dot(gty_) + w.dot(gtg * w);
    gradient_residual_ =
        n_gradient_rows_ > 0 && ss > 0.0
            ? std::sqrt(ss / static_cast<double>(n_gradient_rows_))
            : 0.0;
    return true;
}

void PairSplineModel::loadCoordinates(const Eigen::VectorXd& x) const
{
    const std::size_t nm3 = static_cast<std::size_t>(3 * n_moving_);
    const std::size_t nf3 = static_cast<std::size_t>(frozen_.size());
    if (xall_.size() != nm3 + nf3) {
        xall_.resize(nm3 + nf3);
        std::copy(frozen_.data(), frozen_.data() + nf3, xall_.data() + nm3);
    }
    std::copy(x.data(), x.data() + nm3, xall_.data());
}

void PairSplineModel::sumRange(List& list, std::size_t begin, std::size_t end,
                               double& e, double* gp) const
{
    if (begin >= end || table_.empty()) return;
    const double* X = xall_.data();
    const int* oi = list.oi.data();
    const int* oj = list.oj.data();
    const double* sx = list.sx.data();
    const double* sy = list.sy.data();
    const double* sz = list.sz.data();
    const double* coef = table_.front().data();
    const int n_intervals = static_cast<int>(table_.size());
    const int nm3 = static_cast<int>(3 * n_moving_);
    const double rmin2 = r_min_ * r_min_, rcut2 = r_cut_ * r_cut_;
    const double r_min = r_min_, inv_h = 1.0 / h_;
    double esum = 0.0;
    std::size_t k = begin;
#if defined(__AVX2__)
    const __m256d vr_min = _mm256_set1_pd(r_min);
    const __m256d vinv_h = _mm256_set1_pd(inv_h);
    for (; k + 4 <= end; k += 4) {
        alignas(32) double dxs[4], dys[4], dzs[4];
        int as[4], bs[4];
        for (int lane = 0; lane < 4; ++lane) {
            const std::size_t slot = k + static_cast<std::size_t>(lane);
            as[lane] = oi[slot];
            bs[lane] = oj[slot];
            dxs[lane] = X[as[lane]] - X[bs[lane]] + sx[slot];
            dys[lane] = X[as[lane] + 1] - X[bs[lane] + 1] + sy[slot];
            dzs[lane] = X[as[lane] + 2] - X[bs[lane] + 2] + sz[slot];
        }
        const __m256d dx = _mm256_load_pd(dxs);
        const __m256d dy = _mm256_load_pd(dys);
        const __m256d dz = _mm256_load_pd(dzs);
        const __m256d r2v = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
            _mm256_mul_pd(dz, dz));
        const __m256d rv = _mm256_sqrt_pd(r2v);
        const __m256d tv = _mm256_mul_pd(_mm256_sub_pd(rv, vr_min), vinv_h);
        alignas(32) double r2s[4], rs[4], ts[4];
        _mm256_store_pd(r2s, r2v);
        _mm256_store_pd(rs, rv);
        _mm256_store_pd(ts, tv);
        for (int lane = 0; lane < 4; ++lane) {
            if (!pairInRange(r2s[lane], rmin2, rcut2)) continue;
            const double t = ts[lane];
            int idx = 0;
            if (!splineInterval(t, static_cast<std::size_t>(n_intervals), idx))
                continue;
            const double v = t - static_cast<double>(idx);
            const double* c = coef + 4 * idx;
            double phi = c[0] + v * (c[1] + v * (c[2] + v * c[3]));
            double dphi = (c[1] + v * (2.0 * c[2] + 3.0 * c[3] * v)) * inv_h;
            double unused = 0.0;
            applyEnvelope(rs[lane], phi, dphi, unused);
            esum += phi;
            // r == 0 has no direction. Keep the finite value, skip the force.
            if (!gp || !(rs[lane] > 0.0)) continue;
            const double s = dphi / rs[lane];
            const double gx = s * dxs[lane], gy = s * dys[lane],
                         gz = s * dzs[lane];
            double* gi = gp + as[lane];
            gi[0] += gx;
            gi[1] += gy;
            gi[2] += gz;
            if (bs[lane] < nm3) {
                double* gj = gp + bs[lane];
                gj[0] -= gx;
                gj[1] -= gy;
                gj[2] -= gz;
            }
        }
    }
#endif
    for (; k < end; ++k) {
        const int a = oi[k];
        const int b = oj[k];
        const double dx = X[a] - X[b] + sx[k];
        const double dy = X[a + 1] - X[b + 1] + sy[k];
        const double dz = X[a + 2] - X[b + 2] + sz[k];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (!pairInRange(r2, rmin2, rcut2)) continue;
        const double r = std::sqrt(r2);
        const double t = (r - r_min) * inv_h;
        int idx = 0;
        if (!splineInterval(t, static_cast<std::size_t>(n_intervals), idx))
            continue;
        const double v = t - static_cast<double>(idx);
        const double* c = coef + 4 * idx;
        double phi = c[0] + v * (c[1] + v * (c[2] + v * c[3]));
        double dphi = (c[1] + v * (2.0 * c[2] + 3.0 * c[3] * v)) * inv_h;
        double unused = 0.0;
        applyEnvelope(r, phi, dphi, unused);
        esum += phi;
        // r == 0 has no direction. Keep the finite value, skip the force.
        if (!gp || !(r > 0.0)) continue;
        const double s = dphi / r;
        const double gx = s * dx, gy = s * dy, gz = s * dz;
        double* gi = gp + a;
        gi[0] += gx;
        gi[1] += gy;
        gi[2] += gz;
        if (b < nm3) {
            double* gj = gp + b;
            gj[0] -= gx;
            gj[1] -= gy;
            gj[2] -= gz;
        }
    }
    e += esum;
}

void PairSplineModel::sumIndexed(const List& list,
                                 const std::vector<int>& index, double& e,
                                 double* gp) const
{
    if (index.empty() || table_.empty()) return;
    const double* X = xall_.data();
    const int* oi = list.oi.data();
    const int* oj = list.oj.data();
    const double* sx = list.sx.data();
    const double* sy = list.sy.data();
    const double* sz = list.sz.data();
    const double* coef = table_.front().data();
    const int n_intervals = static_cast<int>(table_.size());
    const int nm3 = static_cast<int>(3 * n_moving_);
    const double rmin2 = r_min_ * r_min_, rcut2 = r_cut_ * r_cut_;
    const double r_min = r_min_, inv_h = 1.0 / h_;
    double esum = 0.0;
    for (const int k: index) {
        const int a = oi[static_cast<std::size_t>(k)];
        const int b = oj[static_cast<std::size_t>(k)];
        const double dx = X[a] - X[b] + sx[static_cast<std::size_t>(k)];
        const double dy = X[a + 1] - X[b + 1] + sy[static_cast<std::size_t>(k)];
        const double dz = X[a + 2] - X[b + 2] + sz[static_cast<std::size_t>(k)];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (!pairInRange(r2, rmin2, rcut2)) continue;
        const double r = std::sqrt(r2);
        const double t = (r - r_min) * inv_h;
        int idx = 0;
        if (!splineInterval(t, static_cast<std::size_t>(n_intervals), idx))
            continue;
        const double v = t - static_cast<double>(idx);
        const double* c = coef + 4 * idx;
        double phi = c[0] + v * (c[1] + v * (c[2] + v * c[3]));
        double dphi = (c[1] + v * (2.0 * c[2] + 3.0 * c[3] * v)) * inv_h;
        double unused = 0.0;
        applyEnvelope(r, phi, dphi, unused);
        esum += phi;
        // r == 0 has no direction. Keep the finite value, skip the force.
        if (!gp || !(r > 0.0)) continue;
        const double s = dphi / r;
        const double gx = s * dx, gy = s * dy, gz = s * dz;
        double* gi = gp + a;
        gi[0] += gx;
        gi[1] += gy;
        gi[2] += gz;
        if (b < nm3) {
            double* gj = gp + b;
            gj[0] -= gx;
            gj[1] -= gy;
            gj[2] -= gz;
        }
    }
    e += esum;
}

double PairSplineModel::maskedEnergy(const Eigen::VectorXd& x,
                                     const std::vector<char>& atom_mask,
                                     Eigen::VectorXd* gradient, int slot) const
{
    if (gradient) gradient->setZero(x.size());
    if (!ready_ || x.size() != 3 * n_moving_ ||
        atom_mask.size() != static_cast<std::size_t>(n_moving_))
        return 0.0;
    List& list = ensureList(x, slot);
    loadCoordinates(x);
    if (list.masked_atoms != atom_mask) {
        const int nm3 = static_cast<int>(3 * n_moving_);
        list.masked.clear();
        for (int k = 0; k < static_cast<int>(list.oi.size()); ++k) {
            const int a = list.oi[static_cast<std::size_t>(k)] / 3;
            const int b = list.oj[static_cast<std::size_t>(k)];
            if (atom_mask[static_cast<std::size_t>(a)] ||
                (b < nm3 && atom_mask[static_cast<std::size_t>(b / 3)]))
                list.masked.push_back(k);
        }
        list.masked_atoms = atom_mask;
    }
    double e = 0.0;
    sumIndexed(list, list.masked, e, gradient ? gradient->data() : nullptr);
    return e;
}

double PairSplineModel::energy(const Eigen::VectorXd& x,
                               Eigen::VectorXd* gradient, int slot) const
{
    if (gradient) gradient->setZero(x.size());
    if (!ready_ || x.size() != 3 * n_moving_) return 0.0;
    List& list = ensureList(x, slot);
    loadCoordinates(x);
    const std::size_t n_pairs = list.oi.size();
    double* gp = gradient ? gradient->data() : nullptr;
    if (list.n_near >= n_pairs) {
        double e = weights_(0);
        sumRange(list, 0, n_pairs, e, gp);
        return e;
    }
    // Tail pairs change slowly: their sum is held as a linear model of the
    // geometry it was taken at, so the surrogate stays one fixed function
    // between refreshes.
    bool stale = list.tail_fit != fit_count_ ||
                 list.tail_positions.size() != x.size() ||
                 list.tail_gradient.size() != x.size();
    if (!stale && tail_refresh_ > 0.0) {
        for (Eigen::Index i = 0; i < n_moving_ && !stale; ++i)
            stale =
                (x.segment<3>(3 * i) - list.tail_positions.segment<3>(3 * i))
                    .squaredNorm() > tail_refresh_ * tail_refresh_;
    }
    if (stale) {
        list.tail_energy = 0.0;
        list.tail_gradient.setZero(x.size());
        sumRange(list, list.n_near, n_pairs, list.tail_energy,
                 list.tail_gradient.data());
        list.tail_positions = x;
        list.tail_fit = fit_count_;
    }
    double e = weights_(0) + list.tail_energy +
               list.tail_gradient.dot(x - list.tail_positions);
    if (gradient) *gradient = list.tail_gradient;
    sumRange(list, 0, list.n_near, e, gp);
    return e;
}

double PairSplineModel::partialEnergy(const Eigen::VectorXd& x,
                                      const std::vector<char>& atom_mask,
                                      Eigen::VectorXd* gradient, int slot) const
{
    if (gradient) gradient->setZero(x.size());
    if (!ready_ || x.size() != 3 * n_moving_ ||
        atom_mask.size() != static_cast<std::size_t>(n_moving_))
        return 0.0;
    const auto& list_ = ensureList(x, slot).pairs;
    double e = 0.0;
    Eigen::Vector3d d;
    double r;
    int first;
    double b[4], db[4], d2b[4];
    for (const auto& p: list_) {
        const bool mi = atom_mask[static_cast<std::size_t>(p.i)] != 0;
        const bool mj =
            !p.frozen && atom_mask[static_cast<std::size_t>(p.j)] != 0;
        if (!mi && !mj) continue;
        if (!separation(p, x, d, r)) continue;
        basis(r, first, b, db, d2b);
        double phi = 0.0, dphi = 0.0;
        for (int k = 0; k < 4; ++k) {
            const int index = first + k;
            if (index < 0 || index >= n_basis_) continue;
            phi += weights_(1 + index) * b[k];
            dphi += weights_(1 + index) * db[k];
        }
        e += phi;
        if (gradient && r > 0.0) {
            const Eigen::Vector3d g = (dphi / r) * d;
            if (mi) gradient->segment<3>(3 * p.i) += g;
            if (mj) gradient->segment<3>(3 * p.j) -= g;
        }
    }
    return e;
}

Eigen::MatrixXd PairSplineModel::hessian(const Eigen::VectorXd& x,
                                         const std::vector<Eigen::Index>& dofs,
                                         int slot) const
{
    const Eigen::Index n = static_cast<Eigen::Index>(dofs.size());
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n, n);
    if (!ready_ || x.size() != 3 * n_moving_) return H;
    const auto& list_ = ensureList(x, slot).pairs;
    // Atom -> first row of its block in H, or -1 when absent. Only whole
    // atoms are supported; a partial atom contributes its present rows.
    std::vector<Eigen::Index> row_of(static_cast<std::size_t>(x.size()), -1);
    for (Eigen::Index k = 0; k < n; ++k)
        row_of[static_cast<std::size_t>(dofs[k])] = k;
    Eigen::Vector3d d;
    double r;
    for (const auto& p: list_) {
        if (!separation(p, x, d, r) || !(r > 0.0)) continue;
        double phi, dphi, d2phi;
        radial(r, phi, dphi, d2phi);
        const Eigen::Vector3d nvec = d / r;
        const Eigen::Matrix3d block =
            d2phi * (nvec * nvec.transpose()) +
            (dphi / r) *
                (Eigen::Matrix3d::Identity() - nvec * nvec.transpose());
        const auto add = [&](int ai, int aj, double sign) {
            for (int a = 0; a < 3; ++a) {
                const Eigen::Index ra =
                    row_of[static_cast<std::size_t>(3 * ai + a)];
                if (ra < 0) continue;
                for (int c = 0; c < 3; ++c) {
                    const Eigen::Index rc =
                        row_of[static_cast<std::size_t>(3 * aj + c)];
                    if (rc < 0) continue;
                    H(ra, rc) += sign * block(a, c);
                }
            }
        };
        add(p.i, p.i, 1.0);
        if (!p.frozen) {
            add(p.j, p.j, 1.0);
            add(p.i, p.j, -1.0);
            add(p.j, p.i, -1.0);
        }
    }
    return H;
}

}  // namespace neb
}  // namespace gpr
