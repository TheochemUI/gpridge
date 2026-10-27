// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "PairSplineModel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_map>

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

}  // namespace

PairSplineModel::PairSplineModel(Eigen::Index n_moving,
                                 Eigen::VectorXd frozen_positions,
                                 const std::array<double, 9>& cell,
                                 double r_min, double r_cut, double spacing)
    : n_moving_(n_moving),
      frozen_(std::move(frozen_positions)),
      box_(cell),
      r_min_(r_min),
      r_cut_(r_cut),
      h_(spacing > 0.0 ? spacing : 0.25)
{
    if (!(r_cut_ > r_min_)) r_cut_ = r_min_ + 4.0 * h_;
    // An orthorhombic periodic cell gets the inline minimum image.
    const bool diagonal = cell[1] == 0.0 && cell[2] == 0.0 && cell[3] == 0.0 &&
                          cell[5] == 0.0 && cell[6] == 0.0 && cell[7] == 0.0;
    orthorhombic_ = diagonal && cell[0] > 0.0 && cell[4] > 0.0 && cell[8] > 0.0;
    edge_ = {cell[0], cell[4], cell[8]};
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
        if (orthorhombic_) {
            double r2 = 0.0;
            for (int k = 0; k < 3; ++k) {
                double raw = a[k] - b[k];
                raw -= std::round(raw / edge_[k]) * edge_[k];
                r2 += raw * raw;
            }
            return r2;
        }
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
    const int k = static_cast<int>(t);
    if (t < 0.0 || k >= static_cast<int>(table_.size())) return false;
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
    if (!ready_ || r < r_min_ || r >= r_cut_) return;
    (void)lookup(r, phi, dphi, d2phi);
}

void PairSplineModel::rebuildList(const Eigen::VectorXd& x, List& list) const
{
    const auto t0 = std::chrono::steady_clock::now();
    auto& list_ = list.pairs;
    list_.clear();
    const double reach = r_cut_ + skin_;
    const double reach2 = reach * reach;
    const Eigen::Index n_frozen = frozen_.size() / 3;
    const double* xp = x.data();
    const double* fp = frozen_.data();
    // Minimum-image separation xi - xj and the lattice shift that realises it.
    auto separation = [&](const double* xi, const double* xj,
                          Eigen::Vector3d& d, Eigen::Vector3d& shift) {
        if (orthorhombic_) {
            for (int a = 0; a < 3; ++a) {
                const double raw = xi[a] - xj[a];
                const double n = std::round(raw / edge_[a]);
                shift[a] = -n * edge_[a];
                d[a] = raw + shift[a];
            }
            return;
        }
        const Eigen::Vector3d pi(xi[0], xi[1], xi[2]), pj(xj[0], xj[1], xj[2]);
        d = box_.displacement(pj, pi);
        shift = d - (pi - pj);
    };
    Eigen::Vector3d d, shift;
    for (Eigen::Index i = 0; i < n_moving_; ++i) {
        const double* xi = xp + 3 * i;
        for (Eigen::Index j = i + 1; j < n_moving_; ++j) {
            separation(xi, xp + 3 * j, d, shift);
            if (d.squaredNorm() > reach2) continue;
            list_.push_back(
                {static_cast<int>(i), static_cast<int>(j), false, shift});
        }
        for (Eigen::Index j = 0; j < n_frozen; ++j) {
            separation(xi, fp + 3 * j, d, shift);
            if (d.squaredNorm() > reach2) continue;
            list_.push_back(
                {static_cast<int>(i), static_cast<int>(j), true, shift});
        }
    }
    list.positions = x;
    list.tail_fit = -1;
    // Flat arrays in two blocks: pairs that can come within the split
    // radius before the next rebuild, then the tail. Without a split every
    // pair is a near pair.
    const std::size_t n_pairs = list_.size();
    list.oi.resize(n_pairs);
    list.oj.resize(n_pairs);
    list.sx.resize(n_pairs);
    list.sy.resize(n_pairs);
    list.sz.resize(n_pairs);
    list.masked.clear();
    list.masked_atoms.clear();
    const double near2 = (split_ + skin_) * (split_ + skin_);
    const int nm3 = static_cast<int>(3 * n_moving_);
    std::size_t front = 0, back = n_pairs;
    for (const auto& p: list_) {
        bool near = true;
        if (split_ > 0.0) {
            const double* xi = xp + 3 * p.i;
            const double* xj = p.frozen ? fp + 3 * p.j : xp + 3 * p.j;
            const double dx = xi[0] - xj[0] + p.shift[0];
            const double dy = xi[1] - xj[1] + p.shift[1];
            const double dz = xi[2] - xj[2] + p.shift[2];
            near = dx * dx + dy * dy + dz * dz < near2;
        }
        const std::size_t k = near ? front++ : --back;
        list.oi[k] = 3 * p.i;
        list.oj[k] = p.frozen ? nm3 + 3 * p.j : 3 * p.j;
        list.sx[k] = p.shift[0];
        list.sy[k] = p.shift[1];
        list.sz[k] = p.shift[2];
    }
    list.n_near = front;
    ++list_builds_;
    list_seconds_ +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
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
        if (moved < 0.5 * skin_) return list;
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
        const Eigen::Vector3d n = d / r;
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
    weights_ = ldlt.solve(rhs);
    if (!weights_.allFinite()) return false;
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
    for (std::size_t k = begin; k < end; ++k) {
        const int a = oi[k];
        const int b = oj[k];
        const double dx = X[a] - X[b] + sx[k];
        const double dy = X[a + 1] - X[b + 1] + sy[k];
        const double dz = X[a + 2] - X[b + 2] + sz[k];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < rmin2 || r2 >= rcut2) continue;
        const double r = std::sqrt(r2);
        const double t = (r - r_min) * inv_h;
        const int idx = static_cast<int>(t);
        if (t < 0.0 || idx >= n_intervals) continue;
        const double v = t - static_cast<double>(idx);
        const double* c = coef + 4 * idx;
        esum += c[0] + v * (c[1] + v * (c[2] + v * c[3]));
        if (!gp) continue;
        const double s = (c[1] + v * (2.0 * c[2] + 3.0 * c[3] * v)) * inv_h / r;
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
        const int a = oi[k];
        const int b = oj[k];
        const double dx = X[a] - X[b] + sx[k];
        const double dy = X[a + 1] - X[b + 1] + sy[k];
        const double dz = X[a + 2] - X[b + 2] + sz[k];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < rmin2 || r2 >= rcut2) continue;
        const double r = std::sqrt(r2);
        const double t = (r - r_min) * inv_h;
        const int idx = static_cast<int>(t);
        if (t < 0.0 || idx >= n_intervals) continue;
        const double v = t - static_cast<double>(idx);
        const double* c = coef + 4 * idx;
        esum += c[0] + v * (c[1] + v * (c[2] + v * c[3]));
        if (!gp) continue;
        const double s = (c[1] + v * (2.0 * c[2] + 3.0 * c[3] * v)) * inv_h / r;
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
    if (gradient && gradient->size() != x.size()) gradient->setZero(x.size());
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
        if (gradient) {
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
        if (!separation(p, x, d, r)) continue;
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
