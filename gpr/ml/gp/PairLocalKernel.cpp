// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "PairLocalKernel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "../../../backend/Macros.h"
#include "../../auxiliary/MinImage.h"
#include "../../auxiliary/PairCutoff.h"
#include "../../numerics/PortableMath.h"

namespace gpr {
namespace pairlocal {

namespace {
bool activePairtype(const AtomsConfiguration& configuration, Index_t pt)
{
    if (pt == static_cast<Index_t>(EMPTY)) return false;
    return pt < configuration.n_pt;
}
}  // namespace

bool buildGeometry(const AtomsConfiguration& configuration,
                   const Eigen::MatrixXd& positions, Geometry& geometry)
{
    return buildGeometry(configuration, positions, geometry, 0.0);
}

bool buildGeometry(const AtomsConfiguration& configuration,
                   const Eigen::MatrixXd& positions, Geometry& geometry,
                   double far_radius)
{
    geometry = Geometry{};
    const Eigen::Index n_mov = configuration.atoms_mov.type.size();
    const Eigen::Index n_fro = configuration.atoms_froz_active.type.size();
    const Eigen::Index n_conf = positions.rows();
    const Eigen::Index dof = 3 * n_mov;
    if (n_conf <= 0 || n_mov <= 0 || positions.cols() < dof ||
        configuration.n_pt <= 0)
        return false;
    if (far_radius > 0.0) {
        const auto rows = radialPairFeatures(positions.leftCols(dof),
                                             configuration, far_radius);
        if (rows.size() != static_cast<std::size_t>(n_conf) || rows.empty())
            return false;
        const Eigen::Index features = rows.front().size();
        geometry.n_conf = n_conf;
        geometry.dof = dof;
        geometry.n_pt = configuration.n_pt;
        geometry.q.resize(n_conf, features);
        geometry.grad.resize(n_conf, 3 * features);
        for (const auto& feature: rows.front()) {
            const Eigen::Index first = feature.first;
            const Eigen::Index second = feature.second;
            if (first < 0 || first >= n_mov || feature.type < 0 ||
                feature.type >= configuration.n_pt) {
                geometry = Geometry{};
                return false;
            }
            // Frozen atoms and far-field modes both sit at or past the moving
            // range. Modes use synthetic indices past the frozen atoms. Both
            // encode as a negative partner so the Cartesian gradient stays on
            // the moving atom.
            const Eigen::Index partner =
                second < n_mov ? second : -1 - (second - n_mov);
            geometry.pairs.push_back({first, partner, feature.type});
        }
        for (Eigen::Index c = 0; c < n_conf; ++c) {
            if (static_cast<Eigen::Index>(rows[c].size()) != features)
                throw std::logic_error(
                    "far-field feature vocabulary changed across rows");
            for (Eigen::Index f = 0; f < features; ++f) {
                geometry.q(c, f) = rows[c][f].value;
                geometry.grad.block(c, 3 * f, 1, 3) =
                    rows[c][f].gradient.transpose();
            }
        }
        if ((geometry.q.size() > 0 && !geometry.q.allFinite()) ||
            (geometry.grad.size() > 0 && !geometry.grad.allFinite())) {
            geometry = Geometry{};
            return false;
        }
        geometry.valid = true;
        return true;
    }
    std::vector<Pair> pairs;
    pairs.reserve(
        static_cast<std::size_t>(n_mov * (n_mov - 1) / 2 + n_mov * n_fro));
    for (Eigen::Index j = 0; j + 1 < n_mov; ++j) {
        for (Eigen::Index i = j + 1; i < n_mov; ++i) {
            const Index_t pt =
                configuration.pairtype(configuration.atoms_mov.type(0, i),
                                       configuration.atoms_mov.type(0, j));
            if (!activePairtype(configuration, pt)) continue;
            pairs.push_back(Pair{i, j, static_cast<Eigen::Index>(pt)});
        }
    }
    for (Eigen::Index j = 0; j < n_mov; ++j) {
        for (Eigen::Index i = 0; i < n_fro; ++i) {
            const Index_t pt = configuration.pairtype(
                configuration.atoms_froz_active.type(0, i),
                configuration.atoms_mov.type(0, j));
            if (!activePairtype(configuration, pt)) continue;
            // The frozen partner is encoded below the moving range.
            pairs.push_back(Pair{j, -1 - i, static_cast<Eigen::Index>(pt)});
        }
    }
    const Eigen::Index n_pairs = static_cast<Eigen::Index>(pairs.size());
    if (n_pairs == 0) return false;

    const geometry::PairBox box(configuration.cell);
    const PairCutoff cutoff(configuration.pair_cutoff,
                            configuration.pair_cutoff_width);
    geometry.q.resize(n_conf, n_pairs);
    geometry.grad.resize(n_conf, 3 * n_pairs);
    const auto& frozen = configuration.atoms_froz_active.positions;
    for (Eigen::Index c = 0; c < n_conf; ++c) {
        for (Eigen::Index f = 0; f < n_pairs; ++f) {
            const Pair& pair = pairs[static_cast<std::size_t>(f)];
            const Eigen::Vector3d xa =
                positions.block(c, 3 * pair.first, 1, 3).transpose();
            Eigen::Vector3d xb;
            if (pair.second >= 0) {
                xb = positions.block(c, 3 * pair.second, 1, 3).transpose();
            } else {
                const Eigen::Index frozen_index = -1 - pair.second;
                xb = Eigen::Vector3d(frozen.data() + 3 * frozen_index);
            }
            // Displacement from the partner to the first atom, so the
            // gradient of 1 / r with respect to the first atom is
            // -delta / r^3.
            const Eigen::Vector3d delta = box.displacement(xb, xa);
            const double r = delta.norm();
            if (!(r > 0.0) || !std::isfinite(r)) {
                geometry = Geometry{};
                return false;
            }
            if (configuration.pair_cutoff > 0.0) {
                const auto radial = cutoff(r);
                geometry.q(c, f) = radial.value;
                geometry.grad.block(c, 3 * f, 1, 3) =
                    (radial.first * (delta / r)).transpose();
            } else {
                const double inv_r = 1.0 / r;
                const double inv_r3 = inv_r * inv_r * inv_r;
                geometry.q(c, f) = inv_r;
                geometry.grad.block(c, 3 * f, 1, 3) =
                    (-delta * inv_r3).transpose();
            }
            if (!std::isfinite(geometry.q(c, f)) ||
                !geometry.grad.block(c, 3 * f, 1, 3).allFinite()) {
                geometry = Geometry{};
                return false;
            }
        }
    }
    geometry.n_conf = n_conf;
    geometry.dof = dof;
    geometry.n_pt = configuration.n_pt;
    geometry.pairs = std::move(pairs);
    geometry.valid = true;
    return true;
}

Weights weightsFromLogParameters(const Eigen::VectorXd& theta,
                                 Eigen::Index n_pt)
{
    Weights weights;
    if (theta.size() < 2 || n_pt <= 0) return weights;
    if (!std::isfinite(theta(0))) return weights;
    weights.scalar_length = theta.size() == 2 && n_pt > 1;
    if (!weights.scalar_length && theta.size() != 1 + n_pt) return weights;
    weights.magnitude = numerics::exp(theta(0));
    if (!std::isfinite(weights.magnitude)) return weights;
    weights.inverse_square.resize(n_pt);
    for (Eigen::Index t = 0; t < n_pt; ++t) {
        const double log_length =
            weights.scalar_length ? theta(1) : theta(1 + t);
        if (std::isnan(log_length)) return weights;
        const double w = numerics::exp(-2.0 * log_length);
        if (!std::isfinite(w)) return weights;
        weights.inverse_square(t) = w;
    }
    weights.valid = true;
    return weights;
}

TileEvaluator::TileEvaluator(const Geometry& geometry, const Weights& weights)
    : TileEvaluator(geometry, geometry, weights)
{
}

TileEvaluator::TileEvaluator(const Geometry& left, const Geometry& right,
                             const Weights& weights)
    : TileEvaluator(left, right, weights, {})
{
}

TileEvaluator::TileEvaluator(const Geometry& geometry, const Weights& weights,
                             const std::vector<Eigen::Index>& derivative_groups)
    : TileEvaluator(geometry, geometry, weights, derivative_groups)
{
}

TileEvaluator::TileEvaluator(const Geometry& left, const Geometry& right,
                             const Weights& weights,
                             const std::vector<Eigen::Index>& derivative_groups)
    : geometry_(left),
      right_(right),
      weights_(weights),
      derivative_groups_(derivative_groups)
{
    i_ = -1;
    j_ = -1;
    Eigen::Index group_count = left.n_pt;
    if (!derivative_groups_.empty()) {
        if (derivative_groups_.size() != static_cast<std::size_t>(left.n_pt))
            throw std::invalid_argument("Pair derivative group count mismatch");
        std::vector<bool> seen(static_cast<std::size_t>(left.n_pt), false);
        group_count = 0;
        for (const Eigen::Index group: derivative_groups_) {
            if (group < 0 || group >= left.n_pt)
                throw std::invalid_argument("Invalid pair derivative group");
            seen[static_cast<std::size_t>(group)] = true;
            group_count = std::max(group_count, group + 1);
        }
        if (std::find(seen.begin(), seen.begin() + group_count, false) !=
            seen.begin() + group_count)
            throw std::invalid_argument(
                "Pair derivative groups are not compact");
        if (weights.scalar_length && group_count != 1)
            throw std::invalid_argument("A shared length requires one group");
    }
    length_count_ = weights.scalar_length ? 1 : group_count;
    s_t_.setZero(group_count);
    const Eigen::Index n_pairs = static_cast<Eigen::Index>(left.pairs.size());
    const Eigen::Index n_atom = left.dof / 3;
    coef_.setZero(n_pairs);
    g_.setZero(left.dof);
    h_.setZero(left.dof);
    gt_.setZero(group_count, left.dof);
    ht_.setZero(group_count, left.dof);
    prepared_pairs_.reserve(static_cast<std::size_t>(n_pairs));
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const Pair& pair = left.pairs[static_cast<std::size_t>(f)];
        if (pair.type < 0 || pair.type >= weights_.inverse_square.size())
            throw std::out_of_range("pair type");
        if (!derivative_groups_.empty() &&
            static_cast<std::size_t>(pair.type) >= derivative_groups_.size())
            throw std::out_of_range("pair type");
        const Eigen::Index group = groupIndex(pair.type);
        if (group < 0 || group >= group_count)
            throw std::out_of_range("pair derivative group");
        if (pair.first < 0 || pair.first >= n_atom || pair.second >= n_atom)
            throw std::out_of_range("pair atom");
        prepared_pairs_.push_back(PreparedPair{
            3 * pair.first,
            pair.second >= 0 ? 3 * pair.second : -1,
            group,
            weights_.inverse_square(pair.type),
        });
    }
}

void TileEvaluator::prepare(Eigen::Index i, Eigen::Index j)
{
    if (i < 0 || j < 0 || i >= geometry_.q.rows() || j >= right_.q.rows())
        throw std::out_of_range("pair tile configuration index");
    i_ = i;
    j_ = j;
    s_t_.setZero();
    gt_.setZero();
    ht_.setZero();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(prepared_pairs_.size());
    if (coef_.size() < n_pairs || geometry_.q.cols() < n_pairs ||
        right_.q.cols() < n_pairs || geometry_.grad.cols() < 3 * n_pairs ||
        right_.grad.cols() < 3 * n_pairs)
        throw std::out_of_range("pair tile feature count mismatch");
    const double* const qi = geometry_.q.row(i).data();
    const double* const qj = right_.q.row(j).data();
    const double* const gi_row = geometry_.grad.row(i).data();
    const double* const gj_row = right_.grad.row(j).data();
    double* const gt_data = gt_.data();
    double* const ht_data = ht_.data();
    const Eigen::Index dof = geometry_.dof;
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const PreparedPair& p = prepared_pairs_[static_cast<std::size_t>(f)];
        const double d = qi[f] - qj[f];
        s_t_(p.group) += p.weight * d * d;
        const double coef = 2.0 * p.weight * d;
        coef_(f) = coef;
        if (coef == 0.0) continue;
        const double* const gi = gi_row + 3 * f;
        const double* const gj = gj_row + 3 * f;
        const Eigen::Index row_base = p.group * dof;
        double* const gt_a = gt_data + row_base + p.first_off;
        double* const ht_a = ht_data + row_base + p.first_off;
        gt_a[0] += coef * gi[0];
        gt_a[1] += coef * gi[1];
        gt_a[2] += coef * gi[2];
        ht_a[0] += coef * gj[0];
        ht_a[1] += coef * gj[1];
        ht_a[2] += coef * gj[2];
        if (p.second_off >= 0) {
            double* const gt_b = gt_data + row_base + p.second_off;
            double* const ht_b = ht_data + row_base + p.second_off;
            gt_b[0] -= coef * gi[0];
            gt_b[1] -= coef * gi[1];
            gt_b[2] -= coef * gi[2];
            ht_b[0] -= coef * gj[0];
            ht_b[1] -= coef * gj[1];
            ht_b[2] -= coef * gj[2];
        }
    }
    if (s_t_.size() > 0) {
        std::copy_n(gt_data, dof, g_.data());
        std::copy_n(ht_data, dof, h_.data());
        double* const g_data = g_.data();
        double* const h_data = h_.data();
        for (Eigen::Index t = 1; t < s_t_.size(); ++t) {
            const double* const gt_t = gt_data + t * dof;
            const double* const ht_t = ht_data + t * dof;
            for (Eigen::Index k = 0; k < dof; ++k) {
                g_data[k] += gt_t[k];
                h_data[k] += ht_t[k];
            }
        }
    } else {
        g_.setZero();
        h_.setZero();
    }
    kernel_ = weights_.magnitude * numerics::exp(-s_t_.sum());
    if (!std::isfinite(kernel_) || !g_.allFinite() || !h_.allFinite())
        throw std::logic_error("non-finite pair kernel tile");
}

void TileEvaluator::tile(Eigen::Index parameter, Eigen::MatrixXd& out) const
{
    if (i_ < 0 || j_ < 0)
        throw std::logic_error("pair tile used before prepare");
    if (parameter < 0 || parameter >= parameterCount())
        throw std::out_of_range("pair kernel parameter");
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index size = dof + 1;
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(prepared_pairs_.size());
    // The four channel blocks cover every covariance entry. A covariance
    // request writes directly into the caller's reusable tile storage.
    Eigen::MatrixXd value_storage;
    Eigen::MatrixXd& value = parameter == 0 ? out : value_storage;
    value.resize(size, size);
    if (parameter != 0) out.setZero(size, size);
    value(0, 0) = kernel_;
    value.block(0, 1, 1, dof) = kernel_ * h_.transpose();
    value.block(1, 0, dof, 1) = -kernel_ * g_;
    value.block(1, 1, dof, dof).noalias() = (-kernel_) * g_ * h_.transpose();
    const double* const gi_row = geometry_.grad.row(i_).data();
    const double* const gj_row = right_.grad.row(j_).data();
    const auto add_pair_products = [&](Eigen::MatrixXd& target,
                                       const double scale,
                                       const Eigen::Index only_type) {
        double* const base = target.data();
        const Eigen::Index ld = target.outerStride();
        for (Eigen::Index f = 0; f < n_pairs; ++f) {
            const PreparedPair& p =
                prepared_pairs_[static_cast<std::size_t>(f)];
            if (p.weight == 0.0) continue;
            if (only_type >= 0 && p.group != only_type) continue;
            const double sw = scale * p.weight;
            const double* const gi = gi_row + 3 * f;
            const double* const gj = gj_row + 3 * f;
            const Eigen::Index a = 1 + p.first_off;
            if (p.second_off < 0) {
                for (Eigen::Index c = 0; c < 3; ++c) {
                    const double jc = gj[c];
                    double* const col_a = base + (a + c) * ld + a;
                    col_a[0] += sw * (gi[0] * jc);
                    col_a[1] += sw * (gi[1] * jc);
                    col_a[2] += sw * (gi[2] * jc);
                }
            } else {
                const Eigen::Index b = 1 + p.second_off;
                for (Eigen::Index c = 0; c < 3; ++c) {
                    const double jc = gj[c];
                    const double p0 = sw * (gi[0] * jc);
                    const double p1 = sw * (gi[1] * jc);
                    const double p2 = sw * (gi[2] * jc);
                    double* const col_a = base + (a + c) * ld;
                    double* const col_b = base + (b + c) * ld;
                    col_a[a] += p0;
                    col_a[a + 1] += p1;
                    col_a[a + 2] += p2;
                    col_b[a] -= p0;
                    col_b[a + 1] -= p1;
                    col_b[a + 2] -= p2;
                    col_a[b] -= p0;
                    col_a[b + 1] -= p1;
                    col_a[b + 2] -= p2;
                    col_b[b] += p0;
                    col_b[b + 1] += p1;
                    col_b[b + 2] += p2;
                }
            }
        }
    };
    add_pair_products(value, 2.0 * kernel_, -1);
    if (parameter == 0) return;
    const auto add_length = [&](const Eigen::Index t) {
        out += (2.0 * s_t_(t)) * value;
        out.block(0, 1, 1, dof) += (-2.0 * kernel_) * ht_.row(t);
        out.block(1, 0, dof, 1) += (2.0 * kernel_) * gt_.row(t).transpose();
        out.block(1, 1, dof, dof).noalias() +=
            (2.0 * kernel_) * gt_.row(t).transpose() * h_.transpose();
        out.block(1, 1, dof, dof).noalias() +=
            (2.0 * kernel_) * g_ * ht_.row(t);
        add_pair_products(out, -4.0 * kernel_, t);
    };
    if (weights_.scalar_length) {
        for (Eigen::Index t = 0; t < s_t_.size(); ++t)
            add_length(t);
    } else {
        add_length(parameter - 1);
    }
}

void TileEvaluator::directional(const Eigen::VectorXd& direction,
                                Eigen::MatrixXd& first,
                                Eigen::MatrixXd& second) const
{
    if (i_ < 0 || j_ < 0 || direction.size() != parameterCount() ||
        !direction.allFinite())
        throw std::invalid_argument(
            "Prepared pair tile and finite parameter direction required");
    const Eigen::Index dof = geometry_.dof;
    Eigen::VectorXd g1 = Eigen::VectorXd::Zero(dof), h1 = g1;
    Eigen::VectorXd g2 = g1, h2 = g1;
    double a = direction(0), b = 0.0;
    for (Eigen::Index t = 0; t < s_t_.size(); ++t) {
        const double d = direction(1 + lengthIndex(t));
        a += 2.0 * d * s_t_(t);
        b -= 4.0 * d * d * s_t_(t);
        g1.noalias() -= (2.0 * d) * gt_.row(t).transpose();
        h1.noalias() -= (2.0 * d) * ht_.row(t).transpose();
        g2.noalias() += (4.0 * d * d) * gt_.row(t).transpose();
        h2.noalias() += (4.0 * d * d) * ht_.row(t).transpose();
    }
    const double c = a * a + b;
    first.resize(dof + 1, dof + 1);
    second.resize(dof + 1, dof + 1);
    first(0, 0) = kernel_ * a;
    second(0, 0) = kernel_ * c;
    first.block(0, 1, 1, dof) = kernel_ * (a * h_ + h1).transpose();
    second.block(0, 1, 1, dof) =
        kernel_ * (c * h_ + 2.0 * a * h1 + h2).transpose();
    first.block(1, 0, dof, 1) = -kernel_ * (a * g_ + g1);
    second.block(1, 0, dof, 1) = -kernel_ * (c * g_ + 2.0 * a * g1 + g2);
    first.block(1, 1, dof, dof).noalias() =
        (-kernel_) *
        (a * g_ * h_.transpose() + g1 * h_.transpose() + g_ * h1.transpose());
    second.block(1, 1, dof, dof).noalias() =
        (-kernel_) *
        (c * g_ * h_.transpose() + (2.0 * a) * g1 * h_.transpose() +
         (2.0 * a) * g_ * h1.transpose() + g2 * h_.transpose() +
         2.0 * g1 * h1.transpose() + g_ * h2.transpose());
    const double* const gi_row = geometry_.grad.row(i_).data();
    const double* const gj_row = right_.grad.row(j_).data();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(prepared_pairs_.size());
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const PreparedPair& p = prepared_pairs_[static_cast<std::size_t>(f)];
        if (p.weight == 0.0) continue;
        const double d = direction(1 + lengthIndex(p.group));
        const double* const gi = gi_row + 3 * f;
        const double* const gj = gj_row + 3 * f;
        const double sw = 2.0 * kernel_ * p.weight;
        Eigen::Matrix3d product;
        for (Eigen::Index c = 0; c < 3; ++c) {
            const double jc = gj[c];
            product(0, c) = sw * (gi[0] * jc);
            product(1, c) = sw * (gi[1] * jc);
            product(2, c) = sw * (gi[2] * jc);
        }
        const auto add = [&](Eigen::MatrixXd& target, double scale) {
            const Eigen::Index left = 1 + p.first_off;
            target.block<3, 3>(left, left) += scale * product;
            if (p.second_off >= 0) {
                const Eigen::Index right = 1 + p.second_off;
                target.block<3, 3>(left, right) -= scale * product;
                target.block<3, 3>(right, left) -= scale * product;
                target.block<3, 3>(right, right) += scale * product;
            }
        };
        add(first, a - 2.0 * d);
        add(second, c - 4.0 * a * d + 4.0 * d * d);
    }
}

void TileEvaluator::contract(const double* W, Eigen::Index row_stride,
                             Eigen::Index col_stride, bool lower_only,
                             Eigen::VectorXd& out) const
{
    if (W == nullptr || i_ < 0 || j_ < 0)
        throw std::invalid_argument("prepared pair tile and weights required");
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index n_pt = s_t_.size();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(prepared_pairs_.size());
    out.setZero(parameterCount());
    const double* const gi_row = geometry_.grad.row(i_).data();
    const double* const gj_row = right_.grad.row(j_).data();
    // sigma_f = J_if^T W_grad J_jf, bucketed by type.
    Eigen::VectorXd sigma_t = Eigen::VectorXd::Zero(n_pt);
    if (lower_only) {
        const auto entry = [&](Eigen::Index c, Eigen::Index cc) {
            if (c < cc) std::swap(c, cc);
            return W[c * row_stride + cc * col_stride];
        };
        for (Eigen::Index f = 0; f < n_pairs; ++f) {
            const PreparedPair& p =
                prepared_pairs_[static_cast<std::size_t>(f)];
            if (p.weight == 0.0) continue;
            const double* const gi = gi_row + 3 * f;
            const double* const gj = gj_row + 3 * f;
            const Eigen::Index a = 1 + p.first_off;
            const Eigen::Index b = p.second_off >= 0 ? 1 + p.second_off : -1;
            double sigma = 0.0;
            for (Eigen::Index d = 0; d < 3; ++d) {
                const double gid = gi[d];
                for (Eigen::Index e = 0; e < 3; ++e) {
                    double weight = entry(a + d, a + e);
                    if (b >= 0)
                        weight += entry(b + d, b + e) - entry(a + d, b + e) -
                                  entry(b + d, a + e);
                    sigma += weight * gid * gj[e];
                }
            }
            sigma_t(p.group) += p.weight * sigma;
        }
        const double sigma_sum = sigma_t.sum();
        // The diagonal tile: d_f = 0, so g = h = 0 and every S_t = 0.
        out(0) = kernel_ * (W[0] + 2.0 * sigma_sum);
        for (Eigen::Index t = 0; t < n_pt; ++t)
            out(1 + lengthIndex(t)) += kernel_ * (-4.0 * sigma_t(t));
        return;
    }
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const PreparedPair& p = prepared_pairs_[static_cast<std::size_t>(f)];
        if (p.weight == 0.0) continue;
        const double* const gi = gi_row + 3 * f;
        const double* const gj = gj_row + 3 * f;
        const Eigen::Index a = 1 + p.first_off;
        double sigma = 0.0;
        if (p.second_off < 0) {
            for (Eigen::Index d = 0; d < 3; ++d) {
                const double gid = gi[d];
                const double* const ra =
                    W + (a + d) * row_stride + a * col_stride;
                for (Eigen::Index e = 0; e < 3; ++e) {
                    sigma += ra[e * col_stride] * gid * gj[e];
                }
            }
        } else {
            const Eigen::Index b = 1 + p.second_off;
            for (Eigen::Index d = 0; d < 3; ++d) {
                const double gid = gi[d];
                const double* const ra = W + (a + d) * row_stride;
                const double* const rb = W + (b + d) * row_stride;
                for (Eigen::Index e = 0; e < 3; ++e) {
                    const Eigen::Index ac = (a + e) * col_stride;
                    const Eigen::Index bc = (b + e) * col_stride;
                    const double weight =
                        ra[ac] + (rb[bc] - ra[bc] - rb[ac]);
                    sigma += weight * gid * gj[e];
                }
            }
        }
        sigma_t(p.group) += p.weight * sigma;
    }
    const double sigma_sum = sigma_t.sum();
    using Strided = Eigen::Map<const Eigen::MatrixXd, 0,
                               Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>>;
    const Strided grad_weight(
        W + row_stride + col_stride, dof, dof,
        Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(col_stride, row_stride));
    const Strided energy_row(
        W + col_stride, 1, dof,
        Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(col_stride, row_stride));
    const Strided energy_col(
        W + row_stride, dof, 1,
        Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(col_stride, row_stride));
    const Eigen::VectorXd p = grad_weight * h_;
    const Eigen::VectorXd q = grad_weight.transpose() * g_;
    const double row_h = (energy_row * h_)(0, 0);
    const double col_g = (energy_col.transpose() * g_)(0, 0);
    const double value =
        kernel_ * (W[0] + row_h - col_g - g_.dot(p) + 2.0 * sigma_sum);
    out(0) = value;
    for (Eigen::Index t = 0; t < n_pt; ++t) {
        const double row_ht = (energy_row * ht_.row(t).transpose())(0, 0);
        const double col_gt =
            (energy_col.transpose() * gt_.row(t).transpose())(0, 0);
        const double derivative =
            2.0 * s_t_(t) * value +
            kernel_ * (-2.0 * row_ht + 2.0 * col_gt + 2.0 * gt_.row(t).dot(p) +
                       2.0 * q.dot(ht_.row(t)) - 4.0 * sigma_t(t));
        out(1 + lengthIndex(t)) += derivative;
    }
}

void TileEvaluator::quadratic(const double* alpha_i, const double* alpha_j,
                              Eigen::VectorXd& out) const
{
    if (alpha_i == nullptr || alpha_j == nullptr || i_ < 0 || j_ < 0)
        throw std::invalid_argument("prepared pair tile and weights required");
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index n_pt = s_t_.size();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(prepared_pairs_.size());
    out.setZero(parameterCount());
    const Eigen::Map<const Eigen::VectorXd> ai(alpha_i + 1, dof);
    const Eigen::Map<const Eigen::VectorXd> aj(alpha_j + 1, dof);
    const double* const ai_data = alpha_i + 1;
    const double* const aj_data = alpha_j + 1;
    const double* const gi_row = geometry_.grad.row(i_).data();
    const double* const gj_row = right_.grad.row(j_).data();
    Eigen::VectorXd mixed_t = Eigen::VectorXd::Zero(n_pt);
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const PreparedPair& p = prepared_pairs_[static_cast<std::size_t>(f)];
        if (p.weight == 0.0) continue;
        const double* const gi = gi_row + 3 * f;
        const double* const gj = gj_row + 3 * f;
        double ri0 = ai_data[p.first_off];
        double ri1 = ai_data[p.first_off + 1];
        double ri2 = ai_data[p.first_off + 2];
        double rj0 = aj_data[p.first_off];
        double rj1 = aj_data[p.first_off + 1];
        double rj2 = aj_data[p.first_off + 2];
        if (p.second_off >= 0) {
            ri0 -= ai_data[p.second_off];
            ri1 -= ai_data[p.second_off + 1];
            ri2 -= ai_data[p.second_off + 2];
            rj0 -= aj_data[p.second_off];
            rj1 -= aj_data[p.second_off + 1];
            rj2 -= aj_data[p.second_off + 2];
        }
        // Match Eigen::Vector3d::dot (redux_novec_unroller<0, 3>) grouping so
        // scalar-Eigen runs preserve bit-identical marginal-likelihood
        // gradients.
        const double dot_i = gi[0] * ri0 + (gi[1] * ri1 + gi[2] * ri2);
        const double dot_j = gj[0] * rj0 + (gj[1] * rj1 + gj[2] * rj2);
        mixed_t(p.group) += p.weight * dot_i * dot_j;
    }
    const double left = alpha_i[0] - g_.dot(ai);
    const double right = alpha_j[0] + h_.dot(aj);
    const double value = kernel_ * (left * right + 2.0 * mixed_t.sum());
    out(0) = value;
    for (Eigen::Index t = 0; t < n_pt; ++t) {
        const double derivative =
            2.0 * s_t_(t) * value +
            kernel_ * (2.0 * gt_.row(t).dot(ai) * right -
                       2.0 * left * ht_.row(t).dot(aj) - 4.0 * mixed_t(t));
        out(1 + lengthIndex(t)) += derivative;
    }
}

void TileEvaluator::action(const double* vector, bool transpose,
                           Eigen::MatrixXd& out) const
{
    if (vector == nullptr || i_ < 0 || j_ < 0)
        throw std::invalid_argument("prepared pair tile and vector required");
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index groups = s_t_.size();
    const Eigen::Map<const Eigen::VectorXd> gradient(vector + 1, dof);
    const double* const grad_data = vector + 1;
    const double* const gi_row = geometry_.grad.row(i_).data();
    const double* const gj_row = right_.grad.row(j_).data();
    RowMatrixXd products = RowMatrixXd::Zero(groups, dof);
    double* const prod_data = products.data();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(prepared_pairs_.size());
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const PreparedPair& p = prepared_pairs_[static_cast<std::size_t>(f)];
        if (p.weight == 0.0) continue;
        const double* const left = gi_row + 3 * f;
        const double* const right = gj_row + 3 * f;
        double d0 = grad_data[p.first_off];
        double d1 = grad_data[p.first_off + 1];
        double d2 = grad_data[p.first_off + 2];
        if (p.second_off >= 0) {
            d0 -= grad_data[p.second_off];
            d1 -= grad_data[p.second_off + 1];
            d2 -= grad_data[p.second_off + 2];
        }
        const double* const basis = transpose ? right : left;
        // Match Eigen::Vector3d::dot (redux_novec_unroller<0, 3>) grouping.
        const double dot =
            transpose ? (left[0] * d0 + (left[1] * d1 + left[2] * d2))
                      : (right[0] * d0 + (right[1] * d1 + right[2] * d2));
        const double scale = p.weight * dot;
        const double p0 = scale * basis[0];
        const double p1 = scale * basis[1];
        const double p2 = scale * basis[2];
        const Eigen::Index row_base = p.group * dof;
        double* const out_a = prod_data + row_base + p.first_off;
        out_a[0] += p0;
        out_a[1] += p1;
        out_a[2] += p2;
        if (p.second_off >= 0) {
            double* const out_b = prod_data + row_base + p.second_off;
            out_b[0] -= p0;
            out_b[1] -= p1;
            out_b[2] -= p2;
        }
    }
    const double energy =
        vector[0] + (transpose ? -g_.dot(gradient) : h_.dot(gradient));
    out.setZero(parameterCount(), dof + 1);
    out(0, 0) = kernel_ * energy;
    out.row(0).tail(dof) = (2.0 * kernel_) * products.colwise().sum();
    if (transpose)
        out.row(0).tail(dof) += (kernel_ * energy) * h_.transpose();
    else
        out.row(0).tail(dof) -= (kernel_ * energy) * g_.transpose();
    for (Eigen::Index t = 0; t < groups; ++t) {
        const Eigen::Index parameter = 1 + lengthIndex(t);
        const double projection =
            transpose ? gt_.row(t).dot(gradient) : ht_.row(t).dot(gradient);
        out.row(parameter) += (2.0 * s_t_(t)) * out.row(0);
        out(parameter, 0) += (transpose ? 2.0 : -2.0) * kernel_ * projection;
        if (transpose) {
            out.row(parameter).tail(dof) +=
                kernel_ *
                (-2.0 * energy * ht_.row(t) +
                 2.0 * projection * h_.transpose() - 4.0 * products.row(t));
        } else {
            out.row(parameter).tail(dof) +=
                kernel_ *
                (2.0 * energy * gt_.row(t) + 2.0 * projection * g_.transpose() -
                 4.0 * products.row(t));
        }
    }
}

void TileEvaluator::diagonals(Eigen::MatrixXd& out) const
{
    if (i_ < 0 || j_ < 0)
        throw std::logic_error("pair tile used before prepare");
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index n_pt = s_t_.size();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(prepared_pairs_.size());
    out.setZero(parameterCount(), dof + 1);
    // Per channel and type: sum_{f in t} w_f J_if,n J_jf,n.
    RowMatrixXd pair_diag = RowMatrixXd::Zero(n_pt, dof);
    double* const diag_data = pair_diag.data();
    const double* const gi_row = geometry_.grad.row(i_).data();
    const double* const gj_row = right_.grad.row(j_).data();
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const PreparedPair& p = prepared_pairs_[static_cast<std::size_t>(f)];
        if (p.weight == 0.0) continue;
        const double* const gi = gi_row + 3 * f;
        const double* const gj = gj_row + 3 * f;
        const double p0 = p.weight * gi[0] * gj[0];
        const double p1 = p.weight * gi[1] * gj[1];
        const double p2 = p.weight * gi[2] * gj[2];
        const Eigen::Index row_base = p.group * dof;
        double* const da = diag_data + row_base + p.first_off;
        da[0] += p0;
        da[1] += p1;
        da[2] += p2;
        if (p.second_off >= 0) {
            double* const db = diag_data + row_base + p.second_off;
            db[0] += p0;
            db[1] += p1;
            db[2] += p2;
        }
    }
    const Eigen::RowVectorXd pair_diag_sum = pair_diag.colwise().sum();
    out(0, 0) = kernel_;
    for (Eigen::Index n = 0; n < dof; ++n)
        out(0, 1 + n) = kernel_ * (-g_(n) * h_(n) + 2.0 * pair_diag_sum(n));
    for (Eigen::Index t = 0; t < n_pt; ++t) {
        const Eigen::Index p = 1 + lengthIndex(t);
        out.row(p) += (2.0 * s_t_(t)) * out.row(0);
        for (Eigen::Index n = 0; n < dof; ++n)
            out(p, 1 + n) +=
                kernel_ * (2.0 * gt_(t, n) * h_(n) + 2.0 * g_(n) * ht_(t, n) -
                           4.0 * pair_diag(t, n));
    }
}

bool TiledLayoutSource::channelOrder(const Eigen::VectorXd& tile_ind,
                                     Eigen::Index tile_size,
                                     std::vector<Eigen::Index>& order)
{
    if (tile_ind.size() < tile_size) return false;
    order.assign(static_cast<std::size_t>(tile_size), -1);
    std::vector<bool> seen(static_cast<std::size_t>(tile_size), false);
    for (Eigen::Index k = 0; k < tile_size; ++k) {
        const auto channel = static_cast<Eigen::Index>(tile_ind(k));
        if (channel < 0 || channel >= tile_size ||
            seen[static_cast<std::size_t>(channel)])
            return false;
        seen[static_cast<std::size_t>(channel)] = true;
        order[static_cast<std::size_t>(k)] = channel;
    }
    return true;
}

bool TiledLayoutSource::positionsOf(const Eigen::MatrixXd& x_tiled,
                                    Eigen::Index tile_size, Eigen::Index dof,
                                    Eigen::MatrixXd& positions)
{
    if (tile_size <= 0 || x_tiled.cols() < dof ||
        x_tiled.rows() % tile_size != 0)
        return false;
    const Eigen::Index n_obs = x_tiled.rows() / tile_size;
    positions.resize(n_obs, dof);
    for (Eigen::Index i = 0; i < n_obs; ++i)
        positions.row(i) = x_tiled.row(i * tile_size).head(dof);
    return true;
}

bool TiledLayoutSource::prepare(const AtomsConfiguration& configuration,
                                const Eigen::VectorXd& theta,
                                const Eigen::MatrixXd& x_tiled,
                                Eigen::Index tile_size,
                                const Eigen::VectorXd& tile_ind)
{
    return prepare(configuration, theta, x_tiled, tile_size, tile_ind, x_tiled,
                   tile_size, tile_ind);
}

bool TiledLayoutSource::prepare(
    const AtomsConfiguration& configuration, const Eigen::VectorXd& theta,
    const Eigen::MatrixXd& left, Eigen::Index left_tile,
    const Eigen::VectorXd& left_ind, const Eigen::MatrixXd& right,
    Eigen::Index right_tile, const Eigen::VectorXd& right_ind)
{
    return prepare(configuration, theta, left, left_tile, left_ind, right,
                   right_tile, right_ind, 0.0);
}

bool TiledLayoutSource::prepare(
    const AtomsConfiguration& configuration, const Eigen::VectorXd& theta,
    const Eigen::MatrixXd& left, Eigen::Index left_tile,
    const Eigen::VectorXd& left_ind, const Eigen::MatrixXd& right,
    Eigen::Index right_tile, const Eigen::VectorXd& right_ind,
    double far_radius)
{
    evaluator_.reset();
    const Eigen::Index dof = 3 * configuration.atoms_mov.type.size();
    if (dof <= 0 || left_tile != dof + 1 || right_tile != dof + 1) return false;
    if (!channelOrder(left_ind, left_tile, left_order_) ||
        !channelOrder(right_ind, right_tile, right_order_))
        return false;
    Eigen::MatrixXd left_positions, right_positions;
    if (!positionsOf(left, left_tile, dof, left_positions) ||
        !positionsOf(right, right_tile, dof, right_positions))
        return false;
    if (!buildGeometry(configuration, left_positions, left_, far_radius))
        return false;
    if (&left == &right && left_tile == right_tile) {
        right_ = left_;
    } else if (!buildGeometry(configuration, right_positions, right_,
                              far_radius)) {
        return false;
    }
    if (left_.pairs.size() != right_.pairs.size()) return false;
    for (std::size_t pair_index = 0; pair_index < left_.pairs.size();
         ++pair_index) {
        const Pair& left_pair = left_.pairs[pair_index];
        const Pair& right_pair = right_.pairs[pair_index];
        if (left_pair.first != right_pair.first ||
            left_pair.second != right_pair.second ||
            left_pair.type != right_pair.type)
            return false;
    }
    weights_ = weightsFromLogParameters(theta, left_.n_pt);
    if (!weights_.valid) return false;
    identity_order_ = true;
    for (std::size_t k = 0; k < left_order_.size(); ++k) {
        if (left_order_[k] != static_cast<Eigen::Index>(k)) {
            identity_order_ = false;
            break;
        }
    }
    if (identity_order_) {
        for (std::size_t k = 0; k < right_order_.size(); ++k) {
            if (right_order_[k] != static_cast<Eigen::Index>(k)) {
                identity_order_ = false;
                break;
            }
        }
    }
    evaluator_.emplace(left_, right_, weights_);
    return true;
}

TileEvaluator TiledLayoutSource::makeEvaluator() const
{
    if (!evaluator_) throw std::logic_error("pair tile source is not prepared");
    return TileEvaluator(left_, right_, weights_);
}

void TiledLayoutSource::tileWith(Eigen::Index i, Eigen::Index j,
                                 TileEvaluator& evaluator,
                                 Eigen::MatrixXd& scratch,
                                 Eigen::MatrixXd& out) const
{
    if (!evaluator_) throw std::logic_error("pair tile source is not prepared");
    evaluator.prepare(i, j);
    if (identity_order_) {
        evaluator.tile(0, out);
        return;
    }
    evaluator.tile(0, scratch);
    const Eigen::Index rows = static_cast<Eigen::Index>(left_order_.size());
    const Eigen::Index cols = static_cast<Eigen::Index>(right_order_.size());
    out.resize(rows, cols);
    for (Eigen::Index l = 0; l < cols; ++l)
        for (Eigen::Index k = 0; k < rows; ++k)
            out(k, l) = scratch(left_order_[static_cast<std::size_t>(k)],
                                right_order_[static_cast<std::size_t>(l)]);
}

void TiledLayoutSource::tile(Eigen::Index i, Eigen::Index j,
                             Eigen::MatrixXd& out)
{
    if (!evaluator_) throw std::logic_error("pair tile source is not prepared");
    tileWith(i, j, *evaluator_, block_, out);
}

}  // namespace pairlocal
}  // namespace gpr
