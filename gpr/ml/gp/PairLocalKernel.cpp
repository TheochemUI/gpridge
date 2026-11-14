// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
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
        const Eigen::Index features = rows.front().size();
        geometry.n_conf = n_conf;
        geometry.dof = dof;
        geometry.n_pt = configuration.n_pt;
        geometry.q.resize(n_conf, features);
        geometry.grad.resize(n_conf, 3 * features);
        for (const auto& feature: rows.front())
            geometry.pairs.push_back({feature.first,
                                      feature.second < n_mov
                                          ? feature.second
                                          : -1 - (feature.second - n_mov),
                                      feature.type});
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
            if (!(r > 0.0) || !std::isfinite(r)) return false;
            if (configuration.pair_cutoff > 0.0) {
                const auto radial = cutoff(r);
                geometry.q(c, f) = radial.value;
                geometry.grad.block(c, 3 * f, 1, 3) =
                    (radial.first * (delta / r)).transpose();
            } else {
                const double inv_r = 1.0 / r;
                geometry.q(c, f) = inv_r;
                geometry.grad.block(c, 3 * f, 1, 3) =
                    (-delta * (inv_r * inv_r * inv_r)).transpose();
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
    coef_.setZero(static_cast<Eigen::Index>(left.pairs.size()));
    g_.setZero(left.dof);
    h_.setZero(left.dof);
    gt_.setZero(group_count, left.dof);
    ht_.setZero(group_count, left.dof);
}

void TileEvaluator::prepare(Eigen::Index i, Eigen::Index j)
{
    i_ = i;
    j_ = j;
    s_t_.setZero();
    gt_.setZero();
    ht_.setZero();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(geometry_.pairs.size());
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const Pair& pair = geometry_.pairs[static_cast<std::size_t>(f)];
        const double w = weights_.inverse_square(pair.type);
        const double d = geometry_.q(i, f) - right_.q(j, f);
        s_t_(groupIndex(pair.type)) += w * d * d;
        const double coef = 2.0 * w * d;
        coef_(f) = coef;
        if (coef == 0.0) continue;
        const auto gi = geometry_.grad.block(i, 3 * f, 1, 3);
        const auto gj = right_.grad.block(j, 3 * f, 1, 3);
        gt_.block(groupIndex(pair.type), 3 * pair.first, 1, 3) += coef * gi;
        ht_.block(groupIndex(pair.type), 3 * pair.first, 1, 3) += coef * gj;
        if (pair.second >= 0) {
            gt_.block(groupIndex(pair.type), 3 * pair.second, 1, 3) -=
                coef * gi;
            ht_.block(groupIndex(pair.type), 3 * pair.second, 1, 3) -=
                coef * gj;
        }
    }
    g_ = gt_.colwise().sum().transpose();
    h_ = ht_.colwise().sum().transpose();
    kernel_ = weights_.magnitude * numerics::exp(-s_t_.sum());
    factor_ = 1.0;
    extra_ = 0.0;
    g_low_.setZero(geometry_.dof);
    h_low_.setZero(geometry_.dof);
    low_hess_.setZero(geometry_.dof, geometry_.dof);
    if (!metric_) return;
    const Eigen::VectorXd dz =
        (metric_Z_left_.row(i) - metric_Z_right_.row(j)).transpose();
    const Eigen::VectorXd v = metric_A_ * dz;
    extra_ = dz.dot(v);
    g_low_.noalias() = 2.0 * metric_P_left_[static_cast<std::size_t>(i)].transpose() * v;
    h_low_.noalias() = 2.0 * metric_P_right_[static_cast<std::size_t>(j)].transpose() * v;
    low_hess_.noalias() = 2.0 * metric_P_left_[static_cast<std::size_t>(i)].transpose() *
                          metric_A_ * metric_P_right_[static_cast<std::size_t>(j)];
    factor_ = std::exp(-extra_);
}

void TileEvaluator::tile(Eigen::Index parameter, Eigen::MatrixXd& out) const
{
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index size = dof + 1;
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(geometry_.pairs.size());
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
    const auto add_pair_products = [&](Eigen::MatrixXd& target,
                                       const double scale,
                                       const Eigen::Index only_type) {
        for (Eigen::Index f = 0; f < n_pairs; ++f) {
            const Pair& pair = geometry_.pairs[static_cast<std::size_t>(f)];
            if (only_type >= 0 && groupIndex(pair.type) != only_type) continue;
            const double w = weights_.inverse_square(pair.type);
            if (w == 0.0) continue;
            const Eigen::Matrix3d product =
                (scale * w) *
                geometry_.grad.block(i_, 3 * f, 1, 3).transpose() *
                right_.grad.block(j_, 3 * f, 1, 3);
            const Eigen::Index a = 1 + 3 * pair.first;
            target.block<3, 3>(a, a) += product;
            if (pair.second >= 0) {
                const Eigen::Index b = 1 + 3 * pair.second;
                target.block<3, 3>(a, b) -= product;
                target.block<3, 3>(b, a) -= product;
                target.block<3, 3>(b, b) += product;
            }
        }
    };
    add_pair_products(value, 2.0 * kernel_, -1);
    if (parameter == 0) {
        applyMetric(out, true, 0.0);
        return;
    }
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
    if (parameter != 0) {
        const double length_term =
            weights_.scalar_length ? 2.0 * s_t_.sum() : 2.0 * s_t_(parameter - 1);
        applyMetric(out, false, length_term);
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
    for (Eigen::Index f = 0;
         f < static_cast<Eigen::Index>(geometry_.pairs.size()); ++f) {
        const Pair& pair = geometry_.pairs[static_cast<std::size_t>(f)];
        const double w = weights_.inverse_square(pair.type);
        if (w == 0.0) continue;
        const double d = direction(1 + lengthIndex(groupIndex(pair.type)));
        const Eigen::Matrix3d product =
            (2.0 * kernel_ * w) *
            geometry_.grad.block(i_, 3 * f, 1, 3).transpose() *
            right_.grad.block(j_, 3 * f, 1, 3);
        const auto add = [&](Eigen::MatrixXd& target, double scale) {
            const Eigen::Index left = 1 + 3 * pair.first;
            target.block<3, 3>(left, left) += scale * product;
            if (pair.second >= 0) {
                const Eigen::Index right = 1 + 3 * pair.second;
                target.block<3, 3>(left, right) -= scale * product;
                target.block<3, 3>(right, left) -= scale * product;
                target.block<3, 3>(right, right) += scale * product;
            }
        };
        add(first, a - 2.0 * d);
        add(second, c - 4.0 * a * d + 4.0 * d * d);
    }
    if (metric_) {
        Eigen::MatrixXd correction;
        metricCorrection(correction);
        first = factor_ * first + a * correction;
        second = factor_ * second + c * correction;
    }
}

void TileEvaluator::contract(const double* W, Eigen::Index row_stride,
                             Eigen::Index col_stride, bool lower_only,
                             Eigen::VectorXd& out) const
{
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index n_pt = s_t_.size();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(geometry_.pairs.size());
    out.setZero(parameterCount());
    const auto entry = [&](Eigen::Index c, Eigen::Index cc) {
        if (lower_only && c < cc) std::swap(c, cc);
        return W[c * row_stride + cc * col_stride];
    };
    // sigma_f = J_if^T W_grad J_jf, bucketed by type.
    Eigen::VectorXd sigma_t = Eigen::VectorXd::Zero(n_pt);
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const Pair& pair = geometry_.pairs[static_cast<std::size_t>(f)];
        const double w = weights_.inverse_square(pair.type);
        if (w == 0.0) continue;
        const Eigen::Vector3d gi =
            geometry_.grad.block(i_, 3 * f, 1, 3).transpose();
        const Eigen::Vector3d gj =
            right_.grad.block(j_, 3 * f, 1, 3).transpose();
        const Eigen::Index a = 1 + 3 * pair.first;
        const Eigen::Index b = pair.second >= 0 ? 1 + 3 * pair.second : -1;
        double sigma = 0.0;
        for (Eigen::Index d = 0; d < 3; ++d) {
            for (Eigen::Index e = 0; e < 3; ++e) {
                double weight = entry(a + d, a + e);
                if (b >= 0)
                    weight += entry(b + d, b + e) - entry(a + d, b + e) -
                              entry(b + d, a + e);
                sigma += weight * gi(d) * gj(e);
            }
        }
        sigma_t(groupIndex(pair.type)) += w * sigma;
    }
    const double sigma_sum = sigma_t.sum();
    if (lower_only) {
        // The diagonal tile: d_f = 0, so g = h = 0 and every S_t = 0.
        out(0) = kernel_ * (entry(0, 0) + 2.0 * sigma_sum);
        for (Eigen::Index t = 0; t < n_pt; ++t)
            out(1 + lengthIndex(t)) += kernel_ * (-4.0 * sigma_t(t));
        if (metric_) {
            Eigen::MatrixXd correction;
            metricCorrection(correction);
            double form = 0.0;
            for (Eigen::Index c = 0; c < correction.rows(); ++c)
                for (Eigen::Index cc = 0; cc <= c; ++cc)
                    form += entry(c, cc) * correction(c, cc);
            out(0) = factor_ * out(0) + form;
            if (weights_.scalar_length) {
                out(1) = factor_ * out(1) + 2.0 * s_t_.sum() * form;
            } else {
                for (Eigen::Index t = 0; t < n_pt; ++t)
                    out(1 + t) = factor_ * out(1 + t) + 2.0 * s_t_(t) * form;
            }
        }
        return;
    }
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
        kernel_ * (entry(0, 0) + row_h - col_g - g_.dot(p) + 2.0 * sigma_sum);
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
    if (metric_) {
        Eigen::MatrixXd correction;
        metricCorrection(correction);
        double form = 0.0;
        for (Eigen::Index c = 0; c < correction.rows(); ++c)
            for (Eigen::Index cc = 0; cc < correction.cols(); ++cc)
                form += entry(c, cc) * correction(c, cc);
        const Eigen::VectorXd ard = out;
        out(0) = factor_ * ard(0) + form;
        if (weights_.scalar_length) {
            out(1) = factor_ * ard(1) + 2.0 * s_t_.sum() * form;
        } else {
            for (Eigen::Index t = 0; t < n_pt; ++t)
                out(1 + t) = factor_ * ard(1 + t) + 2.0 * s_t_(t) * form;
        }
    }
}

void TileEvaluator::quadratic(const double* alpha_i, const double* alpha_j,
                              Eigen::VectorXd& out) const
{
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index n_pt = s_t_.size();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(geometry_.pairs.size());
    out.setZero(parameterCount());
    const Eigen::Map<const Eigen::VectorXd> ai(alpha_i + 1, dof);
    const Eigen::Map<const Eigen::VectorXd> aj(alpha_j + 1, dof);
    Eigen::VectorXd mixed_t = Eigen::VectorXd::Zero(n_pt);
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const Pair& pair = geometry_.pairs[static_cast<std::size_t>(f)];
        const double w = weights_.inverse_square(pair.type);
        if (w == 0.0) continue;
        const Eigen::Vector3d gi =
            geometry_.grad.block(i_, 3 * f, 1, 3).transpose();
        const Eigen::Vector3d gj =
            right_.grad.block(j_, 3 * f, 1, 3).transpose();
        Eigen::Vector3d ri = ai.segment<3>(3 * pair.first);
        Eigen::Vector3d rj = aj.segment<3>(3 * pair.first);
        if (pair.second >= 0) {
            ri -= ai.segment<3>(3 * pair.second);
            rj -= aj.segment<3>(3 * pair.second);
        }
        mixed_t(groupIndex(pair.type)) += w * gi.dot(ri) * gj.dot(rj);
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
    if (metric_) {
        Eigen::MatrixXd correction;
        metricCorrection(correction);
        const Eigen::Map<const Eigen::VectorXd> left_tile(alpha_i, dof + 1);
        const Eigen::Map<const Eigen::VectorXd> right_tile(alpha_j, dof + 1);
        const double form = left_tile.dot(correction * right_tile);
        const Eigen::VectorXd ard = out;
        out(0) = factor_ * ard(0) + form;
        if (weights_.scalar_length) {
            out(1) = factor_ * ard(1) + 2.0 * s_t_.sum() * form;
        } else {
            for (Eigen::Index t = 0; t < n_pt; ++t)
                out(1 + t) = factor_ * ard(1 + t) + 2.0 * s_t_(t) * form;
        }
    }
}

void TileEvaluator::action(const double* vector, bool transpose,
                           Eigen::MatrixXd& out) const
{
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index groups = s_t_.size();
    const Eigen::Map<const Eigen::VectorXd> gradient(vector + 1, dof);
    Eigen::MatrixXd products = Eigen::MatrixXd::Zero(groups, dof);
    for (Eigen::Index f = 0;
         f < static_cast<Eigen::Index>(geometry_.pairs.size()); ++f) {
        const Pair& pair = geometry_.pairs[static_cast<std::size_t>(f)];
        const double weight = weights_.inverse_square(pair.type);
        if (weight == 0.0) continue;
        const Eigen::Vector3d left =
            geometry_.grad.block(i_, 3 * f, 1, 3).transpose();
        const Eigen::Vector3d right =
            right_.grad.block(j_, 3 * f, 1, 3).transpose();
        Eigen::Vector3d difference = gradient.segment<3>(3 * pair.first);
        if (pair.second >= 0)
            difference -= gradient.segment<3>(3 * pair.second);
        const Eigen::Vector3d product =
            transpose ? (weight * left.dot(difference)) * right
                      : (weight * right.dot(difference)) * left;
        products.block<1, 3>(groupIndex(pair.type), 3 * pair.first) +=
            product.transpose();
        if (pair.second >= 0)
            products.block<1, 3>(groupIndex(pair.type), 3 * pair.second) -=
                product.transpose();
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
    if (metric_) {
        Eigen::MatrixXd correction;
        metricCorrection(correction);
        Eigen::VectorXd full(dof + 1);
        full(0) = vector[0];
        full.tail(dof) = gradient;
        Eigen::VectorXd extra(dof + 1);
        if (transpose) extra.noalias() = correction.transpose() * full;
        else extra.noalias() = correction * full;
        const Eigen::MatrixXd ard = out;
        out.row(0) = factor_ * ard.row(0) + extra.transpose();
        if (weights_.scalar_length) {
            out.row(1) = factor_ * ard.row(1) + (2.0 * s_t_.sum()) * extra.transpose();
        } else {
            for (Eigen::Index t = 0; t < groups; ++t)
                out.row(1 + t) =
                    factor_ * ard.row(1 + t) + (2.0 * s_t_(t)) * extra.transpose();
        }
    }
}

void TileEvaluator::diagonals(Eigen::MatrixXd& out) const
{
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index n_pt = s_t_.size();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(geometry_.pairs.size());
    out.setZero(parameterCount(), dof + 1);
    // Per channel and type: sum_{f in t} w_f J_if,n J_jf,n.
    Eigen::MatrixXd pair_diag = Eigen::MatrixXd::Zero(n_pt, dof);
    for (Eigen::Index f = 0; f < n_pairs; ++f) {
        const Pair& pair = geometry_.pairs[static_cast<std::size_t>(f)];
        const double w = weights_.inverse_square(pair.type);
        if (w == 0.0) continue;
        const Eigen::Array3d product =
            w * geometry_.grad.block(i_, 3 * f, 1, 3).transpose().array() *
            right_.grad.block(j_, 3 * f, 1, 3).transpose().array();
        pair_diag.block(groupIndex(pair.type), 3 * pair.first, 1, 3) +=
            product.matrix().transpose();
        if (pair.second >= 0)
            pair_diag.block(groupIndex(pair.type), 3 * pair.second, 1, 3) +=
                product.matrix().transpose();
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
    if (metric_) {
        Eigen::MatrixXd correction;
        metricCorrection(correction);
        const Eigen::MatrixXd ard = out;
        for (Eigen::Index n = 0; n < dof + 1; ++n)
            out(0, n) = factor_ * ard(0, n) + correction(n, n);
        if (weights_.scalar_length) {
            for (Eigen::Index n = 0; n < dof + 1; ++n)
                out(1, n) = factor_ * ard(1, n) +
                            (2.0 * s_t_.sum()) * correction(n, n);
        } else {
            for (Eigen::Index t = 0; t < n_pt; ++t)
                for (Eigen::Index n = 0; n < dof + 1; ++n)
                    out(1 + t, n) = factor_ * ard(1 + t, n) +
                                    (2.0 * s_t_(t)) * correction(n, n);
        }
    }
}

void TileEvaluator::adoptMetric(const Eigen::MatrixXd* U,
                               const Eigen::MatrixXd* S)
{
    metric_ = false;
    factor_ = 1.0;
    if (U == nullptr || S == nullptr || U->size() == 0 || S->size() == 0)
        return;
    if (U->cols() != S->rows() || S->rows() != S->cols() || !U->allFinite() ||
        !S->allFinite())
        return;
    if (S->cwiseAbs().maxCoeff() == 0.0) return;
    if (U->rows() != static_cast<Eigen::Index>(geometry_.pairs.size())) return;
    metric_A_ = 0.5 * (*S + S->transpose());
    metric_Z_left_ = geometry_.q * (*U);
    metric_Z_right_ = (&right_ == &geometry_) ? metric_Z_left_ : right_.q * (*U);
    const Eigen::Index rank = U->cols();
    const Eigen::Index dof = geometry_.dof;
    const auto project = [&](const Geometry& geom,
                             std::vector<Eigen::MatrixXd>& projected) {
        projected.assign(static_cast<std::size_t>(geom.n_conf),
                         Eigen::MatrixXd::Zero(rank, dof));
        for (Eigen::Index config = 0; config < geom.n_conf; ++config) {
            Eigen::MatrixXd& P =
                projected[static_cast<std::size_t>(config)];
            for (Eigen::Index feature = 0; feature < U->rows(); ++feature) {
                const Pair& pair =
                    geom.pairs[static_cast<std::size_t>(feature)];
                const Eigen::RowVector3d slope =
                    geom.grad.block(config, 3 * feature, 1, 3);
                P.block(0, 3 * pair.first, rank, 3).noalias() +=
                    U->row(feature).transpose() * slope;
                if (pair.second >= 0) {
                    P.block(0, 3 * pair.second, rank, 3).noalias() -=
                        U->row(feature).transpose() * slope;
                }
            }
        }
    };
    project(geometry_, metric_P_left_);
    if (&right_ == &geometry_) metric_P_right_ = metric_P_left_;
    else project(right_, metric_P_right_);
    metric_ = true;
}

void TileEvaluator::metricCorrection(Eigen::MatrixXd& correction) const
{
    const Eigen::Index dof = geometry_.dof;
    correction.setZero(dof + 1, dof + 1);
    if (!metric_) return;
    const double phi = factor_ * kernel_;
    correction.block(0, 1, 1, dof) = phi * h_low_.transpose();
    correction.block(1, 0, dof, 1) = -phi * g_low_;
    correction.block(1, 1, dof, dof).noalias() = -phi * g_ * h_low_.transpose();
    correction.block(1, 1, dof, dof).noalias() -= phi * g_low_ * h_.transpose();
    correction.block(1, 1, dof, dof).noalias() -=
        phi * g_low_ * h_low_.transpose();
    correction.block(1, 1, dof, dof).noalias() += phi * low_hess_;
}

void TileEvaluator::applyMetric(Eigen::MatrixXd& ard, bool covariance,
                                double length_term) const
{
    if (!metric_) return;
    Eigen::MatrixXd correction;
    metricCorrection(correction);
    ard = factor_ * ard + (covariance ? 1.0 : length_term) * correction;
}

void TileEvaluator::accumulateMetricDerivative(const Eigen::MatrixXd& weight,
                                               Eigen::MatrixXd& gU,
                                               Eigen::MatrixXd& gS) const
{
    if (!metric_ || i_ < 0 || j_ < 0) return;
    const Eigen::Index dof = geometry_.dof;
    const Eigen::Index features = metric_Z_left_.cols() == 0
                                      ? 0
                                      : metric_P_left_.empty()
                                            ? 0
                                            : metric_Z_left_.cols();
    if (features == 0 || weight.rows() != dof + 1 || weight.cols() != dof + 1)
        return;
    Eigen::MatrixXd full;
    tile(0, full);
    const double dotT = (weight.array() * full.array()).sum();
    const Eigen::VectorXd delta =
        (geometry_.q.row(i_) - right_.q.row(j_)).transpose();
    const Eigen::VectorXd dz =
        (metric_Z_left_.row(i_) - metric_Z_right_.row(j_)).transpose();
    const Eigen::VectorXd v = metric_A_ * dz;
    gU.noalias() += (-dotT) * (2.0 * delta * v.transpose());
    gS.noalias() += (-dotT) * (dz * dz.transpose());

    const double phi = factor_ * kernel_;
    const Eigen::VectorXd w_ef = weight.block(0, 1, 1, dof).transpose();
    const Eigen::VectorXd w_fe = weight.block(1, 0, dof, 1);
    const Eigen::MatrixXd force = weight.block(1, 1, dof, dof);
    const Eigen::VectorXd adj_h =
        w_ef - force.transpose() * g_ - force.transpose() * g_low_;
    const Eigen::VectorXd adj_g = -w_fe - force * h_ - force * h_low_;
    Eigen::VectorXd adj_v = 2.0 * metric_P_left_[static_cast<std::size_t>(i_)] * adj_g +
                            2.0 * metric_P_right_[static_cast<std::size_t>(j_)] * adj_h;
    Eigen::MatrixXd adj_Pi = 2.0 * v * adj_g.transpose();
    Eigen::MatrixXd adj_Pj = 2.0 * v * adj_h.transpose();
    Eigen::MatrixXd adj_A =
        2.0 * metric_P_left_[static_cast<std::size_t>(i_)] * force *
        metric_P_right_[static_cast<std::size_t>(j_)].transpose();
    adj_Pi.noalias() += 2.0 * metric_A_ *
                        metric_P_right_[static_cast<std::size_t>(j_)] *
                        force.transpose();
    adj_Pj.noalias() += 2.0 * metric_A_ *
                        metric_P_left_[static_cast<std::size_t>(i_)] * force;
    adj_A.noalias() += adj_v * dz.transpose();
    const Eigen::VectorXd adj_dz = metric_A_ * adj_v;
    gU.noalias() += phi * (delta * adj_dz.transpose());
    gS.noalias() += phi * adj_A;

    const auto reverse = [&](const Geometry& geom, const Eigen::MatrixXd& adjP,
                             Eigen::Index config) {
        for (Eigen::Index feature = 0; feature < delta.size(); ++feature) {
            const Pair& pair = geom.pairs[static_cast<std::size_t>(feature)];
            const Eigen::Vector3d slope =
                geom.grad.block(config, 3 * feature, 1, 3).transpose();
            gU.row(feature) +=
                phi * (adjP.block(0, 3 * pair.first, adjP.rows(), 3) * slope)
                          .transpose();
            if (pair.second >= 0) {
                gU.row(feature) -=
                    phi * (adjP.block(0, 3 * pair.second, adjP.rows(), 3) * slope)
                              .transpose();
            }
        }
    };
    reverse(geometry_, adj_Pi, i_);
    reverse(right_, adj_Pj, j_);
    gS = 0.5 * (gS + gS.transpose());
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
    weights_ = weightsFromLogParameters(theta, left_.n_pt);
    if (!weights_.valid) return false;
    evaluator_.emplace(left_, right_, weights_);
    return true;
}

void TiledLayoutSource::tile(Eigen::Index i, Eigen::Index j,
                             Eigen::MatrixXd& out)
{
    evaluator_->prepare(i, j);
    evaluator_->tile(0, block_);
    const Eigen::Index rows = static_cast<Eigen::Index>(left_order_.size());
    const Eigen::Index cols = static_cast<Eigen::Index>(right_order_.size());
    out.resize(rows, cols);
    for (Eigen::Index l = 0; l < cols; ++l)
        for (Eigen::Index k = 0; k < rows; ++k)
            out(k, l) = block_(left_order_[static_cast<std::size_t>(k)],
                               right_order_[static_cast<std::size_t>(l)]);
}

}  // namespace pairlocal
}  // namespace gpr
