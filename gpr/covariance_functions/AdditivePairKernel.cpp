// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "AdditivePairKernel.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "../linalg/CollectiveAssembly.h"
#include "../linalg/CompensatedSum.h"
#include "../linalg/SafeMath.h"
#include "../ml/PhaseTimers.h"
#include "../prior/PriorMeanHessian.h"

namespace gpr {

namespace {

// Squared-exponential factors of one pair term: the energy value, the
// coefficient of d u_p / d x (left gradient), the coefficient of
// d u'_q / d x' (right gradient) and the coefficient of their outer product.
// With k = m exp(-s delta^2 / 2), s = 1 / l^2 and delta = u_p - u'_q:
//   d k / d u_p = -s delta k,  d k / d u'_q = s delta k,
//   d^2 k / d u_p d u'_q = s k (1 - s delta^2).
// The log-length derivative uses d s / d log l = -2 s and
// d k / d log l = k s delta^2.
struct PairTermWeights {
    double energy = 0.0;
    double left = 0.0;
    double right = 0.0;
    double product = 0.0;
};

double inverseLengthSquared(double length)
{
    if (!(length > 0.0) || !std::isfinite(length))
        throw std::invalid_argument("pair kernel lengths must be positive");
    const double squared = length * length;
    if (!(squared > 0.0))
        throw std::invalid_argument("pair kernel lengths must be positive");
    if (!std::isfinite(squared)) return 0.0;
    return 1.0 / squared;
}

struct SeValue {
    double k = 0.0;
    double sd2 = 0.0;
    bool vanished = false;
};

SeValue squaredExponential(double magnitude, double s, double delta)
{
    SeValue out;
    if (magnitude == 0.0 || delta == 0.0 || s == 0.0) {
        out.k = magnitude;
        return out;
    }
    const double ad = std::abs(delta);
    const double ad2 = ad * ad;
    if (!std::isfinite(ad2) ||
        (ad2 > 0.0 && !(s <= std::numeric_limits<double>::max() / ad2))) {
        out.vanished = true;
        return out;
    }
    out.sd2 = s * ad2;
    if (!std::isfinite(out.sd2)) {
        out.vanished = true;
        out.sd2 = 0.0;
        return out;
    }
    out.k = magnitude * gpr::safemath::expCertified(-0.5 * out.sd2);
    return out;
}

PairTermWeights pairTermWeightsFromSe(const SeValue& se, double s, double delta,
                                      bool log_length_derivative)
{
    PairTermWeights w;
    if (se.vanished) return w;
    const double k = se.k;
    const double sd2 = se.sd2;
    if (!log_length_derivative) {
        w.energy = k;
        w.left = -s * delta * k;
        w.right = s * delta * k;
        w.product = s * k * (1.0 - sd2);
        return w;
    }
    w.energy = k * sd2;
    w.left = s * delta * k * (2.0 - sd2);
    w.right = -w.left;
    w.product = s * k * (-2.0 + 5.0 * sd2 - sd2 * sd2);
    return w;
}

PairTermWeights pairTermWeights(double magnitude, double s, double delta,
                                bool log_length_derivative)
{
    return pairTermWeightsFromSe(squaredExponential(magnitude, s, delta), s,
                                 delta, log_length_derivative);
}

void requireDimension(const Eigen::MatrixXd& positions, Eigen::Index dof,
                      const char* what)
{
    if (positions.cols() != dof || !positions.allFinite())
        throw std::invalid_argument(std::string(what) +
                                    " has invalid shape or values");
}

// Scatter coefficient * (d u_p / d x) into a joint row or column segment.
template <typename Segment>
void scatterPair(Segment&& segment, const AdditivePairKernel::Pair& pair,
                 const Eigen::MatrixXd& gradient, Eigen::Index p,
                 double coefficient)
{
    for (int c = 0; c < 3; ++c) {
        const double g = coefficient * gradient(p, c);
        segment(3 * pair.first + c) += g;
        if (pair.second >= 0) segment(3 * pair.second + c) -= g;
    }
}

// The joint block of one configuration pair for every requested channel.
// Channel 0 is the covariance; channel 1 + i differentiates with respect to
// the log length of types[i], so only pairs of that type contribute there.
// Each output block is (1 + dof) x (1 + dof) in [E; gradient] order.
void configurationPairBlocks(const AdditivePairKernel::PairFeatures& left,
                             const AdditivePairKernel::PairFeatures& right,
                             const std::vector<AdditivePairKernel::Pair>& pairs,
                             Eigen::Index dof,
                             const Eigen::VectorXd& length_scales,
                             double magnitude_variance,
                             const std::vector<Eigen::Index>& types,
                             std::vector<Eigen::MatrixXd>& blocks)
{
    const Eigen::Index count = static_cast<Eigen::Index>(pairs.size());
    const std::size_t channels = 1 + types.size();
    blocks.resize(channels);
    for (auto& block: blocks)
        block.setZero(1 + dof, 1 + dof);
    if (magnitude_variance == 0.0 || count == 0) return;
    std::vector<Eigen::VectorXd> right_coefficient(
        channels, Eigen::VectorXd::Zero(count));
    std::vector<Eigen::VectorXd> product(channels, Eigen::VectorXd::Zero(dof));
    std::vector<double> energy(channels, 0.0);
    std::vector<double> left_coefficient(channels, 0.0);
    for (Eigen::Index p = 0; p < count; ++p) {
        const auto& pair_p = pairs[static_cast<std::size_t>(p)];
        const double s = inverseLengthSquared(length_scales(pair_p.type));
        std::fill(energy.begin(), energy.end(), 0.0);
        std::fill(left_coefficient.begin(), left_coefficient.end(), 0.0);
        for (auto& row: product)
            row.setZero();
        for (Eigen::Index q = 0; q < count; ++q) {
            const auto& pair_q = pairs[static_cast<std::size_t>(q)];
            if (pair_q.type != pair_p.type) continue;
            const double delta = left.u(p) - right.u(q);
            const SeValue se = squaredExponential(magnitude_variance, s, delta);
            const PairTermWeights w0 =
                pairTermWeightsFromSe(se, s, delta, false);
            energy[0] += w0.energy;
            left_coefficient[0] += w0.left;
            right_coefficient[0](q) += w0.right;
            scatterPair(product[0], pair_q, right.gradient, q, w0.product);
            if (channels > 1) {
                bool need_deriv = false;
                for (std::size_t channel = 1; channel < channels; ++channel) {
                    if (types[channel - 1] == pair_p.type) {
                        need_deriv = true;
                        break;
                    }
                }
                if (need_deriv) {
                    const PairTermWeights w1 =
                        pairTermWeightsFromSe(se, s, delta, true);
                    for (std::size_t channel = 1; channel < channels;
                         ++channel) {
                        if (types[channel - 1] != pair_p.type) continue;
                        energy[channel] += w1.energy;
                        left_coefficient[channel] += w1.left;
                        right_coefficient[channel](q) += w1.right;
                        scatterPair(product[channel], pair_q, right.gradient, q,
                                    w1.product);
                    }
                }
            }
        }
        for (std::size_t channel = 0; channel < channels; ++channel) {
            auto& block = blocks[channel];
            block(0, 0) += energy[channel];
            auto column = block.col(0).segment(1, dof);
            scatterPair(column, pair_p, left.gradient, p,
                        left_coefficient[channel]);
            // Rows of the two atoms of p receive (d u_p / d x) (x) product.
            for (int c = 0; c < 3; ++c) {
                const double g = left.gradient(p, c);
                block.row(1 + 3 * pair_p.first + c).segment(1, dof) +=
                    g * product[channel].transpose();
                if (pair_p.second >= 0)
                    block.row(1 + 3 * pair_p.second + c).segment(1, dof) -=
                        g * product[channel].transpose();
            }
        }
    }
    for (std::size_t channel = 0; channel < channels; ++channel) {
        auto row = blocks[channel].row(0).segment(1, dof);
        for (Eigen::Index q = 0; q < count; ++q)
            scatterPair(row, pairs[static_cast<std::size_t>(q)], right.gradient,
                        q, right_coefficient[channel](q));
    }
}

Eigen::Index channelOffset(Eigen::Index channel, Eigen::Index rows)
{
    return channel < 0 ? 0 : rows * (1 + channel);
}

struct ConfigurationPairTask {
    Eigen::Index left, right, index;
};

std::vector<ConfigurationPairTask> ownedConfigurationPairs(
    Eigen::Index count, const linalg::MpiContext& communication)
{
    std::vector<ConfigurationPairTask> result;
    Eigen::Index index = 0;
    for (Eigen::Index i = 0; i < count; ++i)
        for (Eigen::Index j = i; j < count; ++j, ++index)
            if (index % communication.nprocs == communication.rank)
                result.push_back({i, j, index});
    return result;
}

}  // namespace

AdditivePairKernel::AdditivePairKernel(const AtomsConfiguration& configuration,
                                       Eigen::VectorXd length_scales,
                                       double magnitude_variance)
    : pairs_(enumeratePairs(configuration, length_scales.size())),
      length_scales_(std::move(length_scales)),
      magnitude_variance_(magnitude_variance),
      dof_(3 * configuration.atoms_mov.type.size()),
      frozen_positions_(configuration.atoms_froz_active.positions),
      box_(configuration.cell)
{
    if (!(magnitude_variance_ >= 0.0) || !std::isfinite(magnitude_variance_))
        throw std::invalid_argument("pair kernel magnitude must be finite");
    for (Eigen::Index t = 0; t < length_scales_.size(); ++t)
        (void)inverseLengthSquared(length_scales_(t));
    if (configuration.atoms_froz_active.positions.size() !=
            3 * configuration.atoms_froz_active.type.size() ||
        !configuration.atoms_froz_active.positions.allFinite())
        throw std::invalid_argument(
            "pair kernel frozen positions have invalid shape");
    if (dof_ <= 0)
        throw std::invalid_argument("pair kernel needs moving atoms");
}

std::vector<AdditivePairKernel::Pair> AdditivePairKernel::enumeratePairs(
    const AtomsConfiguration& configuration, Eigen::Index length_count)
{
    std::vector<Pair> pairs;
    const Eigen::Index moving = configuration.atoms_mov.type.size();
    const Eigen::Index frozen = configuration.atoms_froz_active.type.size();
    const auto active = [&](Index_t type) {
        return type != static_cast<Index_t>(EMPTY) &&
               static_cast<Eigen::Index>(type) < length_count;
    };
    for (Eigen::Index j = 0; j + 1 < moving; ++j)
        for (Eigen::Index i = j + 1; i < moving; ++i) {
            const Index_t type =
                configuration.pairtype(configuration.atoms_mov.type(0, i),
                                       configuration.atoms_mov.type(0, j));
            if (!active(type)) continue;
            pairs.push_back({j, i, -1, static_cast<Eigen::Index>(type)});
        }
    for (Eigen::Index j = 0; j < moving; ++j)
        for (Eigen::Index i = 0; i < frozen; ++i) {
            const Index_t type = configuration.pairtype(
                configuration.atoms_froz_active.type(0, i),
                configuration.atoms_mov.type(0, j));
            if (!active(type)) continue;
            pairs.push_back({j, -1, i, static_cast<Eigen::Index>(type)});
        }
    return pairs;
}

AdditivePairKernel::PairFeatures AdditivePairKernel::features(
    const Eigen::VectorXd& positions) const
{
    if (positions.size() != dof_ || !positions.allFinite())
        throw std::invalid_argument("pair kernel positions have invalid shape");
    PairFeatures result;
    const Eigen::Index count = static_cast<Eigen::Index>(pairs_.size());
    result.u.resize(count);
    result.gradient.resize(count, 3);
    for (Eigen::Index p = 0; p < count; ++p) {
        const Pair& pair = pairs_[static_cast<std::size_t>(p)];
        const double* a = positions.data() + 3 * pair.first;
        const double* b = pair.second >= 0
                              ? positions.data() + 3 * pair.second
                              : frozen_positions_.data() + 3 * pair.frozen;
        double dr[3];
        box_.displacement(a, b, dr);
        const double r = gpr::safemath::blueNorm2(dr, 3);
        if (!(r > 0.0) || !std::isfinite(r))
            throw std::invalid_argument("pair kernel met a coincident pair");
        const double inverse_r = 1.0 / r;
        const double scale = inverse_r * inverse_r * inverse_r;
        if (!std::isfinite(scale))
            throw std::invalid_argument(
                "pair kernel met a non-finite inverse distance");
        result.u(p) = inverse_r;
        // d(1/r)/dx_a = -(x_a - x_b) / r^3 = dr / r^3 with dr = x_b - x_a.
        result.gradient(p, 0) = dr[0] * scale;
        result.gradient(p, 1) = dr[1] * scale;
        result.gradient(p, 2) = dr[2] * scale;
    }
    return result;
}

std::vector<AdditivePairKernel::PairFeatures> AdditivePairKernel::rowFeatures(
    const Eigen::MatrixXd& positions) const
{
    requireDimension(positions, dof_, "pair kernel positions");
    std::vector<PairFeatures> result;
    result.reserve(static_cast<std::size_t>(positions.rows()));
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        result.push_back(features(positions.row(row).transpose()));
    return result;
}

Eigen::MatrixXd AdditivePairKernel::assemble(
    const std::vector<PairFeatures>& left,
    const std::vector<PairFeatures>& right) const
{
    const Eigen::Index nl = static_cast<Eigen::Index>(left.size());
    const Eigen::Index nr = static_cast<Eigen::Index>(right.size());
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Zero(nl * (1 + dof_), nr * (1 + dof_));
    std::vector<Eigen::MatrixXd> blocks;
    for (Eigen::Index i = 0; i < nl; ++i)
        for (Eigen::Index j = 0; j < nr; ++j) {
            configurationPairBlocks(left[static_cast<std::size_t>(i)],
                                    right[static_cast<std::size_t>(j)], pairs_,
                                    dof_, length_scales_, magnitude_variance_,
                                    {}, blocks);
            const auto& block = blocks.front();
            for (Eigen::Index lc = -1; lc < dof_; ++lc)
                for (Eigen::Index rc = -1; rc < dof_; ++rc)
                    result(channelOffset(lc, nl) + i,
                           channelOffset(rc, nr) + j) = block(1 + lc, 1 + rc);
        }
    return result;
}

std::vector<Eigen::MatrixXd> AdditivePairKernel::jointWithLogLengthDerivatives(
    const std::vector<PairFeatures>& features, const std::vector<Pair>& pairs,
    Eigen::Index dimensions, const Eigen::VectorXd& length_scales,
    double magnitude_variance, const std::vector<Eigen::Index>& types,
    const linalg::MpiContext& communication,
    const linalg::LocalExecutor& execution)
{
    const Eigen::Index n = static_cast<Eigen::Index>(features.size());
    const std::size_t channels = 1 + types.size();
    std::vector<Eigen::MatrixXd> result(
        channels,
        Eigen::MatrixXd::Zero(n * (1 + dimensions), n * (1 + dimensions)));
    const auto owned = ownedConfigurationPairs(n, communication);
    const std::size_t workers = std::min(
        owned.size(), static_cast<std::size_t>(execution.concurrency()));
    linalg::assembleCollectively(communication, result, [&] {
        execution.forEach(workers, [&](std::size_t worker) {
            std::vector<Eigen::MatrixXd> blocks;
            for (std::size_t task = worker; task < owned.size();
                 task += workers) {
                const auto [i, j, index] = owned[task];
                configurationPairBlocks(features[static_cast<std::size_t>(i)],
                                        features[static_cast<std::size_t>(j)],
                                        pairs, dimensions, length_scales,
                                        magnitude_variance, types, blocks);
                for (std::size_t channel = 0; channel < channels; ++channel) {
                    const auto& block = blocks[channel];
                    auto& out = result[channel];
                    for (Eigen::Index lc = -1; lc < dimensions; ++lc)
                        for (Eigen::Index rc = -1; rc < dimensions; ++rc) {
                            const double value = block(1 + lc, 1 + rc);
                            out(channelOffset(lc, n) + i,
                                channelOffset(rc, n) + j) = value;
                            if (i != j)
                                out(channelOffset(rc, n) + j,
                                    channelOffset(lc, n) + i) = value;
                        }
                }
            }
        });
    });
    return result;
}

Eigen::VectorXd AdditivePairKernel::contractJointLogLengthDerivatives(
    const std::vector<PairFeatures>& features, const std::vector<Pair>& pairs,
    Eigen::Index dimensions, const Eigen::VectorXd& length_scales,
    double magnitude_variance, const std::vector<Eigen::Index>& types,
    const Eigen::MatrixXd& weight, const linalg::MpiContext& communication,
    const linalg::LocalExecutor& execution)
{
    const Eigen::Index n = static_cast<Eigen::Index>(features.size());
    const auto owned = ownedConfigurationPairs(n, communication);
    const std::size_t workers = std::min(
        owned.size(), static_cast<std::size_t>(execution.concurrency()));
    std::array<Eigen::MatrixXd, 1> products{
        Eigen::MatrixXd::Zero(1 + length_scales.size(), n * (n + 1) / 2)};
    linalg::assembleCollectively(communication, products, [&] {
        if (weight.rows() != n * (1 + dimensions) ||
            weight.cols() != weight.rows() || !weight.allFinite())
            throw std::invalid_argument(
                "pair derivative weight has invalid shape");
        std::vector<std::vector<Eigen::Index>> by_type(length_scales.size());
        for (std::size_t p = 0; p < pairs.size(); ++p)
            by_type.at(pairs[p].type).push_back(static_cast<Eigen::Index>(p));
        std::vector<bool> selected(length_scales.size(), false);
        for (const auto type: types)
            selected.at(type) = true;
        PhaseTimers::pair_contraction_tiles.fetch_add(
            owned.size(), std::memory_order_relaxed);
        execution.forEach(workers, [&](std::size_t worker) {
            Eigen::MatrixXd block(1 + dimensions, 1 + dimensions);
            for (std::size_t task = worker; task < owned.size();
                 task += workers) {
                const auto [i, j, index] = owned[task];
                auto part = products.front().col(index);
                const auto& left = features[i];
                const auto& right = features[j];
                // Off-diagonal configuration blocks include their transposes.
                // The adjoint need not be symmetric.
                for (Eigen::Index lc = -1; lc < dimensions; ++lc)
                    for (Eigen::Index rc = -1; rc < dimensions; ++rc) {
                        const auto row = channelOffset(lc, n) + i;
                        const auto col = channelOffset(rc, n) + j;
                        block(1 + lc, 1 + rc) =
                            weight(row, col) +
                            (i != j ? weight(col, row) : 0.0);
                    }
                for (Eigen::Index type = 0; type < length_scales.size();
                     ++type) {
                    const double s = inverseLengthSquared(length_scales(type));
                    for (const auto p: by_type[type])
                        for (const auto q: by_type[type]) {
                            const auto& a = pairs[p];
                            const auto& b = pairs[q];
                            double l = 0.0, r = 0.0, mixed = 0.0;
                            for (int c = 0; c < 3; ++c) {
                                const auto ac = 1 + 3 * a.first + c;
                                const auto bc = 1 + 3 * b.first + c;
                                l += left.gradient(p, c) *
                                     (block(ac, 0) -
                                      (a.second >= 0
                                           ? block(1 + 3 * a.second + c, 0)
                                           : 0.0));
                                r += right.gradient(q, c) *
                                     (block(0, bc) -
                                      (b.second >= 0
                                           ? block(0, 1 + 3 * b.second + c)
                                           : 0.0));
                                for (int d = 0; d < 3; ++d) {
                                    const auto bd = 1 + 3 * b.first + d;
                                    double w = block(ac, bd);
                                    if (a.second >= 0)
                                        w -= block(1 + 3 * a.second + c, bd);
                                    if (b.second >= 0)
                                        w -= block(ac, 1 + 3 * b.second + d);
                                    if (a.second >= 0 && b.second >= 0)
                                        w += block(1 + 3 * a.second + c,
                                                   1 + 3 * b.second + d);
                                    mixed += left.gradient(p, c) *
                                             right.gradient(q, d) * w;
                                }
                            }
                            const double delta = left.u(p) - right.u(q);
                            const SeValue se = squaredExponential(
                                magnitude_variance, s, delta);
                            const auto contract =
                                [&](const PairTermWeights& w) {
                                    return w.energy * block(0, 0) + w.left * l +
                                           w.right * r + w.product * mixed;
                                };
                            part(0) += contract(
                                pairTermWeightsFromSe(se, s, delta, false));
                            if (selected[type])
                                part(type + 1) += contract(
                                    pairTermWeightsFromSe(se, s, delta, true));
                        }
                }
            }
        });
    });
    // A fixed configuration-pair order makes the final contraction identical
    // for local workers and for any partition of the fitting communicator.
    Eigen::VectorXd total(products.front().rows());
    for (Eigen::Index parameter = 0; parameter < total.size(); ++parameter) {
        linalg::CompensatedSum sum;
        for (Eigen::Index index = 0; index < products.front().cols(); ++index)
            sum.add(products.front()(parameter, index));
        total(parameter) = sum.value();
    }
    Eigen::VectorXd result(1 + types.size());
    result(0) = total(0);
    for (std::size_t i = 0; i < types.size(); ++i)
        result(static_cast<Eigen::Index>(i) + 1) = total(types[i] + 1);
    return result;
}

double AdditivePairKernel::directionalInverseLength(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& direction) const
{
    if (direction.size() != dof_ || !direction.allFinite())
        throw std::invalid_argument("invalid pair-kernel direction");
    const PairFeatures query = features(positions);
    double inverse_length = 0.0;
    for (std::size_t p = 0; p < pairs_.size(); ++p) {
        const Pair& pair = pairs_[p];
        double projected = 0.0;
        for (int c = 0; c < 3; ++c) {
            projected +=
                query.gradient(static_cast<Eigen::Index>(p), c) *
                (direction(3 * pair.first + c) -
                 (pair.second >= 0 ? direction(3 * pair.second + c) : 0.0));
        }
        inverse_length = std::max(
            inverse_length, std::abs(projected) / length_scales_(pair.type));
    }
    return inverse_length;
}

Eigen::MatrixXd AdditivePairKernel::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    return assemble(rowFeatures(left_positions), rowFeatures(right_positions));
}

Eigen::MatrixXd AdditivePairKernel::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    return jointWithLogLengthDerivatives(rowFeatures(positions), pairs_, dof_,
                                         length_scales_, magnitude_variance_,
                                         {})
        .front();
}

Eigen::MatrixXd AdditivePairKernel::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    if (left_channel < -1 || left_channel >= dof_ || right_channel < -1 ||
        right_channel >= dof_)
        throw std::invalid_argument("pair covariance channel is invalid");
    const Eigen::MatrixXd joint =
        jointEnergyGradientCrossCovariance(left_positions, right_positions);
    return joint.block(channelOffset(left_channel, left_positions.rows()),
                       channelOffset(right_channel, right_positions.rows()),
                       left_positions.rows(), right_positions.rows());
}

Eigen::VectorXd AdditivePairKernel::energyDiagonal(
    const Eigen::MatrixXd& positions) const
{
    const auto rows = rowFeatures(positions);
    Eigen::VectorXd result(positions.rows());
    for (Eigen::Index i = 0; i < positions.rows(); ++i) {
        const auto& f = rows[static_cast<std::size_t>(i)];
        gpr::safemath::ReproAccumulator sum;
        for (std::size_t p = 0; p < pairs_.size(); ++p) {
            const double s =
                inverseLengthSquared(length_scales_(pairs_[p].type));
            for (std::size_t q = 0; q < pairs_.size(); ++q) {
                if (pairs_[q].type != pairs_[p].type) continue;
                const double delta = f.u(static_cast<Eigen::Index>(p)) -
                                     f.u(static_cast<Eigen::Index>(q));
                const SeValue se =
                    squaredExponential(magnitude_variance_, s, delta);
                if (!se.vanished) sum.add(se.k);
            }
        }
        result(i) = sum.finalize();
    }
    return result;
}

AdditivePairKernel::MeanBasis AdditivePairKernel::prepareMeanBasis(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    requireDimension(training, dof_, "pair kernel training positions");
    const Eigen::Index rows = training.rows();
    if (weights.size() != rows * (dof_ + 1) || !weights.allFinite())
        throw std::invalid_argument("invalid pair kernel mean coefficients");
    const Eigen::Index count = static_cast<Eigen::Index>(pairs_.size());
    MeanBasis basis;
    basis.type.reserve(static_cast<std::size_t>(rows * count));
    basis.u.resize(rows * count);
    basis.energy_weight.resize(rows * count);
    basis.gradient_weight.resize(rows * count);
    for (Eigen::Index row = 0; row < rows; ++row) {
        const PairFeatures f = features(training.row(row).transpose());
        for (Eigen::Index q = 0; q < count; ++q) {
            const Pair& pair = pairs_[static_cast<std::size_t>(q)];
            double contraction = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double wa =
                    weights((3 * pair.first + c + 1) * rows + row);
                const double wb =
                    pair.second >= 0
                        ? weights((3 * pair.second + c + 1) * rows + row)
                        : 0.0;
                contraction += f.gradient(q, c) * (wa - wb);
            }
            const Eigen::Index index = row * count + q;
            basis.type.push_back(pair.type);
            basis.u(index) = f.u(q);
            basis.energy_weight(index) = weights(row);
            basis.gradient_weight(index) = contraction;
        }
    }
    return basis;
}

void AdditivePairKernel::meanDerivatives(const PairFeatures& query,
                                         const MeanBasis& basis,
                                         Eigen::VectorXd& value,
                                         Eigen::VectorXd& first,
                                         Eigen::VectorXd& second) const
{
    // The fitted scalar process of type t at u:
    //   phi(u) = sum_q [k(u, u_q) e_q + s (u - u_q) k(u, u_q) g_q],
    // its u derivative and second derivative.
    const Eigen::Index count = static_cast<Eigen::Index>(pairs_.size());
    value.setZero(count);
    first.setZero(count);
    second.setZero(count);
    const Eigen::Index terms = basis.u.size();
    for (Eigen::Index p = 0; p < count; ++p) {
        const Eigen::Index type = pairs_[static_cast<std::size_t>(p)].type;
        const double s = inverseLengthSquared(length_scales_(type));
        double v = 0.0, d1 = 0.0, d2 = 0.0;
        for (Eigen::Index q = 0; q < terms; ++q) {
            if (basis.type[static_cast<std::size_t>(q)] != type) continue;
            const double delta = query.u(p) - basis.u(q);
            const SeValue se =
                squaredExponential(magnitude_variance_, s, delta);
            if (se.vanished) continue;
            const double k = se.k;
            const double sd2 = se.sd2;
            const double e = basis.energy_weight(q);
            const double g = basis.gradient_weight(q);
            v += k * e + s * delta * k * g;
            d1 += -s * delta * k * e + s * k * (1.0 - sd2) * g;
            d2 += s * k * (sd2 - 1.0) * e + s * s * delta * k * (sd2 - 3.0) * g;
        }
        value(p) = v;
        first(p) = d1;
        second(p) = d2;
    }
}

KernelOperator::MeanFunction AdditivePairKernel::prepareMean(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    return [kernel = *this, basis = prepareMeanBasis(training, weights)](
               const Eigen::MatrixXd& query) -> Eigen::VectorXd {
        requireDimension(query, kernel.dof_, "pair kernel mean query");
        const Eigen::Index nl = query.rows();
        Eigen::VectorXd result = Eigen::VectorXd::Zero(nl * (kernel.dof_ + 1));
        Eigen::VectorXd value, first, second;
        for (Eigen::Index i = 0; i < nl; ++i) {
            const PairFeatures f = kernel.features(query.row(i).transpose());
            kernel.meanDerivatives(f, basis, value, first, second);
            result(i) = gpr::safemath::sum2(value);
            for (std::size_t p = 0; p < kernel.pairs_.size(); ++p) {
                const Pair& pair = kernel.pairs_[p];
                const double coefficient = first(static_cast<Eigen::Index>(p));
                for (int c = 0; c < 3; ++c) {
                    const double g =
                        coefficient *
                        f.gradient(static_cast<Eigen::Index>(p), c);
                    result(nl * (1 + 3 * pair.first + c) + i) += g;
                    if (pair.second >= 0)
                        result(nl * (1 + 3 * pair.second + c) + i) -= g;
                }
            }
        }
        return result;
    };
}

KernelOperator::CrossCovarianceFunction
AdditivePairKernel::prepareCrossCovariance(
    const Eigen::MatrixXd& training) const
{
    return [kernel = *this, right = rowFeatures(training)](
               const Eigen::MatrixXd& query) -> Eigen::MatrixXd {
        return kernel.assemble(kernel.rowFeatures(query), right);
    };
}

Eigen::VectorXd AdditivePairKernel::applyJointCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions,
    const Eigen::VectorXd& weights) const
{
    return prepareMean(right_positions, weights)(left_positions);
}

KernelOperator::MeanHessianPreparation AdditivePairKernel::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    auto basis =
        std::make_shared<const MeanBasis>(prepareMeanBasis(training, weights));
    return [kernel = *this, basis = std::move(basis)](
               const Eigen::VectorXd& position) -> HessianAction {
        if (position.size() != kernel.dof_ || !position.allFinite()) return {};
        const PairFeatures f = kernel.features(position);
        Eigen::VectorXd value, first, second;
        kernel.meanDerivatives(f, *basis, value, first, second);
        std::vector<priors::PriorHessianPair> pair_blocks;
        pair_blocks.reserve(kernel.pairs_.size());
        for (std::size_t p = 0; p < kernel.pairs_.size(); ++p) {
            const Pair& pair = kernel.pairs_[p];
            const Eigen::Index row = static_cast<Eigen::Index>(p);
            const Eigen::Vector3d g = f.gradient.row(row).transpose();
            // g = dr / r^3 with |g| = 1 / r^2; the Hessian of 1 / r is
            // (3 dr dr^T / r^2 - I) / r^3.
            const double inverse_r2 = gpr::safemath::blueNorm2(g.data(), 3);
            if (!(inverse_r2 > 0.0) || !std::isfinite(inverse_r2)) {
                pair_blocks.push_back({3 * pair.first,
                                       pair.second >= 0 ? 3 * pair.second : -1,
                                       Eigen::Matrix3d::Zero()});
                continue;
            }
            const double inverse_r = std::sqrt(inverse_r2);
            const Eigen::Vector3d unit = g / inverse_r2;
            const Eigen::Matrix3d curvature =
                inverse_r2 * inverse_r *
                (3.0 * unit * unit.transpose() - Eigen::Matrix3d::Identity());
            const Eigen::Matrix3d block =
                second(row) * (g * g.transpose()) + first(row) * curvature;
            if (!block.allFinite()) return {};
            pair_blocks.push_back({3 * pair.first,
                                   pair.second >= 0 ? 3 * pair.second : -1,
                                   block});
        }
        return [pair_blocks = std::move(pair_blocks), dof = kernel.dof_](
                   const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
            if (direction.size() != dof || !direction.allFinite()) return false;
            action = priors::applyPriorHessianPairs(pair_blocks, direction);
            return action.allFinite();
        };
    };
}

KernelOperator::MeanHessianFunction
AdditivePairKernel::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    auto prepare = prepareMeanHessian(training, weights);
    return [prepare = std::move(prepare)](const Eigen::VectorXd& position,
                                          const Eigen::VectorXd& direction,
                                          Eigen::VectorXd& action) {
        const auto apply = prepare(position);
        return static_cast<bool>(apply) && apply(direction, action);
    };
}

bool AdditivePairKernel::meanHessianVector(const Coord& training,
                                           const Eigen::VectorXd& weights,
                                           const Eigen::VectorXd& position,
                                           const Eigen::VectorXd& direction,
                                           Eigen::VectorXd& action) const
{
    if (position.size() != dof_ || direction.size() != dof_ ||
        !position.allFinite() || !direction.allFinite())
        return false;
    const auto apply = prepareMeanHessian(training, weights)(position);
    return static_cast<bool>(apply) && apply(direction, action);
}

}  // namespace gpr
