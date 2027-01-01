// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../auxiliary/MinImage.h"
#include "../linalg/CompensatedSum.h"
#include "../linalg/TileParallel.h"
#include "../numerics/PortableMath.h"
#include "KernelOperator.h"
#include "SexpatCF.h"
#include "gpr/linalg/MpiCollectives.h"
#ifdef GPR_LINALG_SCALAPACK
#include "../linalg/Backend.h"
#endif

namespace gpr {

namespace {
#ifdef GPR_PLAIN_PREDICT_SUM
struct CompSum {
    double sum = 0.0;
    double corr = 0.0;
    inline void add(double x)
    {
        sum += x;
    }
    inline double value() const
    {
        return sum + corr;
    }
};
#else
using CompSum = gpr::linalg::CompensatedSum;
#endif
}  // namespace

namespace {
Eigen::MatrixXd assembleRadialPairCovariance(
    std::span<const CutoffPairFeatures> left_rows,
    std::span<const CutoffPairFeatures> right_rows, Eigen::Index dof,
    const Eigen::VectorXd& lengths, double magnitude)
{
    const Eigen::Index nl = static_cast<Eigen::Index>(left_rows.size());
    const Eigen::Index nr = static_cast<Eigen::Index>(right_rows.size());
    Eigen::MatrixXd result(nl * (dof + 1), nr * (dof + 1));
    using Vector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
    using Matrix = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
    using Matrix3 = Eigen::Matrix<long double, 3, 3>;
    const auto add_gradient = [&](Vector& output, const CutoffPairFeature& pair,
                                  long double weight) {
        const auto contribution =
            (weight * pair.gradient.cast<long double>()).eval();
        output.segment<3>(3 * pair.first) += contribution;
        if (3 * pair.second < dof)
            output.segment<3>(3 * pair.second) -= contribution;
    };

    for (Eigen::Index i = 0; i < nl; ++i) {
        for (Eigen::Index j = 0; j < nr; ++j) {
            long double squared_distance = 0.0L;
            Vector left_projection = Vector::Zero(dof);
            Vector right_projection = Vector::Zero(dof);
            Matrix jacobian_cross = Matrix::Zero(dof, dof);
            forEachCutoffPair(
                left_rows[i], right_rows[j],
                [&](const CutoffPairFeature* a, const CutoffPairFeature* b) {
                    const Eigen::Index type = a ? a->type : b->type;
                    const long double length =
                        lengths.data()[lengths.size() == 1 ? 0 : type];
                    const long double inverse = 1.0L / (length * length);
                    const long double delta =
                        (a ? a->value : 0.0L) - (b ? b->value : 0.0L);
                    squared_distance += inverse * delta * delta;
                    if (a) add_gradient(left_projection, *a, inverse * delta);
                    if (b) add_gradient(right_projection, *b, inverse * delta);
                    if (!a || !b) return;
                    // A pair Jacobian has at most two Cartesian atom blocks.
                    const Matrix3 cross =
                        inverse * a->gradient.cast<long double>() *
                        b->gradient.cast<long double>().transpose();
                    jacobian_cross.block<3, 3>(3 * a->first, 3 * b->first) +=
                        cross;
                    if (3 * b->second < dof)
                        jacobian_cross.block<3, 3>(3 * a->first,
                                                   3 * b->second) -= cross;
                    if (3 * a->second < dof) {
                        jacobian_cross.block<3, 3>(3 * a->second,
                                                   3 * b->first) -= cross;
                        if (3 * b->second < dof)
                            jacobian_cross.block<3, 3>(3 * a->second,
                                                       3 * b->second) += cross;
                    }
                });
            const long double kernel = magnitude * std::exp(-squared_distance);
            result(i, j) = static_cast<double>(kernel);
            for (Eigen::Index a = 0; a < dof; ++a) {
                result((a + 1) * nl + i, j) =
                    static_cast<double>(-2.0L * kernel * left_projection(a));
                result(i, (a + 1) * nr + j) =
                    static_cast<double>(2.0L * kernel * right_projection(a));
                for (Eigen::Index b = 0; b < dof; ++b)
                    result((a + 1) * nl + i, (b + 1) * nr + j) =
                        static_cast<double>(
                            kernel *
                            (2.0L * jacobian_cross(a, b) -
                             4.0L * left_projection(a) * right_projection(b)));
            }
        }
    }
    return result;
}
}  // namespace

Eigen::MatrixXd Sexpat::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    const Eigen::Index dof = 3 * primitive_->conf_info.atoms_mov.type.size();
    if (dof <= 0 || left_positions.cols() != dof ||
        right_positions.cols() != dof || !left_positions.allFinite() ||
        !right_positions.allFinite())
        throw std::invalid_argument(
            "Sexpat joint covariance requires molecular Cartesian rows");
    const auto& lengths = primitive_->lengthScale;
    bool positive_lengths =
        lengths.size() == 1 || lengths.size() == primitive_->conf_info.n_pt;
    for (Eigen::Index i = 0; i < lengths.size(); ++i)
        positive_lengths = positive_lengths && lengths.data()[i] > 0.0;
    // Infinite lengths remove inactive pair types with an exact zero weight.
    if (!positive_lengths)
        throw std::invalid_argument(
            "Sexpat joint covariance requires positive pair length scales");

    const auto left_rows = radialPairFeatures(
        left_positions, primitive_->conf_info, primitive_->farFieldRadius());
    const auto right_rows = radialPairFeatures(
        right_positions, primitive_->conf_info, primitive_->farFieldRadius());
    return assembleRadialPairCovariance(
        left_rows, right_rows, dof,
        Eigen::Map<const Eigen::VectorXd>(lengths.data(), lengths.size()),
        primitive_->magnSigma2);
}

KernelOperator::JointCovarianceTileFunction Sexpat::prepareJointCovarianceTiles(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dof = 3 * primitive_->conf_info.atoms_mov.type.size();
    if (dof <= 0 || positions.cols() != dof || !positions.allFinite())
        throw std::invalid_argument(
            "Sexpat joint covariance requires molecular Cartesian rows");
    const auto& parameters = primitive_->lengthScale;
    const Eigen::VectorXd lengths =
        Eigen::Map<const Eigen::VectorXd>(parameters.data(), parameters.size());
    if ((lengths.size() != 1 && lengths.size() != primitive_->conf_info.n_pt) ||
        !(lengths.array() > 0.0).all())
        throw std::invalid_argument(
            "Sexpat joint covariance requires positive pair length scales");
    return [rows = radialPairFeatures(positions, primitive_->conf_info,
                                      primitive_->farFieldRadius()),
            lengths, magnitude = primitive_->magnSigma2,
            dof](Eigen::Index i, Eigen::Index j) -> Eigen::MatrixXd {
        const auto count = static_cast<Eigen::Index>(rows.size());
        if (i < 0 || j < 0 || i >= count || j >= count)
            throw std::out_of_range("pair covariance tile index is invalid");
        const std::span<const CutoffPairFeatures> span(rows);
        return assembleRadialPairCovariance(
            span.subspan(i, 1), span.subspan(j, 1), dof, lengths, magnitude);
    };
}

bool Sexpat::meanHessianVector(const Coord& training,
                               const Eigen::VectorXd& weights,
                               const Eigen::VectorXd& position,
                               const Eigen::VectorXd& direction,
                               Eigen::VectorXd& action) const
{
    const auto fitted = prepareMeanHessianVector(training, weights);
    return fitted && fitted(position, direction, action);
}

KernelOperator::MeanHessianFunction Sexpat::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const auto prepare = prepareMeanHessian(training, weights);
    if (!prepare) return {};
    return
        [prepare](const Eigen::VectorXd& position,
                  const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
            const auto apply = prepare(position);
            return apply && apply(direction, action);
        };
}

namespace {

using LongVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
using LongMatrix = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
using LongVector3 = Eigen::Matrix<long double, 3, 1>;
using LongMatrix3 = Eigen::Matrix<long double, 3, 3>;

constexpr Eigen::Index kHessianBlock = 8;
using HessianPacket = Eigen::Array<double, kHessianBlock, 1>;

// Branchless Knuth TwoSum / Ogita-Rump-Oishi Sum2 compensation over SIMD lanes.
struct PacketTwoSum {
    HessianPacket sum = HessianPacket::Zero();
    HessianPacket err = HessianPacket::Zero();

    inline void add(const HessianPacket& value) noexcept
    {
        const HessianPacket s = sum + value;
        const HessianPacket v = s - sum;
        err += (sum - (s - v)) + (value - v);
        sum = s;
    }

    [[nodiscard]] inline HessianPacket value() const noexcept
    {
        return sum + err;
    }
};

struct CutoffTrainPair {
    Eigen::Index first = 0;
    Eigen::Index second = 0;
    Eigen::Index type = 0;
    double value = 0.0;
    double contraction = 0.0;
};

template <typename LeftRow, typename Function>
void forEachPairUnion(const LeftRow& left, const CutoffPairFeatures& right,
                      Function&& function)
{
    std::size_t i = 0, j = 0;
    while (i < left.size() || j < right.size()) {
        if (j == right.size() ||
            (i < left.size() &&
             std::make_pair(left[i].first, left[i].second) <
                 std::make_pair(right[j].first, right[j].second))) {
            function(&left[i++], nullptr);
        } else if (i == left.size() ||
                   std::make_pair(right[j].first, right[j].second) <
                       std::make_pair(left[i].first, left[i].second)) {
            function(nullptr, &right[j++]);
        } else {
            function(&left[i++], &right[j++]);
        }
    }
}

[[nodiscard]] bool validSexpatHessianInputs(const SexpatCF& source,
                                            const Eigen::MatrixXd& training,
                                            const Eigen::VectorXd& weights)
{
    const Eigen::Index n = training.rows(), dof = training.cols();
    const auto& conf = source.getConfInfo();
    const auto& lengths = source.getAtomisticLengthScaleRef();
    return n >= 0 && dof > 0 && dof == 3 * conf.atoms_mov.type.size() &&
           weights.size() == n * (dof + 1) && training.allFinite() &&
           weights.allFinite() && lengths.size() > 0 &&
           (lengths.size() == 1 || lengths.size() == conf.n_pt) &&
           (lengths.array() > 0.0).all() && lengths.allFinite() &&
           std::isfinite(source.getMagnSigma2()) &&
           source.getMagnSigma2() >= 0.0 &&
           std::isfinite(source.farFieldRadius()) &&
           source.farFieldRadius() >= 0.0 &&
           !(source.farFieldRadius() > 0.0 && conf.pair_cutoff > 0.0);
}

// k = sigma^2 exp(-d) vanishes identically at sigma^2 = 0, so its Hessian is
// exactly zero for every length scale and coefficient.
Sexpat::MeanHessianMatrixFunction zeroSexpatMeanHessianMatrix(Eigen::Index dof)
{
    return [dof](const Eigen::VectorXd& position, Eigen::MatrixXd& hessian) {
        if (position.size() != dof || !position.allFinite()) return false;
        hessian = Eigen::MatrixXd::Zero(dof, dof);
        return true;
    };
}

KernelOperator::MeanHessianPreparation zeroSexpatMeanHessian(Eigen::Index dof)
{
    return
        [dof](
            const Eigen::VectorXd& position) -> KernelOperator::HessianAction {
            if (position.size() != dof || !position.allFinite()) return {};
            return [dof](const Eigen::VectorXd& direction,
                         Eigen::VectorXd& action) {
                if (direction.size() != dof || !direction.allFinite())
                    return false;
                action = Eigen::VectorXd::Zero(dof);
                return true;
            };
        };
}

struct SexpatMeanBasisDouble {
    std::shared_ptr<const SexpatCF> primitive;
    Eigen::VectorXd energy_weights;
    std::vector<double> inverse_lengths;
    Eigen::Index n = 0;
    Eigen::Index dof = 0;
    bool fixed_vocabulary = false;
    Eigen::Index num_pairs = 0;
    std::vector<Eigen::Index> pair_first;
    std::vector<Eigen::Index> pair_second;
    std::vector<Eigen::Index> pair_type;
    std::vector<double> packed_values;
    std::vector<double> packed_contractions;
    std::vector<std::vector<CutoffTrainPair>> cutoff_rows;
};

struct SexpatMeanHessianDouble {
    CutoffPairFeatures pairs;
    std::vector<Eigen::Matrix3d> local;
    Eigen::MatrixXd u, v;
    Eigen::VectorXd kernel, weighted_scalar;
    bool translation_invariant = true;
};

struct SexpatMeanBasisLong {
    std::shared_ptr<const SexpatCF> primitive;
    std::vector<CutoffPairFeatures> rows;
    std::vector<std::vector<long double>> gradient_weights;
    Eigen::VectorXd energy_weights;
    Eigen::Index n = 0;
    Eigen::Index dof = 0;
};

// H = sum_i k_i(s_i u_i u_i^T + v_i u_i^T + u_i v_i^T) + sparse radial
// blocks. The query forms the exponentials and pair contractions once.
struct SexpatMeanHessianLong {
    CutoffPairFeatures pairs;
    std::vector<LongMatrix3> local;
    LongMatrix u, v;
    LongVector kernel, weighted_scalar;
    bool translation_invariant = true;
};

std::shared_ptr<const SexpatMeanBasisDouble> prepareSexpatMeanBasisDouble(
    const SexpatCF& source, const Eigen::MatrixXd& training,
    const Eigen::VectorXd& weights)
{
    if (!validSexpatHessianInputs(source, training, weights)) return nullptr;
    const Eigen::Index n = training.rows(), dof = training.cols();
    auto primitive = std::make_shared<SexpatCF>(source);
    primitive->clearDistanceCache();
    auto basis = std::make_shared<SexpatMeanBasisDouble>();
    basis->n = n;
    basis->dof = dof;
    basis->energy_weights = weights.head(n);
    const auto& conf = primitive->getConfInfo();
    const auto& lengths = primitive->getAtomisticLengthScaleRef();
    // Every pair term carries 2 / l^2, so l^2 and 2 / l^2 must both be normal
    // binary64; the long double path has the wider exponent range.
    basis->inverse_lengths.resize(static_cast<std::size_t>(lengths.size()));
    for (Eigen::Index t = 0; t < lengths.size(); ++t) {
        const double square = lengths.data()[t] * lengths.data()[t];
        const double inverse = 1.0 / square;
        if (!std::isnormal(square) || !std::isnormal(2.0 * inverse))
            throw std::range_error(
                "Sexpat double Hessian: inverse squared length scale is not "
                "representable in binary64; use HessianPrecision::LongDouble");
        basis->inverse_lengths[static_cast<std::size_t>(t)] = inverse;
    }
    const auto representable = [](double contraction) {
        if (!std::isfinite(contraction))
            throw std::range_error(
                "Sexpat double Hessian: gradient-weight contraction is not "
                "representable in binary64; use HessianPrecision::LongDouble");
        return contraction;
    };
    const auto rows =
        radialPairFeatures(training, conf, primitive->farFieldRadius());
    for (Eigen::Index i = 0; i < n; ++i) {
        for (const auto& pair: rows[i]) {
            if (pair.type < 0 ||
                (lengths.size() != 1 && pair.type >= lengths.size()))
                return nullptr;
        }
    }
    if (conf.pair_cutoff == 0.0 && n > 0) {
        const Eigen::Index P = static_cast<Eigen::Index>(rows[0].size());
        for (Eigen::Index i = 1; i < n; ++i) {
            if (static_cast<Eigen::Index>(rows[i].size()) != P) return nullptr;
            for (Eigen::Index p = 0; p < P; ++p) {
                if (rows[i][p].first != rows[0][p].first ||
                    rows[i][p].second != rows[0][p].second ||
                    rows[i][p].type != rows[0][p].type)
                    return nullptr;
            }
        }
        basis->fixed_vocabulary = true;
        basis->num_pairs = P;
        basis->pair_first.resize(P);
        basis->pair_second.resize(P);
        basis->pair_type.resize(P);
        for (Eigen::Index p = 0; p < P; ++p) {
            basis->pair_first[p] = rows[0][p].first;
            basis->pair_second[p] = rows[0][p].second;
            basis->pair_type[p] = rows[0][p].type;
        }
        const Eigen::Index n_blocks = (n + kHessianBlock - 1) / kHessianBlock;
        basis->packed_values.assign(
            static_cast<std::size_t>(n_blocks * P * kHessianBlock), 0.0);
        basis->packed_contractions.assign(
            static_cast<std::size_t>(n_blocks * P * kHessianBlock), 0.0);
        for (Eigen::Index b_idx = 0; b_idx < n_blocks; ++b_idx) {
            const Eigen::Index i0 = b_idx * kHessianBlock;
            const Eigen::Index count = std::min(kHessianBlock, n - i0);
            for (Eigen::Index p = 0; p < P; ++p) {
                const std::size_t offset =
                    static_cast<std::size_t>((b_idx * P + p) * kHessianBlock);
                for (Eigen::Index k = 0; k < count; ++k) {
                    const Eigen::Index i = i0 + k;
                    const auto& pair = rows[i][p];
                    linalg::CompensatedSum contraction;
                    for (Eigen::Index d = 0; d < 3; ++d) {
                        const double first =
                            weights((3 * pair.first + d + 1) * n + i);
                        const double second =
                            pair.second < dof / 3
                                ? weights((3 * pair.second + d + 1) * n + i)
                                : 0.0;
                        contraction.add((first - second) * pair.gradient(d));
                    }
                    basis->packed_values[offset + k] = pair.value;
                    basis->packed_contractions[offset + k] =
                        representable(contraction.value());
                }
            }
        }
    } else {
        basis->fixed_vocabulary = false;
        basis->cutoff_rows.resize(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            auto& dst = basis->cutoff_rows[i];
            dst.reserve(rows[i].size());
            for (const auto& pair: rows[i]) {
                linalg::CompensatedSum contraction;
                for (Eigen::Index d = 0; d < 3; ++d) {
                    const double first =
                        weights((3 * pair.first + d + 1) * n + i);
                    const double second =
                        pair.second < dof / 3
                            ? weights((3 * pair.second + d + 1) * n + i)
                            : 0.0;
                    contraction.add((first - second) * pair.gradient(d));
                }
                dst.push_back({pair.first, pair.second, pair.type, pair.value,
                               representable(contraction.value())});
            }
        }
    }
    basis->primitive = std::move(primitive);
    return basis;
}

std::shared_ptr<const SexpatMeanHessianDouble> prepareSexpatMeanHessianDouble(
    const SexpatMeanBasisDouble& basis, const Eigen::VectorXd& position)
{
    const Eigen::Index n = basis.n, dof = basis.dof;
    if (position.size() != dof || !position.allFinite()) return nullptr;
    const SexpatCF& primitive = *basis.primitive;
    const Coord query_position = position.transpose();
    auto hessian = std::make_shared<SexpatMeanHessianDouble>();
    hessian->pairs = radialPairFeatures(query_position, primitive.getConfInfo(),
                                        primitive.farFieldRadius())
                         .front();
    const auto& query = hessian->pairs;
    const auto& lengths = primitive.getAtomisticLengthScaleRef();
    for (const auto& pair: query) {
        if (pair.type < 0 ||
            (lengths.size() != 1 && pair.type >= lengths.size()))
            return nullptr;
    }
    const auto inverse_length = [&](Eigen::Index type) -> double {
        return basis.inverse_lengths[static_cast<std::size_t>(
            lengths.size() == 1 ? 0 : type)];
    };

    if (basis.fixed_vocabulary) {
        const Eigen::Index P = basis.num_pairs;
        if (static_cast<Eigen::Index>(query.size()) != P) return nullptr;
        std::vector<double> inv_p(P), q_val(P);
        std::vector<Eigen::Vector3d> two_inv_grad(P);
        std::vector<Eigen::Index> first3(P), second3(P);
        for (Eigen::Index p = 0; p < P; ++p) {
            if (query[p].first != basis.pair_first[p] ||
                query[p].second != basis.pair_second[p] ||
                query[p].type != basis.pair_type[p])
                return nullptr;
            inv_p[p] = inverse_length(query[p].type);
            q_val[p] = query[p].value;
            two_inv_grad[p] = (2.0 * inv_p[p]) * query[p].gradient;
            first3[p] = 3 * query[p].first;
            second3[p] = query[p].second < dof / 3 ? 3 * query[p].second : -1;
        }

        hessian->u.resize(n, dof);
        hessian->v.resize(n, dof);
        hessian->kernel.resize(n);
        hessian->weighted_scalar.resize(n);
        std::vector<PacketTwoSum> grad_coeff_pkt(P);
        PacketTwoSum scalar_sum_pkt;
        Eigen::Matrix<double, kHessianBlock, Eigen::Dynamic, Eigen::ColMajor>
            u_blk(kHessianBlock, dof);
        Eigen::Matrix<double, kHessianBlock, Eigen::Dynamic, Eigen::ColMajor>
            v_blk(kHessianBlock, dof);

        const Eigen::Index n_blocks = (n + kHessianBlock - 1) / kHessianBlock;
        for (Eigen::Index b_idx = 0; b_idx < n_blocks; ++b_idx) {
            const Eigen::Index i0 = b_idx * kHessianBlock;
            const Eigen::Index count = std::min(kHessianBlock, n - i0);
            u_blk.setZero();
            v_blk.setZero();

            PacketTwoSum dist_comp, scalar_comp;
            for (Eigen::Index k = 0; k < count; ++k)
                scalar_comp.sum(k) = basis.energy_weights(i0 + k);

            const double* __restrict__ val_base =
                basis.packed_values.data() +
                static_cast<std::size_t>(b_idx * P * kHessianBlock);
            const double* __restrict__ c_base =
                basis.packed_contractions.data() +
                static_cast<std::size_t>(b_idx * P * kHessianBlock);

            for (Eigen::Index p = 0; p < P; ++p) {
                const double inv = inv_p[p];
                const HessianPacket t_val = Eigen::Map<const HessianPacket>(
                    val_base + p * kHessianBlock);
                const HessianPacket c =
                    Eigen::Map<const HessianPacket>(c_base + p * kHessianBlock);
                const HessianPacket delta = t_val - q_val[p];
                dist_comp.add((inv * delta) * delta);
                scalar_comp.add((-2.0 * inv) * (delta * c));

                const Eigen::Vector3d& g = two_inv_grad[p];
                const Eigen::Index a = first3[p];
                const Eigen::Index b = second3[p];
                double* __restrict__ ua = u_blk.col(a).data();
                double* __restrict__ va = v_blk.col(a).data();
                if (b >= 0) {
                    double* __restrict__ ub = u_blk.col(b).data();
                    double* __restrict__ vb = v_blk.col(b).data();
                    for (int d = 0; d < 3; ++d) {
                        const HessianPacket u_term = delta * g(d);
                        const HessianPacket v_term = c * g(d);
                        Eigen::Map<HessianPacket>(ua + d * kHessianBlock) +=
                            u_term;
                        Eigen::Map<HessianPacket>(ub + d * kHessianBlock) -=
                            u_term;
                        Eigen::Map<HessianPacket>(va + d * kHessianBlock) +=
                            v_term;
                        Eigen::Map<HessianPacket>(vb + d * kHessianBlock) -=
                            v_term;
                    }
                } else {
                    for (int d = 0; d < 3; ++d) {
                        const HessianPacket u_term = delta * g(d);
                        const HessianPacket v_term = c * g(d);
                        Eigen::Map<HessianPacket>(ua + d * kHessianBlock) +=
                            u_term;
                        Eigen::Map<HessianPacket>(va + d * kHessianBlock) +=
                            v_term;
                    }
                }
            }

            const HessianPacket dist = dist_comp.value();
            const HessianPacket scalar = scalar_comp.value();
            HessianPacket kern = HessianPacket::Zero();
            HessianPacket w_scalar = HessianPacket::Zero();
            for (Eigen::Index k = 0; k < count; ++k) {
                kern(k) = primitive.getMagnSigma2() * numerics::exp(-dist(k));
                w_scalar(k) = kern(k) * scalar(k);
            }
            scalar_sum_pkt.add(w_scalar);

            for (Eigen::Index p = 0; p < P; ++p) {
                const HessianPacket t_val = Eigen::Map<const HessianPacket>(
                    val_base + p * kHessianBlock);
                const HessianPacket c =
                    Eigen::Map<const HessianPacket>(c_base + p * kHessianBlock);
                const HessianPacket delta = t_val - q_val[p];
                const HessianPacket term =
                    (2.0 * inv_p[p]) * (w_scalar * delta + kern * c);
                grad_coeff_pkt[p].add(term);
            }

            if (count == kHessianBlock) {
                hessian->kernel.segment<kHessianBlock>(i0) = kern.matrix();
                hessian->weighted_scalar.segment<kHessianBlock>(i0) =
                    w_scalar.matrix();
                for (Eigen::Index d = 0; d < dof; ++d) {
                    hessian->u.col(d).segment<kHessianBlock>(i0) = u_blk.col(d);
                    hessian->v.col(d).segment<kHessianBlock>(i0) = v_blk.col(d);
                }
            } else {
                hessian->kernel.segment(i0, count) = kern.head(count).matrix();
                hessian->weighted_scalar.segment(i0, count) =
                    w_scalar.head(count).matrix();
                for (Eigen::Index d = 0; d < dof; ++d) {
                    hessian->u.col(d).segment(i0, count) =
                        u_blk.col(d).head(count);
                    hessian->v.col(d).segment(i0, count) =
                        v_blk.col(d).head(count);
                }
            }
        }

        linalg::CompensatedSum scalar_sum_red;
        for (Eigen::Index k = 0; k < kHessianBlock; ++k) {
            scalar_sum_red.add(scalar_sum_pkt.sum(k));
            scalar_sum_red.add(scalar_sum_pkt.err(k));
        }
        const double scalar_sum = scalar_sum_red.value();

        hessian->local.reserve(P);
        for (Eigen::Index p = 0; p < P; ++p) {
            linalg::CompensatedSum gc_red;
            for (Eigen::Index k = 0; k < kHessianBlock; ++k) {
                gc_red.add(grad_coeff_pkt[p].sum(k));
                gc_red.add(grad_coeff_pkt[p].err(k));
            }
            const double gc = gc_red.value();
            const auto& pair = query[p];
            hessian->local.push_back(gc * pair.hessian -
                                     (2.0 * scalar_sum * inv_p[p]) *
                                         pair.gradient *
                                         pair.gradient.transpose());
            hessian->translation_invariant =
                hessian->translation_invariant && pair.second < dof / 3;
        }
        return hessian;
    }

    std::vector<linalg::CompensatedSum> gradient_coeff(query.size());
    hessian->u = Eigen::MatrixXd::Zero(n, dof);
    hessian->v = Eigen::MatrixXd::Zero(n, dof);
    hessian->kernel.resize(n);
    hessian->weighted_scalar.resize(n);
    linalg::CompensatedSum scalar_sum;
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto& row = basis.cutoff_rows[i];
        linalg::CompensatedSum distance;
        linalg::CompensatedSum scalar;
        scalar.add(basis.energy_weights(i));
        forEachPairUnion(
            row, query,
            [&](const CutoffTrainPair* a, const CutoffPairFeature* b) {
                const double inverse = inverse_length(a ? a->type : b->type);
                const double delta =
                    (a ? a->value : 0.0) - (b ? b->value : 0.0);
                const double c = a ? a->contraction : 0.0;
                distance.add(inverse * delta * delta);
                scalar.add(-2.0 * inverse * delta * c);
                if (!b) return;
                const Eigen::Vector3d u = (2.0 * inverse * delta) * b->gradient;
                const Eigen::Vector3d v = (2.0 * inverse * c) * b->gradient;
                hessian->u.block<1, 3>(i, 3 * b->first) += u.transpose();
                hessian->v.block<1, 3>(i, 3 * b->first) += v.transpose();
                if (b->second < dof / 3) {
                    hessian->u.block<1, 3>(i, 3 * b->second) -= u.transpose();
                    hessian->v.block<1, 3>(i, 3 * b->second) -= v.transpose();
                }
            });
        const double dist_val = distance.value();
        const double scalar_val = scalar.value();
        const double kernel =
            primitive.getMagnSigma2() * numerics::exp(-dist_val);
        hessian->kernel(i) = kernel;
        hessian->weighted_scalar(i) = kernel * scalar_val;
        scalar_sum.add(kernel * scalar_val);
        forEachPairUnion(
            row, query,
            [&](const CutoffTrainPair* a, const CutoffPairFeature* b) {
                if (!b) return;
                const auto p = static_cast<std::size_t>(b - query.data());
                const double inverse = inverse_length(b->type);
                const double delta = (a ? a->value : 0.0) - b->value;
                const double c = a ? a->contraction : 0.0;
                const double factor = 2.0 * inverse * kernel;
                gradient_coeff[p].add(factor * (delta * scalar_val + c));
            });
    }
    const double total_scalar = scalar_sum.value();
    hessian->local.reserve(query.size());
    for (std::size_t p = 0; p < query.size(); ++p) {
        const auto& pair = query[p];
        hessian->local.push_back(
            gradient_coeff[p].value() * pair.hessian -
            (2.0 * total_scalar * inverse_length(pair.type)) * pair.gradient *
                pair.gradient.transpose());
        hessian->translation_invariant =
            hessian->translation_invariant && pair.second < dof / 3;
    }
    return hessian;
}

bool applySexpatMeanHessianDouble(const SexpatMeanHessianDouble& hessian,
                                  Eigen::Index dof,
                                  const Eigen::VectorXd& direction,
                                  Eigen::VectorXd& action)
{
    if (direction.size() != dof || !direction.allFinite()) return false;
    Eigen::VectorXd velocity = direction;
    // Relative velocities preserve the exact translation nullspace
    // even when fitted Hermite coefficients strongly cancel.
    if (hessian.translation_invariant) {
        const Eigen::Vector3d reference = velocity.head<3>();
        for (Eigen::Index atom = 0; atom < dof / 3; ++atom)
            velocity.segment<3>(3 * atom) -= reference;
    }
    const Eigen::VectorXd ud = hessian.u * velocity;
    const Eigen::VectorXd vd = hessian.v * velocity;
    const Eigen::VectorXd left = (hessian.weighted_scalar.array() * ud.array() +
                                  hessian.kernel.array() * vd.array())
                                     .matrix();
    const Eigen::VectorXd right =
        (hessian.kernel.array() * ud.array()).matrix();
    action.noalias() = hessian.u.transpose() * left;
    action.noalias() += hessian.v.transpose() * right;
    for (std::size_t p = 0; p < hessian.pairs.size(); ++p) {
        const auto& pair = hessian.pairs[p];
        Eigen::Vector3d relative = velocity.segment<3>(3 * pair.first);
        if (pair.second < dof / 3)
            relative -= velocity.segment<3>(3 * pair.second);
        const Eigen::Vector3d contribution = hessian.local[p] * relative;
        action.segment<3>(3 * pair.first) += contribution;
        if (pair.second < dof / 3)
            action.segment<3>(3 * pair.second) -= contribution;
    }
    return action.allFinite();
}

bool assembleSexpatMeanHessianDouble(const SexpatMeanHessianDouble& hessian,
                                     Eigen::Index dof, Eigen::MatrixXd& result)
{
    const Eigen::MatrixXd left =
        hessian.weighted_scalar.asDiagonal() * hessian.u +
        hessian.kernel.asDiagonal() * hessian.v;
    result.noalias() = hessian.u.transpose() * left;
    result.noalias() +=
        hessian.v.transpose() * (hessian.kernel.asDiagonal() * hessian.u);
    for (std::size_t p = 0; p < hessian.pairs.size(); ++p) {
        const auto& pair = hessian.pairs[p];
        const Eigen::Matrix3d& block = hessian.local[p];
        const Eigen::Index a = 3 * pair.first, b = 3 * pair.second;
        result.block<3, 3>(a, a) += block;
        if (pair.second < dof / 3) {
            result.block<3, 3>(a, b) -= block;
            result.block<3, 3>(b, a) -= block;
            result.block<3, 3>(b, b) += block;
        }
    }
    // The action applies H to velocities relative to the first atom; the
    // dense columns are H (I - E_0) for the same exact translation nullspace.
    if (hessian.translation_invariant) {
        Eigen::MatrixXd translation = Eigen::MatrixXd::Zero(dof, 3);
        for (Eigen::Index atom = 0; atom < dof / 3; ++atom)
            translation += result.middleCols(3 * atom, 3);
        result.leftCols(3) -= translation;
    }
    return result.allFinite();
}

std::shared_ptr<const SexpatMeanBasisLong> prepareSexpatMeanBasisLong(
    const SexpatCF& source, const Eigen::MatrixXd& training,
    const Eigen::VectorXd& weights)
{
    if (!validSexpatHessianInputs(source, training, weights)) return nullptr;
    const Eigen::Index n = training.rows(), dof = training.cols();
    auto primitive = std::make_shared<SexpatCF>(source);
    primitive->clearDistanceCache();
    auto basis = std::make_shared<SexpatMeanBasisLong>();
    basis->n = n;
    basis->dof = dof;
    basis->rows = radialPairFeatures(training, primitive->getConfInfo(),
                                     primitive->farFieldRadius());
    const auto& lengths = primitive->getAtomisticLengthScaleRef();
    basis->energy_weights = weights.head(n);
    basis->gradient_weights.resize(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        auto& contractions = basis->gradient_weights[i];
        for (const auto& pair: basis->rows[i]) {
            if (pair.type < 0 ||
                (lengths.size() != 1 && pair.type >= lengths.size()))
                return nullptr;
            long double contraction = 0.0L;
            for (Eigen::Index d = 0; d < 3; ++d) {
                const long double first =
                    weights((3 * pair.first + d + 1) * n + i);
                const long double second =
                    pair.second < dof / 3
                        ? weights((3 * pair.second + d + 1) * n + i)
                        : 0.0L;
                contraction += (first - second) * pair.gradient(d);
            }
            contractions.push_back(contraction);
        }
    }
    basis->primitive = std::move(primitive);
    return basis;
}

std::shared_ptr<const SexpatMeanHessianLong> prepareSexpatMeanHessianLong(
    const SexpatMeanBasisLong& basis, const Eigen::VectorXd& position)
{
    const Eigen::Index n = basis.n, dof = basis.dof;
    if (position.size() != dof || !position.allFinite()) return nullptr;
    const SexpatCF& primitive = *basis.primitive;
    const Coord query_position = position.transpose();
    auto hessian = std::make_shared<SexpatMeanHessianLong>();
    hessian->pairs = radialPairFeatures(query_position, primitive.getConfInfo(),
                                        primitive.farFieldRadius())
                         .front();
    const auto& query = hessian->pairs;
    // The energy and gradient kernel contracts with the atomistic pair
    // length. getLengthScaleRef() is the chart length once a manifold
    // chart is fitted, and that scale is not this kernel.
    const auto& lengths = primitive.getAtomisticLengthScaleRef();
    for (const auto& pair: query) {
        if (pair.type < 0 ||
            (lengths.size() != 1 && pair.type >= lengths.size()))
            return nullptr;
    }
    std::vector<long double> gradient_coeff(query.size(), 0.0L);
    hessian->u = LongMatrix::Zero(n, dof);
    hessian->v = LongMatrix::Zero(n, dof);
    hessian->kernel.resize(n);
    hessian->weighted_scalar.resize(n);
    long double scalar_sum = 0.0L;
    const auto inverse_length = [&](Eigen::Index type) -> long double {
        const long double length =
            lengths.data()[lengths.size() == 1 ? 0 : type];
        return 1.0L / (length * length);
    };
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto& row = basis.rows[i];
        const auto& contractions = basis.gradient_weights[i];
        long double distance = 0.0L, scalar = basis.energy_weights(i);
        forEachCutoffPair(
            row, query,
            [&](const CutoffPairFeature* a, const CutoffPairFeature* b) {
                const long double inverse =
                    inverse_length(a ? a->type : b->type);
                const long double delta =
                    (a ? a->value : 0.0L) - (b ? b->value : 0.0L);
                const long double c = a ? contractions[a - row.data()] : 0.0L;
                distance += inverse * delta * delta;
                scalar -= 2.0L * inverse * delta * c;
                if (!b) return;
                const LongVector3 u =
                    (2.0L * inverse * delta) * b->gradient.cast<long double>();
                const LongVector3 v =
                    (2.0L * inverse * c) * b->gradient.cast<long double>();
                hessian->u.block<1, 3>(i, 3 * b->first) += u.transpose();
                hessian->v.block<1, 3>(i, 3 * b->first) += v.transpose();
                if (b->second < dof / 3) {
                    hessian->u.block<1, 3>(i, 3 * b->second) -= u.transpose();
                    hessian->v.block<1, 3>(i, 3 * b->second) -= v.transpose();
                }
            });
        const long double kernel =
            primitive.getMagnSigma2() * numerics::exp(-distance);
        hessian->kernel(i) = kernel;
        hessian->weighted_scalar(i) = kernel * scalar;
        scalar_sum += kernel * scalar;
        forEachCutoffPair(
            row, query,
            [&](const CutoffPairFeature* a, const CutoffPairFeature* b) {
                if (!b) return;
                const auto p = b - query.data();
                const long double inverse = inverse_length(b->type);
                const long double delta = (a ? a->value : 0.0L) - b->value;
                const long double c = a ? contractions[a - row.data()] : 0.0L;
                const long double factor = 2.0L * inverse * kernel;
                gradient_coeff[p] += factor * (delta * scalar + c);
            });
    }
    for (std::size_t p = 0; p < query.size(); ++p) {
        const auto& pair = query[p];
        hessian->local.push_back(
            gradient_coeff[p] * pair.hessian.cast<long double>() -
            (2.0L * scalar_sum * inverse_length(pair.type)) *
                pair.gradient.cast<long double>() *
                pair.gradient.cast<long double>().transpose());
        hessian->translation_invariant =
            hessian->translation_invariant && pair.second < dof / 3;
    }
    return hessian;
}

bool applySexpatMeanHessianLong(const SexpatMeanHessianLong& hessian,
                                Eigen::Index dof,
                                const Eigen::VectorXd& direction,
                                Eigen::VectorXd& action)
{
    if (direction.size() != dof || !direction.allFinite()) return false;
    LongVector velocity = direction.cast<long double>();
    // Relative velocities preserve the exact translation nullspace
    // even when fitted Hermite coefficients strongly cancel.
    if (hessian.translation_invariant) {
        const LongVector3 reference = velocity.head<3>();
        for (Eigen::Index atom = 0; atom < dof / 3; ++atom)
            velocity.segment<3>(3 * atom) -= reference;
    }
    const LongVector ud = hessian.u * velocity;
    const LongVector vd = hessian.v * velocity;
    const LongVector left = (hessian.weighted_scalar.array() * ud.array() +
                             hessian.kernel.array() * vd.array())
                                .matrix();
    const LongVector right = (hessian.kernel.array() * ud.array()).matrix();
    LongVector result =
        hessian.u.transpose() * left + hessian.v.transpose() * right;
    for (std::size_t p = 0; p < hessian.pairs.size(); ++p) {
        const auto& pair = hessian.pairs[p];
        LongVector3 relative = velocity.segment<3>(3 * pair.first);
        if (pair.second < dof / 3)
            relative -= velocity.segment<3>(3 * pair.second);
        const LongVector3 contribution = hessian.local[p] * relative;
        result.segment<3>(3 * pair.first) += contribution;
        if (pair.second < dof / 3)
            result.segment<3>(3 * pair.second) -= contribution;
    }
    action = result.cast<double>();
    return action.allFinite();
}

bool assembleSexpatMeanHessianLong(const SexpatMeanHessianLong& hessian,
                                   Eigen::Index dof, Eigen::MatrixXd& result)
{
    const Eigen::MatrixXd u = hessian.u.cast<double>();
    const Eigen::MatrixXd v = hessian.v.cast<double>();
    const Eigen::VectorXd kernel = hessian.kernel.cast<double>();
    const Eigen::VectorXd scalar = hessian.weighted_scalar.cast<double>();
    const Eigen::MatrixXd left =
        scalar.asDiagonal() * u + kernel.asDiagonal() * v;
    result.noalias() = u.transpose() * left;
    result.noalias() += v.transpose() * (kernel.asDiagonal() * u);
    for (std::size_t p = 0; p < hessian.pairs.size(); ++p) {
        const auto& pair = hessian.pairs[p];
        const Eigen::Matrix3d block = hessian.local[p].cast<double>();
        const Eigen::Index a = 3 * pair.first, b = 3 * pair.second;
        result.block<3, 3>(a, a) += block;
        if (pair.second < dof / 3) {
            result.block<3, 3>(a, b) -= block;
            result.block<3, 3>(b, a) -= block;
            result.block<3, 3>(b, b) += block;
        }
    }
    // The action applies H to velocities relative to the first atom; the
    // dense columns are H (I - E_0) for the same exact translation nullspace.
    if (hessian.translation_invariant) {
        Eigen::MatrixXd translation = Eigen::MatrixXd::Zero(dof, 3);
        for (Eigen::Index atom = 0; atom < dof / 3; ++atom)
            translation += result.middleCols(3 * atom, 3);
        result.leftCols(3) -= translation;
    }
    return result.allFinite();
}

}  // namespace

Sexpat::MeanHessianMatrixFunction Sexpat::prepareMeanHessianMatrix(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    if (hessian_precision_ != HessianPrecision::Double &&
        hessian_precision_ != HessianPrecision::LongDouble)
        return {};
    if (primitive_->getMagnSigma2() == 0.0)
        return validSexpatHessianInputs(*primitive_, training, weights)
                   ? zeroSexpatMeanHessianMatrix(training.cols())
                   : MeanHessianMatrixFunction{};
    if (hessian_precision_ == HessianPrecision::Double) {
        auto basis =
            prepareSexpatMeanBasisDouble(*primitive_, training, weights);
        if (!basis) return {};
        return [basis = std::move(basis)](const Eigen::VectorXd& position,
                                          Eigen::MatrixXd& hessian) {
            const auto prepared =
                prepareSexpatMeanHessianDouble(*basis, position);
            return prepared && assembleSexpatMeanHessianDouble(
                                   *prepared, basis->dof, hessian);
        };
    }
    if (hessian_precision_ == HessianPrecision::LongDouble) {
        auto basis = prepareSexpatMeanBasisLong(*primitive_, training, weights);
        if (!basis) return {};
        return [basis = std::move(basis)](const Eigen::VectorXd& position,
                                          Eigen::MatrixXd& hessian) {
            const auto prepared =
                prepareSexpatMeanHessianLong(*basis, position);
            return prepared && assembleSexpatMeanHessianLong(
                                   *prepared, basis->dof, hessian);
        };
    }
    return {};
}

KernelOperator::MeanHessianPreparation Sexpat::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    if (hessian_precision_ != HessianPrecision::Double &&
        hessian_precision_ != HessianPrecision::LongDouble)
        return {};
    if (primitive_->getMagnSigma2() == 0.0)
        return validSexpatHessianInputs(*primitive_, training, weights)
                   ? zeroSexpatMeanHessian(training.cols())
                   : MeanHessianPreparation{};
    if (hessian_precision_ == HessianPrecision::Double) {
        auto basis =
            prepareSexpatMeanBasisDouble(*primitive_, training, weights);
        if (!basis) return {};
        return [basis = std::move(basis)](
                   const Eigen::VectorXd& position) -> HessianAction {
            auto hessian = prepareSexpatMeanHessianDouble(*basis, position);
            if (!hessian) return {};
            return
                [hessian = std::move(hessian), dof = basis->dof](
                    const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
                    return applySexpatMeanHessianDouble(*hessian, dof,
                                                        direction, action);
                };
        };
    }
    if (hessian_precision_ == HessianPrecision::LongDouble) {
        auto basis = prepareSexpatMeanBasisLong(*primitive_, training, weights);
        if (!basis) return {};
        return [basis = std::move(basis)](
                   const Eigen::VectorXd& position) -> HessianAction {
            auto hessian = prepareSexpatMeanHessianLong(*basis, position);
            if (!hessian) return {};
            return
                [hessian = std::move(hessian), dof = basis->dof](
                    const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
                    return applySexpatMeanHessianLong(*hessian, dof, direction,
                                                      action);
                };
        };
    }
    return {};
}

KernelOperator::MeanFunction Sexpat::prepareMean(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const Eigen::Index dof = 3 * primitive_->conf_info.atoms_mov.type.size();
    const Eigen::Index count = training.rows();
    if (dof <= 0 || training.cols() != dof || !training.allFinite() ||
        weights.size() != count * (dof + 1) || !weights.allFinite())
        throw std::invalid_argument("invalid Sexpat mean coefficients");
    const auto& lengths = primitive_->lengthScale;
    if ((lengths.size() != 1 && lengths.size() != primitive_->conf_info.n_pt) ||
        !(lengths.array() > 0.0).all())
        throw std::invalid_argument("Sexpat mean requires positive lengths");
    auto primitive = std::make_shared<SexpatCF>(*primitive_);
    primitive->clearDistanceCache();
    auto kernel = std::make_shared<const Sexpat>(std::move(primitive));
    auto prepared = std::make_shared<PreparedAlphaK>();
    bool alpha_ready = count == 0;
    if (count > 0) {
        try {
            alpha_ready = kernel->prepareAlphaK(training, weights.head(count),
                                                weights, *prepared);
        } catch (const std::range_error&) {
            // 1/l^2 is outside binary64. The joint product evaluates the
            // same kernel in long double.
            alpha_ready = false;
        }
    }
    if (count > 0 && !alpha_ready) {
        return [kernel, training,
                weights](const Eigen::MatrixXd& query) -> Eigen::VectorXd {
            return kernel->KernelOperator::applyJointCrossCovariance(
                query, training, weights);
        };
    }
    return [kernel,
            prepared =
                std::shared_ptr<const PreparedAlphaK>(std::move(prepared)),
            dof, count](const Eigen::MatrixXd& query) -> Eigen::VectorXd {
        if (query.cols() != dof || !query.allFinite())
            throw std::invalid_argument("invalid Sexpat mean query");
        const Eigen::Index rows = query.rows();
        Eigen::VectorXd result = Eigen::VectorXd::Zero(rows * (dof + 1));
        if (rows == 0 || count == 0) return result;
        Eigen::VectorXd energy = Eigen::VectorXd::Zero(rows);
        Coord gradient = Coord::Zero(rows, dof);
        kernel->predictMeanAlphaKPrepared(*prepared, query, energy, gradient);
        result.head(rows) = energy;
        for (Eigen::Index d = 0; d < dof; ++d)
            result.segment((d + 1) * rows, rows) = gradient.col(d);
        return result;
    };
}

Eigen::VectorXd Sexpat::applyJointCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions,
    const Eigen::VectorXd& weights) const
{
    const Eigen::Index dof = 3 * primitive_->conf_info.atoms_mov.type.size();
    const Eigen::Index nl = left_positions.rows(), nr = right_positions.rows();
    if (dof <= 0 || left_positions.cols() != dof ||
        right_positions.cols() != dof || !left_positions.allFinite() ||
        !right_positions.allFinite() || weights.size() != nr * (dof + 1) ||
        !weights.allFinite())
        throw std::invalid_argument("invalid Sexpat covariance product inputs");
    const auto& lengths = primitive_->lengthScale;
    if ((lengths.size() != 1 && lengths.size() != primitive_->conf_info.n_pt) ||
        !(lengths.array() > 0.0).all())
        throw std::invalid_argument(
            "Sexpat covariance product requires positive lengths");
    Eigen::VectorXd result = Eigen::VectorXd::Zero(nl * (dof + 1));
    if (nl == 0 || nr == 0) return result;
    const Coord training = right_positions, query = left_positions;
    PreparedAlphaK prepared;
    bool alpha_ready = false;
    try {
        alpha_ready =
            prepareAlphaK(training, weights.head(nr), weights, prepared);
    } catch (const std::range_error&) {
        alpha_ready = false;
    }
    if (!alpha_ready)
        return KernelOperator::applyJointCrossCovariance(
            left_positions, right_positions, weights);
    Eigen::VectorXd energy = Eigen::VectorXd::Zero(nl);
    Coord gradient = Coord::Zero(nl, dof);
    predictMeanAlphaKPrepared(prepared, query, energy, gradient);
    result.head(nl) = energy;
    for (Eigen::Index d = 0; d < dof; ++d)
        result.segment((d + 1) * nl, nl) = gradient.col(d);
    return result;
}

namespace {

// Binary64 1/l^2. +Inf length is an exact zero weight. A positive length
// whose square or 2/l^2 is not a normal binary64 value cannot be used here:
// Inf * 0 in the pair contraction is NaN. A zero signal variance does not
// read 1/l^2. Callers that evaluate the kernel in long double catch
// std::range_error and fall back.
[[nodiscard]] double sexpatInverseLength2(double length, double magnitude)
{
    if (std::isinf(length) && length > 0.0) return 0.0;
    if (!(length > 0.0) || !std::isfinite(length))
        throw std::invalid_argument(
            "Sexpat length scale must be positive and finite");
    if (magnitude == 0.0) return 0.0;
    const double square = length * length;
    const double inverse = 1.0 / square;
    if (!std::isnormal(square) || !std::isnormal(2.0 * inverse))
        throw std::range_error(
            "Sexpat inverse squared length scale is not representable in "
            "binary64");
    return inverse;
}

// Coincident atoms are a pole (infinite inverse). Non-finite coordinates stay
// non-finite so the caller can refuse the image or the Hessian. Neither case
// is an invalid argument.
struct SexpatPairInverse {
    double inv_r = 0.0;
    double inv_r3 = 0.0;
};

[[nodiscard]] SexpatPairInverse sexpatPairInverse(double dx, double dy,
                                                  double dz)
{
    SexpatPairInverse out;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 == 0.0) {
        out.inv_r = std::numeric_limits<double>::infinity();
    } else if (std::isnan(r2)) {
        out.inv_r = r2;
    } else if (!(r2 > 0.0) || !std::isfinite(r2)) {
        out.inv_r = std::numeric_limits<double>::quiet_NaN();
    } else {
        out.inv_r = 1.0 / std::sqrt(r2);
    }
    out.inv_r3 = out.inv_r * out.inv_r * out.inv_r;
    return out;
}

// The dense Alpha-K pairs store this factor on AlphaKPairInfo::inv_l2.
[[nodiscard]] double preparedCutoffInvL2(const std::vector<double>& inverse,
                                         Eigen::Index type)
{
    if (inverse.size() != 1 &&
        type >= static_cast<Eigen::Index>(inverse.size()))
        return 0.0;
    return inverse[static_cast<std::size_t>(inverse.size() == 1 ? 0 : type)];
}

}  // namespace

void Sexpat::predictMeanAlphaK(
    const Coord& x_train, const Coord& x_test,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
    Eigen::Ref<Eigen::VectorXd> mu_E_out,
    Eigen::Ref<
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        mu_G_out) const
{
    PreparedAlphaK prepared;
    if (!prepareAlphaK(x_train, alpha_E, alpha_G_flat, prepared)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        mu_E_out.setConstant(nan);
        mu_G_out.setConstant(nan);
        return;
    }
    predictMeanAlphaKPrepared(prepared, x_test, mu_E_out, mu_G_out);
}

bool Sexpat::prepareAlphaK(
    const Coord& x_train, const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
    PreparedAlphaK& prepared) const
{
    const auto& conf_info = primitive_->conf_info;
    const auto& lengthScale = primitive_->lengthScale;
    prepared = PreparedAlphaK{};
    const Eigen::Index num_train = x_train.rows();
    if (num_train == 0 || alpha_G_flat.size() % num_train != 0) return false;
    const Eigen::Index dof = alpha_G_flat.size() / num_train - 1;
    if (dof <= 0 || x_train.cols() < dof) return false;
    if (alpha_E.size() < num_train ||
        alpha_G_flat.size() < num_train * (dof + 1))
        return false;
    if (!std::isfinite(primitive_->magnSigma2) ||
        !alpha_E.head(num_train).allFinite() ||
        !alpha_G_flat.head(num_train * (dof + 1)).allFinite())
        return false;

    if (conf_info.pair_cutoff > 0.0 || primitive_->farFieldRadius() > 0.0) {
        prepared.num_train = num_train;
        prepared.dof = dof;
        prepared.alpha_E.assign(alpha_E.data(), alpha_E.data() + num_train);
        prepared.cutoff_rows = radialPairFeatures(
            x_train.leftCols(dof), conf_info, primitive_->farFieldRadius());
        prepared.cutoff_gradient_weights.resize(num_train);
        for (Eigen::Index i = 0; i < num_train; ++i) {
            auto& weights = prepared.cutoff_gradient_weights[i];
            for (const auto& pair: prepared.cutoff_rows[i]) {
                linalg::CompensatedSum contraction;
                for (Eigen::Index dim = 0; dim < 3; ++dim) {
                    const double first = alpha_G_flat(
                        (3 * pair.first + dim + 1) * num_train + i);
                    const double second =
                        pair.second < dof / 3
                            ? alpha_G_flat(
                                  (3 * pair.second + dim + 1) * num_train + i)
                            : 0.0;
                    contraction.addProduct(first - second, pair.gradient(dim));
                }
                weights.push_back(contraction.value());
            }
        }
        prepared.cutoff_inv_l2.resize(
            static_cast<std::size_t>(lengthScale.size()));
        for (Eigen::Index n = 0; n < lengthScale.size(); ++n) {
            const double length = *(lengthScale.data() + n);
            prepared.cutoff_inv_l2[static_cast<std::size_t>(n)] =
                sexpatInverseLength2(length, primitive_->magnSigma2);
        }
        prepared.valid = true;
        return true;
    }

    const Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.type.cols());
    const Eigen::Index N_fro =
        static_cast<Eigen::Index>(conf_info.atoms_froz_active.type.cols());

    // Enumerate pairs (moving-moving + moving-frozen) and their pairtype +
    // atomic indices. Layout matches Distance::cacheInverseDistances:
    // triangular j<i over moving-moving, then moving x frozen.
    std::vector<AlphaKPairInfo> pairs;
    pairs.reserve(
        static_cast<size_t>((N_mov * (N_mov - 1)) / 2 + N_mov * N_fro));

    const bool scalar_length = lengthScale.size() == 1;
    auto inv_l2_for_pairtype = [&](Index_t pt) {
        const double l =
            scalar_length ? lengthScale(0, 0) : *(lengthScale.data() + pt);
        return sexpatInverseLength2(l, primitive_->magnSigma2);
    };
    auto active_pairtype = [&](Index_t pt) {
        // Index_t is unsigned: `pt < 0` is dead and EMPTY (-1) arrives
        // as UINT32_MAX, which the equality catches. With n_pt == 0 no
        // pair type is registered, so every pt is inactive.
        if (pt == static_cast<Index_t>(EMPTY)) return false;
        if (!scalar_length && pt >= lengthScale.size()) return false;
        if (pt >= conf_info.n_pt) return false;
        return true;
    };

    if (N_mov > 1) {
        for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
            for (Eigen::Index i = j + 1; i < N_mov; ++i) {
                const Index_t pt =
                    conf_info.pairtype(conf_info.atoms_mov.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!active_pairtype(pt)) continue;
                pairs.push_back(AlphaKPairInfo{
                    i, j, false, inv_l2_for_pairtype(pt),
                    scalar_length ? 0 : static_cast<Eigen::Index>(pt)});
            }
        }
    }
    if (N_fro > 0) {
        for (Eigen::Index j = 0; j < N_mov; ++j) {
            for (Eigen::Index i = 0; i < N_fro; ++i) {
                const Index_t pt =
                    conf_info.pairtype(conf_info.atoms_froz_active.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!active_pairtype(pt)) continue;
                pairs.push_back(AlphaKPairInfo{
                    j, i, true, inv_l2_for_pairtype(pt),
                    scalar_length ? 0 : static_cast<Eigen::Index>(pt)});
            }
        }
    }

    if (dof != 3 * N_mov ||
        static_cast<Eigen::Index>(
            conf_info.atoms_froz_active.positions.size()) != 3 * N_fro)
        return false;
    if (!x_train.leftCols(dof).allFinite() ||
        !conf_info.atoms_froz_active.positions.allFinite())
        return false;

    const Eigen::Index n_pairs = static_cast<Eigen::Index>(pairs.size());
    if (n_pairs == 0) {
        // No active pairs: k = magnSigma2 exactly, with zero Cartesian
        // derivatives. Keep the preparation valid so prediction and the
        // training quadratic form apply that constant kernel.
        prepared.num_train = num_train;
        prepared.dof = dof;
        prepared.pairs = std::move(pairs);
        prepared.alpha_E.assign(alpha_E.data(), alpha_E.data() + num_train);
        prepared.valid = true;
        return true;
    }

    // Storage layout: row-major-of-packed-3D, mirrors aux::Distance.
    const double* const x_train_data = x_train.data();
    const Eigen::Index x_train_cols = x_train.cols();
    const double* const froz_data =
        conf_info.atoms_froz_active.positions.data();
    const geometry::PairBox box(conf_info.cell);

    // Per-test-point work. For each (m, i, p) we update:
    //   k_i_m, scalar_i_m, A_p[m]
    // then per d_test_atomic = (atom, xyz) we collect mu_G[m, d].
    //
    // alpha_G_flat layout: alpha_G_flat[d_global * num_train + i] where
    // d_global is the 1-based atomic-coord index per SexpAt convention:
    //   d_global = atom_a * 3 + xyz + 1  (atom_a in 0..N_mov-1; xyz in 0..2)
    // d_global == 0 is reserved for alpha_E (handled separately).
    auto alpha_G_at = [&](Eigen::Index atom_a, int xyz,
                          Eigen::Index i) -> double {
        const Eigen::Index d_global = atom_a * 3 + xyz + 1;
        const Eigen::Index idx = d_global * num_train + i;
        if (idx < 0 || idx >= alpha_G_flat.size()) return 0.0;
        return alpha_G_flat(idx);
    };

    // Per-pair x_train side scratch, stored train-point major:
    //   inv_r_train[i * n_pairs + p] = 1 / ||x_train[i, a] - x_train[i, b]
    //                                        (or frozen)||
    //   c_p_train[i * n_pairs + p] = (alpha_G_a - alpha_G_b) dot du/dx_a
    // Frozen atoms have zero force-observation weight.
    //
    // The prediction hot loop walks p innermost for a fixed train point i, so
    // point-major keeps that walk contiguous. This fill is the transposed
    // access, run once per model refresh against once per predicted point.
    prepared.inv_r_train.assign(static_cast<size_t>(n_pairs * num_train), 0.0);
    prepared.c_p_train.assign(static_cast<size_t>(n_pairs * num_train), 0.0);
    double* const invr_base = prepared.inv_r_train.data();
    double* const cp_base = prepared.c_p_train.data();

    for (Eigen::Index p = 0; p < n_pairs; ++p) {
        const AlphaKPairInfo& pinfo = pairs[static_cast<size_t>(p)];
        const Eigen::Index off_a = 3 * pinfo.atom_a;
        const Eigen::Index off_b = 3 * pinfo.atom_b;

        for (Eigen::Index i = 0; i < num_train; ++i) {
            const size_t slot = static_cast<size_t>(i * n_pairs + p);
            const double* pa = x_train_data + i * x_train_cols + off_a;
            double bx, by, bz;
            if (pinfo.is_frozen) {
                const double* pf = froz_data + 3 * pinfo.atom_b;
                bx = pf[0];
                by = pf[1];
                bz = pf[2];
            } else {
                const double* pb = x_train_data + i * x_train_cols + off_b;
                bx = pb[0];
                by = pb[1];
                bz = pb[2];
            }
            const double bpos[3] = {bx, by, bz};
            double dr[3];
            box.displacement(bpos, pa, dr);
            const double dx = dr[0];
            const double dy = dr[1];
            const double dz = dr[2];
            const SexpatPairInverse inv = sexpatPairInverse(dx, dy, dz);
            const double inv_r = inv.inv_r;
            const double inv_r3 = inv.inv_r3;
            invr_base[slot] = inv_r;
            // du/dx_a = -(x_a - x_b) * inv_r3
            const double da[3] = {-dx * inv_r3, -dy * inv_r3, -dz * inv_r3};
            linalg::CompensatedSum contraction;
            for (int dim = 0; dim < 3; ++dim) {
                // Pair derivatives have opposite signs on movable atoms.
                // Subtract their weights before contracting so a uniform
                // Cartesian translation remains an exact null mode.
                const double difference =
                    alpha_G_at(pinfo.atom_a, dim, i) -
                    (pinfo.is_frozen ? 0.0 : alpha_G_at(pinfo.atom_b, dim, i));
                contraction.addProduct(difference, da[dim]);
            }
            cp_base[slot] = contraction.value();
        }
    }

    prepared.num_train = num_train;
    prepared.dof = dof;
    prepared.pairs = std::move(pairs);
    prepared.alpha_E.assign(alpha_E.data(), alpha_E.data() + num_train);
    prepared.valid = true;
    return true;
}

void Sexpat::predictMeanAlphaKPrepared(
    const PreparedAlphaK& prepared, const Coord& x_test,
    Eigen::Ref<Eigen::VectorXd> mu_E_out,
    Eigen::Ref<
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        mu_G_out) const
{
    const auto& conf_info = primitive_->conf_info;
    const double magnSigma2 = primitive_->magnSigma2;
    // Per-pair alpha-K predict (Schmitz/Chmiela JPCL 2022 eq.6).
    // For each test point m, accumulate:
    //   mu_E[m]     += Sum_i k_i_m * scalar_i_m
    //   mu_G[m, b]  += 2 * Sum_p touching b of (1/l_p^2) *
    //                  (dv_p/dx_m^b) * A_p_m
    if (!prepared.valid || prepared.num_train <= 0 || prepared.dof <= 0 ||
        x_test.cols() != prepared.dof ||
        static_cast<Eigen::Index>(prepared.alpha_E.size()) < prepared.num_train)
        return;

    const auto product_mode = linalg::productMode();
    if (!prepared.cutoff_rows.empty()) {
        if (mu_E_out.size() < x_test.rows() ||
            mu_G_out.rows() < x_test.rows() || mu_G_out.cols() < prepared.dof)
            throw std::invalid_argument(
                "cutoff prediction output has incompatible dimensions");
        const auto query =
            radialPairFeatures(x_test, conf_info, primitive_->farFieldRadius());
        for (Eigen::Index m = 0; m < x_test.rows(); ++m) {
            std::vector<double> kernel_terms;
            std::vector<double> coefficient_terms;
            std::vector<linalg::PredictProduct> gradient(
                static_cast<size_t>(prepared.dof),
                linalg::PredictProduct(product_mode));
            for (Eigen::Index i = 0; i < prepared.num_train; ++i) {
                const auto& training = prepared.cutoff_rows[i];
                const auto& weights = prepared.cutoff_gradient_weights[i];
                linalg::CompensatedSum distance, linear;
                forEachCutoffPair(
                    training, query[m],
                    [&](const CutoffPairFeature* a,
                        const CutoffPairFeature* b) {
                        const double inverse = preparedCutoffInvL2(
                            prepared.cutoff_inv_l2, a ? a->type : b->type);
                        const double delta =
                            (a ? a->value : 0.0) - (b ? b->value : 0.0);
                        const double weight =
                            a ? weights[a - training.data()] : 0.0;
                        distance.addProduct(inverse * delta, delta);
                        linear.addProduct(2.0 * inverse * delta, weight);
                    });
                const double kernel =
                    magnSigma2 * numerics::exp(-distance.value());
                const double coefficient = prepared.alpha_E[i] - linear.value();
                kernel_terms.push_back(kernel);
                coefficient_terms.push_back(coefficient);
                forEachCutoffPair(
                    training, query[m],
                    [&](const CutoffPairFeature* a,
                        const CutoffPairFeature* b) {
                        if (!b) return;
                        const double inverse = preparedCutoffInvL2(
                            prepared.cutoff_inv_l2, b->type);
                        const double delta = (a ? a->value : 0.0) - b->value;
                        const double weight =
                            a ? weights[a - training.data()] : 0.0;
                        const double factor =
                            2.0 * inverse * (delta * coefficient + weight);
                        for (int xyz = 0; xyz < 3; ++xyz) {
                            const double component = factor * b->gradient(xyz);
                            gradient[3 * b->first + xyz].addProduct(kernel,
                                                                    component);
                            if (b->second < prepared.dof / 3)
                                gradient[3 * b->second + xyz].addProduct(
                                    kernel, -component);
                        }
                    });
            }
            if (!kernel_terms.empty()) {
                mu_E_out(m) += linalg::evaluateStoredProduct(
                    kernel_terms.data(), coefficient_terms.data(),
                    static_cast<int>(kernel_terms.size()), product_mode);
            }
            for (Eigen::Index d = 0; d < prepared.dof; ++d)
                mu_G_out(m, d) += gradient[d].value();
        }
        return;
    }

    const Eigen::Index num_train = prepared.num_train;
    const Eigen::Index num_test = x_test.rows();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(prepared.pairs.size());
    if (num_test == 0 || mu_E_out.size() < num_test ||
        mu_G_out.rows() < num_test)
        return;
    if (n_pairs == 0) {
        linalg::CompensatedSum energy;
        for (Eigen::Index i = 0; i < num_train; ++i)
            energy.add(prepared.alpha_E[static_cast<size_t>(i)]);
        const double shift = magnSigma2 * energy.value();
        for (Eigen::Index m = 0; m < num_test; ++m)
            mu_E_out(m) += shift;
        return;
    }

    const double* const x_test_data = x_test.data();
    const Eigen::Index x_test_cols = x_test.cols();
    const double* const froz_data =
        conf_info.atoms_froz_active.positions.data();
    const geometry::PairBox box(conf_info.cell);

    // Per-test-point evaluation: each query row m writes disjoint outputs
    // mu_E_out(m) and mu_G_out.row(m), so multi-query batches parallelize
    // with bit-identical results across thread counts.
    struct QueryScratch {
        std::vector<double> inv_r_test;
        std::vector<double> uv_scratch;
        std::vector<linalg::PredictProduct> A_p;
        std::vector<const linalg::PredictProduct*> product_batch;
        std::vector<double> batch_values;
        std::vector<double> dv_test;
        QueryScratch(Eigen::Index n_pairs_in, linalg::ProductMode mode)
            : inv_r_test(static_cast<size_t>(n_pairs_in)),
              uv_scratch(static_cast<size_t>(n_pairs_in)),
              A_p(static_cast<size_t>(n_pairs_in),
                  linalg::PredictProduct(mode)),
              dv_test(static_cast<size_t>(n_pairs_in) * 6)
        {
            if (mode == linalg::ProductMode::KernelFloat) {
                product_batch.resize(A_p.size() + 1);
                for (size_t p = 0; p < A_p.size(); ++p)
                    product_batch[p + 1] = &A_p[p];
            }
        }
    };

    const Eigen::Index n_g_cols = mu_G_out.cols();
    const auto eval_query = [&](Eigen::Index m, QueryScratch& scratch) {
        auto& inv_r_test = scratch.inv_r_test;
        auto& uv_scratch = scratch.uv_scratch;
        auto& A_p = scratch.A_p;
        auto& product_batch = scratch.product_batch;
        auto& batch_values = scratch.batch_values;
        auto& dv_test = scratch.dv_test;
        // Per-pair v_p_m and dv_p/dx_test_m.
        for (Eigen::Index p = 0; p < n_pairs; ++p) {
            const AlphaKPairInfo& pinfo =
                prepared.pairs[static_cast<size_t>(p)];
            const Eigen::Index off_a = 3 * pinfo.atom_a;
            const Eigen::Index off_b = 3 * pinfo.atom_b;
            const double* pa = x_test_data + m * x_test_cols + off_a;
            double bx, by, bz;
            if (pinfo.is_frozen) {
                const double* pf = froz_data + 3 * pinfo.atom_b;
                bx = pf[0];
                by = pf[1];
                bz = pf[2];
            } else {
                const double* pb = x_test_data + m * x_test_cols + off_b;
                bx = pb[0];
                by = pb[1];
                bz = pb[2];
            }
            const double bpos[3] = {bx, by, bz};
            double dr[3];
            box.displacement(bpos, pa, dr);
            const double dx = dr[0];
            const double dy = dr[1];
            const double dz = dr[2];
            const SexpatPairInverse inv = sexpatPairInverse(dx, dy, dz);
            const double inv_r = inv.inv_r;
            const double inv_r3 = inv.inv_r3;
            inv_r_test[static_cast<size_t>(p)] = inv_r;
            const Eigen::Index row6 = p * 6;
            dv_test[row6 + 0] = -dx * inv_r3;
            dv_test[row6 + 1] = -dy * inv_r3;
            dv_test[row6 + 2] = -dz * inv_r3;
            if (!pinfo.is_frozen) {
                dv_test[row6 + 3] = dx * inv_r3;
                dv_test[row6 + 4] = dy * inv_r3;
                dv_test[row6 + 5] = dz * inv_r3;
            }
        }

        // Reset A_p for this test point.
        for (auto& value: A_p)
            value.clear();

        linalg::PredictProduct mu_E_acc(product_mode);
        // Sum over training points.
        for (Eigen::Index i = 0; i < num_train; ++i) {
            // Compute dist_sq_i_m = 2 * Sum_p inv_l2_p * (u_p_i - v_p_m)^2
            // (matches dist_at_cached_sq convention) and k_i_m.
            double dist_sq = 0.0;
            // scalar_i = alpha_E[i] - 2*Sum_p inv_l2*uv*c cancels the large
            // alpha against the kernel-weighted gradient term; accumulate with
            // compensation so the cancelled low-order bits survive.
            CompSum scalar_acc;
            scalar_acc.add(prepared.alpha_E[static_cast<size_t>(i)]);
            // Row base for this train point; p is contiguous from here.
            const double* const invr_row =
                prepared.inv_r_train.data() + static_cast<size_t>(i * n_pairs);
            const double* const cp_row =
                prepared.c_p_train.data() + static_cast<size_t>(i * n_pairs);
            for (Eigen::Index p = 0; p < n_pairs; ++p) {
                const AlphaKPairInfo& pinfo =
                    prepared.pairs[static_cast<size_t>(p)];
                const double uv = invr_row[static_cast<size_t>(p)] -
                                  inv_r_test[static_cast<size_t>(p)];
                // Held for the A_p pass below, which needs the same
                // difference once scalar_i is known.
                uv_scratch[static_cast<size_t>(p)] = uv;
                dist_sq += 2.0 * pinfo.inv_l2 * uv * uv;
                scalar_acc.add(-(2.0 * pinfo.inv_l2 * uv *
                                 cp_row[static_cast<size_t>(p)]));
            }
            const double scalar_i = scalar_acc.value();
            const double k_i_m = magnSigma2 * numerics::exp(-0.5 * dist_sq);
            mu_E_acc.addProduct(k_i_m, scalar_i);

            // A_p[m] += k_i_m * [scalar_i * uv + c_p_train[i][p]]
            for (Eigen::Index p = 0; p < n_pairs; ++p) {
                A_p[static_cast<size_t>(p)].addProduct(
                    k_i_m, scalar_i * uv_scratch[static_cast<size_t>(p)] +
                               cp_row[static_cast<size_t>(p)]);
            }
        }
        if (product_mode == linalg::ProductMode::KernelFloat) {
            product_batch[0] = &mu_E_acc;
            linalg::PredictProduct::evaluateTogether(product_batch,
                                                     batch_values);
            mu_E_out(m) += batch_values[0];
        } else {
            mu_E_out(m) += mu_E_acc.value();
        }

        // Reduce per pair into mu_G_out(m, d_global) for each of the 6
        // (or 3 for moving-frozen) atomic-coord slots.
        for (Eigen::Index p = 0; p < n_pairs; ++p) {
            const AlphaKPairInfo& pinfo =
                prepared.pairs[static_cast<size_t>(p)];
            const Eigen::Index row6 = p * 6;
            const double prefac =
                2.0 * pinfo.inv_l2 *
                (product_mode == linalg::ProductMode::KernelFloat
                     ? batch_values[static_cast<size_t>(p) + 1]
                     : A_p[static_cast<size_t>(p)].value());
            // atom_a slots
            for (int xyz = 0; xyz < 3; ++xyz) {
                const Eigen::Index d_global =
                    pinfo.atom_a * 3 + xyz;  // 0-based for mu_G_out columns
                if (d_global < n_g_cols) {
                    mu_G_out(m, d_global) += prefac * dv_test[row6 + xyz];
                }
            }
            if (!pinfo.is_frozen) {
                for (int xyz = 0; xyz < 3; ++xyz) {
                    const Eigen::Index d_global = pinfo.atom_b * 3 + xyz;
                    if (d_global < n_g_cols) {
                        mu_G_out(m, d_global) +=
                            prefac * dv_test[row6 + 3 + xyz];
                    }
                }
            }
        }
    };

    if (num_test > 1 && linalg::tileThreadCount().load() > 1) {
        linalg::parallelFor(static_cast<long>(num_test), [&](long m) {
            QueryScratch scratch(n_pairs, product_mode);
            eval_query(static_cast<Eigen::Index>(m), scratch);
        });
    } else {
        QueryScratch scratch(n_pairs, product_mode);
        for (Eigen::Index m = 0; m < num_test; ++m)
            eval_query(m, scratch);
    }
}

void Sexpat::trainingGradientAlphaK(
    const Coord& x_train, const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
    Eigen::Ref<Eigen::VectorXd> quad_out, bool distributed,
    std::size_t* local_pair_count,
    const linalg::MpiContext* process_group) const
{
    const auto& lengthScale = primitive_->lengthScale;
    const double magnSigma2 = primitive_->magnSigma2;
    if (local_pair_count != nullptr) *local_pair_count = 0;
    const Eigen::Index n_hp = 1 + lengthScale.size();
    if (quad_out.size() < n_hp) return;
    PreparedAlphaK prepared;
    if (!prepareAlphaK(x_train, alpha_E, alpha_G_flat, prepared)) return;
    const Eigen::Index num_train = prepared.num_train;
    const auto& pairs = prepared.pairs;
    const Eigen::Index n_pairs = static_cast<Eigen::Index>(pairs.size());

    using Sum = linalg::CompensatedSum;
    Eigen::Index rank = 0, ranks = 1;
    linalg::MpiContext selected = linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    if (distributed) {
        if (process_group != nullptr) {
            selected = *process_group;
        } else {
            auto& state = linalg::DistributedState::instance();
            state.initialize();
            selected = state.communication()->view();
        }
        rank = selected.rank;
        ranks = selected.nprocs;
    }
#else
    (void)distributed;
#endif
    std::vector<linalg::ExactAccumulator<2>> quadratic(n_hp);
    std::vector<Sum> distance(n_hp - 1), left_linear(n_hp - 1),
        right_linear(n_hp - 1), mixed(n_hp - 1);
    std::size_t evaluated_pairs = 0;
    for (Eigen::Index j = 0; j < num_train; ++j) {
        // Number the lower triangle consecutively. Cyclic ownership gives
        // every pair one owner and balances counts to within one pair.
        const Eigen::Index pair_offset = j * (j + 1) / 2;
        const Eigen::Index first = (rank + ranks - pair_offset % ranks) % ranks;
        for (Eigen::Index i = first; i <= j; i += ranks) {
            ++evaluated_pairs;
            std::fill(distance.begin(), distance.end(), Sum{});
            std::fill(left_linear.begin(), left_linear.end(), Sum{});
            std::fill(right_linear.begin(), right_linear.end(), Sum{});
            std::fill(mixed.begin(), mixed.end(), Sum{});
            const auto accumulate_pair = [&](Eigen::Index h, double inverse,
                                             double delta, double ci,
                                             double cj) {
                const double weighted_delta = 2.0 * inverse * delta;
                distance[h].addProduct(weighted_delta, delta);
                left_linear[h].addProduct(weighted_delta, ci);
                right_linear[h].addProduct(weighted_delta, cj);
                mixed[h].addProduct(2.0 * inverse * ci, cj);
            };
            if (!prepared.cutoff_rows.empty()) {
                const auto& left_row = prepared.cutoff_rows[i];
                const auto& right_row = prepared.cutoff_rows[j];
                forEachCutoffPair(
                    left_row, right_row,
                    [&](const CutoffPairFeature* a,
                        const CutoffPairFeature* b) {
                        const Eigen::Index type = a ? a->type : b->type;
                        const Eigen::Index h =
                            lengthScale.size() == 1 ? 0 : type;
                        if (h >= lengthScale.size()) return;
                        const double delta =
                            (a ? a->value : 0.0) - (b ? b->value : 0.0);
                        const double ci =
                            a ? prepared
                                    .cutoff_gradient_weights[i][a -
                                                                left_row.data()]
                              : 0.0;
                        const double cj = b ? prepared.cutoff_gradient_weights
                                                  [j][b - right_row.data()]
                                            : 0.0;
                        accumulate_pair(
                            h,
                            preparedCutoffInvL2(prepared.cutoff_inv_l2, type),
                            delta, ci, cj);
                    });
            } else {
                for (Eigen::Index p = 0; p < n_pairs; ++p) {
                    const auto& pair = pairs[p];
                    const auto left_slot = static_cast<size_t>(i * n_pairs + p);
                    const auto right_slot =
                        static_cast<size_t>(j * n_pairs + p);
                    accumulate_pair(pair.length_index, pair.inv_l2,
                                    prepared.inv_r_train[left_slot] -
                                        prepared.inv_r_train[right_slot],
                                    prepared.c_p_train[left_slot],
                                    prepared.c_p_train[right_slot]);
                }
            }
            Sum exponent, left, right;
            left.add(alpha_E(i));
            right.add(alpha_E(j));
            for (Eigen::Index h = 0; h < n_hp - 1; ++h) {
                exponent.add(distance[h].sum);
                exponent.add(distance[h].corr);
                left.add(-left_linear[h].sum);
                left.add(-left_linear[h].corr);
                right.add(right_linear[h].sum);
                right.add(right_linear[h].corr);
            }
            const double ai = left.value();
            const double bj = right.value();
            Sum block;
            block.addProduct(ai, bj);
            for (const auto& term: mixed) {
                block.add(term.sum);
                block.add(term.corr);
            }
            // The two symmetric blocks share one contraction. The diagonal
            // contributes once and an off-diagonal block contributes twice.
            const double kernel = (i == j ? 1.0 : 2.0) * magnSigma2 *
                                  numerics::exp(-0.5 * exponent.value());
            quadratic[0].addProduct(kernel, block.sum);
            quadratic[0].addProduct(kernel, block.corr);
            for (Eigen::Index h = 0; h < n_hp - 1; ++h) {
                Sum derivative;
                derivative.addProduct(distance[h].value(), block.sum);
                derivative.addProduct(distance[h].value(), block.corr);
                derivative.addProduct(2.0 * left_linear[h].value(), bj);
                derivative.addProduct(-2.0 * right_linear[h].value(), ai);
                derivative.add(-2.0 * mixed[h].sum);
                derivative.add(-2.0 * mixed[h].corr);
                quadratic[h + 1].addProduct(kernel, derivative.sum);
                quadratic[h + 1].addProduct(kernel, derivative.corr);
            }
        }
    }
    if (local_pair_count != nullptr) *local_pair_count = evaluated_pairs;
#ifdef GPR_LINALG_SCALAPACK
    // Exact accumulators: the reduced value is the correctly rounded exact
    // sum, whatever the number of ranks that shared the pairs.
    if (ranks > 1)
        linalg::exact_sum_bcast(quadratic.data(), static_cast<int>(n_hp),
                                selected);
#endif
    for (Eigen::Index h = 0; h < n_hp; ++h)
        quad_out(h) += quadratic[h].value();
}

}  // namespace gpr
