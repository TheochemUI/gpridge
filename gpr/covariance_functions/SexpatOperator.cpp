// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <algorithm>
#include <cmath>
#include <span>
#include <utility>

#include "../auxiliary/MinImage.h"
#include "../linalg/CompensatedSum.h"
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

using SexpatHessianVectorLD = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
using SexpatHessianMatrixLD =
    Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
using SexpatHessianVector3LD = Eigen::Matrix<long double, 3, 1>;
using SexpatHessianMatrix3LD = Eigen::Matrix<long double, 3, 3>;

struct SexpatHessianBasis {
    std::vector<CutoffPairFeatures> rows;
    std::vector<std::vector<long double>> gradient_weights;
    Eigen::VectorXd energy_weights;
};

struct SexpatPreparedHessian {
    CutoffPairFeatures pairs;
    std::vector<SexpatHessianMatrix3LD> local_ld;
    std::vector<Eigen::Matrix3d> local_d;
    SexpatHessianMatrixLD u_ld, v_ld;
    Eigen::MatrixXd u_d, v_d;
    SexpatHessianVectorLD kernel_ld, weighted_scalar_ld;
    Eigen::VectorXd kernel_d, weighted_scalar_d;
    bool translation_invariant = true;
};

std::shared_ptr<SexpatHessianBasis> buildSexpatHessianBasis(
    const AtomsConfiguration& conf_info, double far_radius,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights)
{
    const Eigen::Index n = training.rows();
    const Eigen::Index dof = training.cols();
    auto basis = std::make_shared<SexpatHessianBasis>();
    basis->rows = radialPairFeatures(training, conf_info, far_radius);
    basis->energy_weights = weights.head(n);
    basis->gradient_weights.resize(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i) {
        auto& contractions =
            basis->gradient_weights[static_cast<std::size_t>(i)];
        for (const auto& pair: basis->rows[static_cast<std::size_t>(i)]) {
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
    return basis;
}

std::shared_ptr<SexpatPreparedHessian> buildSexpatPreparedHessian(
    const AtomsConfiguration& conf_info, double far_radius,
    const FieldMatrixd& lengths, double magn_sigma2,
    const SexpatHessianBasis& basis, const Eigen::VectorXd& position,
    Eigen::Index n, Eigen::Index dof)
{
    const Coord query_position = position.transpose();
    auto hessian = std::make_shared<SexpatPreparedHessian>();
    hessian->pairs =
        radialPairFeatures(query_position, conf_info, far_radius).front();
    const auto& query = hessian->pairs;
    std::vector<long double> gradient_coeff(query.size(), 0.0L);
    hessian->u_ld = SexpatHessianMatrixLD::Zero(n, dof);
    hessian->v_ld = SexpatHessianMatrixLD::Zero(n, dof);
    hessian->kernel_ld.resize(n);
    hessian->weighted_scalar_ld.resize(n);
    long double scalar_sum = 0.0L;
    const auto inverse_length = [&](Eigen::Index type) -> long double {
        if (lengths.size() != 1 && type >= lengths.size()) return 0.0L;
        const long double length =
            lengths.data()[lengths.size() == 1 ? 0 : type];
        return 1.0L / (length * length);
    };
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto& row = basis.rows[static_cast<std::size_t>(i)];
        const auto& contractions =
            basis.gradient_weights[static_cast<std::size_t>(i)];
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
                const SexpatHessianVector3LD u =
                    (2.0L * inverse * delta) * b->gradient.cast<long double>();
                const SexpatHessianVector3LD v =
                    (2.0L * inverse * c) * b->gradient.cast<long double>();
                hessian->u_ld.block<1, 3>(i, 3 * b->first) += u.transpose();
                hessian->v_ld.block<1, 3>(i, 3 * b->first) += v.transpose();
                if (b->second < dof / 3) {
                    hessian->u_ld.block<1, 3>(i, 3 * b->second) -=
                        u.transpose();
                    hessian->v_ld.block<1, 3>(i, 3 * b->second) -=
                        v.transpose();
                }
            });
        const long double kernel = magn_sigma2 * numerics::exp(-distance);
        hessian->kernel_ld(i) = kernel;
        hessian->weighted_scalar_ld(i) = kernel * scalar;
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
                gradient_coeff[static_cast<std::size_t>(p)] +=
                    factor * (delta * scalar + c);
            });
    }
    hessian->local_ld.reserve(query.size());
    hessian->local_d.reserve(query.size());
    for (std::size_t p = 0; p < query.size(); ++p) {
        const auto& pair = query[p];
        const SexpatHessianMatrix3LD block_ld =
            gradient_coeff[p] * pair.hessian.cast<long double>() -
            (2.0L * scalar_sum * inverse_length(pair.type)) *
                pair.gradient.cast<long double>() *
                pair.gradient.cast<long double>().transpose();
        hessian->local_ld.push_back(block_ld);
        hessian->local_d.push_back(block_ld.cast<double>());
        hessian->translation_invariant =
            hessian->translation_invariant && pair.second < dof / 3;
    }
    hessian->u_d = hessian->u_ld.cast<double>();
    hessian->v_d = hessian->v_ld.cast<double>();
    hessian->kernel_d = hessian->kernel_ld.cast<double>();
    hessian->weighted_scalar_d = hessian->weighted_scalar_ld.cast<double>();
    return hessian;
}

void sexpatExtendedTransposeAdd(Eigen::MatrixXd& dest,
                                const Eigen::MatrixXd& left_d,
                                const Eigen::MatrixXd& right_d,
                                const SexpatHessianMatrixLD& left_ld,
                                const SexpatHessianMatrixLD& right_ld)
{
    const Eigen::Index n = left_d.rows();
    if (n == 0 || left_d.cols() == 0 || right_d.cols() == 0) return;
    const double term =
        left_d.cwiseAbs().maxCoeff() * right_d.cwiseAbs().maxCoeff();
    const double roundoff =
        static_cast<double>(n) * std::numeric_limits<double>::epsilon() * term;
    if (!(roundoff > 1e-10)) {
        dest.noalias() += left_d.transpose() * right_d;
        return;
    }
    const SexpatHessianMatrixLD product = left_ld.transpose() * right_ld;
    dest += product.cast<double>();
}

}  // namespace

KernelOperator::MeanHessianPreparation Sexpat::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const Eigen::Index n = training.rows(), dof = training.cols();
    if (dof <= 0 || dof != 3 * primitive_->conf_info.atoms_mov.type.size() ||
        weights.size() != n * (dof + 1) || !training.allFinite() ||
        !weights.allFinite())
        return {};
    auto primitive = std::make_shared<SexpatCF>(*primitive_);
    primitive->clearDistanceCache();
    auto basis = buildSexpatHessianBasis(
        primitive->conf_info, primitive->farFieldRadius(), training, weights);
    return [primitive = std::shared_ptr<const SexpatCF>(std::move(primitive)),
            basis = std::shared_ptr<const SexpatHessianBasis>(std::move(basis)),
            n, dof](const Eigen::VectorXd& position) -> HessianAction {
        if (position.size() != dof || !position.allFinite()) return {};
        auto hessian = buildSexpatPreparedHessian(
            primitive->conf_info, primitive->farFieldRadius(),
            primitive->lengthScale, primitive->magnSigma2, *basis, position, n,
            dof);
        // H = sum_i k_i(s_i u_i u_i^T + v_i u_i^T + u_i v_i^T)
        //     + sparse radial blocks. The query preparation forms the
        // exponentials and pair contractions once for this linear operator.
        return [hessian = std::shared_ptr<const SexpatPreparedHessian>(
                    std::move(hessian)),
                dof](const Eigen::VectorXd& direction,
                     Eigen::VectorXd& action) {
            if (direction.size() != dof || !direction.allFinite()) return false;
            SexpatHessianVectorLD velocity = direction.cast<long double>();
            // Relative velocities preserve the exact translation nullspace
            // even when fitted Hermite coefficients strongly cancel.
            if (hessian->translation_invariant) {
                const SexpatHessianVector3LD reference = velocity.head<3>();
                for (Eigen::Index atom = 0; atom < dof / 3; ++atom)
                    velocity.segment<3>(3 * atom) -= reference;
            }
            const SexpatHessianVectorLD ud = hessian->u_ld * velocity;
            const SexpatHessianVectorLD vd = hessian->v_ld * velocity;
            const SexpatHessianVectorLD left =
                (hessian->weighted_scalar_ld.array() * ud.array() +
                 hessian->kernel_ld.array() * vd.array())
                    .matrix();
            const SexpatHessianVectorLD right =
                (hessian->kernel_ld.array() * ud.array()).matrix();
            SexpatHessianVectorLD result = hessian->u_ld.transpose() * left +
                                           hessian->v_ld.transpose() * right;
            for (std::size_t p = 0; p < hessian->pairs.size(); ++p) {
                const auto& pair = hessian->pairs[p];
                SexpatHessianVector3LD relative =
                    velocity.segment<3>(3 * pair.first);
                if (pair.second < dof / 3)
                    relative -= velocity.segment<3>(3 * pair.second);
                const SexpatHessianVector3LD contribution =
                    hessian->local_ld[p] * relative;
                result.segment<3>(3 * pair.first) += contribution;
                if (pair.second < dof / 3)
                    result.segment<3>(3 * pair.second) -= contribution;
            }
            action = result.cast<double>();
            return action.allFinite();
        };
    };
}

KernelOperator::MeanHessianBlockPreparation Sexpat::prepareMeanHessianBlock(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const Eigen::Index n = training.rows(), dof = training.cols();
    if (dof <= 0 || dof != 3 * primitive_->conf_info.atoms_mov.type.size() ||
        weights.size() != n * (dof + 1) || !training.allFinite() ||
        !weights.allFinite())
        return {};
    auto primitive = std::make_shared<SexpatCF>(*primitive_);
    primitive->clearDistanceCache();
    auto basis = buildSexpatHessianBasis(
        primitive->conf_info, primitive->farFieldRadius(), training, weights);
    return [primitive = std::shared_ptr<const SexpatCF>(std::move(primitive)),
            basis = std::shared_ptr<const SexpatHessianBasis>(std::move(basis)),
            n, dof](const Eigen::VectorXd& position) -> HessianBlockAction {
        if (position.size() != dof || !position.allFinite()) return {};
        auto hessian = buildSexpatPreparedHessian(
            primitive->conf_info, primitive->farFieldRadius(),
            primitive->lengthScale, primitive->magnSigma2, *basis, position, n,
            dof);
        return [hessian = std::shared_ptr<const SexpatPreparedHessian>(
                    std::move(hessian)),
                dof](const Eigen::MatrixXd& directions,
                     Eigen::MatrixXd& actions) {
            if (directions.rows() != dof || directions.cols() == 0 ||
                !directions.allFinite())
                return false;
            const Eigen::Index cols = directions.cols();
            Eigen::MatrixXd velocity = directions;
            if (hessian->translation_invariant) {
                const Eigen::Matrix<double, 3, Eigen::Dynamic> reference =
                    velocity.topRows<3>();
                for (Eigen::Index atom = 0; atom < dof / 3; ++atom)
                    velocity.middleRows<3>(3 * atom) -= reference;
            }
            const Eigen::MatrixXd ud_d = hessian->u_d * velocity;
            const Eigen::MatrixXd vd_d = hessian->v_d * velocity;
            const Eigen::MatrixXd left_d =
                (ud_d.array().colwise() * hessian->weighted_scalar_d.array() +
                 vd_d.array().colwise() * hessian->kernel_d.array())
                    .matrix();
            const Eigen::MatrixXd right_d =
                (ud_d.array().colwise() * hessian->kernel_d.array()).matrix();

            const double term_left =
                hessian->u_d.cwiseAbs().maxCoeff() *
                (left_d.size() > 0 ? left_d.cwiseAbs().maxCoeff() : 0.0);
            const double term_right =
                hessian->v_d.cwiseAbs().maxCoeff() *
                (right_d.size() > 0 ? right_d.cwiseAbs().maxCoeff() : 0.0);
            const double max_roundoff =
                static_cast<double>(hessian->u_d.rows()) *
                std::numeric_limits<double>::epsilon() *
                std::max(term_left, term_right);

            actions = Eigen::MatrixXd::Zero(dof, cols);
            if (!(max_roundoff > 1e-10)) {
                actions.noalias() += hessian->u_d.transpose() * left_d;
                actions.noalias() += hessian->v_d.transpose() * right_d;
                Eigen::Matrix<double, 3, Eigen::Dynamic> relative(3, cols);
                Eigen::Matrix<double, 3, Eigen::Dynamic> contribution(3, cols);
                for (std::size_t p = 0; p < hessian->pairs.size(); ++p) {
                    const auto& pair = hessian->pairs[p];
                    relative = velocity.middleRows<3>(3 * pair.first);
                    if (pair.second < dof / 3)
                        relative -= velocity.middleRows<3>(3 * pair.second);
                    contribution.noalias() = hessian->local_d[p] * relative;
                    actions.middleRows<3>(3 * pair.first) += contribution;
                    if (pair.second < dof / 3)
                        actions.middleRows<3>(3 * pair.second) -= contribution;
                }
            } else {
                const SexpatHessianMatrixLD vel_ld =
                    velocity.cast<long double>();
                const SexpatHessianMatrixLD ud_ld = hessian->u_ld * vel_ld;
                const SexpatHessianMatrixLD vd_ld = hessian->v_ld * vel_ld;
                const SexpatHessianMatrixLD left_ld =
                    (ud_ld.array().colwise() *
                         hessian->weighted_scalar_ld.array() +
                     vd_ld.array().colwise() * hessian->kernel_ld.array())
                        .matrix();
                const SexpatHessianMatrixLD right_ld =
                    (ud_ld.array().colwise() * hessian->kernel_ld.array())
                        .matrix();
                SexpatHessianMatrixLD result_ld =
                    hessian->u_ld.transpose() * left_ld +
                    hessian->v_ld.transpose() * right_ld;
                Eigen::Matrix<long double, 3, Eigen::Dynamic> relative(3, cols);
                Eigen::Matrix<long double, 3, Eigen::Dynamic> contribution(
                    3, cols);
                for (std::size_t p = 0; p < hessian->pairs.size(); ++p) {
                    const auto& pair = hessian->pairs[p];
                    relative = vel_ld.middleRows<3>(3 * pair.first);
                    if (pair.second < dof / 3)
                        relative -= vel_ld.middleRows<3>(3 * pair.second);
                    contribution.noalias() = hessian->local_ld[p] * relative;
                    result_ld.middleRows<3>(3 * pair.first) += contribution;
                    if (pair.second < dof / 3)
                        result_ld.middleRows<3>(3 * pair.second) -=
                            contribution;
                }
                actions = result_ld.cast<double>();
            }
            return actions.allFinite();
        };
    };
}

KernelOperator::MeanHessianMatrixFunction Sexpat::prepareMeanHessianMatrix(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const Eigen::Index n = training.rows(), dof = training.cols();
    if (dof <= 0 || dof != 3 * primitive_->conf_info.atoms_mov.type.size() ||
        weights.size() != n * (dof + 1) || !training.allFinite() ||
        !weights.allFinite())
        return {};
    auto primitive = std::make_shared<SexpatCF>(*primitive_);
    primitive->clearDistanceCache();
    auto basis = buildSexpatHessianBasis(
        primitive->conf_info, primitive->farFieldRadius(), training, weights);
    return [primitive = std::shared_ptr<const SexpatCF>(std::move(primitive)),
            basis = std::shared_ptr<const SexpatHessianBasis>(std::move(basis)),
            n, dof](const Eigen::VectorXd& position, Eigen::MatrixXd& out) {
        if (position.size() != dof || !position.allFinite()) return false;
        auto hessian = buildSexpatPreparedHessian(
            primitive->conf_info, primitive->farFieldRadius(),
            primitive->lengthScale, primitive->magnSigma2, *basis, position, n,
            dof);
        // Direct structured rank-2N + O(|P|) sparse 3x3 pair-block assembly:
        // H = U^T (diag(k*s) U + diag(k) V) + V^T (diag(k) U) + scatter(local).
        const Eigen::MatrixXd left_d =
            (hessian->u_d.array().colwise() *
                 hessian->weighted_scalar_d.array() +
             hessian->v_d.array().colwise() * hessian->kernel_d.array())
                .matrix();
        const Eigen::MatrixXd right_d =
            (hessian->u_d.array().colwise() * hessian->kernel_d.array())
                .matrix();
        const SexpatHessianMatrixLD left_ld =
            (hessian->u_ld.array().colwise() *
                 hessian->weighted_scalar_ld.array() +
             hessian->v_ld.array().colwise() * hessian->kernel_ld.array())
                .matrix();
        const SexpatHessianMatrixLD right_ld =
            (hessian->u_ld.array().colwise() * hessian->kernel_ld.array())
                .matrix();
        out = Eigen::MatrixXd::Zero(dof, dof);
        sexpatExtendedTransposeAdd(out, hessian->u_d, left_d, hessian->u_ld,
                                   left_ld);
        sexpatExtendedTransposeAdd(out, hessian->v_d, right_d, hessian->v_ld,
                                   right_ld);
        for (std::size_t p = 0; p < hessian->pairs.size(); ++p) {
            const auto& pair = hessian->pairs[p];
            const Eigen::Index a = 3 * pair.first;
            const Eigen::Matrix3d& block = hessian->local_d[p];
            out.block<3, 3>(a, a) += block;
            if (pair.second < dof / 3) {
                const Eigen::Index b = 3 * pair.second;
                out.block<3, 3>(a, b) -= block;
                out.block<3, 3>(b, a) -= block;
                out.block<3, 3>(b, b) += block;
            }
        }
        out = 0.5 * (out + out.transpose());
        return out.allFinite();
    };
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
    if (count > 0 && !kernel->prepareAlphaK(training, weights.head(count),
                                            weights, *prepared)) {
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
    if (!prepareAlphaK(training, weights.head(nr), weights, prepared))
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
    if (!prepareAlphaK(x_train, alpha_E, alpha_G_flat, prepared)) return;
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
        return 1.0 / (l * l);
    };
    auto active_pairtype = [&](Index_t pt) {
        // Index_t is unsigned: `pt < 0` is dead and EMPTY (-1) arrives
        // as UINT32_MAX, which the equality catches.
        if (pt == static_cast<Index_t>(EMPTY)) return false;
        if (!scalar_length && pt >= lengthScale.size()) return false;
        if (conf_info.n_pt > 0 && pt >= conf_info.n_pt) return false;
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

    const Eigen::Index n_pairs = static_cast<Eigen::Index>(pairs.size());
    if (n_pairs == 0) return false;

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
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double r = std::sqrt(r2);
            const double inv_r = 1.0 / r;
            invr_base[slot] = inv_r;
            const double inv_r3 = inv_r * inv_r * inv_r;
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
        const auto& lengths = primitive_->lengthScale;
        for (Eigen::Index m = 0; m < x_test.rows(); ++m) {
            std::vector<double> kernel_terms;
            std::vector<double> coefficient_terms;
            std::vector<linalg::PredictProduct> gradient(
                static_cast<size_t>(prepared.dof),
                linalg::PredictProduct(product_mode));
            for (Eigen::Index i = 0; i < prepared.num_train; ++i) {
                const auto& training = prepared.cutoff_rows[i];
                const auto& weights = prepared.cutoff_gradient_weights[i];
                const auto inverse_length_squared = [&](Eigen::Index type) {
                    if (lengths.size() != 1 && type >= lengths.size())
                        return 0.0;
                    const double length =
                        lengths.data()[lengths.size() == 1 ? 0 : type];
                    return 1.0 / (length * length);
                };
                linalg::CompensatedSum distance, linear;
                forEachCutoffPair(
                    training, query[m],
                    [&](const CutoffPairFeature* a,
                        const CutoffPairFeature* b) {
                        const double inverse =
                            inverse_length_squared(a ? a->type : b->type);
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
                        const double inverse = inverse_length_squared(b->type);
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
    if (num_test == 0 || n_pairs == 0 || mu_E_out.size() < num_test ||
        mu_G_out.rows() < num_test)
        return;

    const double* const x_test_data = x_test.data();
    const Eigen::Index x_test_cols = x_test.cols();
    const double* const froz_data =
        conf_info.atoms_froz_active.positions.data();
    const geometry::PairBox box(conf_info.cell);

    // Per-test-point loop.
    std::vector<double> inv_r_test(static_cast<size_t>(n_pairs));
    // Pair differences for one train point, shared by the two pair passes:
    // the second needs scalar_i, which only the first can finish.
    std::vector<double> uv_scratch(static_cast<size_t>(n_pairs));
    // A_p and mu_E sum k_i*scalar_i terms whose scalar_i carry max|alpha|~1e5
    // and cancel to an O(1) result (~6 digits). Compensated mode sums the
    // TwoProductFMA expansion exactly and rounds once, so a cancelled product
    // residual is still present at that rounding.
    std::vector<linalg::PredictProduct> A_p(
        static_cast<size_t>(n_pairs), linalg::PredictProduct(product_mode));
    std::vector<const linalg::PredictProduct*> product_batch;
    std::vector<double> batch_values;
    if (product_mode == linalg::ProductMode::KernelFloat) {
        product_batch.resize(A_p.size() + 1);
        for (size_t p = 0; p < A_p.size(); ++p)
            product_batch[p + 1] = &A_p[p];
    }
    std::vector<double> dv_test(static_cast<size_t>(n_pairs) * 6);

    for (Eigen::Index m = 0; m < num_test; ++m) {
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
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double inv_r = 1.0 / r;
            inv_r_test[static_cast<size_t>(p)] = inv_r;
            const double inv_r3 = inv_r * inv_r * inv_r;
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
        // Note: d_global here is the 1-based atomic coord index; matches
        // the existing accumulator's pred_block = uDdim2[j] (1..D).
        // mu_G_out is sized num_test x D_global (where D_global == 3 * N_mov,
        // the max coord index uDdim2 can hit, indexed 0..D-1 by atomic
        // coord 1..D shifted down). The caller is responsible for the
        // mapping.
        const Eigen::Index n_g_cols = mu_G_out.cols();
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
    std::vector<linalg::ExactSum> quadratic(n_hp);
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
                        const double length = lengthScale.data()[h];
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
                        accumulate_pair(h, 1.0 / (length * length), delta, ci,
                                        cj);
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
