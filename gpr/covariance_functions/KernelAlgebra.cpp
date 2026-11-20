// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "KernelAlgebra.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "../auxiliary/InverseDistanceDescriptor.h"
#include "../prior/PriorPairFrame.h"
#include "RadialProfile.h"

namespace gpr {
namespace {

void requireFinitePositive(double value, const char* name)
{
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be positive and finite");
    }
}

void requireFiniteNonnegative(double value, const char* name)
{
    if (!(value >= 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be nonnegative and finite");
    }
}

void requirePositions(const Eigen::MatrixXd& positions, Eigen::Index exact_dim,
                      Eigen::Index min_dim, const char* name)
{
    if (positions.cols() <= 0 || !positions.allFinite()) {
        throw std::invalid_argument(std::string(name) +
                                    " has invalid shape or values");
    }
    if (exact_dim >= 0 && positions.cols() != exact_dim) {
        throw std::invalid_argument(std::string(name) +
                                    " dimension does not match the kernel");
    }
    if (positions.cols() < min_dim) {
        throw std::invalid_argument(
            std::string(name) + " has fewer columns than active dimensions");
    }
}

void requireChannelRange(Eigen::Index left_channel, Eigen::Index right_channel,
                         Eigen::Index n_cols, const char* name)
{
    if (left_channel < -1 || left_channel >= n_cols || right_channel < -1 ||
        right_channel >= n_cols) {
        throw std::invalid_argument(std::string(name) +
                                    " channel is outside geometry dimension");
    }
}

struct CombinedDimension {
    Eigen::Index exact = -1;
    Eigen::Index min_dim = 1;
};

CombinedDimension combineDimensions(const KernelExpr& left,
                                    const KernelExpr& right)
{
    const Eigen::Index l_exact = left.inputDimension();
    const Eigen::Index r_exact = right.inputDimension();
    const Eigen::Index min_req =
        std::max(left.minInputDimension(), right.minInputDimension());
    if (l_exact >= 0 && r_exact >= 0 && l_exact != r_exact) {
        throw std::invalid_argument("composed kernels differ in dimension");
    }
    const Eigen::Index exact = l_exact >= 0 ? l_exact : r_exact;
    if (exact >= 0 && exact < min_req) {
        throw std::invalid_argument(
            "composed kernel dimension is smaller than active indices");
    }
    return {exact, exact >= 0 ? exact : min_req};
}

class RadialKernel final : public KernelOperator {
public:
    RadialKernel(bool matern, Ard ard)
        : matern_(matern),
          variance_(ard.variance),
          length_scales_(std::move(ard.length_scales))
    {
        requireFinitePositive(variance_, "signal variance");
        if (length_scales_.size() == 0) {
            throw std::invalid_argument("length scales are empty");
        }
        for (Eigen::Index i = 0; i < length_scales_.size(); ++i) {
            requireFinitePositive(length_scales_[i], "length scale");
        }
    }

    [[nodiscard]] Eigen::Index dimension() const noexcept
    {
        return length_scales_.size() == 1 ? Eigen::Index{-1}
                                          : length_scales_.size();
    }

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override
    {
        requirePositions(positions, dimension(), 1, "radial kernel positions");
        return Eigen::VectorXd::Constant(positions.rows(), variance_);
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const override
    {
        requirePositions(left, dimension(), 1, "radial kernel left positions");
        requirePositions(right, dimension(), 1,
                         "radial kernel right positions");
        if (left.cols() != right.cols()) {
            throw std::invalid_argument("radial kernel operands differ");
        }
        const Eigen::Index n = left.cols();
        if (length_scales_.size() != 1 && length_scales_.size() != n) {
            throw std::invalid_argument(
                "length scales do not match the vector");
        }
        requireChannelRange(left_channel, right_channel, n, "radial kernel");
        Eigen::MatrixXd block(left.rows(), right.rows());
        for (Eigen::Index i = 0; i < left.rows(); ++i) {
            for (Eigen::Index j = 0; j < right.rows(); ++j) {
                block(i, j) =
                    entry(left.row(i).transpose(), right.row(j).transpose(),
                          left_channel, right_channel);
            }
        }
        return block;
    }

private:
    [[nodiscard]] double length(Eigen::Index axis) const
    {
        return length_scales_.size() == 1 ? length_scales_[0]
                                          : length_scales_[axis];
    }

    [[nodiscard]] double entry(const Eigen::VectorXd& left,
                               const Eigen::VectorXd& right,
                               Eigen::Index left_channel,
                               Eigen::Index right_channel) const
    {
        const Eigen::Index n = left.size();
        Eigen::VectorXd z(n);
        for (Eigen::Index axis = 0; axis < n; ++axis) {
            z[axis] = (left[axis] - right[axis]) / length(axis);
        }
        const double r = radial::scaledNorm(z);
        // Beyond the largest double every block entry is exactly zero; see
        // radial::evaluate.
        if (!(r < std::numeric_limits<double>::infinity())) return 0.0;
        const radial::Profile p = radial::evaluate(
            matern_ ? radial::Family::Matern52
                    : radial::Family::SquaredExponential,
            variance_, r);
        // dq/dx_a = 2 z_a / l_a. The profile multiplies z before any
        // division by a length scale.
        if (left_channel < 0 && right_channel < 0) return p.f0;
        if (left_channel >= 0 && right_channel < 0) {
            return 2.0 * (p.f1 * z[left_channel]) / length(left_channel);
        }
        if (left_channel < 0 && right_channel >= 0) {
            return -2.0 * (p.f1 * z[right_channel]) / length(right_channel);
        }
        double numerator = -4.0 * ((p.f2 * z[left_channel]) * z[right_channel]);
        if (left_channel == right_channel) numerator -= 2.0 * p.f1;
        return numerator / length(left_channel) / length(right_channel);
    }

    bool matern_ = false;
    double variance_ = 1.0;
    Eigen::VectorXd length_scales_;
};

class ConstantKernel final : public KernelOperator {
public:
    ConstantKernel(double variance, Eigen::Index dimension)
        : variance_(variance), dimension_(dimension)
    {
        requireFiniteNonnegative(variance_, "constant kernel variance");
        if (dimension_ == 0 || dimension_ < -1) {
            throw std::invalid_argument("constant kernel dimension is invalid");
        }
    }

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override
    {
        requirePositions(positions, dimension_, 1, "constant kernel positions");
        return Eigen::VectorXd::Constant(positions.rows(), variance_);
    }

    [[nodiscard]] bool meanHessianVector(const Coord& training,
                                         const Eigen::VectorXd& weights,
                                         const Eigen::VectorXd& position,
                                         const Eigen::VectorXd& direction,
                                         Eigen::VectorXd& action) const override
    {
        if (position.size() != training.cols() ||
            direction.size() != training.cols() ||
            weights.size() != training.rows() * (training.cols() + 1)) {
            return false;
        }
        action = Eigen::VectorXd::Zero(position.size());
        return true;
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const override
    {
        requirePositions(left, dimension_, 1, "constant kernel left positions");
        requirePositions(right, dimension_, 1,
                         "constant kernel right positions");
        if (left.cols() != right.cols()) {
            throw std::invalid_argument("constant kernel operands differ");
        }
        requireChannelRange(left_channel, right_channel, left.cols(),
                            "constant kernel");
        if (left_channel < 0 && right_channel < 0) {
            return Eigen::MatrixXd::Constant(left.rows(), right.rows(),
                                             variance_);
        }
        return Eigen::MatrixXd::Zero(left.rows(), right.rows());
    }

private:
    double variance_ = 1.0;
    Eigen::Index dimension_ = -1;
};

class LinearKernel final : public KernelOperator {
public:
    LinearKernel(Eigen::VectorXd variances, Eigen::VectorXd offset,
                 Eigen::Index explicit_dimension)
        : variances_(std::move(variances)),
          offset_(std::move(offset)),
          explicit_dimension_(explicit_dimension)
    {
        if (variances_.size() == 0) {
            throw std::invalid_argument("linear kernel variances are empty");
        }
        for (Eigen::Index i = 0; i < variances_.size(); ++i) {
            requireFiniteNonnegative(variances_[i], "linear kernel variance");
        }
        if (offset_.size() > 0) {
            if (!offset_.allFinite()) {
                throw std::invalid_argument("linear kernel offset is invalid");
            }
            if (variances_.size() > 1 && offset_.size() != variances_.size()) {
                throw std::invalid_argument(
                    "linear kernel offset dimension disagrees");
            }
            if (explicit_dimension_ >= 0 &&
                offset_.size() != explicit_dimension_) {
                throw std::invalid_argument(
                    "linear kernel offset disagrees with dimension");
            }
        }
    }

    [[nodiscard]] Eigen::Index dimension() const noexcept
    {
        if (explicit_dimension_ >= 0) return explicit_dimension_;
        if (variances_.size() > 1) return variances_.size();
        if (offset_.size() > 0) return offset_.size();
        return -1;
    }

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override
    {
        requirePositions(positions, dimension(), 1, "linear kernel positions");
        Eigen::VectorXd diag = Eigen::VectorXd::Zero(positions.rows());
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            double sum = 0.0;
            for (Eigen::Index d = 0; d < positions.cols(); ++d) {
                const double x = positions(row, d) - center(d);
                sum += weight(d) * x * x;
            }
            diag[row] = sum;
        }
        return diag;
    }

    [[nodiscard]] bool meanHessianVector(const Coord& training,
                                         const Eigen::VectorXd& weights,
                                         const Eigen::VectorXd& position,
                                         const Eigen::VectorXd& direction,
                                         Eigen::VectorXd& action) const override
    {
        if (position.size() != training.cols() ||
            direction.size() != training.cols() ||
            weights.size() != training.rows() * (training.cols() + 1)) {
            return false;
        }
        action = Eigen::VectorXd::Zero(position.size());
        return true;
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const override
    {
        requirePositions(left, dimension(), 1, "linear kernel left positions");
        requirePositions(right, dimension(), 1,
                         "linear kernel right positions");
        if (left.cols() != right.cols()) {
            throw std::invalid_argument("linear kernel operands differ");
        }
        const Eigen::Index n = left.cols();
        requireChannelRange(left_channel, right_channel, n, "linear kernel");
        if (left_channel >= 0 && right_channel >= 0) {
            const double val =
                (left_channel == right_channel) ? weight(left_channel) : 0.0;
            return Eigen::MatrixXd::Constant(left.rows(), right.rows(), val);
        }
        Eigen::MatrixXd block(left.rows(), right.rows());
        if (left_channel >= 0 && right_channel < 0) {
            const double w = weight(left_channel);
            const double c = center(left_channel);
            for (Eigen::Index j = 0; j < right.rows(); ++j) {
                block.col(j).setConstant(w * (right(j, left_channel) - c));
            }
            return block;
        }
        if (left_channel < 0 && right_channel >= 0) {
            const double w = weight(right_channel);
            const double c = center(right_channel);
            for (Eigen::Index i = 0; i < left.rows(); ++i) {
                block.row(i).setConstant(w * (left(i, right_channel) - c));
            }
            return block;
        }
        for (Eigen::Index i = 0; i < left.rows(); ++i) {
            for (Eigen::Index j = 0; j < right.rows(); ++j) {
                double dot = 0.0;
                for (Eigen::Index d = 0; d < n; ++d) {
                    dot += weight(d) * (left(i, d) - center(d)) *
                           (right(j, d) - center(d));
                }
                block(i, j) = dot;
            }
        }
        return block;
    }

private:
    [[nodiscard]] double weight(Eigen::Index axis) const
    {
        return variances_.size() == 1 ? variances_[0] : variances_[axis];
    }

    [[nodiscard]] double center(Eigen::Index axis) const
    {
        return offset_.size() == 0 ? 0.0 : offset_[axis];
    }

    Eigen::VectorXd variances_;
    Eigen::VectorXd offset_;
    Eigen::Index explicit_dimension_ = -1;
};

class ScaleKernel final : public KernelOperator {
public:
    ScaleKernel(double scale, std::shared_ptr<const KernelOperator> kernel)
        : scale_(scale), kernel_(std::move(kernel))
    {
        if (!std::isfinite(scale_) || !(scale_ >= 0.0) || !kernel_) {
            throw std::invalid_argument(
                "kernel scale must be nonnegative and finite");
        }
    }

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override
    {
        return scale_ * kernel_->energyDiagonal(positions);
    }

    [[nodiscard]] bool meanHessianVector(const Coord& training,
                                         const Eigen::VectorXd& weights,
                                         const Eigen::VectorXd& position,
                                         const Eigen::VectorXd& direction,
                                         Eigen::VectorXd& action) const override
    {
        if (!kernel_->meanHessianVector(training, weights, position, direction,
                                        action)) {
            return false;
        }
        action *= scale_;
        return action.allFinite();
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const override
    {
        return scale_ * kernel_->covarianceBlock(left, right, left_channel,
                                                 right_channel);
    }

private:
    double scale_ = 1.0;
    std::shared_ptr<const KernelOperator> kernel_;
};

class ProductKernel final : public KernelOperator {
public:
    ProductKernel(std::shared_ptr<const KernelOperator> left,
                  std::shared_ptr<const KernelOperator> right)
        : left_(std::move(left)), right_(std::move(right))
    {
        if (!left_ || !right_) {
            throw std::invalid_argument("product kernel is missing a factor");
        }
    }

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override
    {
        return left_->energyDiagonal(positions).cwiseProduct(
            right_->energyDiagonal(positions));
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const override
    {
        const Eigen::MatrixXd left_energy =
            left_->covarianceBlock(left, right, -1, -1);
        const Eigen::MatrixXd right_energy =
            right_->covarianceBlock(left, right, -1, -1);
        if (left_channel < 0 && right_channel < 0) {
            return left_energy.cwiseProduct(right_energy);
        }
        if (left_channel >= 0 && right_channel < 0) {
            return left_->covarianceBlock(left, right, left_channel, -1)
                       .cwiseProduct(right_energy) +
                   left_energy.cwiseProduct(
                       right_->covarianceBlock(left, right, left_channel, -1));
        }
        if (left_channel < 0 && right_channel >= 0) {
            return left_->covarianceBlock(left, right, -1, right_channel)
                       .cwiseProduct(right_energy) +
                   left_energy.cwiseProduct(
                       right_->covarianceBlock(left, right, -1, right_channel));
        }
        return left_->covarianceBlock(left, right, left_channel, right_channel)
                   .cwiseProduct(right_energy) +
               left_->covarianceBlock(left, right, left_channel, -1)
                   .cwiseProduct(right_->covarianceBlock(left, right, -1,
                                                         right_channel)) +
               left_->covarianceBlock(left, right, -1, right_channel)
                   .cwiseProduct(
                       right_->covarianceBlock(left, right, left_channel, -1)) +
               left_energy.cwiseProduct(right_->covarianceBlock(
                   left, right, left_channel, right_channel));
    }

private:
    std::shared_ptr<const KernelOperator> left_;
    std::shared_ptr<const KernelOperator> right_;
};

using FeatureMap = std::function<void(const Eigen::VectorXd&, Eigen::VectorXd&,
                                      Eigen::MatrixXd&)>;

class FeaturePullback final : public KernelOperator {
public:
    FeaturePullback(FeatureMap feature, Eigen::Index exact_dimension,
                    Eigen::Index min_dimension,
                    std::shared_ptr<const KernelOperator> kernel)
        : feature_(std::move(feature)),
          exact_dimension_(exact_dimension),
          min_dimension_(std::max<Eigen::Index>(1, min_dimension)),
          kernel_(std::move(kernel))
    {
        if (!feature_ || !kernel_ || exact_dimension_ == 0) {
            throw std::invalid_argument("feature pullback is incomplete");
        }
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const override
    {
        requirePositions(left, exact_dimension_, min_dimension_,
                         "pullback left positions");
        requirePositions(right, exact_dimension_, min_dimension_,
                         "pullback right positions");
        if (left.cols() != right.cols()) {
            throw std::invalid_argument("pullback operands differ");
        }
        const Eigen::Index dim = left.cols();
        if (left.rows() == 0 || right.rows() == 0) {
            return Eigen::MatrixXd::Zero(left.rows(), right.rows());
        }
        requireChannelRange(left_channel, right_channel, dim, "pullback");
        std::vector<Eigen::VectorXd> left_phi;
        std::vector<Eigen::MatrixXd> left_jac;
        std::vector<Eigen::VectorXd> right_phi;
        std::vector<Eigen::MatrixXd> right_jac;
        const Eigen::MatrixXd phi_left =
            features(left, dim, left_phi, left_jac);
        const Eigen::MatrixXd phi_right =
            features(right, dim, right_phi, right_jac);
        if (left_channel < 0 && right_channel < 0) {
            return kernel_->covarianceBlock(phi_left, phi_right, -1, -1);
        }
        const Eigen::Index n_feat = phi_left.cols();
        Eigen::MatrixXd block =
            Eigen::MatrixXd::Zero(left.rows(), right.rows());
        if (left_channel >= 0 && right_channel < 0) {
            for (Eigen::Index p = 0; p < n_feat; ++p) {
                bool any_nonzero = false;
                for (Eigen::Index i = 0; i < left.rows(); ++i) {
                    if (left_jac[static_cast<std::size_t>(i)](
                            p, left_channel) != 0.0) {
                        any_nonzero = true;
                        break;
                    }
                }
                if (!any_nonzero) continue;
                const Eigen::MatrixXd part =
                    kernel_->covarianceBlock(phi_left, phi_right, p, -1);
                for (Eigen::Index i = 0; i < left.rows(); ++i) {
                    block.row(i) +=
                        left_jac[static_cast<std::size_t>(i)](p, left_channel) *
                        part.row(i);
                }
            }
            return block;
        }
        if (left_channel < 0 && right_channel >= 0) {
            for (Eigen::Index q = 0; q < n_feat; ++q) {
                bool any_nonzero = false;
                for (Eigen::Index j = 0; j < right.rows(); ++j) {
                    if (right_jac[static_cast<std::size_t>(j)](
                            q, right_channel) != 0.0) {
                        any_nonzero = true;
                        break;
                    }
                }
                if (!any_nonzero) continue;
                const Eigen::MatrixXd part =
                    kernel_->covarianceBlock(phi_left, phi_right, -1, q);
                for (Eigen::Index j = 0; j < right.rows(); ++j) {
                    block.col(j) += right_jac[static_cast<std::size_t>(j)](
                                        q, right_channel) *
                                    part.col(j);
                }
            }
            return block;
        }
        for (Eigen::Index p = 0; p < n_feat; ++p) {
            bool any_left = false;
            for (Eigen::Index i = 0; i < left.rows(); ++i) {
                if (left_jac[static_cast<std::size_t>(i)](p, left_channel) !=
                    0.0) {
                    any_left = true;
                    break;
                }
            }
            if (!any_left) continue;
            for (Eigen::Index q = 0; q < n_feat; ++q) {
                bool any_right = false;
                for (Eigen::Index j = 0; j < right.rows(); ++j) {
                    if (right_jac[static_cast<std::size_t>(j)](
                            q, right_channel) != 0.0) {
                        any_right = true;
                        break;
                    }
                }
                if (!any_right) continue;
                const Eigen::MatrixXd part =
                    kernel_->covarianceBlock(phi_left, phi_right, p, q);
                for (Eigen::Index i = 0; i < left.rows(); ++i) {
                    const double left_weight =
                        left_jac[static_cast<std::size_t>(i)](p, left_channel);
                    if (left_weight == 0.0) continue;
                    for (Eigen::Index j = 0; j < right.rows(); ++j) {
                        block(i, j) += left_weight *
                                       right_jac[static_cast<std::size_t>(j)](
                                           q, right_channel) *
                                       part(i, j);
                    }
                }
            }
        }
        return block;
    }

private:
    [[nodiscard]] Eigen::MatrixXd features(
        const Eigen::MatrixXd& positions, Eigen::Index input_dim,
        std::vector<Eigen::VectorXd>& phi,
        std::vector<Eigen::MatrixXd>& jacobian) const
    {
        phi.resize(static_cast<std::size_t>(positions.rows()));
        jacobian.resize(phi.size());
        Eigen::Index n_feat = -1;
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            feature_(positions.row(row).transpose(),
                     phi[static_cast<std::size_t>(row)],
                     jacobian[static_cast<std::size_t>(row)]);
            const Eigen::VectorXd& value = phi[static_cast<std::size_t>(row)];
            const Eigen::MatrixXd& jac =
                jacobian[static_cast<std::size_t>(row)];
            if (value.size() <= 0 || !value.allFinite() ||
                jac.rows() != value.size() || jac.cols() != input_dim ||
                !jac.allFinite()) {
                throw std::invalid_argument("feature map returned a bad jet");
            }
            if (n_feat < 0) n_feat = value.size();
            if (value.size() != n_feat) {
                throw std::invalid_argument("feature map changed dimension");
            }
        }
        Eigen::MatrixXd encoded(positions.rows(), n_feat);
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            encoded.row(row) = phi[static_cast<std::size_t>(row)].transpose();
        }
        return encoded;
    }

    FeatureMap feature_;
    Eigen::Index exact_dimension_ = -1;
    Eigen::Index min_dimension_ = 1;
    std::shared_ptr<const KernelOperator> kernel_;
};

Eigen::MatrixXd permuteRows(const Eigen::MatrixXd& positions,
                            const std::vector<Eigen::Index>& sigma)
{
    Eigen::MatrixXd out(positions.rows(), positions.cols());
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        for (Eigen::Index i = 0; i < positions.cols(); ++i) {
            out(row, i) = positions(row, sigma[static_cast<std::size_t>(i)]);
        }
    }
    return out;
}

Eigen::Index sourceChannel(const std::vector<Eigen::Index>& sigma,
                           Eigen::Index original)
{
    for (Eigen::Index p = 0; p < static_cast<Eigen::Index>(sigma.size()); ++p) {
        if (sigma[static_cast<std::size_t>(p)] == original) return p;
    }
    throw std::invalid_argument("permutation misses a coordinate");
}

class InvariantKernel final : public KernelOperator {
public:
    InvariantKernel(InvariantGroup group,
                    std::shared_ptr<const KernelOperator> kernel)
        : group_(std::move(group)), kernel_(std::move(kernel))
    {
        if (!kernel_ || group_.order() <= 0) {
            throw std::invalid_argument("invariant kernel needs a group");
        }
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const override
    {
        requirePositions(left, group_.dimension(), group_.dimension(),
                         "invariant left positions");
        requirePositions(right, group_.dimension(), group_.dimension(),
                         "invariant right positions");
        const Eigen::Index n = group_.dimension();
        requireChannelRange(left_channel, right_channel, n, "invariant");
        // Reynolds average k_G(x, y) = |G|^-2 sum_{g,h} k(g x, h y). Each
        // operand is permuted by its own group element, so k_G(g x, y) =
        // k_G(x, y) for every g, and k_G is positive semidefinite whenever k
        // is. The gradient channel c of g x reads channel sigma_g^-1(c) of k.
        const Eigen::Index order = group_.order();
        std::vector<Eigen::MatrixXd> left_images;
        std::vector<Eigen::MatrixXd> right_images;
        left_images.reserve(static_cast<std::size_t>(order));
        right_images.reserve(static_cast<std::size_t>(order));
        for (Eigen::Index g = 0; g < order; ++g) {
            left_images.push_back(permuteRows(left, group_.permutation(g)));
            right_images.push_back(permuteRows(right, group_.permutation(g)));
        }
        Eigen::MatrixXd block =
            Eigen::MatrixXd::Zero(left.rows(), right.rows());
        for (Eigen::Index g = 0; g < order; ++g) {
            const Eigen::Index left_src =
                left_channel < 0
                    ? Eigen::Index{-1}
                    : sourceChannel(group_.permutation(g), left_channel);
            for (Eigen::Index h = 0; h < order; ++h) {
                const Eigen::Index right_src =
                    right_channel < 0
                        ? Eigen::Index{-1}
                        : sourceChannel(group_.permutation(h), right_channel);
                block += kernel_->covarianceBlock(
                    left_images[static_cast<std::size_t>(g)],
                    right_images[static_cast<std::size_t>(h)], left_src,
                    right_src);
            }
        }
        return block / static_cast<double>(order * order);
    }

private:
    InvariantGroup group_;
    std::shared_ptr<const KernelOperator> kernel_;
};

class PeriodKernel final : public KernelOperator {
public:
    PeriodKernel(std::vector<Eigen::VectorXd> shifts,
                 std::shared_ptr<const KernelOperator> kernel)
        : shifts_(std::move(shifts)), kernel_(std::move(kernel))
    {
        if (!kernel_ || shifts_.empty()) {
            throw std::invalid_argument("periodization needs a shift group");
        }
        dimension_ = shifts_.front().size();
        if (dimension_ <= 0) {
            throw std::invalid_argument("period shift dimension is empty");
        }
        for (const auto& shift: shifts_) {
            if (shift.size() != dimension_ || !shift.allFinite()) {
                throw std::invalid_argument("period shifts disagree");
            }
        }
    }

    [[nodiscard]] Eigen::Index dimension() const noexcept
    {
        return dimension_;
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const override
    {
        requirePositions(left, dimension_, dimension_, "period left positions");
        requirePositions(right, dimension_, dimension_,
                         "period right positions");
        // |S|^-1 sum_{s,t in S} k(x + s, y + t) is the inner product of the
        // image sums of the feature map of k, hence symmetric and positive
        // semidefinite for any finite S and any PSD k, stationary or not.
        // The weight keeps the k(x, y) term of a stationary k at one when S
        // contains the zero shift.
        // The pairs (s, t) and (t, s) are added together, so swapping the
        // arguments sums the same terms in the same order and the Gram
        // matrix is exactly as symmetric as the blocks of k.
        const auto images = [this](const Eigen::MatrixXd& points) {
            std::vector<Eigen::MatrixXd> moved(shifts_.size(), points);
            for (std::size_t s = 0; s < shifts_.size(); ++s) {
                moved[s].rowwise() += shifts_[s].transpose();
            }
            return moved;
        };
        const auto left_images = images(left);
        const auto right_images = images(right);
        Eigen::MatrixXd block =
            Eigen::MatrixXd::Zero(left.rows(), right.rows());
        for (std::size_t s = 0; s < shifts_.size(); ++s) {
            block += kernel_->covarianceBlock(left_images[s], right_images[s],
                                              left_channel, right_channel);
            for (std::size_t t = s + 1; t < shifts_.size(); ++t) {
                block += kernel_->covarianceBlock(left_images[s],
                                                  right_images[t],
                                                  left_channel, right_channel) +
                         kernel_->covarianceBlock(left_images[t],
                                                  right_images[s],
                                                  left_channel, right_channel);
            }
        }
        return block / static_cast<double>(shifts_.size());
    }

private:
    std::vector<Eigen::VectorXd> shifts_;
    std::shared_ptr<const KernelOperator> kernel_;
    Eigen::Index dimension_ = 0;
};

KernelExpr requireKernel(const KernelExpr& kernel, const char* name)
{
    if (!kernel) throw std::invalid_argument(std::string(name) + " is empty");
    return kernel;
}

}  // namespace

Ard Ard::isotropic(double length, double variance)
{
    Ard ard;
    ard.length_scales = Eigen::VectorXd::Constant(1, length);
    ard.variance = variance;
    return ard;
}

Ard Ard::anisotropic(Eigen::VectorXd length_scales, double variance)
{
    Ard ard;
    ard.length_scales = std::move(length_scales);
    ard.variance = variance;
    return ard;
}

InvariantGroup::InvariantGroup(
    std::vector<std::vector<Eigen::Index>> permutations)
    : permutations_(std::move(permutations))
{
    if (permutations_.empty()) return;
    dimension_ = static_cast<Eigen::Index>(permutations_.front().size());
    if (dimension_ <= 0) {
        throw std::invalid_argument("permutation dimension is empty");
    }
    for (const auto& sigma: permutations_) {
        if (static_cast<Eigen::Index>(sigma.size()) != dimension_) {
            throw std::invalid_argument("permutations differ in length");
        }
        std::vector<int> seen(static_cast<std::size_t>(dimension_), 0);
        for (Eigen::Index i = 0; i < dimension_; ++i) {
            const Eigen::Index image = sigma[static_cast<std::size_t>(i)];
            if (image < 0 || image >= dimension_ ||
                seen[static_cast<std::size_t>(image)] != 0) {
                throw std::invalid_argument("permutation is not a bijection");
            }
            seen[static_cast<std::size_t>(image)] = 1;
        }
    }
}

InvariantGroup InvariantGroup::swap(Eigen::Index first, Eigen::Index second,
                                    Eigen::Index dimension)
{
    if (dimension <= 1 || first < 0 || second < 0 || first >= dimension ||
        second >= dimension || first == second) {
        throw std::invalid_argument("swap is not a coordinate transposition");
    }
    std::vector<Eigen::Index> identity(static_cast<std::size_t>(dimension));
    for (Eigen::Index i = 0; i < dimension; ++i) {
        identity[static_cast<std::size_t>(i)] = i;
    }
    auto transposed = identity;
    std::swap(transposed[static_cast<std::size_t>(first)],
              transposed[static_cast<std::size_t>(second)]);
    return InvariantGroup({identity, transposed});
}

KernelExpr Kernel::squaredExponential(Ard ard)
{
    auto kernel = std::make_shared<RadialKernel>(false, std::move(ard));
    const Eigen::Index dimension = kernel->dimension();
    return KernelExpr(std::move(kernel), dimension);
}

KernelExpr Kernel::matern52(Ard ard)
{
    auto kernel = std::make_shared<RadialKernel>(true, std::move(ard));
    const Eigen::Index dimension = kernel->dimension();
    return KernelExpr(std::move(kernel), dimension);
}

KernelExpr Kernel::constant(double variance, Eigen::Index dimension)
{
    return KernelExpr(std::make_shared<ConstantKernel>(variance, dimension),
                      dimension);
}

KernelExpr Kernel::linear(Eigen::VectorXd variances, Eigen::VectorXd offset)
{
    auto kernel = std::make_shared<LinearKernel>(
        std::move(variances), std::move(offset), Eigen::Index{-1});
    const Eigen::Index dimension = kernel->dimension();
    return KernelExpr(std::move(kernel), dimension);
}

KernelExpr Kernel::linear(double variance, Eigen::Index dimension)
{
    auto kernel = std::make_shared<LinearKernel>(
        Eigen::VectorXd::Constant(1, variance), Eigen::VectorXd{}, dimension);
    return KernelExpr(std::move(kernel), dimension);
}

KernelExpr Kernel::activeDims(std::vector<Eigen::Index> dims, KernelExpr kernel,
                              Eigen::Index ambient_dimension)
{
    kernel = requireKernel(kernel, "active-dimension kernel");
    if (dims.empty()) {
        throw std::invalid_argument("active dimensions are empty");
    }
    Eigen::Index min_ambient = 0;
    std::set<Eigen::Index> unique_dims;
    for (Eigen::Index dim: dims) {
        if (dim < 0)
            throw std::invalid_argument("active dimension is negative");
        if (!unique_dims.insert(dim).second) {
            throw std::invalid_argument("active dimensions contain duplicates");
        }
        min_ambient = std::max(min_ambient, dim + 1);
    }
    if (ambient_dimension == 0 ||
        (ambient_dimension > 0 && ambient_dimension < min_ambient)) {
        throw std::invalid_argument(
            "ambient dimension is smaller than active dimensions");
    }
    const Eigen::Index n_active = static_cast<Eigen::Index>(dims.size());
    if ((kernel.inputDimension() >= 0 && kernel.inputDimension() != n_active) ||
        kernel.minInputDimension() > n_active) {
        throw std::invalid_argument(
            "active dimensions do not match the inner kernel");
    }
    auto feature = [dims = std::move(dims)](const Eigen::VectorXd& input,
                                            Eigen::VectorXd& value,
                                            Eigen::MatrixXd& jacobian) {
        value.resize(static_cast<Eigen::Index>(dims.size()));
        jacobian = Eigen::MatrixXd::Zero(value.size(), input.size());
        for (Eigen::Index row = 0; row < value.size(); ++row) {
            const Eigen::Index column = dims[static_cast<std::size_t>(row)];
            if (column >= input.size()) {
                throw std::invalid_argument("active dimension is outside");
            }
            value[row] = input[column];
            jacobian(row, column) = 1.0;
        }
    };
    const Eigen::Index exact = ambient_dimension > 0 ? ambient_dimension : -1;
    return KernelExpr(std::make_shared<FeaturePullback>(
                          std::move(feature), exact, min_ambient, kernel.get()),
                      exact, min_ambient);
}

KernelExpr Kernel::speciesActiveDims(const AtomsConfiguration& configuration,
                                     int atomic_number, KernelExpr kernel)
{
    if (atomic_number <= 0) {
        throw std::invalid_argument("atomic number must be positive");
    }
    const priors::PriorPairFrame frame(configuration);
    const Eigen::Index ambient = frame.coordinates();
    if (ambient <= 0) {
        throw std::invalid_argument("configuration has no moving atoms");
    }
    std::vector<Eigen::Index> dims;
    for (std::size_t a = 0; a < frame.moving_numbers.size(); ++a) {
        if (frame.moving_numbers[a] == atomic_number) {
            const Eigen::Index base = static_cast<Eigen::Index>(3 * a);
            dims.push_back(base);
            dims.push_back(base + 1);
            dims.push_back(base + 2);
        }
    }
    if (dims.empty()) {
        throw std::invalid_argument(
            "configuration has no moving atoms of requested species");
    }
    return activeDims(std::move(dims), std::move(kernel), ambient);
}

KernelExpr Kernel::perSpecies(const AtomsConfiguration& configuration,
                              const std::map<int, KernelExpr>& species_kernels)
{
    if (species_kernels.empty()) {
        throw std::invalid_argument("per-species kernel map is empty");
    }
    KernelExpr total;
    for (const auto& [species, expr]: species_kernels) {
        KernelExpr term = speciesActiveDims(configuration, species, expr);
        total = total ? (total + term) : std::move(term);
    }
    return total;
}

KernelExpr Kernel::warp(std::function<void(double, double&, double&)> warp,
                        KernelExpr kernel)
{
    kernel = requireKernel(kernel, "warped kernel");
    if (!warp) throw std::invalid_argument("warp is empty");
    const Eigen::Index exact = kernel.inputDimension();
    const Eigen::Index min_dim = kernel.minInputDimension();
    auto feature = [warp = std::move(warp)](const Eigen::VectorXd& input,
                                            Eigen::VectorXd& value,
                                            Eigen::MatrixXd& jacobian) {
        value.resize(input.size());
        jacobian = Eigen::MatrixXd::Zero(input.size(), input.size());
        for (Eigen::Index i = 0; i < input.size(); ++i) {
            double warped = 0.0;
            double derivative = 0.0;
            warp(input[i], warped, derivative);
            if (!std::isfinite(warped) || !std::isfinite(derivative)) {
                throw std::invalid_argument("warp is not finite");
            }
            value[i] = warped;
            jacobian(i, i) = derivative;
        }
    };
    return KernelExpr(std::make_shared<FeaturePullback>(
                          std::move(feature), exact, min_dim, kernel.get()),
                      exact, min_dim);
}

KernelExpr Kernel::changeOfVariables(
    std::function<void(const Eigen::VectorXd&, Eigen::VectorXd&,
                       Eigen::MatrixXd&)>
        feature,
    Eigen::Index input_dimension, KernelExpr feature_kernel)
{
    feature_kernel = requireKernel(feature_kernel, "feature kernel");
    if (input_dimension <= 0) {
        throw std::invalid_argument("change of variables needs a dimension");
    }
    return KernelExpr(std::make_shared<FeaturePullback>(
                          std::move(feature), input_dimension, input_dimension,
                          feature_kernel.get()),
                      input_dimension);
}

KernelExpr Kernel::inverseDistance(const AtomsConfiguration& configuration,
                                   KernelExpr feature_kernel)
{
    const Eigen::Index moving = configuration.atoms_mov.type.size();
    if (moving <= 1) {
        throw std::invalid_argument(
            "inverse-distance features need two moving atoms");
    }
    auto feature = [configuration](const Eigen::VectorXd& input,
                                   Eigen::VectorXd& value,
                                   Eigen::MatrixXd& jacobian) {
        Coord row(1, input.size());
        row.row(0) = input.transpose();
        EigenMatrix dense;
        InverseDistanceDescriptor::computeWithJacobian(row, configuration,
                                                       value, dense);
        jacobian = dense;
    };
    return changeOfVariables(std::move(feature), 3 * moving,
                             std::move(feature_kernel));
}

KernelExpr Kernel::internalCoordinates(
    std::shared_ptr<const geometry::CoordinateChart> chart,
    KernelExpr feature_kernel)
{
    if (!chart || !chart->valid()) {
        throw std::invalid_argument("internal-coordinate chart is invalid");
    }
    const Eigen::Index dimension = chart->anchor().size();
    auto feature = [chart = std::move(chart)](const Eigen::VectorXd& input,
                                              Eigen::VectorXd& value,
                                              Eigen::MatrixXd& jacobian) {
        value = chart->coordinates(input);
        jacobian = chart->jacobian(input);
    };
    return changeOfVariables(std::move(feature), dimension,
                             std::move(feature_kernel));
}

KernelExpr Kernel::invariant(InvariantGroup group, KernelExpr kernel)
{
    kernel = requireKernel(kernel, "invariant kernel");
    if ((kernel.inputDimension() >= 0 &&
         kernel.inputDimension() != group.dimension()) ||
        kernel.minInputDimension() > group.dimension()) {
        throw std::invalid_argument(
            "invariant group does not match the kernel");
    }
    const Eigen::Index dim = group.dimension();
    return KernelExpr(
        std::make_shared<InvariantKernel>(std::move(group), kernel.get()), dim);
}

KernelExpr Kernel::periodize(std::vector<Eigen::VectorXd> shifts,
                             KernelExpr kernel)
{
    kernel = requireKernel(kernel, "periodized kernel");
    auto period =
        std::make_shared<PeriodKernel>(std::move(shifts), kernel.get());
    const Eigen::Index dimension = period->dimension();
    if ((kernel.inputDimension() >= 0 &&
         kernel.inputDimension() != dimension) ||
        kernel.minInputDimension() > dimension) {
        throw std::invalid_argument("period shifts do not match the kernel");
    }
    return KernelExpr(std::move(period), dimension);
}

Symmetry Kernel::invariant(InvariantGroup group)
{
    Symmetry symmetry;
    symmetry.kind_ = Symmetry::Kind::Invariant;
    symmetry.group_ = std::move(group);
    return symmetry;
}

Symmetry Kernel::periodize(std::vector<Eigen::VectorXd> shifts)
{
    Symmetry symmetry;
    symmetry.kind_ = Symmetry::Kind::Period;
    symmetry.shifts_ = std::move(shifts);
    return symmetry;
}

KernelExpr operator+(const KernelExpr& left, const KernelExpr& right)
{
    if (!left || !right) {
        throw std::invalid_argument("sum kernel is missing a summand");
    }
    const auto dim = combineDimensions(left, right);
    return KernelExpr(std::make_shared<Sum>(
                          std::vector<std::shared_ptr<const KernelOperator>>{
                              left.get(), right.get()}),
                      dim.exact, dim.min_dim);
}

KernelExpr operator*(const KernelExpr& left, const KernelExpr& right)
{
    if (!left || !right) {
        throw std::invalid_argument("product kernel is missing a factor");
    }
    const auto dim = combineDimensions(left, right);
    return KernelExpr(std::make_shared<ProductKernel>(left.get(), right.get()),
                      dim.exact, dim.min_dim);
}

std::shared_ptr<const KernelOperator> scaledKernelOperator(
    double scale, std::shared_ptr<const KernelOperator> kernel)
{
    return std::make_shared<ScaleKernel>(scale, std::move(kernel));
}

KernelExpr operator*(double scale, const KernelExpr& kernel)
{
    if (!kernel) throw std::invalid_argument("scaled kernel is empty");
    return KernelExpr(std::make_shared<ScaleKernel>(scale, kernel.get()),
                      kernel.inputDimension(), kernel.minInputDimension());
}

KernelExpr operator*(const KernelExpr& kernel, double scale)
{
    return scale * kernel;
}

KernelExpr operator*(const KernelExpr& kernel, const Symmetry& symmetry)
{
    if (symmetry.kind_ == Symmetry::Kind::Invariant) {
        return Kernel::invariant(symmetry.group_, kernel);
    }
    return Kernel::periodize(symmetry.shifts_, kernel);
}

KernelExpr operator*(const Symmetry& symmetry, const KernelExpr& kernel)
{
    return kernel * symmetry;
}

KennedyOHagan::KennedyOHagan(double rho, KernelExpr low, KernelExpr delta)
    : rho_(rho), low_(std::move(low)), delta_(std::move(delta))
{
    if (!std::isfinite(rho_) || !low_ || !delta_) {
        throw std::invalid_argument("multi-fidelity prior is incomplete");
    }
    (void)combineDimensions(low_, delta_);
}

Eigen::MatrixXd KennedyOHagan::covarianceBlock(Fidelity left_fidelity,
                                               Fidelity right_fidelity,
                                               const Eigen::MatrixXd& left,
                                               const Eigen::MatrixXd& right,
                                               Eigen::Index left_channel,
                                               Eigen::Index right_channel) const
{
    const Eigen::MatrixXd low =
        low_.get()->covarianceBlock(left, right, left_channel, right_channel);
    const bool left_high = left_fidelity == Fidelity::High;
    const bool right_high = right_fidelity == Fidelity::High;
    if (!left_high && !right_high) return low;
    if (left_high != right_high) return rho_ * low;
    return (rho_ * rho_) * low + delta_.get()->covarianceBlock(
                                     left, right, left_channel, right_channel);
}

Eigen::MatrixXd KennedyOHagan::jointCrossCovariance(
    Fidelity left_fidelity, Fidelity right_fidelity,
    const Eigen::MatrixXd& left, const Eigen::MatrixXd& right) const
{
    const Eigen::MatrixXd low =
        low_.get()->jointEnergyGradientCrossCovariance(left, right);
    const bool left_high = left_fidelity == Fidelity::High;
    const bool right_high = right_fidelity == Fidelity::High;
    if (!left_high && !right_high) return low;
    if (left_high != right_high) return rho_ * low;
    return (rho_ * rho_) * low +
           delta_.get()->jointEnergyGradientCrossCovariance(left, right);
}

}  // namespace gpr
