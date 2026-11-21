// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_ADDITIVEPAIRKERNEL_H_
#define GPR_ADDITIVEPAIRKERNEL_H_

#include <Eigen/Dense>
#include <vector>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"
#include "../auxiliary/MinImage.h"
#include "../linalg/LocalExecutor.h"
#include "../linalg/MpiContext.h"
#include "KernelOperator.h"

namespace gpr {

/// Sum over pairs of one squared-exponential covariance per pair type on the
/// inverse distance,
///
///   k(x, x') = m sum_t sum_{p in t(x)} sum_{q in t(x')}
///              exp(-(u_p - u'_q)^2 / (2 l_t^2)),   u = 1 / r,
///
/// with the pair types of the Sexpat kernel. The joint exponential over all
/// pair coordinates treats "compress pair p" and "compress pair q" as
/// unrelated directions, so one measured bond compression teaches the
/// posterior nothing about the other bonds of the same type; here every pair
/// of a type shares one scalar process, so a single row moves them all.
class AdditivePairKernel : public KernelOperator {
public:
    /// A pair of the configuration: moving atom `first` with either the
    /// moving atom `second` or, when `second` is negative, the active frozen
    /// atom `frozen`. `type` indexes the length scale.
    struct Pair {
        Eigen::Index first = -1;
        Eigen::Index second = -1;
        Eigen::Index frozen = -1;
        Eigen::Index type = -1;
    };

    /// Inverse distances of every pair and the gradient of each with respect
    /// to the Cartesian coordinates of its first atom; the second atom's
    /// gradient is the negative.
    struct PairFeatures {
        Eigen::VectorXd u;
        Eigen::MatrixXd gradient;  // pairs x 3
    };

    /// One length scale per pair type of the configuration; pairs whose type
    /// has no length scale are inactive.
    AdditivePairKernel(const AtomsConfiguration& configuration,
                       Eigen::VectorXd length_scales,
                       double magnitude_variance);

    [[nodiscard]] static std::vector<Pair> enumeratePairs(
        const AtomsConfiguration& configuration, Eigen::Index length_count);

    [[nodiscard]] double magnitudeVariance() const noexcept
    {
        return magnitude_variance_;
    }
    [[nodiscard]] const Eigen::VectorXd& lengthScales() const noexcept
    {
        return length_scales_;
    }
    [[nodiscard]] const std::vector<Pair>& pairs() const noexcept
    {
        return pairs_;
    }
    [[nodiscard]] Eigen::Index dimensions() const noexcept
    {
        return dof_;
    }

    [[nodiscard]] PairFeatures features(const Eigen::VectorXd& positions) const;
    [[nodiscard]] std::vector<PairFeatures> rowFeatures(
        const Eigen::MatrixXd& positions) const;

    /// Joint [E; gradient] covariance between the rows of two feature sets.
    [[nodiscard]] Eigen::MatrixXd assemble(
        const std::vector<PairFeatures>& left,
        const std::vector<PairFeatures>& right) const;

    /// Joint covariance of one feature set followed by its derivative with
    /// respect to the log length of every listed type, in that order.
    [[nodiscard]] static std::vector<Eigen::MatrixXd>
    jointWithLogLengthDerivatives(
        const std::vector<PairFeatures>& features,
        const std::vector<Pair>& pairs, Eigen::Index dimensions,
        const Eigen::VectorXd& length_scales, double magnitude_variance,
        const std::vector<Eigen::Index>& types,
        const linalg::MpiContext& communication = linalg::MpiContext::local(),
        const linalg::LocalExecutor& execution = linalg::LocalExecutor{});

    /// Frobenius products with the log-amplitude and requested log-length
    /// derivatives, without allocating a covariance matrix per parameter.
    [[nodiscard]] static Eigen::VectorXd contractJointLogLengthDerivatives(
        const std::vector<PairFeatures>& features,
        const std::vector<Pair>& pairs, Eigen::Index dimensions,
        const Eigen::VectorXd& length_scales, double magnitude_variance,
        const std::vector<Eigen::Index>& types, const Eigen::MatrixXd& weight,
        const linalg::MpiContext& communication = linalg::MpiContext::local(),
        const linalg::LocalExecutor& execution = linalg::LocalExecutor{});

    /// The largest inverse Cartesian length induced along a direction:
    /// maximize the magnitude of each pair coordinate's directional
    /// derivative divided by that pair type's fitted length scale.
    [[nodiscard]] double directionalInverseLength(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const;

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override;
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const override;
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const override;
    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override;
    [[nodiscard]] MeanFunction prepareMean(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;
    [[nodiscard]] CrossCovarianceFunction prepareCrossCovariance(
        const Eigen::MatrixXd& training) const override;
    [[nodiscard]] Eigen::VectorXd applyJointCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions,
        const Eigen::VectorXd& weights) const override;
    /// Closed-form Hessian of the fitted pair processes; the training basis
    /// is contracted once and each query evaluates its pair derivatives.
    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;
    [[nodiscard]] bool exactMeanHessian() const noexcept override
    {
        return true;
    }
    [[nodiscard]] bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const override;

private:
    /// Fitted mean coefficients: per training pair its type, inverse
    /// distance, energy weight and the contraction of its gradient with the
    /// row's gradient weights.
    struct MeanBasis {
        std::vector<Eigen::Index> type;
        Eigen::VectorXd u;
        Eigen::VectorXd energy_weight;
        Eigen::VectorXd gradient_weight;
    };
    [[nodiscard]] MeanBasis prepareMeanBasis(
        const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const;
    /// Per pair of a query: the value, first and second derivatives with
    /// respect to u of the fitted scalar process of its type.
    void meanDerivatives(const PairFeatures& query, const MeanBasis& basis,
                         Eigen::VectorXd& value, Eigen::VectorXd& first,
                         Eigen::VectorXd& second) const;
    [[nodiscard]] bool applyMeanHessian(const PairFeatures& query,
                                        const Eigen::VectorXd& first,
                                        const Eigen::VectorXd& second,
                                        const Eigen::VectorXd& direction,
                                        Eigen::VectorXd& action) const;

    std::vector<Pair> pairs_;
    Eigen::VectorXd length_scales_;
    double magnitude_variance_ = 1.0;
    Eigen::Index dof_ = 0;
    Coord frozen_positions_;
    geometry::PairBox box_;
};

}  // namespace gpr

#endif  // GPR_ADDITIVEPAIRKERNEL_H_
