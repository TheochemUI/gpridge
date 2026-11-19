// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_BO_KERNEL_EMBEDDING_H_
#define GPR_BO_KERNEL_EMBEDDING_H_

#include <Eigen/Dense>
#include <memory>

#include "gpr/bo/MaternMixture.h"

namespace gpr::bo {

/// Kernel families with exact kernel means.
///
/// SquaredExponential and the two product Matern kernels are products of
/// one-dimensional factors, so kernel means over product measures factor
/// exactly. The radial Matern kernels are exact in one dimension (where they
/// equal the product kernel). For D >= 2 they are the gamma scale mixture of
/// squared exponentials of MaternMixtureRule: the mixture is the model kernel
/// for the Gram matrix and for every mean, so the posterior is exact for a
/// kernel whose uniform distance from the Matern kernel is certified.
enum class EmbeddingKernel {
    SquaredExponential,
    Matern32Product,
    Matern52Product,
    Matern32Radial,
    Matern52Radial,
};

enum class EmbeddingMeasureKind {
    /// Lebesgue measure on a box; mass is the box volume.
    LebesgueBox,
    /// Lebesgue measure divided by the box volume; mass is one.
    UniformBox,
    /// Normal measure; mass is one.
    Gaussian,
};

struct EmbeddingMeasure {
    EmbeddingMeasureKind kind = EmbeddingMeasureKind::LebesgueBox;
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    Eigen::VectorXd mean;
    Eigen::MatrixXd covariance;

    static EmbeddingMeasure lebesgueBox(Eigen::VectorXd lower,
                                        Eigen::VectorXd upper);
    static EmbeddingMeasure uniformBox(Eigen::VectorXd lower,
                                       Eigen::VectorXd upper);
    /// A positive semidefinite covariance is allowed; a zero variance on an
    /// axis is a point mass there.
    static EmbeddingMeasure gaussian(Eigen::VectorXd mean,
                                     Eigen::MatrixXd covariance);

    [[nodiscard]] int dimension() const;
    [[nodiscard]] bool isBox() const;
    [[nodiscard]] double mass() const;
    /// Integral of the coordinate functions: mass times the mean.
    [[nodiscard]] Eigen::VectorXd firstMoment() const;
    [[nodiscard]] bool covarianceIsDiagonal() const;
};

struct KernelEmbeddingSpec {
    EmbeddingKernel kernel = EmbeddingKernel::SquaredExponential;
    double variance = 1.0;
    Eigen::VectorXd lengthscales;
    /// Uniform kernel-error tolerance of the radial Matern mixture; zero
    /// selects machine epsilon.
    double mixture_abs_tol = 0.0;
};

/// Covariance jet of a stationary kernel between two points.
struct KernelJet {
    /// k(x, y).
    double value = 0.0;
    /// Gradient with respect to x.
    Eigen::VectorXd gradient_x;
    /// Cross Hessian d^2 k / dx dy^T (rows index x, columns index y).
    Eigen::MatrixXd cross_hessian;
};

/// Kernel mean z(x) = int k(x, s) dmu(s) and its gradient in x.
struct MeanJet {
    double value = 0.0;
    Eigen::VectorXd gradient;
};

class KernelEmbedding {
public:
    explicit KernelEmbedding(KernelEmbeddingSpec spec);

    [[nodiscard]] int dimension() const noexcept
    {
        return static_cast<int>(spec_.lengthscales.size());
    }
    [[nodiscard]] const KernelEmbeddingSpec& spec() const noexcept
    {
        return spec_;
    }
    [[nodiscard]] const MaternMixtureRule* mixtureRule() const noexcept
    {
        return mixture_.get();
    }
    /// True when the kernel is the squared-exponential mixture.
    [[nodiscard]] bool usesMixture() const noexcept
    {
        return mixture_ != nullptr;
    }

    [[nodiscard]] double kernel(
        const Eigen::Ref<const Eigen::VectorXd>& x,
        const Eigen::Ref<const Eigen::VectorXd>& y) const;
    /// Gradient and cross Hessian are filled only when requested.
    [[nodiscard]] KernelJet kernelJet(
        const Eigen::Ref<const Eigen::VectorXd>& x,
        const Eigen::Ref<const Eigen::VectorXd>& y, bool with_gradient,
        bool with_cross_hessian) const;

    [[nodiscard]] MeanJet kernelMean(const EmbeddingMeasure& measure,
                                     const Eigen::Ref<const Eigen::VectorXd>& x,
                                     bool with_gradient) const;
    /// int int k dmu dmu.
    [[nodiscard]] double doubleIntegral(const EmbeddingMeasure& measure) const;
    /// int int k dmu_a dmu_b for two boxes, or for two identical measures.
    [[nodiscard]] double crossIntegral(const EmbeddingMeasure& a,
                                       const EmbeddingMeasure& b) const;

private:
    void validateMeasure(const EmbeddingMeasure& measure) const;

    KernelEmbeddingSpec spec_;
    std::shared_ptr<const MaternMixtureRule> mixture_;
};

}  // namespace gpr::bo

#endif  // GPR_BO_KERNEL_EMBEDDING_H_
