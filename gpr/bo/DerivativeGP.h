// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_BO_DERIVATIVE_GP_H_
#define GPR_BO_DERIVATIVE_GP_H_

#include <Eigen/Dense>
#include <vector>

#include "gpr/bo/KernelEmbedding.h"

namespace gpr::bo {

/// Parametric mean functions with a flat prior on their coefficients
/// (Bayes-Sard, also called universal kriging).
enum class DerivativeBasis {
    None,
    /// h(x) = 1.
    Constant,
    /// h(x) = (1, x_1, ..., x_D).
    Affine,
};

/// One term c * L f(x) of a linear functional. An empty direction is the point
/// evaluation f(x); otherwise L f(x) = direction . grad f(x).
struct FunctionalTerm {
    Eigen::VectorXd point;
    Eigen::VectorXd direction;
    double coefficient = 1.0;
};

using LinearFunctional = std::vector<FunctionalTerm>;

/// One datum: a value or a directional derivative of f, with a noise variance.
struct DerivativeObservation {
    Eigen::VectorXd point;
    Eigen::VectorXd direction;
    double value = 0.0;
    double noise_variance = 0.0;
};

/// Prior covariance of a functional with every datum, and the values of the
/// basis functionals. Both are needed to condition a functional on the data.
struct FunctionalVectors {
    Eigen::VectorXd covariance;
    Eigen::VectorXd basis;
};

struct FunctionalPosterior {
    double mean = 0.0;
    double variance = 0.0;
    double prior_variance = 0.0;
    /// c^T G^-1 c.
    double explained_variance = 0.0;
    /// Variance from the unknown basis coefficients.
    double basis_variance = 0.0;
    /// The posterior mean is weights . data.
    Eigen::VectorXd weights;
};

struct DerivativeGPConfig {
    /// Largest condition number of the equilibrated Gram matrix. The nugget
    /// that enforces it is the smallest one that does. Zero selects
    /// (n eps)^(-2/3), the value used by BayesianQuadratureModel.
    double kappa_max = 0.0;
};

struct DerivativeGPFitConfig {
    /// Lengthscale search interval is [smallest nonzero spacing of the data,
    /// range_factor * data diameter]. The data cannot resolve scales below the
    /// spacing, and a lengthscale far beyond the diameter is a polynomial
    /// fit. Zero selects 8.
    double lengthscale_range_factor = 0.0;
    /// Signal variance search interval is [mean square / f, mean square * f]
    /// for f = variance_range_factor. Zero selects 1e4.
    double variance_range_factor = 0.0;
    /// Golden-section tolerance on log hyperparameters. Zero selects the
    /// square root of machine epsilon, the limit of a one-sided minimum
    /// location from function values.
    double log_tolerance = 0.0;
    /// Coordinate sweeps stop when one sweep raises the log marginal
    /// likelihood by less than this. Zero selects 1e-6.
    double sweep_tolerance = 0.0;
    int max_sweeps = 12;
    bool fit_variance = true;
    bool fit_lengthscales = true;
    /// One shared lengthscale instead of one per axis.
    bool isotropic = false;
};

/// Gaussian process on f with value and directional-derivative data. Every
/// quantity is a linear functional of f, so inference reduces to prior
/// covariances between functionals. Derivative covariances are exact kernel
/// derivatives (KernelEmbedding::kernelJet).
class DerivativeGP {
public:
    DerivativeGP(KernelEmbedding embedding, DerivativeBasis basis,
                 DerivativeGPConfig config = {});

    void setObservations(std::vector<DerivativeObservation> observations);

    [[nodiscard]] const KernelEmbedding& embedding() const noexcept
    {
        return embedding_;
    }
    [[nodiscard]] DerivativeBasis basis() const noexcept
    {
        return basis_;
    }
    [[nodiscard]] Eigen::Index size() const noexcept
    {
        return static_cast<Eigen::Index>(observations_.size());
    }
    [[nodiscard]] const std::vector<DerivativeObservation>& observations()
        const noexcept
    {
        return observations_;
    }
    /// Nugget added to the equilibrated Gram matrix (unit diagonal scale).
    [[nodiscard]] double nugget() const noexcept
    {
        return nugget_;
    }
    [[nodiscard]] double conditionNumber() const noexcept
    {
        return condition_;
    }
    [[nodiscard]] Eigen::Index basisSize() const noexcept
    {
        return basis_columns_.size();
    }

    /// Prior covariance of two functionals.
    [[nodiscard]] double covariance(const LinearFunctional& a,
                                    const LinearFunctional& b) const;
    /// Covariance with each datum and the basis values.
    [[nodiscard]] FunctionalVectors vectors(const LinearFunctional& f) const;
    /// Basis values of a functional, for a functional built from kernel means.
    [[nodiscard]] Eigen::VectorXd basisValues(const LinearFunctional& f) const;

    /// Posterior of a functional with the given prior variance.
    [[nodiscard]] FunctionalPosterior infer(const FunctionalVectors& f,
                                            double prior_variance) const;
    /// Posterior covariance of two functionals; prior_covariance is their
    /// prior covariance.
    [[nodiscard]] double posteriorCovariance(const FunctionalVectors& a,
                                             const FunctionalVectors& b,
                                             double prior_covariance) const;
    /// Posterior of a functional given as terms.
    [[nodiscard]] FunctionalPosterior infer(const LinearFunctional& f) const;

    /// Restricted log marginal likelihood: the flat prior on the basis
    /// coefficients is integrated out.
    [[nodiscard]] double logMarginalLikelihood() const;
    /// Leave-one-out residuals y_i - mu_{-i} and variances through the
    /// augmented inverse (Dubrule).
    struct LeaveOneOut {
        Eigen::VectorXd residual;
        Eigen::VectorXd variance;
    };
    [[nodiscard]] LeaveOneOut leaveOneOut() const;

    /// Gram matrix with the noise on the diagonal, before the nugget.
    [[nodiscard]] const Eigen::MatrixXd& gram() const noexcept
    {
        return gram_;
    }

    /// Prior covariance between two single terms (the building block of every
    /// other covariance).
    [[nodiscard]] double termCovariance(const FunctionalTerm& a,
                                        const FunctionalTerm& b) const;

private:
    [[nodiscard]] Eigen::VectorXd solveGram(const Eigen::VectorXd& v) const;
    [[nodiscard]] Eigen::MatrixXd solveGram(const Eigen::MatrixXd& m) const;
    void factor();

    KernelEmbedding embedding_;
    DerivativeBasis basis_;
    DerivativeGPConfig config_;
    std::vector<DerivativeObservation> observations_;
    Eigen::VectorXd values_;
    Eigen::MatrixXd gram_;
    Eigen::VectorXd scale_;
    Eigen::MatrixXd factor_;
    Eigen::MatrixXd basis_data_;
    Eigen::VectorXi basis_columns_;
    Eigen::MatrixXd solved_basis_;
    Eigen::MatrixXd basis_precision_;
    Eigen::MatrixXd basis_precision_factor_;
    Eigen::VectorXd precision_values_;
    Eigen::VectorXd basis_coefficients_;
    double nugget_ = 0.0;
    double condition_ = 1.0;
};

/// Maximises the restricted log marginal likelihood over the signal variance
/// and lengthscales by coordinate-wise golden-section search on the log
/// hyperparameters. The kernel family and the noise variances stay fixed.
/// Returns the fitted spec.
[[nodiscard]] KernelEmbeddingSpec fitDerivativeGP(
    const KernelEmbeddingSpec& initial, DerivativeBasis basis,
    const std::vector<DerivativeObservation>& observations,
    const DerivativeGPFitConfig& fit = {}, DerivativeGPConfig config = {});

}  // namespace gpr::bo

#endif  // GPR_BO_DERIVATIVE_GP_H_
