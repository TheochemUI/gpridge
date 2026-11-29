// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ScalarSurrogate.h
 * @brief Scalar GP with a run-time kernel shape and fitted hyperparameters.
 *
 * ScalarGaussianProcess is a template on its kernel. This class fixes the
 * kernel family to a radial shape of a scaled Euclidean distance with one
 * length scale per axis, so the shape, the hyperparameters and the mean
 * basis are values a caller sets at run time, and the hyperparameters can
 * be fitted by maximizing the log marginal likelihood.
 */

#ifndef GPR_BO_SCALAR_SURROGATE_H_
#define GPR_BO_SCALAR_SURROGATE_H_

#include <Eigen/Dense>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/bo/ScalarGaussianProcess.h"
#include "gpr/bo/ScalarHyperparameterFit.h"
#include "gpr/bo/StationaryKernel.h"

namespace gpr {
namespace bo {

/// @brief Built-in mean bases of ScalarSurrogate.
enum class MeanBasisKind {
    /// Zero mean.
    None,
    /// phi(x) = 1.
    Constant,
    /// phi(x) = (1, x_1, ..., x_d).
    Affine,
};

/// @brief Scalar GP on a parameter vector for a noisy oracle.
class ScalarSurrogate {
public:
    using Kernel = StationaryKernel<ScaledEuclideanDistance, RadialShape>;

    /// @brief A surrogate over dimension axes with unit hyperparameters.
    explicit ScalarSurrogate(Eigen::Index dimension,
                             RadialKind radial = RadialKind::Matern52)
        : dimension_(dimension), radial_(radial)
    {
        if (dimension_ <= 0) {
            throw std::invalid_argument("surrogate dimension must be positive");
        }
        // Validates the tag.
        (void)RadialShape(radial_);
        hyperparameters_.length_scales = Eigen::VectorXd::Ones(dimension_);
        hyperparameters_.signal_variance = 1.0;
        hyperparameters_.noise_variance = 1e-8;
    }

    [[nodiscard]] Eigen::Index dimension() const noexcept
    {
        return dimension_;
    }

    [[nodiscard]] RadialKind radialKind() const noexcept
    {
        return radial_;
    }

    void setRadialKind(RadialKind radial)
    {
        (void)RadialShape(radial);
        radial_ = radial;
        process_.reset();
    }

    /// @brief Mark axes of unordered labels, one flag per axis; empty marks
    /// none. See ScaledEuclideanDistance.
    void setCategorical(std::vector<bool> categorical)
    {
        if (!categorical.empty() &&
            static_cast<Eigen::Index>(categorical.size()) != dimension_) {
            throw std::invalid_argument(
                "categorical flags do not match the length scales");
        }
        categorical_ = std::move(categorical);
        process_.reset();
    }

    [[nodiscard]] const std::vector<bool>& categorical() const noexcept
    {
        return categorical_;
    }

    /// @brief Select a built-in mean basis. The zero mean is the default.
    void setMeanBasis(MeanBasisKind kind)
    {
        switch (kind) {
            case MeanBasisKind::None:
                mean_basis_ = MeanBasis{};
                break;
            case MeanBasisKind::Constant:
                mean_basis_ = [](const Eigen::Ref<const Eigen::VectorXd>&)
                    -> Eigen::VectorXd { return Eigen::VectorXd::Ones(1); };
                break;
            case MeanBasisKind::Affine:
                mean_basis_ = [](const Eigen::Ref<const Eigen::VectorXd>& point)
                    -> Eigen::VectorXd {
                    Eigen::VectorXd values(point.size() + 1);
                    values[0] = 1.0;
                    values.tail(point.size()) = point;
                    return values;
                };
                break;
            default:
                throw std::invalid_argument("mean basis kind is unknown");
        }
        process_.reset();
    }

    /// @brief Set caller-supplied basis functions; empty for the zero mean.
    void setMeanBasis(MeanBasis basis)
    {
        mean_basis_ = std::move(basis);
        process_.reset();
    }

    /**
     * @brief Set the length scales, signal variance and noise variance.
     *
     * One length scale applies to every axis. The noise variance is the
     * shared one; rows observed with their own variances ignore it.
     */
    void setHyperparameters(const ScalarHyperparameters& hyperparameters)
    {
        ScalarHyperparameters stored = hyperparameters;
        if (stored.length_scales.size() == 1 && dimension_ > 1) {
            stored.length_scales = Eigen::VectorXd::Constant(
                dimension_, hyperparameters.length_scales[0]);
        }
        if (stored.length_scales.size() != dimension_) {
            throw std::invalid_argument(
                "length scales do not match the vector");
        }
        for (Eigen::Index dim = 0; dim < dimension_; ++dim) {
            if (!(stored.length_scales[dim] > 0.0) ||
                !std::isfinite(stored.length_scales[dim])) {
                throw std::invalid_argument("length scale must be positive");
            }
        }
        if (!(stored.signal_variance > 0.0) ||
            !std::isfinite(stored.signal_variance)) {
            throw std::invalid_argument("signal variance must be positive");
        }
        if (!(stored.noise_variance >= 0.0) ||
            !std::isfinite(stored.noise_variance)) {
            throw std::invalid_argument("noise variance must be non-negative");
        }
        hyperparameters_ = std::move(stored);
        process_.reset();
    }

    [[nodiscard]] const ScalarHyperparameters& hyperparameters() const noexcept
    {
        return hyperparameters_;
    }

    /// @brief Rows observed with the shared noise variance.
    void setObservations(const Eigen::MatrixXd& x, const Eigen::VectorXd& y)
    {
        setObservations(x, y, Eigen::VectorXd());
    }

    /// @brief Rows observed with one noise variance each. An empty vector
    /// selects the shared noise variance.
    void setObservations(const Eigen::MatrixXd& x, const Eigen::VectorXd& y,
                         const Eigen::VectorXd& noise_variances)
    {
        if (x.rows() == 0 || x.rows() != y.size()) {
            throw std::invalid_argument("observation rows and y differ");
        }
        if (x.cols() != dimension_) {
            throw std::invalid_argument("observation dimension differs");
        }
        if (noise_variances.size() != 0 && noise_variances.size() != y.size()) {
            throw std::invalid_argument(
                "observation noise count differs from observations");
        }
        for (Eigen::Index i = 0; i < noise_variances.size(); ++i) {
            if (!(noise_variances[i] >= 0.0) ||
                !std::isfinite(noise_variances[i])) {
                throw std::invalid_argument(
                    "observation noise variance must be non-negative");
            }
        }
        if (!x.allFinite() || !y.allFinite()) {
            throw std::invalid_argument("observations are not finite");
        }
        x_ = x;
        y_ = y;
        noise_variances_ = noise_variances;
        process_.reset();
    }

    [[nodiscard]] Eigen::Index observationCount() const noexcept
    {
        return x_.rows();
    }

    [[nodiscard]] const Eigen::MatrixXd& inputs() const noexcept
    {
        return x_;
    }

    [[nodiscard]] const Eigen::VectorXd& outputs() const noexcept
    {
        return y_;
    }

    /// @brief True when the rows carry their own noise variances.
    [[nodiscard]] bool hasRowNoise() const noexcept
    {
        return noise_variances_.size() != 0;
    }

    [[nodiscard]] const Eigen::VectorXd& rowNoiseVariances() const noexcept
    {
        return noise_variances_;
    }

    /// @brief Condition on the observations at the stored hyperparameters.
    /// @return False when the covariance does not factor.
    bool fit()
    {
        process_.reset();
        if (x_.rows() == 0) return false;
        ScalarGaussianProcess<Kernel> process(stationaryKernel(
            ScaledEuclideanDistance(hyperparameters_.length_scales,
                                    categorical_),
            RadialShape(radial_, hyperparameters_.signal_variance)));
        process.setMeanBasis(mean_basis_);
        process.setObservations(x_, y_);
        if (hasRowNoise()) {
            process.setObservationNoiseVariances(noise_variances_);
        } else {
            process.setNoiseVariance(hyperparameters_.noise_variance);
        }
        if (!process.fit()) return false;
        process_.emplace(std::move(process));
        return true;
    }

    /**
     * @brief Maximize the log marginal likelihood, then condition.
     *
     * The stored hyperparameters are the first start of
     * fitScalarHyperparameters() and are replaced by its result. Per-row
     * noise variances stay as given; without them the shared noise
     * variance is fitted too.
     *
     * @throws std::runtime_error when no start has a finite likelihood or
     *         the covariance at the optimum does not factor.
     */
    ScalarFitResult optimizeHyperparameters(const ScalarFitConfig& config = {})
    {
        if (x_.rows() == 0) {
            throw std::logic_error("scalar surrogate has no observations");
        }
        const ScalarFitResult result = fitScalarHyperparameters(
            likelihoodData(), hyperparameters_, config);
        ScalarHyperparameters fitted = result.hyperparameters;
        if (hasRowNoise()) {
            fitted.noise_variance = hyperparameters_.noise_variance;
        }
        setHyperparameters(fitted);
        if (!fit()) {
            throw std::runtime_error(
                "scalar surrogate covariance is not definite");
        }
        return result;
    }

    /// @brief The observations in the form the likelihood functions take.
    [[nodiscard]] ScalarLikelihoodData likelihoodData() const
    {
        ScalarLikelihoodData data;
        data.x = x_;
        data.y = y_;
        data.noise_variances = noise_variances_;
        data.radial = radial_;
        data.categorical = categorical_;
        if (mean_basis_) {
            for (Eigen::Index i = 0; i < x_.rows(); ++i) {
                const Eigen::VectorXd point = x_.row(i).transpose();
                const Eigen::VectorXd values = mean_basis_(point);
                if (i == 0) data.basis.resize(x_.rows(), values.size());
                if (values.size() != data.basis.cols() || values.size() == 0) {
                    throw std::invalid_argument("mean basis length differs");
                }
                data.basis.row(i) = values.transpose();
            }
        }
        return data;
    }

    [[nodiscard]] bool fitted() const noexcept
    {
        return process_.has_value();
    }

    /// @brief Latent mean and standard deviation at each query row.
    void predict(const Eigen::Ref<const Eigen::MatrixXd>& queries,
                 Eigen::VectorXd& mean,
                 Eigen::VectorXd& standard_deviation) const
    {
        process().predict(queries, mean, standard_deviation);
    }

    /// @brief Mean and standard deviation of a new run at each query row,
    /// whose noise variance is query_noise_variances (one entry, or one
    /// per row).
    void predictObservation(const Eigen::Ref<const Eigen::MatrixXd>& queries,
                            const Eigen::VectorXd& query_noise_variances,
                            Eigen::VectorXd& mean,
                            Eigen::VectorXd& standard_deviation) const
    {
        process().predictObservation(queries, query_noise_variances, mean,
                                     standard_deviation);
    }

    /// @brief Log marginal likelihood at the last fit.
    [[nodiscard]] double logMarginalLikelihood() const
    {
        return process().logMarginalLikelihood();
    }

    /// @brief The conditioned process.
    /// @throws std::logic_error before a successful fit.
    [[nodiscard]] const ScalarGaussianProcess<Kernel>& process() const
    {
        if (!process_) {
            throw std::logic_error("scalar GP is not fitted");
        }
        return *process_;
    }

private:
    Eigen::Index dimension_;
    RadialKind radial_;
    ScalarHyperparameters hyperparameters_;
    MeanBasis mean_basis_;
    std::vector<bool> categorical_;
    Eigen::MatrixXd x_;
    Eigen::VectorXd y_;
    Eigen::VectorXd noise_variances_;
    std::optional<ScalarGaussianProcess<Kernel>> process_;
};

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_SCALAR_SURROGATE_H_
