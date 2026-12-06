// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * LikGaussian.h
 *
 *  Created on: 22 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_OBSERVATION_MODELS_LIKGAUSSIAN_H_
#define GPR_OBSERVATION_MODELS_LIKGAUSSIAN_H_

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../prior/PriorBase.h"

namespace gpr {

/**
 * @brief Gaussian noise with variance.
 */
class LikGaussian {
public:
    LikGaussian() : sigma2(0.) { }
    virtual ~LikGaussian() { }

    /**
     * \brief Evaluate the log prior of covariance function parameters.
     *
     * This function returns \f[ log(p(th)) \f], where th collects the
     * parameters. This function is needed when there are likelihood parameters.
     */
    double evaluateLogPrior();

    /**
     * @brief Evaluate gradient of the log prior with respect to the parameters.
     *
     * This function takes a Gaussian likelihood and returns
     * \f[ LPG = d log (p(th))/dth \f], where th is the vector of parameters.
     * This function is needed when there are likelihood parameters.
     *
     * @param lpg Result
     */
    void evaluateLogPriorGradient(FieldMatrixd& lpg);

    /**
     * @brief Evaluate training covariance matrix of inputs.
     *
     * @param x Set of coordinates
     * @param C Covariance matrix
     */
    void evaluateTrainingCovarianceMatrix(const Coord& x, FieldMatrixd& C);

    /// Noise on each assembly row, including virtual and robust geometry tags.
    Eigen::VectorXd evaluateTrainingVariance(const Coord& x);

    /**
     * @brief Set sigma2 value.
     */
    inline void setSigma2(const double value);

    /**
     * @brief Get sigma2 value (the per-row noise variance added to
     *        the energy diagonal of the training kernel by
     *        evaluateTrainingCovarianceMatrix).
     */
    [[nodiscard]] inline double getSigma2() const noexcept
    {
        return sigma2;
    }

    /// Include log(sigma2) in the shared optimization vector so SCG
    /// learns the likelihood noise (Empirical Bayes on the joint [E,F]
    /// misfit scale). Off keeps the fixed-sigma2 published behavior.
    inline void setOptimizeSigma2(bool optimize) noexcept
    {
        optimize_sigma2_ = optimize;
    }
    [[nodiscard]] inline bool getOptimizeSigma2() const noexcept
    {
        return optimize_sigma2_;
    }

    /**
     * @brief Register virtual (conditioning-only) geometries whose
     *        covariance rows carry extra heteroscedastic noise.
     *
     * @p extra_sigma2 is the physical derivative-pin variance (eV^2 on an
     * energy row, (eV/A)^2 on a force component). The training diagonal
     * receives that variance divided by the squared output scale from
     * setTrainingOutputVarianceScale. A unit scale, the raw-target fit,
     * leaves the registered number unchanged.
     *
     * evaluateTrainingCovarianceMatrix matches assembly rows against
     * these geometries by bitwise coordinate equality (both sides are
     * pure copies of the same observation rows), so the tag survives
     * row permutation, tiled layouts, and subset assemblies without
     * index bookkeeping. Assemblies that contain none of the
     * geometries (hyperparameter fitting on real rows only) are
     * untouched. An empty matrix clears the tag.
     */
    inline void setVirtualGeometryNoise(const Coord& geometries,
                                        double extra_sigma2)
    {
        virtual_geometries_ = geometries;
        virtual_noise_sigma2_ = extra_sigma2;
        ++geometry_noise_revision_;
    }
    /**
     * @brief Set the squared output scale that converts the physical
     *        virtual pin into training-diagonal units.
     *
     * The likelihood noise is already stored in those units. The virtual
     * pin is not: callers register a physical variance, and a standardized
     * surrogate has divided its targets by this scale. One is the
     * raw-target fit. A non-positive or non-finite scale is ignored.
     */
    inline void setTrainingOutputVarianceScale(double scale_squared)
    {
        if (!std::isfinite(scale_squared) || !(scale_squared > 0.0)) return;
        if (scale_squared == training_output_variance_scale_) return;
        training_output_variance_scale_ = scale_squared;
        ++geometry_noise_revision_;
    }
    [[nodiscard]] inline Eigen::Index virtualGeometryCount() const noexcept
    {
        return virtual_geometries_.rows();
    }
    /**
     * @brief Register per-geometry extra noise for every row of a
     *        geometry (energy and derivatives alike): the robust-row
     *        weights of the Student-t scale mixture, applied as
     *        heteroscedastic Gaussian noise. Rows are matched by bitwise
     *        coordinate equality, as for the virtual tag. An empty matrix
     *        clears the registration.
     */
    inline void setGeometryExtraNoise(const Coord& geometries,
                                      const Eigen::VectorXd& extra_sigma2)
    {
        ++geometry_noise_revision_;
        if (geometries.rows() != extra_sigma2.size()) {
            robust_geometries_.resize(0, 0);
            robust_extra_sigma2_.resize(0);
            return;
        }
        robust_geometries_ = geometries;
        robust_extra_sigma2_ = extra_sigma2;
    }
    [[nodiscard]] inline const Eigen::VectorXd& geometryExtraNoise()
        const noexcept
    {
        return robust_extra_sigma2_;
    }

    /// Revision of the virtual and per-geometry noise registrations.
    [[nodiscard]] std::uint64_t geometryNoiseRevision() const noexcept
    {
        return geometry_noise_revision_;
    }

    inline void setPriorParametersGaussian(const PriorBase& prior);

    inline void setPriorParametersSqrtt(const PriorBase& prior);

    inline void setParameters(const Eigen::VectorXd& w);

    /**
     * @brief Combine parameters of the gaussian likelihood into one Eigen
     * vector.
     */
    inline Eigen::VectorXd combineParameters();

private:
    /// Effectively removes a virtual geometry's energy row from the
    /// posterior: its residual target sits at the raw-energy scale the
    /// constant-offset block absorbs, so only the derivative rows may
    /// constrain (Riihimaki-Vehtari virtual derivative observations).
    static constexpr double kVirtualEnergyRowNoise = 1.0e6;

    double sigma2;
    bool optimize_sigma2_ = false;
    Coord virtual_geometries_;
    double virtual_noise_sigma2_ = 0.0;
    /// y_scale^2. Divides the physical virtual pin onto the training
    /// diagonal. One when the surrogate trains on raw targets.
    double training_output_variance_scale_ = 1.0;
    Coord robust_geometries_;
    Eigen::VectorXd robust_extra_sigma2_;
    std::uint64_t geometry_noise_revision_ = 0;
    PriorBase prior_parameters_gaussian;
    PriorBase prior_parameters_sqrtt;
};

} /* namespace gpr */

#include "LikGaussian.inl"

#endif /* GPR_OBSERVATION_MODELS_LIKGAUSSIAN_H_ */
