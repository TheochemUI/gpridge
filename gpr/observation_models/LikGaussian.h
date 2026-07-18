// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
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
     * \breif Evaluate the log prior of covariance function parameters.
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

    inline void setPriorParametersGaussian(const PriorBase& prior);

    inline void setPriorParametersSqrtt(const PriorBase& prior);

    inline void setParameters(const Eigen::VectorXd& w);

    /**
     * @brief Combine parameters of the gaussian likelihood into one Eigen
     * vector.
     */
    inline Eigen::VectorXd combineParameters();

private:
    double sigma2;
    bool optimize_sigma2_ = false;
    PriorBase prior_parameters_gaussian;
    PriorBase prior_parameters_sqrtt;
};

} /* namespace gpr */

#include "LikGaussian.inl"

#endif /* GPR_OBSERVATION_MODELS_LIKGAUSSIAN_H_ */
