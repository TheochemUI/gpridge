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
#include "../prior/PriorParameters.h"

namespace gpr {

/**
 * \brief Gaussian noise with variance.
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
     *
     * @param prior_parameters_gaussian
     * @param prior_parameters_sqrtt
     * @param lp
     */
    void lp(double& lp);

    /**
     * \brief Evaluate gradient of the log prior with respect to the parameters.
     *
     * This function takes a Gaussian likelihood and returns
     * \f[ LPG = d log (p(th))/dth \f], where th is the vector of parameters.
     * This function is needed when there are likelihood parameters.
     *
     * @param prior_parameters_gaussian
     * @param prior_parameters_sqrtt
     * @param lpg
     */
    void lpg(Field<double>& lpg);

    /**
     * \brief Evaluate training covariance matrix of inputs.
     *
     * @param x
     * @param C
     */
    void trcov(Coord& x, Field<double>& C);

    /**
     * \brief Set sigma2 value.
     * @param value
     */
    void setSigma2(const double value)
    {
        sigma2 = value;
    }

    void setPriorParametersGaussian(const PriorParameters& prior)
    {
        prior_parameters_gaussian.setParameters(prior);
    }

    void setPriorParametersSqrtt(const PriorParameters& prior)
    {
        prior_parameters_sqrtt.setParameters(prior);
    }

    inline void setParameters(const Eigen::VectorXd& w)
    {
        // FIXME: this function does nothing in MATLAB code (see
        // lik_gaussian_unpak)
        //        sigma2 = std::exp(w(0));
    }
    
    /**
     * \brief Combine parameters of the gaussian likelyhood into one Eigen vector.
     */
    inline Eigen::VectorXd combineParameters() {
        Eigen::VectorXd res;
        return res;
    }

private:
    double sigma2;
    PriorParameters prior_parameters_gaussian;
    PriorParameters prior_parameters_sqrtt;
};

} /* namespace gpr */

#endif /* GPR_OBSERVATION_MODELS_LIKGAUSSIAN_H_ */
