/*
 * PriorSqrtt.h
 *
 *  Created on: 9 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_PRIORSQRTT_H_
#define GPR_PRIOR_PRIORSQRTT_H_

#include <string>

#include "../../data_types/Field.h"
#include "PriorParameters.h"

namespace gpr {

/**
 * \brief Student-t prior structure for the square root of the parameter
 *
 * Creates for the square root of the parameter Student's
 * t-distribution prior structure in which the named parameters
 * have the specified values. Any unspecified parameters are set
 * to default values.
 *
 * Parameters for Student-t prior [default]
 *   mu       - location [0]
 *   s2       - scale [1]
 *   nu       - degrees of freedom [4]
 *   mu_prior - prior for mu [prior_fixed]
 *   s2_prior - prior for s2 [prior_fixed]
 *   nu_prior - prior for nu [prior_fixed]
 */
class PriorSqrtt : public PriorParameters {
public:
    PriorSqrtt() { }
    virtual ~PriorSqrtt() { }

    double evaluateLogPrior(const Field<double>& x);

    void evaluateLogPriorGradient(const Field<double>& x, Field<double>& lpg);
};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORSQRTT_H_ */
