/*
 * PriorSqrtt.h
 *
 *  Created on: 9 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_PRIORSQRTT_H_
#define GPR_PRIOR_PRIORSQRTT_H_

#include "../../data_types/Field.h"
#include "PriorParameters.h"
#include <string>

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

//    void pak(const PriorParameters& p, Field<double>& w,
//            Field<double>& s, Field<double>& h);
//
//    void unpak(PriorParameters& p, Field<double>& w);

    double lp(Field<double>& x, PriorSqrtt& p);

    void lpg(Field<double>& x, PriorSqrtt& p, Field<double>& lpg);

    void recappend(Field<double>& rec, Field<double>& ri, PriorSqrtt& p);

};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORSQRTT_H_ */
