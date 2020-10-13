/*
 * PriorT.h
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_PRIORT_H_
#define GPR_PRIOR_PRIORT_H_

#include "../../data_types/Field.h"
#include "PriorParameters.h"
#include <string>


namespace gpr {

/**
 * \brief Student-t prior structure
 *
 * Creates Student's t-distribution prior structure in which the
 * named parameters have the specified values. Any unspecified
 * parameters are set to default values.
 *
 * P = PRIOR_T(P, 'PARAM1', VALUE1, 'PARAM2', VALUE2, ...)
 * modify a prior structure with the named parameters altered
 * with the specified values.
 *
 * The parameterization is as in Gelman, Carlin, Stern, Dunson, Vehtari,
 * and Rubin (2013). Bayesian Data Analysis, third edition.
 *
 * Parameters for Student-t prior [default]
 *   mu       - location [0]
 *   s2       - scale [1]
 *   nu       - degrees of freedom [4]
 *   mu_prior - prior for mu [prior_fixed]
 *   s2_prior - prior for s2 [prior_fixed]
 *   nu_prior - prior for nu [prior_fixed]
 */
class PriorT : public PriorParameters {
public:
    PriorT() : type("t") { }
    virtual ~PriorT() { }

//    void pak(const PriorParameters& p, Field<double>& w,
//            Field<double>& s, Field<double>& h);
//
//    void unpak(PriorParameters& p, Field<double>& w);

    double lp(Field<double>& x, PriorT& p);

    void lpg(Field<double>& x, PriorT& p, Field<double>& lpg);

    void recappend(Field<double>& rec, Field<double>& ri, PriorT& p);

private:
    std::string type;
};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORT_H_ */
