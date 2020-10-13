/*
 * PriorGaussian.h
 *
 *  Created on: 9 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_PRIORGAUSSIAN_H_
#define GPR_PRIOR_PRIORGAUSSIAN_H_

#include "../../data_types/Field.h"
#include "PriorParameters.h"
#include <string>

namespace gpr {

/**
 * \brief Gaussian prior structure.
 *
 * Creates Gaussian prior structure in which the named parameters have the
 * specified values. Any unspecified parameters are set to default values.
 *
 * Parameters for Gaussian prior [default]
 *  mu       - location [0]
 *  s2       - scale squared (variance) [1]
 *  mu_prior - prior for mu [prior_fixed]
 *  s2_prior - prior for s2 [prior_fixed]
 *
 */
class PriorGaussian : public PriorParameters {
public:
    PriorGaussian() { }
    virtual ~PriorGaussian() { }

//    void pak(const PriorParameters& p, Field<double>& w,
//            Field<double>& s, Field<double>& h);
//
//    void unpak(PriorParameters& p, Field<double>& w);

    double lp(Field<double>& x, PriorGaussian& p);

    void lpg(Field<double>& x, PriorGaussian& p, Field<double>& lpg);

    void recappend(Field<double>& rec, Field<double>& ri, PriorGaussian& p);

};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORGAUSSIAN_H_ */
