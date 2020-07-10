/*
 * PriorParameters.h
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_PRIORPARAMETERS_H_
#define GPR_PRIOR_PRIORPARAMETERS_H_

#include "../../data_types/Field.h"

struct PriorParameters {
    gpr::Field<double> mu;       // location [0]
    gpr::Field<double> s2;       // scale squared (variance) [1]
    gpr::Field<double> nu;       // degrees of freedom
    gpr::Field<double> mu_prior; // prior for mu [prior_fixed]
    gpr::Field<double> s2_prior; // prior for s2 [prior_fixed]
    gpr::Field<double> nu_prior; // prior for nu [prior_fixed]

    void clear() {
        mu.clear();
        s2.clear();
        nu.clear();
        mu_prior.clear();
        s2_prior.clear();
        nu_prior.clear();
    }
};



#endif /* GPR_PRIOR_PRIORPARAMETERS_H_ */
