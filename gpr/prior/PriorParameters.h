/*
 * PriorParameters.h
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_PRIORPARAMETERS_H_
#define GPR_PRIOR_PRIORPARAMETERS_H_

struct PriorParameters {
    double mu;       // location [0]
    double s2;       // scale squared (variance) [1]
    double mu_prior; // prior for mu [prior_fixed]
    double s2_prior; // prior for s2 [prior_fixed]

    void clear() {
        mu = 0.;
        s2 = 0.;
        mu_prior = 0.;
        s2_prior = 0.;
    }
};



#endif /* GPR_PRIOR_PRIORPARAMETERS_H_ */
