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

class PriorParameters {

public:
    void clear() {
//        mu.clear();
//        s2.clear();
//        nu.clear();
    }

    double getMu() const {
        return mu;
    }

    double getS2() const {
        return s2;
    }

    double getNu() const {
        return nu;
    }

private:
    double mu;       // location [0]
    double s2;       // scale squared (variance) [1]
    double nu;       // degrees of freedom
//    gpr::Field<double> mu;       // location [0]
//    gpr::Field<double> s2;       // scale squared (variance) [1]
//    gpr::Field<double> nu;       // degrees of freedom
};



#endif /* GPR_PRIOR_PRIORPARAMETERS_H_ */
