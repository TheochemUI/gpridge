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

namespace gpr {
class PriorParameters {
public:
    PriorParameters()
    {
        clear();
    }

    void clear()
    {
        mu = s2 = nu = 0.;
        //        mu.clear();
        //        s2.clear();
        //        nu.clear();
    }

    double getMu() const
    {
        return mu;
    }

    double getS2() const
    {
        return s2;
    }

    double getNu() const
    {
        return nu;
    }

    void setMu(const double value)
    {
        mu = value;
    }

    void setS2(const double value)
    {
        s2 = value;
    }

    void setNu(const double value)
    {
        nu = value;
    }

    void setParameters(const PriorParameters& other)
    {
        mu = other.getMu();
        s2 = other.getS2();
        nu = other.getNu();
    }

protected:
    double mu;  // location [0]
    double s2;  // scale squared (variance) [1]
    double nu;  // degrees of freedom
    //    gpr::Field<double> mu;       // location [0]
    //    gpr::Field<double> s2;       // scale squared (variance) [1]
    //    gpr::Field<double> nu;       // degrees of freedom
};

}  // namespace gpr

#endif /* GPR_PRIOR_PRIORPARAMETERS_H_ */
