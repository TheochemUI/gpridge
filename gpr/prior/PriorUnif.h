/*
 * PriorUnif.h
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_PRIORUNIF_H_
#define GPR_PRIOR_PRIORUNIF_H_

#include <string>

#include "../../data_types/Field.h"
#include "PriorParameters.h"

namespace gpr {

/**
 * @brief Uniform prior structure
 *
 * Creates uniform prior structure.
 */
class PriorUnif : public PriorParameters {
public:
    PriorUnif() { }
    virtual ~PriorUnif() { }

    double evaluateLogPrior(const Field<double>& x);

    void evaluateLogPriorGradient(const Field<double>& x, Field<double>& lpg);
};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORUNIF_H_ */
