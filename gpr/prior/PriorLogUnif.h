/*
 * PriorLogUnif.h
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_PRIORLOGUNIF_H_
#define GPR_PRIOR_PRIORLOGUNIF_H_

#include <string>

#include "../../data_types/Field.h"
#include "PriorParameters.h"

namespace gpr {

/**
 * \brief Uniform prior structure for the logarithm of the parameter
 *
 * Creates uniform prior structure for the logarithm of the parameter.
 */
class PriorLogUnif : public PriorParameters {
public:
    PriorLogUnif() { }
    virtual ~PriorLogUnif() { }

    double evaluateLogPrior(const Field<double>& x);

    void evaluateLogPriorGradient(const Field<double>& x, Field<double>& lpg);
};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORLOGUNIF_H_ */
