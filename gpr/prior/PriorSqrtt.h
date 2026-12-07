// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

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
#include "PriorBase.h"

namespace gpr {

/**
 * @brief Student-t prior for the square root of the parameter.
 *
 * Creates for the square root of the parameter Student's
 * t-distribution prior structure in which the named parameters
 * have the specified values. Any unspecified parameters are set
 * to default values.
 */
class PriorSqrtt : public PriorBase {
public:
    PriorSqrtt() { }
    virtual ~PriorSqrtt() { }

    double calculateLogPrior(const FieldMatrixd& x) override;

    FieldMatrixd calculateLogPriorGradient(const FieldMatrixd& x) override;

    /**
     * @brief Derivative of the log-density along w = log(x).
     *
     * Returns d/dw of calculateLogPrior(exp(w)) + w, the natural density
     * plus the change-of-variable Jacobian. The natural gradient divides by
     * x, so multiplying it by x overflows once x is a small subnormal. This
     * form stays finite for every positive finite x.
     */
    double logCoordinateDerivative(double x) const;
};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORSQRTT_H_ */
