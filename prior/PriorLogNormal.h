// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_PRIOR_PRIORLOGNORMAL_H_
#define GPR_PRIOR_PRIORLOGNORMAL_H_

#include <string>

#include "../../data_types/Field.h"
#include "PriorBase.h"

namespace gpr {

/**
 * @brief Log-normal prior.
 *
 * Creates a log-normal prior where the log of the variable is normally
 * distributed with mean mu and variance s2. The variable x must be positive.
 *
 * log p(x) = -0.5*log(2*pi*s2) - log(x) - (log(x) - mu)^2 / (2*s2)
 */
class PriorLogNormal : public PriorBase {
public:
    PriorLogNormal() { }
    virtual ~PriorLogNormal() { }

    double calculateLogPrior(const FieldMatrixd& x) override;

    FieldMatrixd calculateLogPriorGradient(const FieldMatrixd& x) override;
};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORLOGNORMAL_H_ */
