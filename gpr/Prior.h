/*
 * Prior.h
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_H_
#define GPR_PRIOR_H_

#include "../data_types/Field.h"

namespace gpr {

class Prior {
public:
    Prior();
    virtual ~Prior();

    void prior_fixed(Field<double>& p);
};

} /* namespace gpr */

#endif /* GPR_PRIOR_H_ */
