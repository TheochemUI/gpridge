/*
 * Prior.h
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIORFIXED_H_
#define GPR_PRIORFIXED_H_

#include "../data_types/Field.h"

namespace gpr {

class PriorFixed {
public:
    PriorFixed();
    virtual ~PriorFixed();

    /**
     * \brief Fix parameter to its current value. Do no infer it.
     *
     * Method returns an empty (cleared) field, which is used instead of a prior
     * structure and keeps a parameter fixed to its current value.
     *
     * @param p An empty field.
     */
    // FIXME: actually, `p` is a structure of function pointers...
    void prior_fixed(Field<double>& p);
};

} /* namespace gpr */

#endif /* GPR_PRIORFIXED_H_ */
