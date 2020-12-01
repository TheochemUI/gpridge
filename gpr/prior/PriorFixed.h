/*
 * Prior.h
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIORFIXED_H_
#define GPR_PRIORFIXED_H_

#include "../../data_types/Field.h"
#include "PriorParameters.h"

namespace gpr {

/**
 * \brief Fix parameter to its current value. Do no infer it.
 */
class PriorFixed : public PriorParameters {
public:
    PriorFixed() { }
    virtual ~PriorFixed() { }

    /**
     * \brief Returns an empty (cleared) field, which is used instead of a prior
     *        structure and keeps a parameter fixed to its current value.
     *
     * @param p An empty field.
     */
    template <typename T>
    void fixed(T& p)
    {
        // TODO: make sure that structure `p` has method `clear()!
        // TODO: most probably this logic can be removed and the method
        // `clear()`
        //       can be called directly from the structure.
        p.clear();
    }
};

} /* namespace gpr */

#endif /* GPR_PRIORFIXED_H_ */
