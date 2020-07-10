/*
 * PriorLogUnif.h
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_PRIORLOGUNIF_H_
#define GPR_PRIOR_PRIORLOGUNIF_H_

#include "../../data_types/Field.h"

namespace gpr {

class PriorLogUnif {
public:
    PriorLogUnif();
    virtual ~PriorLogUnif();

    void prior_unif_pak(const Field<double>& p, Field<double>& w,
            Field<double>& s, Field<double>& h);

    void prior_unif_unpak(Field<double>& p, Field<double>& w);

    Index_t prior_unif_lp(Field<double>& x, Field<double>& p);

    void prior_unif_lpg(Field<double>& x, Field<double>& p, Field<double>& lpg);

    void prior_unif_recappend(Field<double>& rec, Field<double>& ri, Field<double>& p);
};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORLOGUNIF_H_ */
