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
#include "PriorParameters.h"
#include <string>

namespace gpr {

class PriorLogUnif {
public:
    PriorLogUnif() : type("Log-Uniform") { }
    virtual ~PriorLogUnif() { }

    void prior_unif_pak(const PriorParameters& p, Field<double>& w,
            Field<double>& s, Field<double>& h);

    void prior_unif_unpak(PriorParameters& p, Field<double>& w);

    double prior_unif_lp(Field<double>& x, PriorParameters& p);

    void prior_unif_lpg(Field<double>& x, PriorParameters& p, Field<double>& lpg);

    void prior_unif_recappend(Field<double>& rec, Field<double>& ri, PriorParameters& p);

private:
    std::string type;
};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORLOGUNIF_H_ */
