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

/**
 * \brief Uniform prior structure for the logarithm of the parameter
 *
 * Creates uniform prior structure for the logarithm of the parameter.
 */
class PriorLogUnif : public PriorParameters {
public:
    PriorLogUnif() : type("Log-Uniform") { }
    virtual ~PriorLogUnif() { }

//    void pak(const PriorParameters& p, Field<double>& w,
//            Field<double>& s, Field<double>& h);
//
//    void unpak(PriorParameters& p, Field<double>& w);

    double lp(Field<double>& x, PriorLogUnif& p);

    void lpg(Field<double>& x, PriorLogUnif& p, Field<double>& lpg);

    void recappend(Field<double>& rec, Field<double>& ri, PriorLogUnif& p);

private:
    std::string type;
};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORLOGUNIF_H_ */
