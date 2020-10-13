/*
 * PriorUnif.h
 *
 *  Created on: 10 Jul 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_PRIOR_PRIORUNIF_H_
#define GPR_PRIOR_PRIORUNIF_H_

#include "../../data_types/Field.h"
#include "PriorParameters.h"
#include <string>

namespace gpr {

/**
 * \brief Uniform prior structure
 *
 * Creates uniform prior structure.
 */
class PriorUnif : public PriorParameters {
public:
    PriorUnif() : type("Uniform") { }
    virtual ~PriorUnif() { }

//    void pak(const PriorParameters& p, Field<double>& w,
//            Field<double>& s, Field<double>& h);
//
//    void unpak(PriorParameters& p, Field<double>& w);

    double lp(Field<double>& x, PriorUnif& p);

    void lpg(Field<double>& x, PriorUnif& p, Field<double>& lpg);

    void recappend(Field<double>& rec, Field<double>& ri, PriorUnif& p);

private:
    std::string type;
};

} /* namespace gpr */

#endif /* GPR_PRIOR_PRIORUNIF_H_ */
