/*
 * Gradient.h
 *
 *  Created on: 20 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_GRADIENT_H_
#define GPR_GRADIENT_H_

#include <vector>
#include "../structures/Structures.h"
#include "../backend/Vector.h"
#include "../backend/Matrix.h"
#include "../data_types/Field.h"
#include "../data_types/Coord.h"

namespace gpr {

class Gradient {
public:
    Gradient() { }
    virtual ~Gradient() { }

    /**
     * \brief Evaluate gradient of covariance function.
     */
    void calculateDerivatives(const Coord& x1, const Coord& x2,
            const ConfInfo& conf_info, const Field<double>& lengthscale,
            const Field<Index_t>& dims,
            std::vector<Field<double> >& derivatives);

    /**
     * \brief Evaluate gradient of covariance function for all active pairtypes.
     */
    void calculateDerivatives_vec(const Coord& x1, const Coord& x2,
            const ConfInfo& conf_info, const Field<double>& lengthscale,
            const Field<Index_t>& dims,
            std::vector<Field<double> >& derivatives,
            std::vector<Field<double> >& derivatives_pt);
};

} /* namespace gpr */

#endif /* GPR_GRADIENT_H_ */
