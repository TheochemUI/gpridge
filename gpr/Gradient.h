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
     * \brief Evaluate gradient of covariance function with respect to x.
     */
    void calculateDerivativesX(const Coord& x1, const Coord& x2,
            const ConfInfo& conf_info, const Field<double>& lengthScale,
            const Field<Index_t>& dims,
            std::vector<Field<double> >& derivatives);

    /**
     * \brief Evaluate gradient of covariance function with respect to x for all
     * active pairtypes.
     * The \e first member of \e derivatives will contain a vector of fields for
     * every derivative calculated for \e x (analog of D1). The \e second member
     * of \e derivatives will contain derivatives calculated for active pairtypes.
     * @param derivatives Pair with the result.
     */
    void calculateDerivativesX_vec(const Coord& x1, const Coord& x2,
            const ConfInfo& conf_info, const Field<double>& lengthScale,
            const Field<Index_t>& dims,
            Pair<std::vector<Field<double> > >& derivatives);

    /**
     * \brief Evaluate gradient of covariance function with respect to both input
     * variables x and x2 (in same dimension).
     */
    void calculateDerivativesX1X2(const Coord& x1, const Coord& x2,
            const ConfInfo& conf_info, const Field<double>& lengthScale,
            const Field<Index_t>& dims,
            Triplet<std::vector<Field<double> > >& derivatives);

    /**
     * \brief Evaluate gradient of covariance function with respect to both input
     * variables x and x2 (in different dimensions).
     */
    void calculateDerivativesX1X2DiffDim(const Coord& x1, const Coord& x2,
            const ConfInfo& conf_info, const Field<double>& lengthScale,
            const Field<Index_t>& dims1, const Field<Index_t>& dims2,
            Triplet<std::vector<Field<double> > >& derivatives);

    /**
     * \brief Evaluate gradient of covariance function, of which has been taken
     * partial derivatives with respect to both input variables x and x2 with
     * respect to parameters.
     */
    void calculateDerivativesX1X2DiffDim_vec(const Coord& x1, const Coord& x2,
            const ConfInfo& conf_info, const Field<double>& lengthScale,
            const Field<Index_t>& dims1, const Field<Index_t>& dims2,
            Triplet<std::vector<Field<double> > >& derivatives,
            Triplet<std::vector<Field<double> > >& derivatives_pt);
};

} /* namespace gpr */

#endif /* GPR_GRADIENT_H_ */
