/*
 * Setup.h
 *
 *  Created on: 18 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_SETUP_H_
#define GPR_SETUP_H_

#include <vector>

#include "../backend/Field.h"

namespace gpr {

/**
 * \brief Sets up the problem
 */
class Setup {
public:
    Setup();
    virtual ~Setup();

    void ECuH2(const Field<double>& R, const Field<double>& conf,
            const double box[3], Field<double>& E, Field<double>& G);

    // called from ECuH2.m
    void CuH2(const double box[3], const double x, double &Gi, double &Ei);

    void update_conf(const std::vector<double>& vec,
            const std::vector<double>& conf_old,
            std::vector<double>& conf_new) {
        conf_new = conf_old;
//        conf_new(conf_old(:,4)==0,1:3) = reshape(vec,3,size(vec,2)/3)';
    }

    /**
     * \brief An auxiliary function for the dimer method ('dimer.m').
     * @param G01 Gradient vectors at the middle point and image 1 of the dimer (2 x D)
     * @param orient Unit vector along the direction of the dimer (1 x D)
     * @param dimer_sep Dimer separation (distance from the middle point of the dimer to the two images)
     * @return F_rot Rotational force acting on image 1 of the dimer (1 x D)
     */
    void force_rot(const Field<double>& G01, const Field<double>& orient,
            const double dimer_sep, Field<double>& F_rot);
};

} /* namespace gpr */

#endif /* GPR_SETUP_H_ */
