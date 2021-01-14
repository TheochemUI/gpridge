/*
 * AtomicDimer.inl
 *
 *  Created on: 18 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ATOMICDIMER_INL_
#define GPR_ATOMICDIMER_INL_

namespace atmd {

inline Eigen::VectorXd AtomicDimer::getFinalForceAtMidPoint()
{
    Eigen::VectorXd force(middle_point_final.G.getNj());
    
    for(Index_t n = 0; n < force.rows(); ++n)
        force(n) = middle_point_final.G(0, n);
    
    return force;
}

inline Eigen::VectorXd AtomicDimer::getFinalCoordOfMidPoint()
{
    Eigen::VectorXd coord(middle_point_final.R.getNj());
    
    for(Index_t n = 0; n < coord.rows(); ++n)
        coord(n) = middle_point_final.R(0, n);
    
    return coord;
}

inline double AtomicDimer::getFinalEnergy()
{
    return middle_point_final.E(0, 0);
}

}

#endif /* GPR_ATOMICDIMER_INL_ */
