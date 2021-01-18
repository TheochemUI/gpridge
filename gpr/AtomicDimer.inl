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

inline gpr::Coord& AtomicDimer::getInitialOrientation()
{
    return orient_init;
}

inline gpr::Coord& AtomicDimer::getMidPointCoordForAllObservationPointsRef()
{
    return all_obs.R;
}

/**
 * \brief Return energies for all observation points.
 */
inline gpr::Field<double>& AtomicDimer::getEnergyForAllObservationPointsRef()
{
    return all_obs.E;
}

/**
 * \brief Return gradients for all observation points.
 */
inline gpr::Coord& AtomicDimer::getGradientForAllObservationPointsRef()
{
    return all_obs.G;
}

/**
 * \brief Get GPR model.
 */
inline gpr::GaussianProcessRegression* AtomicDimer::getGPRModel()
{
    return gpr_model;
}

template <typename FuncName>
void AtomicDimer::callGeneralPotentialFromEON(const AtomsConfiguration& atoms_config,
                                              const vector3_reg& cell_dimensions,
                                              Observation& mid_point,
                                              FuncName potential)
{
    const double box[3] = {cell_dimensions.x, cell_dimensions.y, cell_dimensions.z};
    long N;
    const double* R;
    const int* atomicNrs;
    double* F;
    double* U;
    
    // FIXME: check if the size is correct!!!
    mid_point.E.resize(mid_point.R.getNi(), 1);
    mid_point.G.resize(mid_point.R.getNi(), mid_point.R.getNj());
    
    // Total number of atoms
    N = atom_config.positions.getNi();
    
    // Positions of all atoms
    R = atom_config.positions.getInternalVector().data();
    
    // Force at middle point
    F = mid_point.G.getInternalVector().data();
    
    // Energy at middle point
    U = mid_point.E.getInternalVector().data();

    // Atom types
    atomicNrs = reinterpret_cast<const int*>(atoms_config.is_frozen.getInternalVector().data());
    
    // Call for the potential calculations
    potential(N, R, atomicNrs, F, U, box);
}
}

#endif /* GPR_ATOMICDIMER_INL_ */
