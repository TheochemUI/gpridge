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

inline double AtomicDimer::getFinalCurvature()
{
    return curvature_final;
}

inline gpr::Coord* AtomicDimer::getFinalOrientation()
{
    return &orient_final;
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

template <typename T>
void AtomicDimer::callGeneralPotentialFromEON(const AtomsConfiguration& atoms_config,
                                              const vector3_reg (&cell_dimensions)[3],
                                              Observation& mid_point,
                                              T& potential)
{
    long N;
    const double* R;
    const int* atomicNrs;
    double* F;
    double* U;
    const double box[9] = {
        cell_dimensions[0].x, cell_dimensions[0].y, cell_dimensions[0].z,
        cell_dimensions[1].x, cell_dimensions[1].y, cell_dimensions[1].z,
        cell_dimensions[2].x, cell_dimensions[2].y, cell_dimensions[2].z};
    
    // FIXME: check if the size is correct!!!
    mid_point.E.resize(mid_point.R.getNi(), 1);
    mid_point.G.resize(mid_point.R.getNi(), mid_point.R.getNj());
    
    // Total number of moving atoms
    N = mid_point.R.getNumPoints();
    
    // Position at middle point
    R = mid_point.R.getInternalVector().data();
    
    // Force at middle point
    F = mid_point.G.getInternalVector().data();
    
    // Energy at middle point
    U = mid_point.E.getInternalVector().data();

    // Atom types
    atomicNrs = reinterpret_cast<const int*>(atoms_config.is_frozen.getInternalVector().data());
    
    // Call for the potential calculations
    potential.force(N, R, atomicNrs, F, U, box);
}
}

#endif /* GPR_ATOMICDIMER_INL_ */
