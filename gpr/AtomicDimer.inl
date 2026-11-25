// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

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

inline double AtomicDimer::calculateCurvature(
    const gpr::Coord& orient, const gpr::Observation& approx_obs,
    const bool use_hssvd_analytic, const double cached_hssvd_curvature)
{
    // Minimum-mode curvature is v^T H_mu v (doi:10.1063/1.480097). The
    // cached value is the Ritz value of the mode just installed from the
    // model's Hessian action and still aligned with the orientation; it is
    // the curvature of that mode for every model, from the operator that
    // selected it. After the orientation leaves the mode, a kernel whose
    // meanCurvature is Exact is contracted. A kernel that does not report
    // Exact uses the posterior-mean Hessian action and says so once. The
    // forward difference of the predicted gradient is not a stand-in.
    if (use_hssvd_analytic && std::isfinite(cached_hssvd_curvature))
        return cached_hssvd_curvature;

    if (use_hssvd_analytic) {
        double analytic_curvature = std::numeric_limits<double>::quiet_NaN();
        if (gpr_model == nullptr || orient.rows() != 1 ||
            approx_obs.R.rows() < 1 || approx_obs.R.cols() != orient.cols() ||
            !orient.allFinite() || !approx_obs.R.row(0).allFinite())
            return analytic_curvature;
        const gpr::Coord midpoint = approx_obs.R.topRows(1);
        const Eigen::VectorXd direction = orient.row(0).transpose();
        if (gpr_model->calculateExactDirectionalCurvature(midpoint, direction,
                                                          analytic_curvature))
            return analytic_curvature;
        const auto hessian = gpr_model->prepareMeanHessian(midpoint);
        Eigen::VectorXd hessian_vector;
        if (!hessian || !hessian(direction, hessian_vector) ||
            hessian_vector.size() != direction.size())
            return std::numeric_limits<double>::quiet_NaN();
        analytic_curvature = direction.dot(hessian_vector);
        if (!std::isfinite(analytic_curvature))
            return std::numeric_limits<double>::quiet_NaN();
        // The relaxation phase asks for this curvature on every inner
        // iteration. The note does not.
        if (!inexact_curvature_logged_) {
            inexact_curvature_logged_ = true;
            log_man << "Dimer curvature is v^T H v of the posterior-mean "
                       "Hessian action. The kernel does not report an exact "
                       "mean curvature.\n";
        }
        return analytic_curvature;
    }

    if (approx_obs.G.rows() < 2 || approx_obs.G.cols() != orient.cols() ||
        !(dimer_sep > 0.0) || !std::isfinite(dimer_sep)) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double curvature = 0.;

    for (gpr::Index_t j = 0; j < approx_obs.G.cols(); ++j) {
        curvature += (approx_obs.G(1, j) - approx_obs.G(0, j)) * orient(0, j);
    }
    curvature /= dimer_sep;

    return curvature;
}

inline Eigen::VectorXd AtomicDimer::getFinalGradientAtMidPoint() const
{
    Eigen::VectorXd gradient(middle_point_final.G.cols());

    for (gpr::Index_t n = 0; n < gradient.rows(); ++n)
        gradient(n) = middle_point_final.G(0, n);

    return gradient;
}

inline Eigen::VectorXd AtomicDimer::getFinalForceAtMidPoint() const
{
    return getFinalGradientAtMidPoint();
}

inline double AtomicDimer::getFinalForceNormForConvergence() const
{
    return forceNormForConvergence(middle_point_final);
}

inline Eigen::VectorXd AtomicDimer::getFinalCoordOfMidPoint() const
{
    Eigen::VectorXd coord(middle_point_final.R.cols());

    for (gpr::Index_t n = 0; n < coord.rows(); ++n)
        coord(n) = middle_point_final.R(0, n);

    return coord;
}

inline gpr::Index_t AtomicDimer::getTotalForceCalls() const
{
    return num_of_gen_potential_calls;
}

inline gpr::Index_t AtomicDimer::getTotalGPRForceCalls() const
{
    if (gpr_model != nullptr) {
        return gpr_model->getNumberOfPotentialCalls();
    }
    return 0;
}

inline gpr::Index_t AtomicDimer::getIterations() const
{
    return totalIterations;
}

inline double AtomicDimer::getFinalEnergy() const
{
    return middle_point_final.E(0, 0);
}

inline double AtomicDimer::getFinalCurvature() const
{
    return curvature_final;
}

inline bool AtomicDimer::getConverged() const
{
    return final_converged_;
}

inline const gpr::Coord& AtomicDimer::getFinalOrientation() const
{
    return orient_final;
}

inline gpr::Coord& AtomicDimer::getMidPointCoordForAllObservationPointsRef()
{
    markObservedDataChanged();
    return all_obs.R;
}

/**
 * @brief Return energies for all observation points.
 */
inline gpr::FieldMatrixd& AtomicDimer::getEnergyForAllObservationPointsRef()
{
    markObservedDataChanged();
    return all_obs.E;
}

/**
 * @brief Return gradients for all observation points.
 */
inline gpr::Coord& AtomicDimer::getGradientForAllObservationPointsRef()
{
    markObservedDataChanged();
    return all_obs.G;
}

/**
 * @brief Get GPR model.
 */
inline gpr::GaussianProcessRegression* AtomicDimer::getGPRModel()
{
    return gpr_model;
}

inline void AtomicDimer::setAtomsConfiguration(
    const gpr::AtomsConfiguration& _atoms_config)
{
    atoms_config = _atoms_config;
}

inline void AtomicDimer::assignFinalResults(
    const gpr::Observation& middle_point,
    const std::pair<double, gpr::Coord>& eigen_data)
{
    middle_point_final.R = middle_point.R;
    middle_point_final.E = middle_point.E;
    middle_point_final.G = middle_point.G;
    curvature_final = eigen_data.first;
    latest_mode_curvature_ = eigen_data.first;
    orient_final = eigen_data.second;
}

} /* namespace atmd */

#endif /* GPR_ATOMICDIMER_INL_ */
