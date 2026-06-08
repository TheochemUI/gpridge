// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_INVERSEDISTANCEDESCRIPTOR_H_
#define GPR_AUXILIARY_INVERSEDISTANCEDESCRIPTOR_H_

#include <Eigen/Core>
#include <vector>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"

namespace gpr {

/**
 * @brief Inverse distance descriptor for molecular configurations.
 *
 * Maps Cartesian coordinates to the inverse-distance feature space
 * used by the SexpatCF kernel. The feature vector phi(x) contains
 * 1/r_ij for all atom pairs, in the same ordering as
 * Distance::dist_at().
 *
 * Pair ordering:
 *   1. Moving-moving pairs: j=0..N_mov-2, i=j+1..N_mov-1
 *   2. Moving-frozen pairs: j=0..N_mov-1, i=0..N_fro-1
 *
 * This is a single-configuration descriptor. For pairwise distance
 * matrices between configuration sets, use Distance::dist_at() which
 * has optimized batched evaluation.
 *
 * @see Distance::dist_at() for the kernel distance that operates on
 * these features.
 * @see RFFModel for the primary consumer of these features.
 */
class InverseDistanceDescriptor {
public:
    /**
     * @brief Number of features = n_mov*(n_mov-1)/2 + n_mov*n_fro.
     *
     * @param conf_info Atom configuration with moving/frozen counts.
     * @return Feature dimension.
     */
    static int featureDimension(const AtomsConfiguration& conf_info);

    /**
     * @brief Pairtype index for each feature.
     *
     * Returns vector of length featureDimension, where entry f is the
     * pairtype index for feature f. Used for per-pairtype ARD
     * lengthscale lookup in RFF frequency sampling.
     *
     * @param conf_info Atom configuration.
     * @return Vector of pairtype indices.
     */
    static std::vector<int> featurePairtypes(
        const AtomsConfiguration& conf_info);

    /**
     * @brief Compute phi(x) for a single configuration.
     *
     * @param x (1 x 3*N_mov) row vector of moving atom coordinates.
     * @param conf_info Atom types, pairtypes, frozen positions.
     * @param[out] phi (d_feat,) vector of inverse distances.
     */
    static void compute(const Coord& x,
                        const AtomsConfiguration& conf_info,
                        Eigen::VectorXd& phi);

    /**
     * @brief Compute phi(x) and its Jacobian d(phi)/d(x).
     *
     * The Jacobian for feature f from pair (a,b) with distance r_ab:
     *   J(f, 3*a+d) = +(x_a - x_b)[d] / r_ab^3
     *   J(f, 3*b+d) = -(x_a - x_b)[d] / r_ab^3
     * For moving-frozen pairs, only the moving atom column is nonzero.
     *
     * @param x (1 x 3*N_mov) coordinates.
     * @param conf_info Atom configuration.
     * @param[out] phi (d_feat,) features.
     * @param[out] J_phi (d_feat x 3*N_mov) Jacobian.
     */
    static void computeWithJacobian(const Coord& x,
                                    const AtomsConfiguration& conf_info,
                                    Eigen::VectorXd& phi,
                                    EigenMatrix& J_phi);

    /**
     * @brief Compute phi(x), d(phi)/d(x), and D_direction d(phi)/d(x).
     *
     * H_phi_direction has the same shape as J_phi. Its row f and column c
     * contain the derivative of J_phi(f,c) along the Cartesian direction.
     *
     * @param x (1 x 3*N_mov) coordinates.
     * @param conf_info Atom configuration.
     * @param direction (3*N_mov,) Cartesian direction.
     * @param[out] phi (d_feat,) features.
     * @param[out] J_phi (d_feat x 3*N_mov) Jacobian.
     * @param[out] H_phi_direction (d_feat x 3*N_mov) directional Hessian.
     */
    static void computeWithJacobianAndDirectionalHessian(
        const Coord& x, const AtomsConfiguration& conf_info,
        const Eigen::VectorXd& direction, Eigen::VectorXd& phi,
        EigenMatrix& J_phi, EigenMatrix& H_phi_direction);

    /**
     * @brief Compute phi(x), d(phi)/d(x), and d^2 phi[x](v,v).
     *
     * The final vector is the directional second derivative obtained by
     * contracting the descriptor Hessian with the same Cartesian direction on
     * both sides. For inverse distances this is
     * 3 (r_ab.v_ab)^2/r_ab^5 - |v_ab|^2/r_ab^3.
     *
     * @param x (1 x 3*N_mov) coordinates.
     * @param conf_info Atom configuration.
     * @param direction (3*N_mov,) Cartesian direction.
     * @param[out] phi (d_feat,) features.
     * @param[out] J_phi (d_feat x 3*N_mov) Jacobian.
     * @param[out] H_phi_direction_dot (d_feat,) directional curvature.
     */
    static void computeWithJacobianAndDirectionalSecondDerivative(
        const Coord& x, const AtomsConfiguration& conf_info,
        const Eigen::VectorXd& direction, Eigen::VectorXd& phi,
        EigenMatrix& J_phi, Eigen::VectorXd& H_phi_direction_dot);

    /**
     * @brief Compute D_direction d(phi)/d(x) for a fixed descriptor point.
     *
     * H_phi_direction has the same shape as J_phi from computeWithJacobian.
     * This is the vector-dependent part of a Hessian-vector product when
     * phi(x) and d(phi)/d(x) are already available.
     *
     * @param x (1 x 3*N_mov) coordinates.
     * @param conf_info Atom configuration.
     * @param direction (3*N_mov,) Cartesian direction.
     * @param[out] H_phi_direction (d_feat x 3*N_mov) directional Hessian.
     */
    static void computeDirectionalHessian(
        const Coord& x, const AtomsConfiguration& conf_info,
        const Eigen::VectorXd& direction, EigenMatrix& H_phi_direction);

    /**
     * @brief Compute d^2 phi[x](v,v) for a fixed descriptor point.
     *
     * This is the scalar contraction of computeDirectionalHessian with
     * direction, avoiding the intermediate d_feat x 3*N_mov matrix when only
     * a GP directional curvature is needed.
     *
     * @param x (1 x 3*N_mov) coordinates.
     * @param conf_info Atom configuration.
     * @param direction (3*N_mov,) Cartesian direction.
     * @param[out] H_phi_direction_dot (d_feat,) directional curvature.
     */
    static void computeDirectionalSecondDerivative(
        const Coord& x, const AtomsConfiguration& conf_info,
        const Eigen::VectorXd& direction,
        Eigen::VectorXd& H_phi_direction_dot);
};

}  // namespace gpr

#endif  // GPR_AUXILIARY_INVERSEDISTANCEDESCRIPTOR_H_
