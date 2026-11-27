// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_AUXILIARY_INVERSEDISTANCEDESCRIPTOR_H_
#define GPR_AUXILIARY_INVERSEDISTANCEDESCRIPTOR_H_

#include <Eigen/Core>
#include <utility>
#include <vector>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"
#include "../prior/PriorMeanHessian.h"

namespace gpr {

/**
 * @brief Inverse distance descriptor for molecular configurations.
 *
 * Maps Cartesian coordinates to the inverse-distance feature space
 * used by the SexpatCF kernel. The feature vector phi(x) contains
 * 1/r_ij for active atom pairs, in the same ordering as
 * Distance::dist_at(). EMPTY pairtypes (pt == EMPTY, pt < 0, or
 * pt >= n_pt) are omitted.
 *
 * Pair ordering (inactive pairtypes skipped):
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
     * @brief Number of features after omitting EMPTY pairtypes.
     *
     * Equals featurePairtypes().size(). Matches Distance::dist_at,
     * which skips pt == EMPTY, pt < 0, and pt >= n_pt.
     *
     * @param conf_info Atom configuration with moving/frozen counts.
     * @return Feature dimension.
     */
    static int featureDimension(const AtomsConfiguration& conf_info);

    /// Feature dimension for the fixed-reference far-field representation.
    /// A zero radius preserves the inverse-distance descriptor vocabulary.
    static int featureDimension(const AtomsConfiguration& conf_info,
                                double far_radius);

    /**
     * @brief Pairtype index for each feature.
     *
     * Returns vector of length featureDimension, where entry f is the
     * pairtype index for feature f. EMPTY pairtypes are omitted,
     * matching Distance::dist_at. Used for per-pairtype ARD
     * lengthscale lookup in RFF frequency sampling.
     *
     * @param conf_info Atom configuration.
     * @return Vector of pairtype indices.
     */
    static std::vector<int> featurePairtypes(
        const AtomsConfiguration& conf_info);

    static std::vector<int> featurePairtypes(
        const AtomsConfiguration& conf_info, double far_radius);

    /// The (first, second) atom indices of each feature, in feature order,
    /// in the index vocabulary of CutoffPairFeature. Far-field features name
    /// their linear source in place of the second atom.
    static std::vector<std::pair<Eigen::Index, Eigen::Index>> featurePairs(
        const AtomsConfiguration& conf_info, double far_radius);

    /**
     * @brief Compute phi(x) for a single configuration.
     *
     * @param x (1 x 3*N_mov) row vector of moving atom coordinates.
     * @param conf_info Atom types, pairtypes, frozen positions.
     * @param[out] phi (d_feat,) vector of inverse distances.
     */
    static void compute(const Coord& x, const AtomsConfiguration& conf_info,
                        Eigen::VectorXd& phi);

    /// Positive radii use linear frozen-source features in the model's fixed
    /// reference chart, with the same kernel metric as radialPairFeatures.
    static void compute(const Coord& x, const AtomsConfiguration& conf_info,
                        Eigen::VectorXd& phi, double far_radius);

    /**
     * @brief Compute phi(x) and its Jacobian d(phi)/d(x).
     *
     * The Jacobian for feature f from pair (a,b) with distance r_ab:
     *   J(f, 3*a+d) = -(x_a - x_b)[d] / r_ab^3
     *   J(f, 3*b+d) = +(x_a - x_b)[d] / r_ab^3
     * For moving-frozen pairs (a moving, b frozen), only the moving atom
     * column is nonzero.
     *
     * @param x (1 x 3*N_mov) coordinates.
     * @param conf_info Atom configuration.
     * @param[out] phi (d_feat,) features.
     * @param[out] J_phi (d_feat x 3*N_mov) Jacobian.
     */
    static void computeWithJacobian(const Coord& x,
                                    const AtomsConfiguration& conf_info,
                                    Eigen::VectorXd& phi, EigenMatrix& J_phi);

    static void computeWithJacobian(const Coord& x,
                                    const AtomsConfiguration& conf_info,
                                    Eigen::VectorXd& phi, EigenMatrix& J_phi,
                                    double far_radius);

    /// Feature values, directional rates, and pair types in matching order.
    /// Finite cutoffs include only present pairs and contract their Cartesian
    /// gradients directly, without allocating the dense feature Jacobian.
    static void computeDirectionalFeatures(const Coord& x,
                                           const AtomsConfiguration& conf_info,
                                           const Eigen::VectorXd& direction,
                                           Eigen::VectorXd& phi,
                                           Eigen::VectorXd& rates,
                                           std::vector<int>& pairtypes);

    /// Also return full Cartesian gradient norms, which bound feature motion
    /// for every unit direction, including directions tangent to a level set.
    static void computeDirectionalFeatures(const Coord& x,
                                           const AtomsConfiguration& conf_info,
                                           const Eigen::VectorXd& direction,
                                           Eigen::VectorXd& phi,
                                           Eigen::VectorXd& rates,
                                           std::vector<int>& pairtypes,
                                           Eigen::VectorXd* gradient_norms);

    /// Square root of the sum of per-pair variances within each pair type.
    /// Absent cutoff pairs contribute zero on their missing geometry rows.
    /// Returns true when every type has positive finite motion; static types
    /// retain zero in scales, and invalid features clear the output.
    static bool pairtypeMotionScales(const Coord& positions,
                                     const AtomsConfiguration& configuration,
                                     Eigen::VectorXd& scales);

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

    static void computeWithJacobianAndDirectionalHessian(
        const Coord& x, const AtomsConfiguration& conf_info,
        const Eigen::VectorXd& direction, Eigen::VectorXd& phi,
        EigenMatrix& J_phi, EigenMatrix& H_phi_direction, double far_radius);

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
    static void computeDirectionalHessian(const Coord& x,
                                          const AtomsConfiguration& conf_info,
                                          const Eigen::VectorXd& direction,
                                          EigenMatrix& H_phi_direction);

    static void computeDirectionalHessian(const Coord& x,
                                          const AtomsConfiguration& conf_info,
                                          const Eigen::VectorXd& direction,
                                          EigenMatrix& H_phi_direction,
                                          double far_radius);

    /// Weighted 3x3 local pair Hessian block for sparse descriptor curvature
    /// accumulation: sum_f w_f * d^2(phi_f)/dx^2.
    struct WeightedPairCurvatureBlock {
        Eigen::Index first = 0;
        Eigen::Index second = 0;
        bool second_is_moving = false;
        Eigen::Matrix3d block = Eigen::Matrix3d::Zero();
    };

    /// Precompute weighted 3x3 pair-curvature blocks once per geometry so
    /// block HVP and full Hessian assembly run in O(|P| * K) and O(|P|) without
    /// allocating dense (d_feat x 3*N_mov) directional-Hessian matrices.
    [[nodiscard]] static std::vector<WeightedPairCurvatureBlock>
    weightedPairCurvatureBlocks(const Coord& x,
                                const AtomsConfiguration& conf_info,
                                const Eigen::VectorXd& feature_weights,
                                double far_radius = 0.0);

    /// Accumulate sum_p (E_p^T block_p E_p) * directions into out (dof x K).
    static void addWeightedPairCurvatureAction(
        const std::vector<WeightedPairCurvatureBlock>& blocks,
        const Eigen::MatrixXd& directions, Eigen::MatrixXd& out);

    /// Scatter sum_p (E_p^T block_p E_p) directly into symmetric (dof x dof).
    static void addWeightedPairCurvatureMatrix(
        const std::vector<WeightedPairCurvatureBlock>& blocks,
        Eigen::MatrixXd& hessian);

    /**
     * @brief Precompute weighted 3x3 Cartesian pair-Hessian blocks for
     *        sum_f feature_weights(f) * nabla^2_x phi_f(x).
     *
     * Each active radial feature f depends on a single atom pair (a_f, b_f),
     * so its Cartesian Hessian acts only on x_{a_f} - x_{b_f} (or x_{a_f}
     * alone when b_f is frozen) through a symmetric 3x3 block. Precomputing
     * these blocks once per query geometry allows repeated Hessian-vector and
     * Hessian-block contractions in O(d_feat) per column without allocating
     * the dense d_feat x 3*N_mov directional Hessian matrix.
     */
    static void computeWeightedHessianPairs(
        const Coord& x, const AtomsConfiguration& conf_info,
        const Eigen::VectorXd& feature_weights,
        std::vector<priors::PriorHessianPair>& hessian_pairs,
        double far_radius = 0.0);
};

}  // namespace gpr

#endif  // GPR_AUXILIARY_INVERSEDISTANCEDESCRIPTOR_H_
