// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * Dimer.h
 *
 *  Created on: 30 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_DIMER_H_
#define GPR_DIMER_H_

#include <Eigen/Dense>
#include <functional>

#include "../../data_types/Coord.h"
#include "../../structures/Structures.h"
#include "../ml/GaussianProcessRegression.h"
#include "../optimization/RgminStep.h"

namespace dimer {

/**
 * @brief Build an orthonormal basis for rigid-body translations and rotations.
 *
 * This function constructs a basis for the 3 translational and 3 rotational
 * degrees of freedom. It then orthonormalizes that basis with classical
 * Gram-Schmidt, dropping any vector whose residual norm is at most 1e-9
 * (linear molecules lose one rotation). Periodic systems use translations
 * only.
 *
 * @param R The current atomic coordinates, used to define the rotational
 * basis.
 * @param rotations Include rotational directions for non-periodic systems.
 * @return Orthonormal rigid-motion directions as columns.
 */
/// Orthonormal Cartesian symmetry directions as contiguous columns.
/// Periodic systems request translations only; linear molecules lose one
/// rotation.
Eigen::MatrixXd rigid_motion_basis(const gpr::Coord& R, bool rotations = true);

/**
 * @brief Project rigid-body motion out of a Cartesian optimization step.
 *
 * @param R Current atomic coordinates defining the rigid-motion basis.
 * @param step The 3N-dimensional optimization step, modified in place.
 * @return L2 norm of the rigid-motion component removed from the step.
 */
double project_out_rot_trans_with_feedback(const gpr::Coord& R,
                                           Eigen::VectorXd& step);

/**
 * @brief Dimer method.
 */
class Dimer {
public:
    using Image1Evaluator = std::function<bool(gpr::Observation&)>;
    using HessianVectorEvaluator =
        std::function<bool(const Eigen::VectorXd&, Eigen::VectorXd&)>;

    enum class RotationStepResult {
        Converged,
        Updated,
        EvaluationFailed,
    };

    /**
     * @brief Default constructor.
     *
     * @param separation Dimer separation
     * @param is_subsystem True when the dimer coordinates are a subset of a
     * larger system. Skips rigid rotation/translation removal, which is not
     * robust on partial coordinates.
     */
    Dimer(double separation, bool is_subsystem = false)
        : dimer_sep(separation), is_subsystem(is_subsystem){};

    virtual ~Dimer() { }

    /**
     * @brief Translate dimer.
     *
     * The dimer is translated one step towards saddle point according to the
     * L-BFGS method.
     *
     * @param R Coordinates of the middle point  of the dimer.
     * @param orient Unit vector along the direction of the dimer.
     * @param F Force at the middle point  of the dimer.
     * @param curv Curvature of energy along the direction of the dimer.
     * @param param_trans Predefined step length for convex regions, maximum
     * step length.
     * @param transinfo Structure with information on previous external
     * iterations.
     * @param R_new Coordinates of the new middle point  of the dimer.
     */
    void translate(const gpr::Coord& R, const gpr::Coord& orient,
                   const gpr::Coord& F, const double curv,
                   const gpr::TransitionParameters& param_trans,
                   gpr::LBFGSInfo& transinfo, gpr::Coord& R_new);

    /// Apply a caller-assembled dimer force through the same L-BFGS
    /// translation.
    void translateWithForce(const gpr::Coord& R, const gpr::Coord& force,
                            const gpr::TransitionParameters& parameters,
                            gpr::LBFGSInfo& history, gpr::Coord& output);

    /**
     * @brief Rotate dimer.
     *
     * The dimer is rotated one step towards its minimum energy orientation
     * according to the modified Newton method on a rotation plane chosen based
     * on the L-BFGS method. The rotation angle is then optimized according to
     * the modified Newton method based on a finite difference estimation of the
     * scalar rotational force along the direction of the rotation.
     *
     * @param R Coordinates of the middle point  of the dimer.
     * @param orient Unit vector along the direction of the dimer.
     * @param G01 Gradient at the middle point and image 1 of the dimer.
     * @param potential Potential and gradient function.
     * @param T_anglerot Convergence threshold for the rotation angle.
     * @param estim_Curv If \e true, an estimate for the curvature along the
     * direction of the dimer after the rotation is calculated.
     * @param all_obs Object of all observed points.
     * @param gpr_model Pointer to the GPR model.
     * @param rotinfo Structure with information on previous external
     * iterations.
     * @param orient_new Unit vector along the direction of the dimer after
     * optimal rotation.
     * @param Curv Estimate for the curvature along the direction of the dimer
     * after the rotation (0 if estim_Curv = 0 or no rotation).
     * @param image1 Observation of the new observed location.
     * @return Converged, Updated, or EvaluationFailed. A failed image
     * evaluation leaves the orientation unchanged.
     */
    RotationStepResult rotate(const gpr::Coord& R, const gpr::Coord& orient,
                              const gpr::Coord& G01, const uint8_t potential,
                              const double T_anglerot, const bool estim_Curv,
                              const gpr::Observation& all_obs,
                              gpr::GaussianProcessRegression* gpr_model,
                              gpr::LBFGSInfo& rotinfo, gpr::Coord& orient_new,
                              double& Curv, gpr::Observation& image1);

    RotationStepResult rotateWithImage1Evaluator(
        const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
        const double T_anglerot, const bool estim_Curv,
        const Image1Evaluator& image1_evaluator, gpr::LBFGSInfo& rotinfo,
        gpr::Coord& orient_new, double& Curv, gpr::Observation& image1);

    /// Minimize the analytic curvature in the seed and Hessian-residual
    /// plane, then query the resulting endpoint on the supplied potential.
    RotationStepResult rotateWithHessian(
        const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
        const bool estim_Curv, const Image1Evaluator& image1_evaluator,
        gpr::Coord& orient_new, double& Curv, gpr::Observation& image1,
        const HessianVectorEvaluator& hessian_evaluator);

#ifdef USE_RGMIN
    /// Rotate through rgmin's dimer plane solve and query the resulting
    /// endpoint. The Hessian action overload uses a fixed linear operator
    /// at R; the image-only overload uses finite dimer differences.
    RotationStepResult rotateWithRgminDimer(
        const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
        const bool estim_Curv, const Image1Evaluator& image1_evaluator,
        gpr::Coord& orient_new, double& Curv, gpr::Observation& image1);
    RotationStepResult rotateWithRgminDimer(
        const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
        const bool estim_Curv, const Image1Evaluator& image1_evaluator,
        gpr::Coord& orient_new, double& Curv, gpr::Observation& image1,
        const HessianVectorEvaluator& hessian_evaluator);
#endif

    /**
     * @brief Calculate rotational force acting on image 1 of the dimer.
     *
     * @param G01 Gradient vectors at the middle point and image 1 of the dimer.
     * @param orient Unit vector along the direction of the dimer.
     * @param F_rot Rotational force acting on image 1 of the dimer.
     */
    void rotateForce(const gpr::Coord& G01, const gpr::Coord& orient,
                     gpr::Coord& F_rot);

    /// UA-Dimer: per-degree-of-freedom force variance from the surrogate.
    /// When set and sized to the configuration, rotateForce removes the axial
    /// component in that Sigma^{-1} metric rather than the Euclidean one
    /// (Yu and Wang, DOI 10.48550/arxiv.2605.24401), so the rotation follows
    /// curvature the model resolves instead of the largest raw force
    /// difference. Unset leaves the classical arithmetic untouched.
    void setForceVariance(const Eigen::VectorXd& variance)
    {
        force_variance_ = variance;
    }
    void clearForceVariance()
    {
        force_variance_.resize(0);
    }
    [[nodiscard]] bool hasForceVariance() const
    {
        return force_variance_.size() > 0 &&
               (force_variance_.array() > 0.0).any();
    }

    /**
     * @brief Calculate translational force acting on image 1 of the dimer.
     *
     * @param F Force at the middle point of the dimer.
     * @param orient Unit vector along the direction of the dimer.
     * @param F_trans Translational force acting on image 1 of the dimer.
     */
    void translateForce(const gpr::Coord& F, const gpr::Coord& orient,
                        gpr::Coord& F_trans);

    /**
     * @brief Calculate a rough estimate of the optimal Rotation angle.
     *
     * @param orient Unit vector along the direction of the dimer (before
     * rotation).
     * @param G01 Gradient at the middle point and image 1 of the dimer (before
     * rotation). Each point occupies one row in the field.
     * @param F_rot_oriented Oriented rotational force acting on image 1 of the
     * dimer.
     * @return Rough estimate of the optimal Rotation angle.
     */
    double estimateRotationalAngle(const gpr::Coord& orient,
                                   const gpr::Coord& G01,
                                   const gpr::Coord& F_rot_oriented);

public:
    /// A fixed periodic cell admits translations but not rigid rotations.
    void setProjectRotations(bool enabled) noexcept
    {
        project_rotations_ = enabled;
    }

    /// Orthonormal columns span the allowed Cartesian rotation directions.
    void setRotationBasis(Eigen::MatrixXd basis)
    {
        rotation_basis_ = std::move(basis);
    }

    /// The observed endpoint supplies the sphere objective's energy origin.
    void setRotationObservation(const gpr::Observation* endpoint) noexcept
    {
        rotation_observation_ = endpoint;
    }

    /// Use rgmin for translation when linked. The owner supplies a session
    /// that outlives each Dimer call so accepted L-BFGS pairs persist.
    void setUseRgminTranslation(bool on) noexcept
    {
        use_rgmin_translation_ = on;
    }

#ifdef USE_RGMIN
    void bindRgminTranslation(gpr::optim::RgminStep* session) noexcept
    {
        rgmin_trans_ = session;
    }
#endif

    [[nodiscard]] bool usesRgminTranslation() const noexcept
    {
        return use_rgmin_translation_;
    }

    /// Use rgmin's measured Rayleigh-Ritz initialization and persistent
    /// sphere L-BFGS refinement. False selects the in-tree Fourier angle.
    void setUseRgminRotation(bool on) noexcept
    {
        use_rgmin_rotation_ = on;
    }

    [[nodiscard]] bool usesRgminRotation() const noexcept
    {
        return use_rgmin_rotation_;
    }

private:
#ifdef USE_RGMIN
    bool use_rgmin_translation_ = true;
#else
    bool use_rgmin_translation_ = false;
#endif
    bool use_rgmin_rotation_ = true;
    Eigen::MatrixXd rotation_basis_;
    const gpr::Observation* rotation_observation_ = nullptr;
#ifdef USE_RGMIN
    gpr::optim::RgminStep* rgmin_trans_ = nullptr;
#endif

    /**
     * @brief Translate dimer for negative curvature.
     *
     * @param orient Unit vector along the direction of the dimer.
     * @param F Force at the middle point of the dimer.
     * @param param_trans Predefined step length for convex regions, maximum
     * step length.
     * @param transinfo Structure with information on previous external
     * iterations.
     * @param R Coordinates of the new middle point of the dimer.
     */
    void translateDimerForNegCurv(const gpr::Coord& orient, const gpr::Coord& F,
                                  const gpr::TransitionParameters& param_trans,
                                  gpr::LBFGSInfo& transinfo, gpr::Coord& R);

    /**
     * @brief Translate dimer for positive curvature.
     *
     * @param orient Unit vector along the direction of the dimer.
     * @param F Force at the middle point of the dimer.
     * @param param_trans Predefined step length for convex regions, maximum
     * step length.
     * @param transinfo Structure with information on previous external
     * iterations.
     * @param R Coordinates of the new middle point of the dimer.
     */
    void translateDimerForPosCurv(const gpr::Coord& orient, const gpr::Coord& F,
                                  const gpr::TransitionParameters& param_trans,
                                  gpr::LBFGSInfo& transinfo, gpr::Coord& R);

    /**
     * @brief Update \e LBFGSInfo structure for rotational force.
     *
     * @param observation Observation of the new observed location.
     * @param orient Previous unit vector along the direction of the dimer.
     * @param orient_new New unit vector along the direction of the dimer.
     * @param F_rot Rotational force acting on image 1 of the dimer.
     * @param rotinfo Updated structure with information on previous external
     * iterations.
     */
    void updateLBFGSInfoStructRot(const gpr::Observation& observation,
                                  const gpr::Coord& orient,
                                  const gpr::Coord& orient_new,
                                  gpr::Coord& F_rot, gpr::LBFGSInfo& rotinfo);

    /**
     * @brief Update \e LBFGSInfo structure for translational force.
     *
     * @param param_trans Predefined step length for convex regions, maximum
     * step length.
     * @param F_trans Translational force acting on image 1 of the dimer.
     * @param r New unit vector along the direction of the dimer.
     * @param transinfo Updated structure with information on previous external
     * iterations.
     */
    void updateLBFGSInfoStructTrans(
        const gpr::TransitionParameters& param_trans, const gpr::Coord& F_trans,
        Eigen::VectorXd& r, gpr::LBFGSInfo& transinfo);

public:
    /**
     * @brief Calculate curvature of the energy along the dimer.
     *
     * Two-point estimate from the gradients at the midpoint and at image 1;
     * also the index-1 witness a force-converged start must pass.
     *
     * @param G01 Gradient at the middle point and image 1 of the dimer.
     * @param orient Unit vector along the direction of the dimer.
     * @return Curvature.
     */
    double calculateCurvature(const gpr::Coord& G01, const gpr::Coord& orient);

    /**
     * @brief Optimize rotation angle with modified Newton method.
     *
     * The rotation angle is optimized according to the modified Newton method
     * based on a finite difference estimation of the scalar rotational force
     * along the direction of the rotation.
     *
     * @param R Coordinates of the middle point of the dimer.
     * @param orient Unit vector along the direction of the dimer (before
     * rotation).
     * @param G01 Gradient at the middle point and image 1 of the dimer (before
     * rotation). Each point occupies one row in the field.
     * @param T_anglerot Convergence threshold for the rotation angle.
     * @param estim_Curv If \e true, an estimate for the curvature along the
     * direction of the dimer after the rotation is calculated
     * @param r New unit vector along the direction of the dimer.
     * @param F_rot Rotational force acting on image 1 of the dimer.
     * @param image1_evaluator Energy/gradient evaluator for the trial image.
     * @param orient_new Unit vector along the direction of the dimer after
     * optimal rotation.
     * @param Curv Estimate for the curvature along the direction of the dimer
     * after the rotation (0 if estim_Curv is false)
     * @param image1 Observation of image 1 of the dimer after a small test
     * rotation
     */
    RotationStepResult optimizeRotationAngle(
        const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
        const double T_anglerot, const bool estim_Curv,
        const Eigen::VectorXd& r, const gpr::Coord& F_rot,
        const Image1Evaluator& image1_evaluator, gpr::Coord& orient_new,
        double& Curv, gpr::Observation& image1);

    /**
     * @brief Calculate potential.
     *
     * @param potential Potential type.
     * @param gpr_model Pointer to the GPR model (or nullptr).
     * @param image1 Observation to populate with the selected potential's
     *               energy and gradient.
     */
    void calculatePotential(const uint8_t potential,
                            gpr::GaussianProcessRegression* gpr_model,
                            gpr::Observation& image1);

    void calculateOrientedRotationalForce(const gpr::Coord& orient,
                                          const Eigen::VectorXd& r,
                                          const gpr::Coord& F_rot,
                                          const gpr::Coord& G01,
                                          gpr::Coord& F_rot_oriented);

    /**
     * @brief Calculate optimal Rotation angle.
     *
     * @param F_rot_omega_est Rotational force measured at the estimated angle.
     * @param orient_rot_omega_est Dimer direction at the estimated angle.
     * @param F_rot_oriented Oriented rotational force acting on image 1 of the
     * dimer.
     * @param omega_est Estimated optimal Rotation angle.
     * @param a1 Output coefficient of the fitted angle equation.
     * @param b1 Output coefficient of the fitted angle equation.
     * @return Optimal Rotation angle.
     */
    double calculateRotationAngle(const gpr::Coord& F_rot_omega_est,
                                  const gpr::Coord& orient_rot_omega_est,
                                  const gpr::Coord& F_rot_oriented,
                                  const double omega_est, double& a1,
                                  double& b1);

    /**
     * @brief Calculate orientation vector of the dimer after the rotation.
     *
     * @param orient Old orientation vector.
     * @param orient_rot Old rotation direction.
     * @param omega Rotation angle.
     * @param orient_new New orientation.
     */
    void calculateOrientationVector(const gpr::Coord& orient,
                                    const gpr::Coord orient_rot,
                                    const double omega, gpr::Coord& orient_new);

    /**
     * @brief Calculate the rotation direction in the end of the rotation.
     *
     * @param orient Old orientation vector.
     * @param orient_rot Old rotation direction.
     * @param omega Rotation angle.
     * @param orient_rot_new New rotation direction.
     */
    void calculateRotationDirection(const gpr::Coord& orient,
                                    const gpr::Coord orient_rot,
                                    const double omega,
                                    gpr::Coord& orient_rot_new);

private:
    /**
     * Dimer separation (distance from the middle point of the dimer to the two
     * images)
     */
    double dimer_sep;
    /// Empty means no surrogate variance: the classical projection.
    Eigen::VectorXd force_variance_;
    /**
     * Flag for deactivating the rotation removal, since it is not robust when
     * applied to parts of a larger system
     * Practically this is just a check for if frozen atoms exist
     */
    bool is_subsystem;
    bool project_rotations_ = true;
};

} /* namespace dimer */

#endif /* GPR_DIMER_H_ */
