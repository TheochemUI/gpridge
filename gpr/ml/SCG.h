// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * SCG.h
 *
 *  Created on: 20 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ML_SCG_H_
#define GPR_ML_SCG_H_

#include <Eigen/Dense>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"
#include "MapObjective.h"
#include "MapPriorBarrier.h"

/**
 * \namespace fmin
 * @brief Function minimization algorithms
 */
namespace funcmin {

/**
 * @brief Scaled Conjugate Gradient method.
 */
class SCG {
public:
    SCG();
    bool failedOptim;
    /// True when the loop stopped because iter == max_iter, not because
    /// of a numerical failure (lambda limit, non-finite, vanishing
    /// curvature). A warm-start cap uses this as a completed bounded
    /// step rather than a reason to retry the full budget.
    bool exhaustedIterationBudget;
    /// Iterations completed on the last optimize call.
    int completedIterations = 0;
    /// Gradient evaluations of the last optimize call. A finite-difference
    /// curvature probe counts as one of these.
    int gradientEvaluations = 0;
    /// Analytic Hessian-vector products of the last optimize call. The
    /// finite-difference curvature probe does not increment this.
    int hessianVectorEvaluations = 0;
    /// Why the last optimize call stopped: tolerances, gradient, budget,
    /// or numerical.
    const char* stopReason = "unset";
    /// True when the warm start handed to ~optimize~ sat outside the MAP
    /// amplitude barrier of the rows being fitted (the ceiling follows the
    /// signal-variance anchor, so a theta fitted on another row set can
    /// land above it). Every trial step then crosses the barrier and the
    /// fit cannot move; the caller decides whether to re-seed.
    bool warmStartInfeasible;
    /// True when curvature_mode nlml_hessian_vector could not take a
    /// curvature from the exact NLML Hessian-vector product (no product for
    /// this objective, or a product that failed) and the fit continued with
    /// the finite_difference probe.
    bool hessianVectorFallback = false;
    virtual ~SCG();

    /**
     * @brief Optimization function.
     * Incorporates Squared Conjugate Gradient method. See "A Scaled Conjugate
     * Gradient Algorithm for Fast Supervised Learning", MARTIN FODSLETTE
     * MEILLER, 1993, Neural Networks, vol. 6, pp 525-533
     * @param x Training inputs
     * @param x_ind Per-row observation channel indices, aligned with x
     * @param y Training targets
     * @param w Combination of all parameters of covariance functions and
     * likelihood
     * @param func_to_min Function pointer. Should consist of a full name of the
     * function that will be used during the minimization process (e.g.
     * ClassName::FunctionName)
     * @param holder Object of the class that owns the function \e func_to_min
     * @param current_barrier_strength Barrier strength used to configure the
     *                                 parameter-domain prior
     * @param lengthscale_rho0 Per-pairtype descriptor spread (rho0_k), the
     * scale-free anchor for the default lengthscale prior in MapObjective.h.
     * Empty (the default) falls back to the raw-unit Student-t prior.
     * @param objective_config Optional explicit parameter-domain objective
     *                         configuration; nullptr derives it from the
     *                         training data and settings
     */
    template <typename ClassName, typename FuncName>
    void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder,
                  double current_barrier_strength,
                  const Eigen::VectorXd& lengthscale_rho0 = Eigen::VectorXd(),
                  const MapObjectiveConfig* objective_config = nullptr);

    /**
     * @brief Set parameters of the optimization algorithm.
     */
    inline void setAlgorithmSettings(
        const gpr::ScgOptimizationSettings& _settings);

private:
    /**
     * @brief Look for a maximum absolute value in the vector.
     */
    inline double findMaxAbsValue(const Eigen::VectorXd& vec);

    /**
     * @brief Chack is the vector has any NaN coefficients.
     */
    inline bool isNanCoeff(const Eigen::VectorXd& vec);

    /**
     * @brief Check if the vector ha any Inf coefficients.
     */
    inline bool isInfCoeff(const Eigen::VectorXd& vec);

private:
    gpr::ScgOptimizationSettings settings;
};

} /* namespace funcmin */

#include "SCG.inl"

#endif /* GPR_ML_SCG_H_ */
