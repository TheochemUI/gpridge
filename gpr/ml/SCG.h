// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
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

#include <limits>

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
    /// True when the run stopped only because it reached max_iter, with a
    /// finite objective that improved on the entry point. Such a result is a
    /// usable truncated step, not a failure: a capped warm-start exists
    /// precisely to spend a few NLML evaluations per outer iteration, and
    /// treating the cap as failure makes the caller discard the work and
    /// refit at full budget every time.
    bool hitIterationCap = false;
    /// Objective at entry and at exit, so a caller can see whether a capped
    /// run made progress.
    double objectiveAtEntry = std::numeric_limits<double>::quiet_NaN();
    double objectiveAtExit = std::numeric_limits<double>::quiet_NaN();
    virtual ~SCG();

    /**
     * @brief Optimization function.
     * Incorporates Squared Conjugate Gradient method. See "A Scaled Conjugate
     * Gradient Algorithm for Fast Supervised Learning", MARTIN FODSLETTE
     * MEILLER, 1993, Neural Networks, vol. 6, pp 525-533
     * @param x Training inputs
     * @param y Training targets
     * @param w Combination of all parameters of covariance functions and
     * likelihood
     * @param func_to_min Function pointer. Should consist of a full name of the
     * function that will be used during the minimization process (e.g.
     * ClassName::FunctionName)
     * @param holder Object of the class that owns the function \e func_to_min
     * @param lengthscale_rho0 Per-pairtype descriptor spread (rho0_k), the
     * scale-free anchor for the default lengthscale prior in MapObjective.h.
     * Empty (the default) falls back to the raw-unit Student-t prior.
     */
    template <typename ClassName, typename FuncName>
    void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder, double,
                  const Eigen::VectorXd& lengthscale_rho0 = Eigen::VectorXd());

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
