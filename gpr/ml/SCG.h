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
#include "../../data_types/Coord.h"
#include "../../structures/Structures.h"

/**
 * \namespace fmin
 * \brief Function minimization algorithms
 */
namespace funcmin {

/**
 * \brief Scaled cConjugate Gradient optimization.
 */
class SCG {
public:
    SCG();
    virtual ~SCG();

    /**
     * \brief Optimization function.
     * Incorporates Squared Conjugate Gradient method.
     * @param x Training inputs
     * @param y Training targets
     * @param w Local minimizer of the function \e func_to_min
     * @param func_to_min Function pointer. Should consist of a full name of the
     * function that will be used during the minimization process (e.g.
     * ClassName::FunctionName)
     * @param holder Object of the class that owns the function \e func_to_min
     */
    template <typename ClassName, typename FuncName>
    void optimize(const Eigen::MatrixXd& x, const Eigen::VectorXd& y,
                  Eigen::VectorXd& w, FuncName func_to_min, ClassName& holder);

    inline void setAlgorithmSettings(
        const OptimizationAlgorithmSettings& _settings)
    {
        settings = _settings;
    }
    //    /**
    //     * \brief Switch on/off check for the derivatives.
    //     * Compare user-supplied derivatives (gradient of objective) to
    //     * finite-differencing derivatives. [not implemented]
    //     */
    //    inline void setCheckForDerivative(bool value)
    //    {
    //        check_derivative = value;
    //    }
    //
    //    /**
    //     * \brief Set report level (value between 1 and 3).
    //     */
    //    inline void setReportLevel(uint8_t value)
    //    {
    //        report_level = value;
    //    }
    //
    //    /**
    //     * \brief Set maximum number of iterations.
    //     */
    //    inline void setMaxIterations(Index_t value)
    //    {
    //        max_iter = value;
    //    }
    //
    //    /**
    //     * \brief Set termination tolerance on the function value.
    //     */
    //    inline void setToleranceForFunction(double value)
    //    {
    //        tolerance_func = value;
    //    }
    //
    //    /**
    //     * \brief Set termination tolerance on the solution.
    //     */
    //    inline void setToleranceForSolution(double value)
    //    {
    //        tolerance_sol = value;
    //    }
    //
    //    /**
    //     * \brief Set limit for the scale paramer.
    //     */
    //    inline void setLambdaLimit(double value)
    //    {
    //        lambda_limit = value;
    //    }
    //
    //    /**
    //     * \brief Set initial scale parameter for the optimizer.
    //     */
    //    inline void setLambda(double value)
    //    {
    //        lambda = value;
    //    }

private:
    /**
     * \brief Look for a maximum absolute value in the vector.
     */
    double findMaxAbsValue(const Eigen::VectorXd& vec);

    /**
     * \brief Chack is the vector has any NaN coefficients.
     */
    bool isNanCoeff(const Eigen::VectorXd& vec);

    /**
     * \brief Check if the vector ha any Inf coefficients.
     */
    bool isInfCoeff(const Eigen::VectorXd& vec);

private:
    OptimizationAlgorithmSettings settings;
    //    bool check_derivative;
    //    uint8_t report_level;
    //    Index_t max_iter;
    //    double tolerance_func;
    //    double tolerance_sol;
    //    double lambda_limit;
    //    double lambda;
};

} /* namespace funcmin */

#include "SCG.inl"

#endif /* GPR_ML_SCG_H_ */
