// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_OPT_H_
#define GPR_ML_RGMIN_OPT_H_

#ifdef USE_RGMIN

#if defined(__has_include)
#if !__has_include(<xts.h>)
#error "USE_RGMIN requires dest rgmin include/xts.h"
#endif
#endif
#include <xts.h>
#include <xts/optimize.hpp>

#include <Eigen/Dense>
#include <cstddef>
#include <vector>

#include "../../structures/Structures.h"
#include "MapObjective.h"
#include "MapPriorBarrier.h"

namespace funcmin {

/// Gradient-only dest rgmin session on the same MAP objective the
/// in-tree SCG minimises. The solver axis is xts::optimize::Method.
/// The C ABI is the hourglass; this class drives the RAII wrap.
/// RgminScg stays separate: rgmin_minimize_scg takes SCG parameters
/// and a curvature callback the generic entry does not carry.
///
/// Newton and RFO need an analytic Hessian of the marginal
/// likelihood, which this objective does not supply.
class RgminOpt {
public:
    bool failedOptim = false;
    bool exhaustedIterationBudget = false;

    void setAlgorithmSettings(const gpr::ScgOptimizationSettings& s)
    {
        settings = s;
    }

    void setMethod(xts::optimize::Method m) noexcept { method = m; }
    void setMethod(xts_method_t m) noexcept
    {
        method = static_cast<xts::optimize::Method>(m);
    }
    [[nodiscard]] xts::optimize::Method getMethod() const noexcept
    {
        return method;
    }

    void setMemory(std::size_t m) noexcept { memory = m; }
    void setMaxMove(double m) noexcept { maxmove = m; }
    void setGradTol(double g) noexcept { gtol = g; }

    /// Coordinate box on x + p. Empty is unbounded on that side.
    void setBox(Eigen::VectorXd lower, Eigen::VectorXd upper)
    {
        box_lo = std::move(lower);
        box_hi = std::move(upper);
    }

    template <typename ClassName, typename FuncName>
    void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder, double,
                  const Eigen::VectorXd& lengthscale_rho0 = Eigen::VectorXd());

private:
    gpr::ScgOptimizationSettings settings;
    xts::optimize::Method method = xts::optimize::Method::Lbfgs;
    std::size_t memory = 0;
    double maxmove = 0.0;
    double gtol = 0.0;
    Eigen::VectorXd box_lo;
    Eigen::VectorXd box_hi;
};

}  // namespace funcmin

#include "RgminOpt.inl"

#endif /* USE_RGMIN */

#endif  // GPR_ML_RGMIN_OPT_H_
