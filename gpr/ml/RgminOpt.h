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

#include <Eigen/Dense>
#include <cstddef>
#include <string_view>
#include <vector>

#include "../../structures/Structures.h"
#include "MapObjective.h"
#include "MapPriorBarrier.h"

namespace funcmin {

/// Any gradient-only rgmin method on the same MAP objective the in-tree
/// SCG minimises. RgminScg exists separately because
/// rgmin_minimize_scg takes SCG parameters and an optional curvature
/// callback that the generic entry point has no place for; everything
/// reachable through rgmin_minimize(eval, grad, ...) lives here instead
/// of gaining a class each.
///
/// Newton and RFO are deliberately absent. They need xts_minimize_hess
/// and an analytic Hessian of the marginal likelihood, which the
/// objective does not supply.
class RgminOpt {
public:
    bool failedOptim = false;
    bool exhaustedIterationBudget = false;

    void setAlgorithmSettings(const gpr::ScgOptimizationSettings& s)
    {
        settings = s;
    }

    /// Solver axis. Defaults to the production choice named in xts.h.
    void setMethod(xts_method_t m) noexcept { method = m; }
    [[nodiscard]] xts_method_t getMethod() const noexcept { return method; }

    /// L-BFGS history length. Zero leaves rgmin's own default.
    void setMemory(std::size_t m) noexcept { memory = m; }

    /// Per-step cap. Zero disables it.
    void setMaxMove(double m) noexcept { maxmove = m; }

    /// Gradient-norm stop. Zero leaves the objective's own tolerances
    /// as the only exit, matching how RgminScg drives the SCG entry.
    void setGradTol(double g) noexcept { gtol = g; }

    /// Names accepted on the command line, mapped to the solver axis.
    /// Returns false for a name this build does not expose, leaving the
    /// current method untouched.
    static bool methodFromName(std::string_view name, xts_method_t& out) noexcept
    {
        if (name == "lbfgs") { out = XTS_LBFGS; return true; }
        if (name == "bfgs") { out = XTS_BFGS; return true; }
        if (name == "sr1") { out = XTS_SR1; return true; }
        if (name == "sr2") { out = XTS_SR2; return true; }
        if (name == "steepest") { out = XTS_STEEPEST; return true; }
        if (name == "adam") { out = XTS_ADAM; return true; }
        if (name == "bb") { out = XTS_BB; return true; }
        if (name == "fire") { out = XTS_FIRE; return true; }
        if (name == "fire2") { out = XTS_FIRE2; return true; }
        if (name == "dogleg") { out = XTS_DOGLEG; return true; }
        if (name == "polak_ribiere") { out = XTS_POLAK_RIBIERE; return true; }
        if (name == "fletcher_reeves") { out = XTS_FLETCHER_REEVES; return true; }
        if (name == "hestenes_stiefel") { out = XTS_HESTENES_STIEFEL; return true; }
        if (name == "dai_yuan") { out = XTS_DAI_YUAN; return true; }
        if (name == "conjugate_descent") { out = XTS_CONJUGATE_DESCENT; return true; }
        if (name == "hager_zhang") { out = XTS_HAGER_ZHANG; return true; }
        if (name == "liu_storey") { out = XTS_LIU_STOREY; return true; }
        if (name == "fr_pr") { out = XTS_FR_PR; return true; }
        return false;
    }

    template <typename ClassName, typename FuncName>
    void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder, double,
                  const Eigen::VectorXd& lengthscale_rho0 = Eigen::VectorXd());

private:
    gpr::ScgOptimizationSettings settings;
    xts_method_t method = XTS_LBFGS;
    std::size_t memory = 0;
    double maxmove = 0.0;
    double gtol = 0.0;
};

}  // namespace funcmin

#include "RgminOpt.inl"

#endif /* USE_RGMIN */

#endif  // GPR_ML_RGMIN_OPT_H_
