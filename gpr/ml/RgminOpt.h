// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_OPT_H_
#define GPR_ML_RGMIN_OPT_H_

#if defined(__has_include)
#if !__has_include(<rgmin.h>)
#error "gpridge requires rgmin include/rgmin.h"
#endif
#endif
#include <rgmin.h>

#include <Eigen/Dense>
#include <cstddef>
#include <limits>
#include <memory>
#include <rgmin/optimize.hpp>
#include <vector>

#include "../../structures/Structures.h"
#include "MapObjective.h"
#include "MapPriorBarrier.h"
#include "RgminAbi.h"

namespace funcmin {

/// Gradient-only rgmin session on the MAP objective. The solver axis
/// is rgmin::optimize::Method. MAP_LBFGS selects L-BFGS.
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
    int completedIterations = 0;

    void setAlgorithmSettings(const gpr::ScgOptimizationSettings& s)
    {
        settings = s;
    }

    void setMethod(rgmin::Method m) noexcept
    {
        method = m;
    }
    void setMethod(rgmin_method_t m) noexcept
    {
        method = static_cast<rgmin::Method>(m);
    }
    [[nodiscard]] rgmin::Method getMethod() const noexcept
    {
        return method;
    }

    /// @brief Map a `rgmin:<method>` spelling onto an admitted solver.
    ///
    /// rgmin parses `name`, so its aliases work, case is ignored, and
    /// hyphens, spaces and underscores match each other. Only the 19
    /// methods listed below are admitted. Newton and RFO stay refused:
    /// both need an analytic Hessian of the marginal likelihood, which
    /// the MAP objective does not supply.
    ///
    /// @param name NUL-terminated method name, without the prefix.
    /// @param out Receives the method on success. Unchanged on failure.
    /// @return True for an admitted method. False for a null pointer,
    /// an unknown name, or any method outside that list.
    [[nodiscard]] static bool methodFromName(const char* name,
                                             rgmin_method_t& out) noexcept
    {
        if (name == nullptr) return false;
        rgmin_method_t parsed{};
        if (rgmin_method_from_name(name, &parsed) != RGMIN_SUCCESS)
            return false;
        static constexpr rgmin_method_t admitted[] = {
            RGMIN_LBFGS,
            RGMIN_BFGS,
            RGMIN_SR1,
            RGMIN_SR2,
            RGMIN_STEEPEST,
            RGMIN_ADAM,
            RGMIN_BB,
            RGMIN_FIRE,
            RGMIN_FIRE2,
            RGMIN_DOGLEG,
            RGMIN_PSO,
            RGMIN_POLAK_RIBIERE,
            RGMIN_FLETCHER_REEVES,
            RGMIN_HESTENES_STIEFEL,
            RGMIN_DAI_YUAN,
            RGMIN_CONJUGATE_DESCENT,
            RGMIN_HAGER_ZHANG,
            RGMIN_LIU_STOREY,
            RGMIN_FR_PR,
        };
        for (const rgmin_method_t candidate: admitted) {
            if (candidate == parsed) {
                out = parsed;
                return true;
            }
        }
        return false;
    }

    /// L-BFGS pairs kept by the solver and by the warm-start record.
    /// Zero selects the cap rgmin publishes as the default of
    /// OptimizeControl::memory, which is also the cap the C ABI uses
    /// when a control's memory is 0.
    void setMemory(std::size_t m) noexcept
    {
        memory = m;
    }
    [[nodiscard]] std::size_t lbfgsPairCap() const noexcept
    {
        return memory > 0 ? memory : rgmin::OptimizeControl{}.memory;
    }
    /// Pair cap installed on the session of the last fit. Zero before
    /// that fit.
    [[nodiscard]] std::size_t appliedLbfgsMemoryForTesting() const noexcept
    {
        return session_memory;
    }
    void setMaxMove(double m) noexcept
    {
        maxmove = m;
    }
    void setGradTol(double g) noexcept
    {
        gtol = g;
    }

    /// Coordinate box on x + p. Empty is unbounded on that side.
    void setBox(Eigen::VectorXd lower, Eigen::VectorXd upper)
    {
        box_lo = std::move(lower);
        box_hi = std::move(upper);
    }
    /// Transplant the previous fit's record into the next fit (off by
    /// default: every fit then opens a fresh session at the previous
    /// optimum with the cold opening step). A sequence of marginal
    /// likelihood fits, one per acquisition, minimises objectives that
    /// differ by the rows added since the last: the accepted steps of the
    /// previous fit, as curvature pairs, still describe the curvature at
    /// its optimum. Every fit opens a fresh session (its opening step is
    /// scaled to the new gradient); a warm start transplants the pairs into
    /// it when the record describes this objective (see warmPairs), and a
    /// caller that has found measured rows contradicting the posterior
    /// drops the record first (forgetSession). A
    /// changed dimension, method, tolerance, step cap or active subspace
    /// starts cold, and so does the fit after one that did not converge.
    void setPersistentSession(bool keep) noexcept
    {
        persistent_session = keep;
    }
    /// Largest distance the first step of a cold session may move the
    /// parameters. Hyperparameters live in log coordinates, so one unit is
    /// a factor e in a length scale or an amplitude, and the objective is
    /// only meaningful near the start. The opening step of the session is
    /// not the unit step along the negative gradient when the gradient is
    /// large: the first step is capped through the solver's Euclidean move
    /// cap, which the line searches and trust radii honour, and the
    /// caller's cap is restored after it. Zero leaves the first step to the
    /// solver.
    void setInitialLogMove(double distance) noexcept
    {
        initial_log_move = distance;
    }
    /// How the bound is applied. True (default): the opening step of the
    /// session control is lowered so the first trial of a cold session moves
    /// at most the bound, set from the gradient norm at the cold start, and
    /// it stays lowered for the life of the session, so every line search of
    /// the session opens there. False: only the first step of a cold session
    /// is capped, through the solver's move cap.
    void setInitialLogMoveWholeSession(bool whole_session) noexcept
    {
        initial_log_move_whole_session = whole_session;
    }
    /// Drop the retained memory: the next fit starts cold.
    void forgetSession() noexcept
    {
        session.reset();
        retained_s.clear();
        retained_y.clear();
    }
    /// Fits that opened after a converged fit of a compatible session (the
    /// previous optimum as start; the record consulted when transplanting).
    [[nodiscard]] std::size_t warmStarts() const noexcept
    {
        return warm_starts;
    }
    /// Curvature pairs the last fit took from the previous fit's record:
    /// zero when the record was dropped as another objective's (the move
    /// it proposes for the new gradient exceeds the opening trust, or the
    /// decrease it claims exceeds one nat per parameter).
    [[nodiscard]] std::size_t warmPairs() const noexcept
    {
        return last_warm_pairs;
    }

    /// Objective-count units for the fit under a single-entry request cache.
    [[nodiscard]] std::size_t logicalObjectiveWork() const noexcept
    {
        return logical_objective_work;
    }
    /// Executed objective-count units, including final holder restoration.
    [[nodiscard]] std::size_t physicalObjectiveWork() const noexcept
    {
        return physical_objective_work;
    }

    template <typename ClassName, typename FuncName>
    void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder, double,
                  const Eigen::VectorXd& lengthscale_rho0 = Eigen::VectorXd(),
                  const MapObjectiveConfig* objective_config = nullptr);

    template <typename ClassName, typename FuncName>
    void optimizeWithObjectiveValues(const gpr::EigenMatrix& x,
                                     const Eigen::VectorXd& x_ind,
                                     const Eigen::VectorXd& y,
                                     Eigen::VectorXd& w, FuncName func_to_min,
                                     ClassName& holder, double barrier_strength,
                                     const Eigen::VectorXd& lengthscale_rho0,
                                     const MapObjectiveConfig* objective_config,
                                     double* opening_value_out,
                                     double* last_value_out);

private:
    template <typename ClassName, typename FuncName>
    void optimizeImpl(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                      const Eigen::VectorXd& y, Eigen::VectorXd& w,
                      FuncName func_to_min, ClassName& holder, double,
                      const Eigen::VectorXd& lengthscale_rho0,
                      const MapObjectiveConfig* objective_config,
                      double* opening_value_out, double* last_value_out);
    gpr::ScgOptimizationSettings settings;
    rgmin::Method method = rgmin::Method::Lbfgs;
    std::size_t memory = 0;
    double maxmove = 0.0;
    double gtol = 0.0;
    double initial_log_move = 1.0;
    bool initial_log_move_whole_session = true;
    Eigen::VectorXd box_lo;
    Eigen::VectorXd box_hi;
    bool persistent_session = false;
    std::unique_ptr<rgmin::Solver> session;
    std::size_t session_dim = 0;
    rgmin::Method session_method = rgmin::Method::Lbfgs;
    std::size_t session_memory = 0;
    double session_gtol = 0.0;
    double session_maxmove = 0.0;
    bool session_has_box = false;
    Eigen::VectorXd session_lower;
    Eigen::VectorXd session_upper;
    std::vector<bool> session_active;
    /// The accepted steps of the last converged fit as curvature pairs
    /// (s = x+ - x, y = g+ - g of the penalized objective), oldest first.
    std::vector<std::vector<double>> retained_s;
    std::vector<std::vector<double>> retained_y;
    std::size_t warm_starts = 0;
    std::size_t last_warm_pairs = 0;
    std::size_t logical_objective_work = 0;
    std::size_t physical_objective_work = 0;
};

}  // namespace funcmin

#include "RgminOpt.inl"

#endif  // GPR_ML_RGMIN_OPT_H_
