// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_OPT_H_
#define GPR_ML_RGMIN_OPT_H_

#ifdef USE_RGMIN

#if defined(__has_include)
#if !__has_include(<rgmin.h>)
#error "USE_RGMIN requires rgmin include/rgmin.h"
#endif
#endif
#include <rgmin.h>

#include <Eigen/Dense>
#include <cstddef>
#include <limits>
#include <memory>
#include <rgmin/optimize.hpp>
#include <string_view>
#include <vector>

#include "../../structures/Structures.h"
#include "MapObjective.h"
#include "MapPriorBarrier.h"
#include "RgminAbi.h"

namespace funcmin {

/// Gradient-only rgmin session on the same MAP objective the
/// in-tree SCG minimises. The solver axis is rgmin::optimize::Method.
/// The C ABI is the hourglass; this class drives the RAII wrap.
/// RgminScg stays separate: rgmin_minimize_scg takes SCG parameters
/// and a curvature callback the generic entry does not carry.
///
class RgminOpt {
public:
    enum class NewtonRoute {
        NotSelected,
        Selected,
        Completed,
        UnavailableHessian,
        InvalidConfiguration,
        WallClockStopped,
        IterationBudget,
        NotConverged,
        SolverFailure,
    };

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
        exact_newton =
            method == rgmin::Method::Newton || method == rgmin::Method::Rfo;
    }
    void setMethod(rgmin_method_t m) noexcept
    {
        setMethod(static_cast<rgmin::Method>(m));
    }
    [[nodiscard]] rgmin::Method getMethod() const noexcept
    {
        return method;
    }
    /// Opt into exact-Hessian RFO.
    void setExactNewton(bool enabled) noexcept
    {
        exact_newton = enabled;
        if (enabled)
            method = rgmin::Method::Rfo;
        else if (method == rgmin::Method::Newton ||
                 method == rgmin::Method::Rfo)
            method = rgmin::Method::Lbfgs;
    }
    /// Install a method and exact-Newton decision the caller already made.
    /// setMethod infers the flag from the method, and setExactNewton
    /// rewrites the method. The flag is stored as given. Newton and RFO
    /// reject a gradient-only step, so a false decision installs L-BFGS,
    /// the first-order method a mode that does not own exact Newton runs.
    /// getMethod() is the method the session will run.
    void applyOwnedExactNewton(rgmin_method_t owned_method, bool exact) noexcept
    {
        exact_newton = exact;
        if (!exact &&
            (owned_method == RGMIN_NEWTON || owned_method == RGMIN_RFO)) {
            method = rgmin::Method::Lbfgs;
            return;
        }
        method = static_cast<rgmin::Method>(owned_method);
    }
    [[nodiscard]] static const char* methodName(rgmin::Method method) noexcept
    {
        switch (method) {
            case rgmin::Method::PolakRibiere:
                return "polak-ribiere";
            case rgmin::Method::FletcherReeves:
                return "fletcher-reeves";
            case rgmin::Method::Bfgs:
                return "bfgs";
            case rgmin::Method::Lbfgs:
                return "lbfgs";
            case rgmin::Method::Sr1:
                return "sr1";
            case rgmin::Method::Adam:
                return "adam";
            case rgmin::Method::Steepest:
                return "steepest";
            case rgmin::Method::Sr2:
                return "sr2";
            case rgmin::Method::Pso:
                return "pso";
            case rgmin::Method::HestenesStiefel:
                return "hestenes-stiefel";
            case rgmin::Method::DaiYuan:
                return "dai-yuan";
            case rgmin::Method::ConjugateDescent:
                return "conjugate-descent";
            case rgmin::Method::HagerZhang:
                return "hager-zhang";
            case rgmin::Method::LiuStorey:
                return "liu-storey";
            case rgmin::Method::FrPr:
                return "fr-pr";
            case rgmin::Method::Newton:
                return "newton";
            case rgmin::Method::Rfo:
                return "rfo";
            case rgmin::Method::Fire:
                return "fire";
            case rgmin::Method::Bb:
                return "bb";
            case rgmin::Method::Dogleg:
                return "dogleg";
            case rgmin::Method::Fire2:
                return "fire2";
            case rgmin::Method::QuickMin:
                return "quickmin";
            case rgmin::Method::Diis:
                return "diis";
            case rgmin::Method::Ode12r:
                return "ode12r";
            case rgmin::Method::NewtonCg:
                return "newton-cg";
            case rgmin::Method::NewtonPcg:
                return "newton-pcg";
            case rgmin::Method::PolakRibierePlus:
                return "polak-ribiere-plus";
            case rgmin::Method::EonCg:
                return "eon-cg";
            case rgmin::Method::GromacsSteep:
                return "gromacs-steep";
        }
        return "unknown";
    }
    [[nodiscard]] bool usesExactNewton() const noexcept
    {
        return exact_newton;
    }
    [[nodiscard]] NewtonRoute newtonRoute() const noexcept
    {
        return newton_route;
    }

    /// Map a `rgmin:<method>` spelling onto the solver enum.
    ///
    /// Newton and RFO both select the analytic-Hessian RFO integration.
    [[nodiscard]] static bool methodFromName(const char* name,
                                             rgmin_method_t& out) noexcept
    {
        if (name == nullptr) return false;
        const std::string_view n{name};
        struct Entry {
            std::string_view name;
            rgmin_method_t method;
        };
        static constexpr Entry table[] = {
            {"lbfgs", RGMIN_LBFGS},
            {"bfgs", RGMIN_BFGS},
            {"sr1", RGMIN_SR1},
            {"sr2", RGMIN_SR2},
            {"steepest", RGMIN_STEEPEST},
            {"adam", RGMIN_ADAM},
            {"bb", RGMIN_BB},
            {"fire", RGMIN_FIRE},
            {"fire2", RGMIN_FIRE2},
            {"newton", RGMIN_RFO},
            {"rfo", RGMIN_RFO},
            {"dogleg", RGMIN_DOGLEG},
            {"pso", RGMIN_PSO},
            // Nonlinear conjugate gradient rules.
            {"polak-ribiere", RGMIN_POLAK_RIBIERE},
            {"fletcher-reeves", RGMIN_FLETCHER_REEVES},
            {"hestenes-stiefel", RGMIN_HESTENES_STIEFEL},
            {"dai-yuan", RGMIN_DAI_YUAN},
            {"conjugate-descent", RGMIN_CONJUGATE_DESCENT},
            {"hager-zhang", RGMIN_HAGER_ZHANG},
            {"liu-storey", RGMIN_LIU_STOREY},
            {"fr-pr", RGMIN_FR_PR},
        };
        for (const auto& e: table) {
            if (e.name == n) {
                out = e.method;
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
    /// Accepted solver steps reported by the most recent fit.
    [[nodiscard]] std::size_t acceptedSteps() const noexcept
    {
        return last_steps;
    }
    /// Bit-exact accepted parameter path of the most recent fit, including
    /// its initial point. Exposed for deterministic distributed regression
    /// tests.
    [[nodiscard]] const std::vector<Eigen::VectorXd>& acceptedPathForTesting()
        const noexcept
    {
        return accepted_path;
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
    bool exact_newton = false;
    NewtonRoute newton_route = NewtonRoute::NotSelected;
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
    std::size_t last_steps = 0;
    std::size_t logical_objective_work = 0;
    std::size_t physical_objective_work = 0;
    std::vector<Eigen::VectorXd> accepted_path;
};

}  // namespace funcmin

#include "RgminOpt.inl"

#endif /* USE_RGMIN */

#endif  // GPR_ML_RGMIN_OPT_H_
