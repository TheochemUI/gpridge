#ifndef GPR_ML_PHASE_TIMERS_H_
#define GPR_ML_PHASE_TIMERS_H_

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "gpr/linalg/MpiContext.h"

namespace gpr {

/// A monotonic wall-clock deadline shared by a complete search and every
/// nested phase. The optional clock makes deadline behaviour testable without
/// sleeping; production uses steady_clock.
class WallClockLimit {
public:
    using Clock = std::chrono::steady_clock;
    using Now = std::function<Clock::time_point()>;

    explicit WallClockLimit(double seconds, Now now = {})
        : seconds_(seconds),
          now_(now ? std::move(now) : Now{[] { return Clock::now(); }}),
          start_(now_())
    {
    }

    [[nodiscard]] bool enabled() const noexcept
    {
        return seconds_ > 0.0 && std::isfinite(seconds_);
    }

    [[nodiscard]] double elapsedSeconds() const
    {
        return std::chrono::duration<double>(now_() - start_).count();
    }

    [[nodiscard]] bool reached() const
    {
        return enabled() && elapsedSeconds() >= seconds_;
    }

    [[nodiscard]] double seconds() const noexcept { return seconds_; }

private:
    double seconds_ = 0.0;
    Now now_;
    Clock::time_point start_;
};

/// Control-flow signal used only inside search code. Search drivers catch it,
/// restore their best measured state, and report a wall-clock stop.
class WallClockLimitReached : public std::exception {
public:
    [[nodiscard]] const char* what() const noexcept override
    {
        return "wall-clock limit reached";
    }
};

inline void requireWallClock(const std::shared_ptr<const WallClockLimit>& limit)
{
    if (limit && limit->reached()) throw WallClockLimitReached{};
}

/// Agree at a shared phase boundary before entering further collectives.
/// Rank-local oracle callbacks use requireWallClock and agree their outcome
/// through the oracle batch protocol instead.
inline bool collectiveWallClockLimitReached(
    const std::shared_ptr<const WallClockLimit>& limit,
    const linalg::MpiContext& context)
{
    if (!limit || !limit->enabled()) return false;
    const bool reached = limit->reached();
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (context.is_distributed()) {
        const int local = reached ? 1 : 0;
        int global = 0;
        if (MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX,
                          context.comm) != MPI_SUCCESS)
            throw std::runtime_error("could not agree on wall-clock limit");
        return global != 0;
    }
#else
    (void)context;
#endif
    return reached;
}

/// The oracle/search process group, with a local fallback outside MPI.
inline bool collectiveWallClockLimitReached(
    const std::shared_ptr<const WallClockLimit>& limit)
{
    if (!limit || !limit->enabled()) return false;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (initialized && !finalized)
        return collectiveWallClockLimitReached(limit,
                                                linalg::MpiContext::world());
#endif
    return limit->reached();
}

/// The fields the end-of-run summary prints. An outer loop that
/// reports and resets once per iteration would otherwise leave the
/// summary only the seconds since its last reset.
struct PhaseTotals {
    double objective_seconds = 0.0;
    int objective_count = 0;
    double assembly_seconds = 0.0;
    double gradient_seconds = 0.0;
    double factorization_seconds = 0.0;
    int factorization_count = 0;
    double cholesky_seconds = 0.0;
    double eigensolve_seconds = 0.0;
    double predict_seconds = 0.0;
    int predict_count = 0;
    double variance_seconds = 0.0;
    int variance_count = 0;
    double residual_seconds = 0.0;
    double correction_seconds = 0.0;
    double condition_seconds = 0.0;
    double subset_seconds = 0.0;
};

/// Process-wide wall-time accumulators for the GP model phases that
/// dominate an outer iteration: training-kernel assembly, stable-basis
/// factorization, and hyperparameter-objective evaluations. The outer
/// loop reports and resets them once per iteration. Static so that model
/// copies and parked instances cannot lose the count.
struct PhaseTimers {
    static inline double assembly_seconds = 0.0;
    static inline double factorization_seconds = 0.0;
    static inline double objective_seconds = 0.0;
    static inline int objective_count = 0;
    static inline long objective_rows = 0;      // sum of rows per objective
    static inline long objective_channels = 0;  // sum of targets per objective
    static inline int gradient_count = 0;
    static inline int geometry_builds = 0;
    /// Configuration pairs contracted by this process, excluding transposes.
    static inline std::atomic_size_t pair_contraction_tiles = 0;
    static inline std::atomic_size_t chart_assembly_tiles = 0;
    static inline double gradient_seconds = 0.0;
    static inline double gradient_inverse_seconds = 0.0;  // cached inverse
    static inline double gradient_blocks_seconds = 0.0;   // derivative blocks
    static inline double gradient_accumulate_seconds = 0.0;  // trace/quadratic
    /// Stable-basis factorizations since the last reset and the rows they
    /// factorized in total: which of a refit's factorizations are the
    /// objective's subset and which the full-data rebuild.
    static inline int factorization_count = 0;
    static inline long factorization_rows = 0;
    /// Residual-kernel candidate fits of the active correction.
    static inline double residual_seconds = 0.0;
    static inline double correction_seconds = 0.0;
    /// Candidate fits and support expansion have separate scopes. A selected
    /// chart can be refitted against a larger support inside the expansion.
    static inline double pair_objective_seconds = 0.0;
    static inline double pair_covariance_seconds = 0.0;
    static inline double pair_contraction_seconds = 0.0;
    static inline int pair_objective_count = 0;
    static inline long pair_max_joint_rows = 0;
    static inline double chart_objective_seconds = 0.0;
    static inline int chart_objective_count = 0;
    static inline long chart_max_joint_rows = 0;
    static inline double support_seconds = 0.0;
    static inline double support_refit_seconds = 0.0;
    static inline int support_expansions = 0;
    static inline int support_refit_count = 0;
    static inline double projection_assembly_seconds = 0.0;
    static inline double projection_factor_seconds = 0.0;
    static inline double projection_cross_seconds = 0.0;
    static inline double projection_solve_seconds = 0.0;
    static inline double projection_schur_seconds = 0.0;
    static inline int projection_count = 0;
    static inline long projection_max_anchor_rows = 0;
    static inline double subset_seconds = 0.0;     // FPS subset selection
    static inline double condition_seconds = 0.0;  // full-data conditioning
    static inline double cholesky_seconds = 0.0;   // dense/ScaLAPACK factor
    /// Stable-basis symmetric eigensolve. Kept apart from the Cholesky
    /// factor so a train can name which of the two owns the wall.
    static inline double eigensolve_seconds = 0.0;
    /// Model setup before the optimizer, dual-kernel descriptors, and the
    /// posterior weights that follow the eigensolve.
    static inline double setup_seconds = 0.0;
    static inline double descriptor_seconds = 0.0;
    static inline double posterior_seconds = 0.0;
    /// Inverse-distance cache built once before the hyperparameter fit.
    static inline double cache_seconds = 0.0;
    /// Directional curvature outside the factor, solve, eigen, and kernel
    /// walls. Those nested walls stay on their own accumulators.
    static inline double curvature_seconds = 0.0;
    /// Objective energy outside factor, solve, eigen, kernel, and curvature.
    static inline double energy_seconds = 0.0;
    /// Optimizer outside the named numerical leaves.
    static inline double schedule_seconds = 0.0;
    /// Energy and gradient allreduces for oracle batches. Excludes model
    /// assembly, factorization, prediction, and their internal MPI calls.
    static inline double communication_seconds = 0.0;
    static inline double predict_seconds = 0.0;  // surrogate predictions
    static inline int predict_count = 0;
    static inline double variance_seconds = 0.0;  // posterior variances
    static inline int variance_count = 0;
    static inline double oracle_seconds = 0.0;  // oracle evaluations
    /// Hyperparameter fits since resetRun(), with their objective
    /// evaluations, and the share of both spent in fits whose result lies
    /// within the optimizer's step tolerance of their start in every
    /// parameter. reset() leaves these alone.
    static inline long fit_count = 0;
    static inline long fit_evaluations = 0;
    static inline long unmoved_fit_count = 0;
    static inline long unmoved_fit_evaluations = 0;
    static void recordFit(long evaluations, bool unmoved) noexcept
    {
        ++fit_count;
        fit_evaluations += evaluations;
        if (!unmoved) return;
        ++unmoved_fit_count;
        unmoved_fit_evaluations += evaluations;
    }
    /// Peak resident size seen at the end of any timed phase since the last
    /// reset (MB), and the phase that set it: where an outer iteration's
    /// memory goes (a refit's dense temporaries are freed before the outer
    /// line is printed, so the per-outer resident size alone hides them).
    static inline double rss_peak_mb = 0.0;
    static inline const char* rss_peak_phase = "";
    static double residentMegabytes() noexcept
    {
        std::ifstream statm("/proc/self/statm");
        long pages = 0, resident = 0;
        if (!(statm >> pages >> resident)) return 0.0;
        return static_cast<double>(resident) *
               static_cast<double>(sysconf(_SC_PAGESIZE)) / (1024.0 * 1024.0);
    }
    static void notePeak(const char* phase) noexcept
    {
        // A resident-size read opens /proc on every scope. That cost is
        // not part of the train, so the scaling clock does not pay it.
        (void)phase;
    }
    using Totals = PhaseTotals;
    static Totals current() noexcept
    {
        Totals t;
        t.objective_seconds = objective_seconds;
        t.objective_count = objective_count;
        t.assembly_seconds = assembly_seconds;
        t.gradient_seconds = gradient_seconds;
        t.factorization_seconds = factorization_seconds;
        t.factorization_count = factorization_count;
        t.cholesky_seconds = cholesky_seconds;
        t.eigensolve_seconds = eigensolve_seconds;
        t.predict_seconds = predict_seconds;
        t.predict_count = predict_count;
        t.variance_seconds = variance_seconds;
        t.variance_count = variance_count;
        t.residual_seconds = residual_seconds;
        t.correction_seconds = correction_seconds;
        t.condition_seconds = condition_seconds;
        t.subset_seconds = subset_seconds;
        return t;
    }
    /// Everything accumulated since the last resetRun(), across reset().
    static Totals runTotals() noexcept
    {
        return add(run_, current());
    }
    static void resetRun() noexcept
    {
        reset();
        run_ = {};
        fit_count = 0;
        fit_evaluations = 0;
        unmoved_fit_count = 0;
        unmoved_fit_evaluations = 0;
    }
    static void reset() noexcept
    {
        run_ = add(run_, current());
        assembly_seconds = 0.0;
        factorization_seconds = 0.0;
        objective_seconds = 0.0;
        objective_count = 0;
        objective_rows = 0;
        objective_channels = 0;
        gradient_count = 0;
        geometry_builds = 0;
        pair_contraction_tiles.store(0, std::memory_order_relaxed);
        chart_assembly_tiles.store(0, std::memory_order_relaxed);
        gradient_seconds = 0.0;
        gradient_inverse_seconds = 0.0;
        gradient_blocks_seconds = 0.0;
        gradient_accumulate_seconds = 0.0;
        factorization_count = 0;
        factorization_rows = 0;
        residual_seconds = 0.0;
        correction_seconds = 0.0;
        pair_objective_seconds = 0.0;
        pair_covariance_seconds = 0.0;
        pair_contraction_seconds = 0.0;
        pair_objective_count = 0;
        pair_max_joint_rows = 0;
        chart_objective_seconds = 0.0;
        chart_objective_count = 0;
        chart_max_joint_rows = 0;
        support_seconds = 0.0;
        support_refit_seconds = 0.0;
        support_expansions = 0;
        support_refit_count = 0;
        projection_assembly_seconds = 0.0;
        projection_factor_seconds = 0.0;
        projection_cross_seconds = 0.0;
        projection_solve_seconds = 0.0;
        projection_schur_seconds = 0.0;
        projection_count = 0;
        projection_max_anchor_rows = 0;
        subset_seconds = 0.0;
        condition_seconds = 0.0;
        cholesky_seconds = 0.0;
        eigensolve_seconds = 0.0;
        setup_seconds = 0.0;
        descriptor_seconds = 0.0;
        posterior_seconds = 0.0;
        cache_seconds = 0.0;
        curvature_seconds = 0.0;
        energy_seconds = 0.0;
        schedule_seconds = 0.0;
        predict_seconds = 0.0;
        predict_count = 0;
        oracle_seconds = 0.0;
        variance_seconds = 0.0;
        variance_count = 0;
        rss_peak_mb = 0.0;
        rss_peak_phase = "";
    }

private:
    static inline Totals run_{};
    static Totals add(const Totals& a, const Totals& b) noexcept
    {
        Totals t;
        t.objective_seconds = a.objective_seconds + b.objective_seconds;
        t.objective_count = a.objective_count + b.objective_count;
        t.assembly_seconds = a.assembly_seconds + b.assembly_seconds;
        t.gradient_seconds = a.gradient_seconds + b.gradient_seconds;
        t.factorization_seconds =
            a.factorization_seconds + b.factorization_seconds;
        t.factorization_count = a.factorization_count + b.factorization_count;
        t.cholesky_seconds = a.cholesky_seconds + b.cholesky_seconds;
        t.eigensolve_seconds = a.eigensolve_seconds + b.eigensolve_seconds;
        t.predict_seconds = a.predict_seconds + b.predict_seconds;
        t.predict_count = a.predict_count + b.predict_count;
        t.variance_seconds = a.variance_seconds + b.variance_seconds;
        t.variance_count = a.variance_count + b.variance_count;
        t.residual_seconds = a.residual_seconds + b.residual_seconds;
        t.correction_seconds = a.correction_seconds + b.correction_seconds;
        t.condition_seconds = a.condition_seconds + b.condition_seconds;
        t.subset_seconds = a.subset_seconds + b.subset_seconds;
        return t;
    }
};

/// Adds the enclosing scope's wall time to one accumulator.
/// Setup, cache, descriptor, posterior, subset, eigen, kernel, factor,
/// gradient, curvature, energy, and schedule form one partition. A scope
/// subtracts any of those siblings that grew inside it, so the sums do
/// not cover the same seconds twice. The snapshot array is private to the
/// calling thread. OpenMP workers do not construct this timer; they join
/// before the calling thread reads the static accumulators.
class ScopedPhaseTimer {
public:
    explicit ScopedPhaseTimer(double& accumulator,
                              const char* label = nullptr) noexcept
        : accumulator_(accumulator),
          start_(std::chrono::steady_clock::now()),
          label_(label),
          partition_(isPartition(accumulator))
    {
        if (partition_) snapshot();
    }
    ~ScopedPhaseTimer()
    {
        double wall = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - start_)
                          .count();
        if (partition_) wall -= children();
        if (wall > 0.0) accumulator_ += wall;
        PhaseTimers::notePeak(
            label_ != nullptr                                 ? label_
            : &accumulator_ == &PhaseTimers::assembly_seconds ? "assembly"
            : &accumulator_ == &PhaseTimers::factorization_seconds
                ? "factorization"
            : &accumulator_ == &PhaseTimers::objective_seconds ? "objective"
            : &accumulator_ == &PhaseTimers::gradient_seconds  ? "gradient"
            : &accumulator_ == &PhaseTimers::residual_seconds  ? "residual"
                                                               : "phase");
    }
    ScopedPhaseTimer(const ScopedPhaseTimer&) = delete;
    ScopedPhaseTimer& operator=(const ScopedPhaseTimer&) = delete;

private:
    static double* const* partitionTimers() noexcept
    {
        static double* const timers[] = {
            &PhaseTimers::setup_seconds,      &PhaseTimers::cache_seconds,
            &PhaseTimers::descriptor_seconds, &PhaseTimers::posterior_seconds,
            &PhaseTimers::subset_seconds,     &PhaseTimers::eigensolve_seconds,
            &PhaseTimers::assembly_seconds,   &PhaseTimers::cholesky_seconds,
            &PhaseTimers::gradient_seconds,   &PhaseTimers::curvature_seconds,
            &PhaseTimers::energy_seconds,     &PhaseTimers::schedule_seconds};
        return timers;
    }
    static constexpr int partitionCount() noexcept { return 12; }
    static bool isPartition(const double& accumulator) noexcept
    {
        for (int i = 0; i < partitionCount(); ++i)
            if (partitionTimers()[i] == &accumulator) return true;
        return false;
    }
    void snapshot() noexcept
    {
        for (int i = 0; i < partitionCount(); ++i)
            snap_[i] = *partitionTimers()[i];
    }
    double children() const noexcept
    {
        // Include this accumulator. Nested scopes already added their
        // exclusive part; subtracting that growth keeps the outer scope
        // from recording those seconds again.
        double nested = 0.0;
        for (int i = 0; i < partitionCount(); ++i) {
            const double grew = *partitionTimers()[i] - snap_[i];
            if (grew > 0.0) nested += grew;
        }
        return nested;
    }

    double& accumulator_;
    std::chrono::steady_clock::time_point start_;
    const char* label_;
    bool partition_ = false;
    double snap_[12] = {};
};

/// Times the outermost posterior-variance evaluation on the stack: the
/// dispatch, the marginal, the gate and the active posterior nest, and
/// only the outermost frame accumulates.
class ScopedVarianceTimer {
public:
    ScopedVarianceTimer() noexcept
        : outermost_(depth_++ == 0), start_(std::chrono::steady_clock::now())
    {
        if (outermost_) ++PhaseTimers::variance_count;
    }
    ~ScopedVarianceTimer()
    {
        --depth_;
        if (outermost_)
            PhaseTimers::variance_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start_)
                    .count();
    }
    ScopedVarianceTimer(const ScopedVarianceTimer&) = delete;
    ScopedVarianceTimer& operator=(const ScopedVarianceTimer&) = delete;

private:
    static inline int depth_ = 0;
    bool outermost_ = false;
    std::chrono::steady_clock::time_point start_;
};

/// Times one surrogate prediction into predict_seconds and predict_count.
/// The model's dispatchers and the drivers that wrap them both open one;
/// only the outermost scope counts.
class ScopedPredictTimer {
public:
    ScopedPredictTimer() noexcept
        : outermost_(depth_++ == 0), start_(std::chrono::steady_clock::now())
    {
        if (outermost_) ++PhaseTimers::predict_count;
    }
    ~ScopedPredictTimer()
    {
        --depth_;
        if (outermost_)
            PhaseTimers::predict_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start_)
                    .count();
    }
    ScopedPredictTimer(const ScopedPredictTimer&) = delete;
    ScopedPredictTimer& operator=(const ScopedPredictTimer&) = delete;

private:
    static inline int depth_ = 0;
    bool outermost_ = false;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace gpr

#endif  // GPR_ML_PHASE_TIMERS_H_
