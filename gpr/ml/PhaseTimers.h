#ifndef GPR_ML_PHASE_TIMERS_H_
#define GPR_ML_PHASE_TIMERS_H_

#include <chrono>

namespace gpr {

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
    static inline double gradient_seconds = 0.0;
    static void reset() noexcept
    {
        assembly_seconds = 0.0;
        factorization_seconds = 0.0;
        objective_seconds = 0.0;
        objective_count = 0;
        gradient_seconds = 0.0;
    }
};

/// Adds the enclosing scope's wall time to one accumulator.
class ScopedPhaseTimer {
public:
    explicit ScopedPhaseTimer(double& accumulator) noexcept
        : accumulator_(accumulator),
          start_(std::chrono::steady_clock::now())
    {
    }
    ~ScopedPhaseTimer()
    {
        accumulator_ += std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - start_)
                            .count();
    }
    ScopedPhaseTimer(const ScopedPhaseTimer&) = delete;
    ScopedPhaseTimer& operator=(const ScopedPhaseTimer&) = delete;

private:
    double& accumulator_;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace gpr

#endif  // GPR_ML_PHASE_TIMERS_H_
