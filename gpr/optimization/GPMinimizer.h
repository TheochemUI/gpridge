// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file GPMinimizer.h
 * @brief GP-accelerated geometry minimization.
 *
 * Uses a Gaussian process surrogate to accelerate minimization by reducing
 * the number of expensive oracle (energy/force) evaluations. The surrogate
 * is trained on accumulated observations and used for inner L-BFGS steps.
 * The oracle is called when the step leaves the trust region and when the
 * surrogate gradient proposes a stop: convergence is decided by the oracle
 * gradient at the reported point, never by the surrogate.
 *
 * From ChemGP minimize.rs.
 *
 * @see GaussianProcessRegression, NEBPath, AtomicDimer
 */

#ifndef GPRIDGEIZATION_GPMINIMIZER_H_
#define GPRIDGEIZATION_GPMINIMIZER_H_

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"
#include "gpr/optimization/SecantCurvature.h"
#include "gpr/optimization/SecantHessian.h"
#include "gpr/policy/TrainingPolicy.h"

namespace gpr {
namespace optim {

/// Layout of MinimizationConfig and MinimizationResult. Bump when either
/// struct's layout changes, including a reorder that keeps the size.
/// 2: MinimizationResult::prior_observations.
inline constexpr std::uint32_t kMinimizationLayoutVersion = 2;

struct MinimizationResult;

/**
 * @brief Configuration for GP-guided minimization.
 *
 * The first 16 bytes are the layout stamp. gp_minimize reads those bytes
 * before any other member, so a caller built against an older header is
 * refused instead of having its trust radius interpreted as a version.
 */
struct MinimizationConfig {
    std::uint32_t abi_version = kMinimizationLayoutVersion;
    std::uint32_t reserved = 0;
    std::uint32_t config_bytes = 0;
    std::uint32_t result_bytes = 0;
    /// Default maximum inner surrogate L-BFGS steps per outer cycle.
    static constexpr int kDefaultMaxInnerSteps = 200;

    double trust_radius = 0.1;
    double conv_tol = 5e-3;  // oracle gradient norm at the reported point
    int max_iter =
        500;  // max outer cycles (up to max_inner_steps inner steps each)
    int max_inner_steps =
        kDefaultMaxInnerSteps;  // max inner surrogate L-BFGS steps per cycle
    int max_oracle_calls = 0;   // 0 = unlimited; never exceeded
    int gp_train_iter = 300;
    int n_initial_perturb = 4;
    double perturb_scale = 0.1;
    double max_move = 0.1;        // max displacement per step
    int max_training_points = 0;  // 0 = keep all
    int fps_history = 0;          // 0 = no FPS pruning
    double jitter_sigma2 = 1e-6;
    bool use_hssvd_solver = true;
    bool verbose = true;
    unsigned int seed = 42;
    /// True-force secant curvature features. Every member is off by default.
    SecantHessianConfig secant;

    MinimizationConfig();
};

/**
 * @brief Result of GP-guided minimization.
 *
 * x_final, e_final and g_final are exact oracle values from an evaluation at
 * x_final (never surrogate predictions or merged/averaged session rows). When
 * converged, they are an oracle evaluation whose gradient norm is below
 * conv_tol; otherwise they are the lowest-energy finite oracle evaluation of
 * the run.
 */
struct MinimizationResult {
    Eigen::VectorXd x_final;
    double e_final = 0.0;
    Eigen::VectorXd g_final;
    bool converged = false;
    int oracle_calls = 0;
    /// Rows supplied by the caller. They are not included in oracle_calls.
    int prior_observations = 0;
    int total_iterations =
        0;  // inner surrogate steps taken across outer cycles
    int secant_pairs = 0;
    int secant_update_failures = 0;
    int finite_difference_hvp_calls = 0;
    int secant_curvature_seed_steps = 0;
    /// Inner steps whose secant Newton step was refused. The step then
    /// follows the surrogate gradient; the reason is the last status.
    int secant_curvature_seed_refusals = 0;
    SecantSeedStatus last_secant_seed_status = SecantSeedStatus::NoAcceptedPair;
    double last_secant_relative_error =
        std::numeric_limits<double>::quiet_NaN();
    /// @brief Finite energies returned by this run's oracle, in order.
    /// Prior rows supplied by the caller are not entries.
    std::vector<double> energy_trajectory;
};

inline MinimizationConfig::MinimizationConfig()
    : abi_version(kMinimizationLayoutVersion),
      reserved(0),
      config_bytes(static_cast<std::uint32_t>(sizeof(MinimizationConfig))),
      result_bytes(static_cast<std::uint32_t>(sizeof(MinimizationResult)))
{
}

/// Byte counts of the minimization structs this translation unit compiled.
struct MinimizationLayoutStamp {
    std::uint32_t version = 0;
    std::uint32_t config_bytes = 0;
    std::uint32_t result_bytes = 0;
};

[[nodiscard]] inline MinimizationLayoutStamp
compiledMinimizationLayout() noexcept
{
    return {kMinimizationLayoutVersion,
            static_cast<std::uint32_t>(sizeof(MinimizationConfig)),
            static_cast<std::uint32_t>(sizeof(MinimizationResult))};
}

/// What libgpridge was built with. Defined in the library, not inline.
[[nodiscard]] MinimizationLayoutStamp libraryMinimizationLayout();

[[nodiscard]] inline std::string minimizationLayoutMismatch(
    const MinimizationLayoutStamp& driver,
    const MinimizationLayoutStamp& library)
{
    if (driver.version == library.version &&
        driver.config_bytes == library.config_bytes &&
        driver.result_bytes == library.result_bytes)
        return {};
    return "libgpridge minimization layout mismatch: this program was "
           "built against layout " +
           std::to_string(driver.version) + " (MinimizationConfig " +
           std::to_string(driver.config_bytes) + " bytes, MinimizationResult " +
           std::to_string(driver.result_bytes) +
           " bytes) but the loaded library reports layout " +
           std::to_string(library.version) + " (MinimizationConfig " +
           std::to_string(library.config_bytes) +
           " bytes, MinimizationResult " +
           std::to_string(library.result_bytes) +
           " bytes). Rebuild the caller against this libgpridge.";
}

inline void requireMinimizationLayout()
{
    const std::string message = minimizationLayoutMismatch(
        compiledMinimizationLayout(), libraryMinimizationLayout());
    if (!message.empty()) throw std::runtime_error(message);
}

/**
 * @brief Oracle function: positions -> (energy, gradient).
 */
using OracleFn = std::function<std::pair<double, Eigen::VectorXd>(
    const Eigen::VectorXd& positions)>;

/**
 * @brief GP-accelerated geometry minimization.
 *
 * @param oracle Energy/gradient evaluation function
 * @param x_init Initial positions (flat 3*N_atoms vector)
 * @param atoms_config Atomic configuration for GP kernel
 * @param config Minimization parameters
 * @return MinimizationResult
 *
 * The four-argument overload is the original symbol. A defaulted fifth
 * parameter would change that mangled name, so the policy is a separate
 * overload and is not defaulted.
 */
MinimizationResult gp_minimize(OracleFn oracle, const Eigen::VectorXd& x_init,
                               const AtomsConfiguration& atoms_config,
                               const MinimizationConfig& config = {});

}  // namespace optim

namespace io {
struct TrainedGpState;
}

namespace optim {

/**
 * @brief GP-accelerated geometry minimization with a training policy.
 *
 * @param oracle Energy and gradient evaluator.
 * @param x_init Starting Cartesian coordinates, flattened in atom order.
 * @param atoms_config Atomic configuration for the GP kernel.
 * @param config Surrogate and minimization settings.
 * @param policy Training policy. Null keeps the engine's decisions.
 * @param seed Observations already paid for. A row at x_init is reused
 *        and is not an oracle call. Null starts from the oracle.
 * @param gp_state Saved hyperparameters. Null keeps a cold first fit.
 */
MinimizationResult gp_minimize(OracleFn oracle, const Eigen::VectorXd& x_init,
                               const AtomsConfiguration& atoms_config,
                               const MinimizationConfig& config,
                               const policy::TrainingPolicy* policy,
                               const Observation* seed = nullptr,
                               const io::TrainedGpState* gp_state = nullptr);

}  // namespace optim
}  // namespace gpr

#endif  // GPRIDGEIZATION_GPMINIMIZER_H_
