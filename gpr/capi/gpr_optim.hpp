// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file gpr_optim.hpp
 * @brief Header-only C++17 RAII wrapper over the gpr_optim C API (ABI 1.17).
 */

#ifndef GPR_OPTIM_HPP
#define GPR_OPTIM_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gpr_optim_c.h"

namespace gpr {
namespace capi {

inline constexpr int kAbiMajor = GPR_C_ABI_MAJOR;
inline constexpr int kAbiMinor = GPR_C_ABI_MINOR;

struct adopt_t {
    explicit adopt_t() = default;
};
struct borrow_t {
    explicit borrow_t() = default;
};
inline constexpr adopt_t adopt{};
inline constexpr borrow_t borrow{};

enum class Status : int {
    Success = GPR_SUCCESS,
    NullHandle = GPR_ERR_NULL_HANDLE,
    InvalidArg = GPR_ERR_INVALID_ARG,
    NotTrained = GPR_ERR_NOT_TRAINED,
    Alloc = GPR_ERR_ALLOC,
    Cholesky = GPR_ERR_CHOLESKY,
    Optimizer = GPR_ERR_OPTIMIZER,
    NotConverged = GPR_ERR_NOT_CONVERGED,
    SizeLimit = GPR_ERR_SIZE_LIMIT,
    Oracle = GPR_ERR_ORACLE,
    Unsupported = GPR_ERR_UNSUPPORTED,
    Abi = GPR_ERR_ABI,
    Internal = GPR_ERR_INTERNAL,
};

enum class OptimAlg : int {
    Scg = GPR_OPT_SCG,
    Factorized = GPR_OPT_FACTORIZED,
};

enum class NebMode : int {
    Standard = GPR_NEB_STANDARD,
    Aie = GPR_NEB_AIE,
    Oie = GPR_NEB_OIE,
    GpAie = GPR_NEB_GP_AIE,
    GpOie = GPR_NEB_GP_OIE,
    GpLocal = GPR_NEB_GP_LOCAL,
};

enum class Acquisition : int {
    MaxVariance = GPR_ACQ_MAX_VARIANCE,
    MaxForce = GPR_ACQ_MAX_FORCE,
    Ucb = GPR_ACQ_UCB,
    Thompson = GPR_ACQ_THOMPSON,
    Imspe = GPR_ACQ_IMSPE,
    Ei = GPR_ACQ_EI,
    PriorityCascade = GPR_ACQ_PRIORITY_CASCADE,
    Tpe = GPR_ACQ_TPE,
    Psbax = GPR_ACQ_PSBAX,
};

enum class ConvNorm : int {
    L2 = GPR_NORM_L2,
    Linf = GPR_NORM_LINF,
    MaxAtom = GPR_NORM_MAX_ATOM,
};

enum class DistanceMetric : int {
    Max1dLog = GPR_DIST_MAX_1D_LOG,
    Rmsd = GPR_DIST_RMSD,
    Emd = GPR_DIST_EMD,
};

enum class ModelType : int {
    Gp = GPR_MODEL_GP,
    Tp = GPR_MODEL_TP,
};

enum class BqKernel : int {
    SquaredExponential = GPR_BQ_KERNEL_SE,
    Matern32Product = GPR_BQ_KERNEL_MATERN32_PRODUCT,
    Matern52Product = GPR_BQ_KERNEL_MATERN52_PRODUCT,
    Matern32Isotropic = GPR_BQ_KERNEL_MATERN32_ISOTROPIC,
    Matern52Isotropic = GPR_BQ_KERNEL_MATERN52_ISOTROPIC,
};

enum class BqHyperMode : int {
    Fixed = GPR_BQ_HYPER_FIXED,
    Ml = GPR_BQ_HYPER_ML,
    Map = GPR_BQ_HYPER_MAP,
    TpMarginal = GPR_BQ_HYPER_TP_MARGINAL,
    Marginalized = GPR_BQ_HYPER_MARGINALIZED,
};

enum class BqMeasure : int {
    LebesgueBox = GPR_BQ_MEASURE_LEBESGUE_BOX,
    UniformBox = GPR_BQ_MEASURE_UNIFORM_BOX,
    Gaussian = GPR_BQ_MEASURE_GAUSSIAN,
};

enum class BqBasis : int {
    FollowConfig = GPR_BQ_BASIS_FOLLOW_CONFIG,
    None = GPR_BQ_BASIS_NONE,
    Constant = GPR_BQ_BASIS_CONSTANT,
    Affine = GPR_BQ_BASIS_AFFINE,
};

enum class UncertaintyMode : int {
    Map = GPR_UQ_MAP,
    Bma = GPR_UQ_BMA,
    Laplace = GPR_UQ_LAPLACE,
    Eb = GPR_UQ_EB,
    Svgd = GPR_UQ_SVGD,
    LaplaceSlice = GPR_UQ_LAPLACE_SLICE,
};

enum class HyperparameterMode : int {
    Scg = GPR_HOPT_SCG,
    Inla = GPR_HOPT_INLA,
};

enum class HyperparameterObjective : int {
    Nlml = GPR_HOBJ_NLML,
    Loo = GPR_HOBJ_LOO,
};

enum class PeriodicBandInitial : int {
    Linear = GPR_PERIODIC_BAND_LINEAR,
    Idpp = GPR_PERIODIC_BAND_IDPP,
    Sidpp = GPR_PERIODIC_BAND_SIDPP,
};

enum class DimerStop : int {
    Unspecified = GPR_DIMER_STOP_UNSPECIFIED,
    ForceConverged = GPR_DIMER_STOP_FORCE_CONVERGED,
    MeasuredNonDescent = GPR_DIMER_STOP_MEASURED_NON_DESCENT,
    DegenerateProbe = GPR_DIMER_STOP_DEGENERATE_PROBE,
    UninformativeRotation = GPR_DIMER_STOP_UNINFORMATIVE_ROTATION,
    AlignmentLoss = GPR_DIMER_STOP_ALIGNMENT_LOSS,
    IterationBudget = GPR_DIMER_STOP_ITERATION_BUDGET,
    InteratomicCollapse = GPR_DIMER_STOP_INTERATOMIC_COLLAPSE,
    InvalidAtoms = GPR_DIMER_STOP_INVALID_ATOMS,
    OracleBudget = GPR_DIMER_STOP_ORACLE_BUDGET,
    InvalidParameters = GPR_DIMER_STOP_INVALID_PARAMETERS,
    MeasuredIndexZero = GPR_DIMER_STOP_MEASURED_INDEX_ZERO,
    UncertifiedForceStop = GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP,
};

enum class NebStatus : int {
    NotConverged = GPR_NEB_NOT_CONVERGED,
    ForceTolerance = GPR_NEB_FORCE_TOLERANCE,
    ModelNoiseFloor = GPR_NEB_MODEL_NOISE_FLOOR,
};

using AtomsConfig = gpr_atoms_config_t;
using ModelConfig = gpr_model_config_t;
using DimerConfig = gpr_dimer_config_t;
using NebConfig = gpr_neb_config_t;
using LocalBandConfig = gpr_local_band_config_t;
using PeriodicBandConfig = gpr_periodic_band_config_t;
using MinimizeConfig = gpr_minimize_config_t;
using RffSelection = gpr_rff_selection_t;
using MarginalLikelihoodReport = gpr_marginal_likelihood_report_t;
using CalibrationReport = gpr_calibration_report_t;
using NoiseFloorReport = gpr_noise_floor_report_t;
using BqConfig = gpr_bq_config_t;
using BqIntegralReport = gpr_bq_integral_report_t;
using BqLooReport = gpr_bq_loo_report_t;
using BqFitReport = gpr_bq_fit_report_t;
using DimerReport = gpr_dimer_report_t;
using NebReport = gpr_neb_report_t;
using OcinebConfig = gpr_ocineb_config_t;
using LjParams = gpr_lj_params_t;

class Error : public std::runtime_error {
public:
    Error(int status_code, std::string msg)
        : std::runtime_error(msg.empty()
                                 ? std::string(gpr_status_name(status_code))
                                 : std::move(msg)),
          status_(status_code)
    {
    }

    [[nodiscard]] int status() const noexcept
    {
        return status_;
    }
    [[nodiscard]] const char* status_name() const noexcept
    {
        return gpr_status_name(status_);
    }

private:
    int status_;
};

inline void check(int status)
{
    if (status != GPR_SUCCESS) {
        const char* msg = gpr_last_error_message();
        throw Error(status, msg ? msg : "");
    }
}

[[nodiscard]] inline std::string version()
{
    return gpr_version();
}

[[nodiscard]] inline std::tuple<int, int, int> version_components()
{
    int major = 0, minor = 0, patch = 0;
    gpr_version_components(&major, &minor, &patch);
    return {major, minor, patch};
}

[[nodiscard]] inline std::pair<int, int> abi_version()
{
    int major = 0, minor = 0;
    gpr_abi_version(&major, &minor);
    return {major, minor};
}

inline void check_abi(int major = GPR_C_ABI_MAJOR, int minor = GPR_C_ABI_MINOR)
{
    if (major == GPR_C_ABI_MAJOR && minor == GPR_C_ABI_MINOR) {
        check(GPR_ABI_CHECK());
    } else {
        check(gpr_abi_check(major, minor));
    }
}

[[nodiscard]] inline std::string last_error()
{
    return gpr_last_error();
}

[[nodiscard]] inline std::string last_error_message()
{
    return gpr_last_error_message();
}

[[nodiscard]] inline std::size_t last_error_copy(char* buf,
                                                 std::size_t capacity)
{
    return gpr_last_error_copy(buf, capacity);
}

[[nodiscard]] inline int last_status()
{
    return gpr_last_status();
}

[[nodiscard]] inline const char* status_name(int status)
{
    return gpr_status_name(status);
}

[[nodiscard]] inline AtomsConfig atoms_config_defaults()
{
    return gpr_atoms_config_defaults();
}

[[nodiscard]] inline AtomsConfig atoms_simple(int n_atoms)
{
    return gpr_atoms_simple(n_atoms);
}

[[nodiscard]] inline ModelConfig model_config_defaults()
{
    return gpr_model_config_defaults();
}

[[nodiscard]] inline BqConfig bq_config_defaults()
{
    return gpr_bq_config_defaults();
}

[[nodiscard]] inline DimerConfig dimer_config_defaults()
{
    return gpr_dimer_config_defaults();
}

[[nodiscard]] inline NebConfig neb_config_defaults()
{
    return gpr_neb_config_defaults();
}

[[nodiscard]] inline LocalBandConfig local_band_config_defaults()
{
    return gpr_local_band_config_defaults();
}

[[nodiscard]] inline PeriodicBandConfig periodic_band_config_defaults()
{
    return gpr_periodic_band_config_defaults();
}

[[nodiscard]] inline MinimizeConfig minimize_config_defaults()
{
    return gpr_minimize_config_defaults();
}

[[nodiscard]] inline OcinebConfig ocineb_config_defaults()
{
    return gpr_ocineb_config_defaults();
}

[[nodiscard]] inline DimerReport make_dimer_report(
    int max_oracle_calls = 0, double certificate_step = 0.0)
{
    DimerReport report{};
    report.struct_size = sizeof(DimerReport);
    report.max_oracle_calls = max_oracle_calls;
    report.certificate_step = certificate_step;
    return report;
}

[[nodiscard]] inline NebReport make_neb_report()
{
    NebReport report{};
    report.struct_size = sizeof(NebReport);
    return report;
}

class BayesianQuadrature {
public:
    BayesianQuadrature() = default;
    BayesianQuadrature(gpr_bq_t h, adopt_t) noexcept : handle_(h), owns_(true)
    {
    }
    BayesianQuadrature(gpr_bq_t h, borrow_t) noexcept : handle_(h), owns_(false)
    {
    }
    ~BayesianQuadrature()
    {
        reset();
    }

    BayesianQuadrature(const BayesianQuadrature&) = delete;
    BayesianQuadrature& operator=(const BayesianQuadrature&) = delete;
    BayesianQuadrature(BayesianQuadrature&& other) noexcept
        : handle_(other.handle_), owns_(other.owns_)
    {
        other.handle_ = nullptr;
        other.owns_ = false;
    }
    BayesianQuadrature& operator=(BayesianQuadrature&& other) noexcept
    {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            owns_ = other.owns_;
            other.handle_ = nullptr;
            other.owns_ = false;
        }
        return *this;
    }

    [[nodiscard]] static BayesianQuadrature create(const BqConfig& config)
    {
        gpr_bq_t h = gpr_bq_create(&config);
        if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
        return BayesianQuadrature(h, adopt);
    }

    void reset() noexcept
    {
        if (handle_ && owns_) gpr_bq_destroy(handle_);
        handle_ = nullptr;
        owns_ = false;
    }

    void reset(const BqConfig& config)
    {
        check(gpr_bq_reset(handle_, &config));
    }

    /// Return the raw handle and leave the wrapper empty. When the wrapper
    /// owned the handle, the caller now owns it and must pass it to
    /// gpr_bq_destroy; a borrowed handle stays with its owner.
    [[nodiscard]] gpr_bq_t release() noexcept
    {
        gpr_bq_t h = handle_;
        handle_ = nullptr;
        owns_ = false;
        return h;
    }

    [[nodiscard]] bool owns() const noexcept
    {
        return owns_;
    }
    [[nodiscard]] gpr_bq_t handle() const noexcept
    {
        return handle_;
    }
    [[nodiscard]] explicit operator bool() const noexcept
    {
        return handle_ != nullptr;
    }

    /// Each query throws Error with Status::NullHandle on a moved-from or
    /// released wrapper, where the C query would return an indistinguishable 0.
    [[nodiscard]] int dimension() const
    {
        return checked_count(gpr_bq_dimension(require_handle()));
    }
    [[nodiscard]] int n_observations() const
    {
        return checked_count(gpr_bq_n_observations(require_handle()));
    }
    [[nodiscard]] int n_lengthscales() const
    {
        return checked_count(gpr_bq_n_lengthscales(require_handle()));
    }

    void train(const std::vector<double>& x, const std::vector<double>& y,
               const std::vector<double>& noise_var, int n_obs, int n_dims)
    {
        check(gpr_bq_train_checked(handle_, x.data(), x.size(), y.data(),
                                   y.size(), optional_data(noise_var),
                                   noise_var.size(), n_obs, n_dims));
    }

    void train_bounded(const std::vector<double>& x,
                       const std::vector<double>& y,
                       const std::vector<double>& noise_var,
                       const std::vector<double>& lower,
                       const std::vector<double>& upper, int n_obs, int n_dims)
    {
        check(gpr_bq_train_bounded_checked(
            handle_, x.data(), x.size(), y.data(), y.size(),
            optional_data(noise_var), noise_var.size(), lower.data(),
            lower.size(), upper.data(), upper.size(), n_obs, n_dims));
    }

    void append(const std::vector<double>& x, const std::vector<double>& y,
                const std::vector<double>& noise_var, int n_new, int n_dims,
                bool refit)
    {
        check(gpr_bq_append_checked(handle_, x.data(), x.size(), y.data(),
                                    y.size(), optional_data(noise_var),
                                    noise_var.size(), n_new, n_dims,
                                    refit ? 1 : 0));
    }

    [[nodiscard]] std::pair<BqFitReport, std::vector<double>>
    fit_hyperparameters(BqHyperMode mode)
    {
        std::vector<double> scales(static_cast<std::size_t>(n_lengthscales()));
        BqFitReport report{};
        check(gpr_bq_fit_hyperparameters_checked(
            handle_, static_cast<gpr_bq_hyper_mode_t>(mode), &report,
            scales.data(), scales.size()));
        return {report, std::move(scales)};
    }

    [[nodiscard]] std::vector<double> lengthscales() const
    {
        std::vector<double> out(static_cast<std::size_t>(n_lengthscales()));
        check(gpr_bq_get_lengthscales_checked(handle_, out.data(), out.size()));
        return out;
    }
    void set_lengthscales(const std::vector<double>& values)
    {
        check(gpr_bq_set_lengthscales_checked(handle_, values.data(),
                                              values.size()));
    }
    [[nodiscard]] double magn_sigma2() const
    {
        double out = 0.0;
        check(gpr_bq_get_magn_sigma2(handle_, &out));
        return out;
    }
    void set_magn_sigma2(double value)
    {
        check(gpr_bq_set_magn_sigma2(handle_, value));
    }
    [[nodiscard]] double extra_sigma2() const
    {
        double out = 0.0;
        check(gpr_bq_get_extra_sigma2(handle_, &out));
        return out;
    }
    void set_extra_sigma2(double value)
    {
        check(gpr_bq_set_extra_sigma2(handle_, value));
    }

    [[nodiscard]] std::pair<std::vector<double>, std::vector<double>> predict(
        const std::vector<double>& x, int n_queries, int n_dims) const
    {
        std::vector<double> mean(static_cast<std::size_t>(n_queries));
        std::vector<double> var(static_cast<std::size_t>(n_queries));
        check(gpr_bq_predict_batch_checked(handle_, x.data(), x.size(),
                                           mean.data(), mean.size(), var.data(),
                                           var.size(), n_queries, n_dims));
        return {std::move(mean), std::move(var)};
    }

    [[nodiscard]] std::vector<double> kernel_mean(
        const std::vector<double>& lower, const std::vector<double>& upper,
        const std::vector<double>& x, int n_points, int n_dims) const
    {
        std::vector<double> out(static_cast<std::size_t>(n_points));
        check(gpr_bq_kernel_mean_checked(handle_, lower.data(), lower.size(),
                                         upper.data(), upper.size(),
                                         optional_data(x), x.size(), n_points,
                                         n_dims, out.data(), out.size()));
        return out;
    }

    [[nodiscard]] double kernel_double_integral(
        const std::vector<double>& lower, const std::vector<double>& upper,
        int n_dims) const
    {
        double out = 0.0;
        check(gpr_bq_kernel_double_integral_checked(
            handle_, lower.data(), lower.size(), upper.data(), upper.size(),
            n_dims, &out));
        return out;
    }

    [[nodiscard]] std::pair<double, double> integrate(
        const std::vector<double>& lower, const std::vector<double>& upper,
        int n_dims) const
    {
        double mean = 0.0, variance = 0.0;
        check(gpr_bq_integrate_checked(handle_, lower.data(), lower.size(),
                                       upper.data(), upper.size(), n_dims,
                                       &mean, &variance));
        return {mean, variance};
    }

    [[nodiscard]] BqIntegralReport integrate_report(
        const std::vector<double>& lower, const std::vector<double>& upper,
        int n_dims) const
    {
        BqIntegralReport report{};
        check(gpr_bq_integrate_report_checked(handle_, lower.data(),
                                              lower.size(), upper.data(),
                                              upper.size(), n_dims, &report));
        return report;
    }

    void set_basis(BqBasis basis)
    {
        check(gpr_bq_set_basis(handle_, static_cast<int>(basis)));
    }

    [[nodiscard]] BqBasis basis() const
    {
        int value = 0;
        check(gpr_bq_get_basis(handle_, &value));
        return static_cast<BqBasis>(value);
    }

    [[nodiscard]] std::tuple<double, double, double> integrate_measure(
        BqMeasure kind, const std::vector<double>& lower,
        const std::vector<double>& upper, const std::vector<double>& mean,
        const std::vector<double>& covariance, int n_dims) const
    {
        double integral = 0.0;
        double variance = 0.0;
        double mass = 0.0;
        check(gpr_bq_integrate_measure_checked(
            handle_, static_cast<int>(kind), lower.data(), lower.size(),
            upper.data(), upper.size(), mean.data(), mean.size(),
            covariance.data(), covariance.size(), n_dims, &integral, &variance,
            &mass));
        return {integral, variance, mass};
    }

    [[nodiscard]] gpr_bq_uncertainty_t integrate_uncertainty(
        BqMeasure kind, const std::vector<double>& lower,
        const std::vector<double>& upper, const std::vector<double>& mean,
        const std::vector<double>& covariance, int n_dims) const
    {
        gpr_bq_uncertainty_t report{};
        check(gpr_bq_integrate_uncertainty_checked(
            handle_, static_cast<int>(kind), lower.data(), lower.size(),
            upper.data(), upper.size(), mean.data(), mean.size(),
            covariance.data(), covariance.size(), n_dims, &report));
        return report;
    }

    [[nodiscard]] std::pair<std::vector<double>, std::vector<double>>
    integrate_cumulative(const std::vector<double>& lower,
                         const std::vector<double>& upper_limits, int n_limits,
                         int n_dims) const
    {
        std::vector<double> mean(static_cast<std::size_t>(n_limits));
        std::vector<double> covariance(static_cast<std::size_t>(n_limits) *
                                       static_cast<std::size_t>(n_limits));
        check(gpr_bq_integrate_cumulative_checked(
            handle_, lower.data(), lower.size(), upper_limits.data(),
            upper_limits.size(), n_limits, n_dims, mean.data(), mean.size(),
            covariance.data(), covariance.size()));
        return {std::move(mean), std::move(covariance)};
    }

    [[nodiscard]] std::vector<double> sample_cumulative(
        const std::vector<double>& lower,
        const std::vector<double>& upper_limits, int n_limits, int n_dims,
        int n_draws, std::uint64_t seed) const
    {
        std::vector<double> draws(static_cast<std::size_t>(n_limits) *
                                  static_cast<std::size_t>(n_draws));
        check(gpr_bq_sample_cumulative_checked(
            handle_, lower.data(), lower.size(), upper_limits.data(),
            upper_limits.size(), n_limits, n_dims, n_draws, seed, draws.data(),
            draws.size()));
        return draws;
    }

    [[nodiscard]] std::vector<double> candidate_variance_reduction(
        const std::vector<double>& lower, const std::vector<double>& upper,
        const std::vector<double>& candidates,
        const std::vector<double>& candidate_noise_var, int n_candidates,
        int n_dims) const
    {
        std::vector<double> out(static_cast<std::size_t>(n_candidates));
        const double* noise = optional_data(candidate_noise_var);
        check(gpr_bq_candidate_variance_reduction_checked(
            handle_, lower.data(), lower.size(), upper.data(), upper.size(),
            candidates.data(), candidates.size(), noise,
            candidate_noise_var.size(), n_candidates, n_dims, out.data(),
            out.size()));
        return out;
    }

    [[nodiscard]] std::pair<std::vector<int>, std::vector<double>>
    select_batch_candidates(const std::vector<double>& lower,
                            const std::vector<double>& upper,
                            const std::vector<double>& candidates,
                            const std::vector<double>& candidate_noise_var,
                            int n_candidates, int n_dims, int batch_size) const
    {
        std::vector<int> indices(static_cast<std::size_t>(batch_size));
        std::vector<double> reductions(static_cast<std::size_t>(batch_size));
        const double* noise = optional_data(candidate_noise_var);
        check(gpr_bq_select_batch_candidates_checked(
            handle_, lower.data(), lower.size(), upper.data(), upper.size(),
            candidates.data(), candidates.size(), noise,
            candidate_noise_var.size(), n_candidates, n_dims, batch_size,
            indices.data(), indices.size(), reductions.data(),
            reductions.size()));
        return {std::move(indices), std::move(reductions)};
    }

    [[nodiscard]] CalibrationReport calibrate_loo(double nominal) const
    {
        CalibrationReport report{};
        check(gpr_bq_calibrate_loo_checked(handle_, nominal, &report));
        return report;
    }

    [[nodiscard]] std::pair<BqLooReport, std::vector<double>>
    calibrate_loo_scores(double nominal) const
    {
        BqLooReport report{};
        std::vector<double> z(static_cast<std::size_t>(n_observations()));
        check(gpr_bq_calibrate_loo_scores_checked(handle_, nominal, &report,
                                                  z.data(), z.size()));
        z.resize(report.z_score_count);
        return {report, std::move(z)};
    }

private:
    /// An absent optional buffer is NULL with length 0. A cleared vector keeps
    /// its allocation, so its data() is not NULL.
    static const double* optional_data(const std::vector<double>& values)
    {
        return values.empty() ? nullptr : values.data();
    }

    gpr_bq_t require_handle() const
    {
        if (!handle_) {
            throw Error(GPR_ERR_NULL_HANDLE,
                        "BayesianQuadrature wrapper holds no handle");
        }
        return handle_;
    }

    static int checked_count(int value)
    {
        if (value < 0) throw Error(gpr_last_status(), gpr_last_error_message());
        return value;
    }

    gpr_bq_t handle_ = nullptr;
    bool owns_ = false;
};

class Atoms {
public:
    Atoms() = default;
    Atoms(gpr_atoms_t h, adopt_t) noexcept : handle_(h), owns_(true) { }
    Atoms(gpr_atoms_t h, borrow_t) noexcept : handle_(h), owns_(false) { }
    ~Atoms()
    {
        reset();
    }

    Atoms(const Atoms&) = delete;
    Atoms& operator=(const Atoms&) = delete;
    Atoms(Atoms&& other) noexcept : handle_(other.handle_), owns_(other.owns_)
    {
        other.handle_ = nullptr;
        other.owns_ = false;
    }
    Atoms& operator=(Atoms&& other) noexcept
    {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            owns_ = other.owns_;
            other.handle_ = nullptr;
            other.owns_ = false;
        }
        return *this;
    }

    [[nodiscard]] static Atoms simple(int n_atoms)
    {
        gpr_atoms_t h = gpr_atoms_create_simple(n_atoms);
        if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
        return Atoms(h, adopt);
    }

    [[nodiscard]] static Atoms create(const AtomsConfig& config)
    {
        gpr_atoms_t h = gpr_atoms_create(&config);
        if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
        return Atoms(h, adopt);
    }

    void reset() noexcept
    {
        if (handle_ && owns_) {
            gpr_atoms_destroy(handle_);
        }
        handle_ = nullptr;
        owns_ = false;
    }

    [[nodiscard]] gpr_atoms_t release() noexcept
    {
        gpr_atoms_t h = handle_;
        handle_ = nullptr;
        owns_ = false;
        return h;
    }

    [[nodiscard]] bool owns() const noexcept
    {
        return owns_;
    }
    [[nodiscard]] gpr_atoms_t handle() const noexcept
    {
        return handle_;
    }
    [[nodiscard]] explicit operator bool() const noexcept
    {
        return handle_ != nullptr;
    }

    [[nodiscard]] int n_moving() const
    {
        return gpr_atoms_n_moving(handle_);
    }
    [[nodiscard]] int n_pairtypes() const
    {
        return gpr_atoms_n_pairtypes(handle_);
    }

private:
    gpr_atoms_t handle_ = nullptr;
    bool owns_ = false;
};

class Potential {
public:
    Potential() = default;
    Potential(gpr_potential_t h, adopt_t) noexcept : handle_(h), owns_(true) { }
    Potential(gpr_potential_t h, borrow_t) noexcept : handle_(h), owns_(false)
    {
    }
    ~Potential()
    {
        reset();
    }

    Potential(const Potential&) = delete;
    Potential& operator=(const Potential&) = delete;
    Potential(Potential&& other) noexcept
        : handle_(other.handle_), owns_(other.owns_)
    {
        other.handle_ = nullptr;
        other.owns_ = false;
    }
    Potential& operator=(Potential&& other) noexcept
    {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            owns_ = other.owns_;
            other.handle_ = nullptr;
            other.owns_ = false;
        }
        return *this;
    }

    [[nodiscard]] static Potential from_force(gpr_force_fn fn,
                                              void* user_data = nullptr)
    {
        gpr_potential_t h = gpr_potential_from_force(fn, user_data);
        if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
        return Potential(h, adopt);
    }

    [[nodiscard]] static Potential from_force_with_uncertainty(
        gpr_force_with_uncertainty_fn fn, void* user_data = nullptr)
    {
        gpr_potential_t h =
            gpr_potential_from_force_with_uncertainty(fn, user_data);
        if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
        return Potential(h, adopt);
    }

    void reset() noexcept
    {
        if (handle_ && owns_) {
            gpr_potential_destroy(handle_);
        }
        handle_ = nullptr;
        owns_ = false;
    }

    [[nodiscard]] gpr_potential_t release() noexcept
    {
        gpr_potential_t h = handle_;
        handle_ = nullptr;
        owns_ = false;
        return h;
    }

    [[nodiscard]] bool owns() const noexcept
    {
        return owns_;
    }
    [[nodiscard]] gpr_potential_t handle() const noexcept
    {
        return handle_;
    }
    [[nodiscard]] explicit operator bool() const noexcept
    {
        return handle_ != nullptr;
    }

    void force(long n_atoms, const double* R, const int* atomic_nrs, double* F,
               double* energy, double* energy_noise_rms = nullptr,
               const double* box = nullptr) const
    {
        const double zero_box[9] = {0.0, 0.0, 0.0, 0.0, 0.0,
                                    0.0, 0.0, 0.0, 0.0};
        check(gpr_potential_force(handle_, n_atoms, R, atomic_nrs, F, energy,
                                  energy_noise_rms, box ? box : zero_box));
    }

    void force_with_uncertainty(long n_atoms, const double* R,
                                const int* atomic_nrs, double* F,
                                double* energy,
                                double* energy_noise_rms = nullptr,
                                double* force_noise_rms = nullptr,
                                const double* box = nullptr) const
    {
        const double zero_box[9] = {0.0, 0.0, 0.0, 0.0, 0.0,
                                    0.0, 0.0, 0.0, 0.0};
        check(gpr_potential_force_with_uncertainty(
            handle_, n_atoms, R, atomic_nrs, F, energy, energy_noise_rms,
            force_noise_rms, box ? box : zero_box));
    }

private:
    gpr_potential_t handle_ = nullptr;
    bool owns_ = false;
};

class Model {
public:
    Model() = default;
    Model(gpr_model_t h, adopt_t) noexcept : handle_(h), owns_(true) { }
    Model(gpr_model_t h, borrow_t) noexcept : handle_(h), owns_(false) { }
    ~Model()
    {
        reset();
    }

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&& other) noexcept : handle_(other.handle_), owns_(other.owns_)
    {
        other.handle_ = nullptr;
        other.owns_ = false;
    }
    Model& operator=(Model&& other) noexcept
    {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            owns_ = other.owns_;
            other.handle_ = nullptr;
            other.owns_ = false;
        }
        return *this;
    }

    [[nodiscard]] static Model create(ModelType type = ModelType::Gp)
    {
        gpr_model_t h = gpr_model_create(static_cast<gpr_model_type_t>(type));
        if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
        return Model(h, adopt);
    }

    void reset() noexcept
    {
        if (handle_ && owns_) {
            gpr_model_destroy(handle_);
        }
        handle_ = nullptr;
        owns_ = false;
    }

    [[nodiscard]] gpr_model_t release() noexcept
    {
        gpr_model_t h = handle_;
        handle_ = nullptr;
        owns_ = false;
        return h;
    }

    [[nodiscard]] bool owns() const noexcept
    {
        return owns_;
    }
    [[nodiscard]] gpr_model_t handle() const noexcept
    {
        return handle_;
    }
    [[nodiscard]] explicit operator bool() const noexcept
    {
        return handle_ != nullptr;
    }

    [[nodiscard]] ModelType type() const
    {
        return static_cast<ModelType>(gpr_model_type(handle_));
    }

    void init(const ModelConfig& config, const Atoms& atoms)
    {
        check(gpr_model_init(handle_, &config, atoms.handle()));
    }

    void train(const double* R, std::size_t R_len, const double* E,
               std::size_t E_len, const double* G, std::size_t G_len, int n_obs,
               int n_coords)
    {
        check(gpr_model_train_checked(handle_, R, R_len, E, E_len, G, G_len,
                                      n_obs, n_coords));
    }

    void train(const std::vector<double>& R, const std::vector<double>& E,
               const std::vector<double>& G, int n_obs, int n_coords)
    {
        train(R.data(), R.size(), E.data(), E.size(), G.data(), G.size(), n_obs,
              n_coords);
    }

    void train_unchecked(const double* R, const double* E, const double* G,
                         int n_obs, int n_coords)
    {
        check(gpr_model_train(handle_, R, E, G, n_obs, n_coords));
    }

    [[nodiscard]] std::pair<MarginalLikelihoodReport, std::vector<double>>
    train_marginal_likelihood(const double* R, std::size_t R_len,
                              const double* E, std::size_t E_len,
                              const double* G, std::size_t G_len, int n_obs,
                              int n_coords)
    {
        const int n_scales = n_lengthscales();
        if (n_scales < 0)
            throw Error(gpr_last_status(), gpr_last_error_message());
        std::vector<double> lengthscales(static_cast<std::size_t>(n_scales));
        MarginalLikelihoodReport report{};
        check(gpr_model_train_marginal_likelihood_checked(
            handle_, R, R_len, E, E_len, G, G_len, n_obs, n_coords, &report,
            lengthscales.data(), lengthscales.size()));
        return {report, std::move(lengthscales)};
    }

    [[nodiscard]] std::pair<MarginalLikelihoodReport, std::vector<double>>
    train_marginal_likelihood(const std::vector<double>& R,
                              const std::vector<double>& E,
                              const std::vector<double>& G, int n_obs,
                              int n_coords)
    {
        return train_marginal_likelihood(R.data(), R.size(), E.data(), E.size(),
                                         G.data(), G.size(), n_obs, n_coords);
    }

    void update(const double* R_new, std::size_t R_len, const double* E_new,
                std::size_t E_len, const double* G_new, std::size_t G_len,
                int n_new, int n_coords)
    {
        check(gpr_model_update_checked(handle_, R_new, R_len, E_new, E_len,
                                       G_new, G_len, n_new, n_coords));
    }

    void update(const std::vector<double>& R_new,
                const std::vector<double>& E_new,
                const std::vector<double>& G_new, int n_new, int n_coords)
    {
        update(R_new.data(), R_new.size(), E_new.data(), E_new.size(),
               G_new.data(), G_new.size(), n_new, n_coords);
    }

    void update_unchecked(const double* R_new, const double* E_new,
                          const double* G_new, int n_new, int n_coords)
    {
        check(gpr_model_update(handle_, R_new, E_new, G_new, n_new, n_coords));
    }

    void append_fixed(const double* R_new, std::size_t R_len,
                      const double* E_new, std::size_t E_len,
                      const double* G_new, std::size_t G_len, int n_new,
                      int n_coords)
    {
        check(gpr_model_append_fixed_checked(handle_, R_new, R_len, E_new,
                                             E_len, G_new, G_len, n_new,
                                             n_coords));
    }

    void append_fixed(const std::vector<double>& R_new,
                      const std::vector<double>& E_new,
                      const std::vector<double>& G_new, int n_new, int n_coords)
    {
        append_fixed(R_new.data(), R_new.size(), E_new.data(), E_new.size(),
                     G_new.data(), G_new.size(), n_new, n_coords);
    }

    [[nodiscard]] CalibrationReport calibrate_forces(
        const double* R_holdout, std::size_t R_len, const double* G_true,
        std::size_t G_len, int n_holdout, int n_coords,
        double nominal_probability) const
    {
        CalibrationReport report{};
        check(gpr_model_calibrate_forces_checked(
            handle_, R_holdout, R_len, G_true, G_len, n_holdout, n_coords,
            nominal_probability, &report));
        return report;
    }

    [[nodiscard]] CalibrationReport calibrate_forces(
        const std::vector<double>& R_holdout, const std::vector<double>& G_true,
        int n_holdout, int n_coords, double nominal_probability) const
    {
        return calibrate_forces(R_holdout.data(), R_holdout.size(),
                                G_true.data(), G_true.size(), n_holdout,
                                n_coords, nominal_probability);
    }

    [[nodiscard]] CalibrationReport calibrate_loo(
        double nominal_probability) const
    {
        CalibrationReport report{};
        check(gpr_model_calibrate_loo_checked(handle_, nominal_probability,
                                              &report));
        return report;
    }

    void predict(const double* R_query, std::size_t R_len, double* E_out,
                 double* G_out, std::size_t G_len, int n_coords) const
    {
        check(gpr_model_predict_checked(handle_, R_query, R_len, E_out, G_out,
                                        G_len, n_coords));
    }

    std::pair<double, std::vector<double>> predict(
        const std::vector<double>& R_query) const
    {
        const int n_coords = static_cast<int>(R_query.size());
        double e = 0.0;
        std::vector<double> g(static_cast<std::size_t>(n_coords));
        predict(R_query.data(), R_query.size(), &e, g.data(), g.size(),
                n_coords);
        return {e, std::move(g)};
    }

    void predict_unchecked(const double* R_query, double* E_out, double* G_out,
                           int n_coords) const
    {
        check(gpr_model_predict(handle_, R_query, E_out, G_out, n_coords));
    }

    void predict_variance(const double* R_query, std::size_t R_len,
                          double* var_E_out, double* var_G_out,
                          std::size_t var_G_len, int n_coords) const
    {
        check(gpr_model_predict_variance_checked(handle_, R_query, R_len,
                                                 var_E_out, var_G_out,
                                                 var_G_len, n_coords));
    }

    std::pair<double, std::vector<double>> predict_variance(
        const std::vector<double>& R_query) const
    {
        const int n_coords = static_cast<int>(R_query.size());
        double ve = 0.0;
        std::vector<double> vg(static_cast<std::size_t>(n_coords));
        predict_variance(R_query.data(), R_query.size(), &ve, vg.data(),
                         vg.size(), n_coords);
        return {ve, std::move(vg)};
    }

    void predict_variance_unchecked(const double* R_query, double* var_E_out,
                                    double* var_G_out, int n_coords) const
    {
        check(gpr_model_predict_variance(handle_, R_query, var_E_out, var_G_out,
                                         n_coords));
    }

    void predict_full(const double* R_query, std::size_t R_len, double* E_out,
                      double* G_out, std::size_t G_len, double* var_E_out,
                      double* var_G_out, std::size_t var_G_len,
                      int n_coords) const
    {
        check(gpr_model_predict_full_checked(handle_, R_query, R_len, E_out,
                                             G_out, G_len, var_E_out, var_G_out,
                                             var_G_len, n_coords));
    }

    void predict_full_unchecked(const double* R_query, double* E_out,
                                double* G_out, double* var_E_out,
                                double* var_G_out, int n_coords) const
    {
        check(gpr_model_predict_full(handle_, R_query, E_out, G_out, var_E_out,
                                     var_G_out, n_coords));
    }

    void predict_batch(const double* R_queries, std::size_t R_len,
                       double* E_out, std::size_t E_len, double* G_out,
                       std::size_t G_len, double* var_E_out,
                       std::size_t var_E_len, double* var_G_out,
                       std::size_t var_G_len, int n_queries, int n_coords) const
    {
        check(gpr_model_predict_batch_checked(
            handle_, R_queries, R_len, E_out, E_len, G_out, G_len, var_E_out,
            var_E_len, var_G_out, var_G_len, n_queries, n_coords));
    }

    void predict_batch_unchecked(const double* R_queries, double* E_out,
                                 double* G_out, double* var_E_out,
                                 double* var_G_out, int n_queries,
                                 int n_coords) const
    {
        check(gpr_model_predict_batch(handle_, R_queries, E_out, G_out,
                                      var_E_out, var_G_out, n_queries,
                                      n_coords));
    }

    [[nodiscard]] std::vector<double> predict_hessian(
        const std::vector<double>& R_query) const
    {
        const int n_coords = static_cast<int>(R_query.size());
        std::vector<double> H(static_cast<std::size_t>(n_coords) * n_coords);
        check(gpr_model_predict_hessian(handle_, R_query.data(), H.data(),
                                        n_coords));
        return H;
    }

    void predict_hessian_action(const double* R_query, std::size_t R_len,
                                const double* v, std::size_t v_len,
                                double* Hv_out, std::size_t Hv_len,
                                int n_coords) const
    {
        check(gpr_model_predict_hessian_action_checked(
            handle_, R_query, R_len, v, v_len, Hv_out, Hv_len, n_coords));
    }

    [[nodiscard]] std::vector<double> predict_hessian_action(
        const std::vector<double>& R_query, const std::vector<double>& v) const
    {
        const int n_coords = static_cast<int>(R_query.size());
        std::vector<double> hv(static_cast<std::size_t>(n_coords));
        predict_hessian_action(R_query.data(), R_query.size(), v.data(),
                               v.size(), hv.data(), hv.size(), n_coords);
        return hv;
    }

    void predict_hessian_action_unchecked(const double* R_query,
                                          const double* v, double* Hv_out,
                                          int n_coords) const
    {
        check(gpr_model_predict_hessian_action(handle_, R_query, v, Hv_out,
                                               n_coords));
    }

    void predict_energy_variance_interval(const double* R_queries,
                                          std::size_t R_len, double* lower,
                                          std::size_t lower_len, double* upper,
                                          std::size_t upper_len, int n_queries,
                                          int n_coords) const
    {
        check(gpr_model_predict_energy_variance_interval_checked(
            handle_, R_queries, R_len, n_queries, n_coords, lower, lower_len,
            upper, upper_len));
    }

    /// Certified [lower, upper] energy-variance enclosures, one pair per
    /// query row of the contiguous n_queries * n_coords array.
    [[nodiscard]] std::pair<std::vector<double>, std::vector<double>>
    predict_energy_variance_interval(const std::vector<double>& R_queries,
                                     int n_coords) const
    {
        const int n_queries =
            n_coords > 0 ? static_cast<int>(R_queries.size() /
                                            static_cast<std::size_t>(n_coords))
                         : 0;
        std::vector<double> lower(static_cast<std::size_t>(n_queries));
        std::vector<double> upper(static_cast<std::size_t>(n_queries));
        predict_energy_variance_interval(
            R_queries.data(), R_queries.size(), lower.data(), lower.size(),
            upper.data(), upper.size(), n_queries, n_coords);
        return {std::move(lower), std::move(upper)};
    }

    void predict_energy_variance_interval_unchecked(const double* R_queries,
                                                    double* lower,
                                                    double* upper,
                                                    int n_queries,
                                                    int n_coords) const
    {
        check(gpr_model_predict_energy_variance_interval(
            handle_, R_queries, n_queries, n_coords, lower, upper));
    }

    [[nodiscard]] NoiseFloorReport noise_floor_report() const
    {
        NoiseFloorReport out{};
        check(gpr_model_get_noise_floor_report(handle_, &out));
        return out;
    }

    [[nodiscard]] bool prediction_supported(
        const std::vector<double>& R_query) const
    {
        int supported = 0;
        check(gpr_model_prediction_supported_checked(
            handle_, R_query.data(), R_query.size(),
            static_cast<int>(R_query.size()), &supported));
        return supported != 0;
    }

    [[nodiscard]] bool prediction_supported_unchecked(const double* R_query,
                                                      int n_coords) const
    {
        int supported = 0;
        check(gpr_model_prediction_supported(handle_, R_query, n_coords,
                                             &supported));
        return supported != 0;
    }

    int prediction_factors(const double* R_query, int n_coords, double* energy,
                           double* scale, double* mean, double* kstar,
                           double* weights, int capacity) const
    {
        int order = 0;
        check(gpr_model_prediction_factors(handle_, R_query, n_coords, energy,
                                           scale, mean, kstar, weights,
                                           capacity, &order));
        return order;
    }

    /// Optimizer iterations of the last train: with rgmin the SCG steps plus
    /// the L-BFGS fallback steps, with the builtin SCG the SCG steps only.
    [[nodiscard]] int fit_iterations() const
    {
        return gpr_model_fit_iterations(handle_);
    }

    [[nodiscard]] int fit_restarts() const
    {
        int out = 0;
        check(gpr_model_fit_restarts(handle_, &out));
        return out;
    }

    [[nodiscard]] std::string fit_stop_reason() const
    {
        return gpr_model_fit_stop_reason(handle_);
    }

    [[nodiscard]] int n_lengthscales() const
    {
        return gpr_model_n_lengthscales(handle_);
    }

    [[nodiscard]] std::vector<double> lengthscales() const
    {
        const int n = n_lengthscales();
        if (n < 0) throw Error(gpr_last_status(), gpr_last_error_message());
        std::vector<double> out(static_cast<std::size_t>(n));
        if (n > 0) check(gpr_model_get_lengthscales(handle_, out.data()));
        return out;
    }

    void set_lengthscales(const std::vector<double>& values)
    {
        check(gpr_model_set_lengthscales(handle_, values.data(),
                                         static_cast<int>(values.size())));
    }

    [[nodiscard]] double magn_sigma2() const
    {
        double out = 0.0;
        check(gpr_model_get_magn_sigma2(handle_, &out));
        return out;
    }

    void set_magn_sigma2(double value)
    {
        check(gpr_model_set_magn_sigma2(handle_, value));
    }

    [[nodiscard]] double sigma2() const
    {
        double out = 0.0;
        check(gpr_model_get_sigma2(handle_, &out));
        return out;
    }

    void set_sigma2(double value)
    {
        check(gpr_model_set_sigma2(handle_, value));
    }

    void set_rff_features(int n_features, double force_tol_fraction = 0.0)
    {
        check(gpr_model_set_rff_features(handle_, n_features,
                                         force_tol_fraction));
    }

    [[nodiscard]] RffSelection rff_selection() const
    {
        RffSelection out{};
        check(gpr_model_get_rff_selection(handle_, &out));
        return out;
    }

    [[nodiscard]] double jitter() const
    {
        double out = 0.0;
        check(gpr_model_get_jitter(handle_, &out));
        return out;
    }

    [[nodiscard]] int n_observations() const
    {
        return gpr_model_n_observations(handle_);
    }

    [[nodiscard]] std::vector<double> alpha(int capacity) const
    {
        std::vector<double> out(static_cast<std::size_t>(capacity));
        check(gpr_model_get_alpha(handle_, out.data(), capacity));
        return out;
    }

    [[nodiscard]] double tp_prefactor() const
    {
        double out = 0.0;
        check(gpr_model_tp_prefactor(handle_, &out));
        return out;
    }

private:
    gpr_model_t handle_ = nullptr;
    bool owns_ = false;
};

class NebResult {
public:
    NebResult() = default;
    NebResult(gpr_neb_t h, adopt_t) noexcept : handle_(h), owns_(true) { }
    NebResult(gpr_neb_t h, borrow_t) noexcept : handle_(h), owns_(false) { }
    ~NebResult()
    {
        reset();
    }

    NebResult(const NebResult&) = delete;
    NebResult& operator=(const NebResult&) = delete;
    NebResult(NebResult&& other) noexcept
        : handle_(other.handle_), owns_(other.owns_)
    {
        other.handle_ = nullptr;
        other.owns_ = false;
    }
    NebResult& operator=(NebResult&& other) noexcept
    {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            owns_ = other.owns_;
            other.handle_ = nullptr;
            other.owns_ = false;
        }
        return *this;
    }

    void reset() noexcept
    {
        if (handle_ && owns_) {
            gpr_neb_result_destroy(handle_);
        }
        handle_ = nullptr;
        owns_ = false;
    }

    [[nodiscard]] gpr_neb_t release() noexcept
    {
        gpr_neb_t h = handle_;
        handle_ = nullptr;
        owns_ = false;
        return h;
    }

    [[nodiscard]] bool owns() const noexcept
    {
        return owns_;
    }
    [[nodiscard]] gpr_neb_t handle() const noexcept
    {
        return handle_;
    }
    [[nodiscard]] explicit operator bool() const noexcept
    {
        return handle_ != nullptr;
    }

    [[nodiscard]] bool converged() const
    {
        return gpr_neb_result_converged(handle_) != 0;
    }

    [[nodiscard]] NebStatus convergence_status() const
    {
        return static_cast<NebStatus>(
            gpr_neb_result_convergence_status(handle_));
    }

    [[nodiscard]] int oracle_calls() const
    {
        return gpr_neb_result_oracle_calls(handle_);
    }

    [[nodiscard]] int outer_iterations() const
    {
        return gpr_neb_result_outer_iterations(handle_);
    }

    [[nodiscard]] double barrier() const
    {
        return gpr_neb_result_barrier(handle_);
    }

    [[nodiscard]] int max_energy_image() const
    {
        return gpr_neb_result_max_energy_image(handle_);
    }

    [[nodiscard]] int n_images() const
    {
        return gpr_neb_result_n_images(handle_);
    }

    [[nodiscard]] std::vector<double> image_positions(int image_idx,
                                                      int n_coords) const
    {
        std::vector<double> out(static_cast<std::size_t>(n_coords));
        check(gpr_neb_result_image_positions(handle_, image_idx, out.data(),
                                             n_coords));
        return out;
    }

    [[nodiscard]] double image_energy(int image_idx) const
    {
        double e = 0.0;
        check(gpr_neb_result_image_energy(handle_, image_idx, &e));
        return e;
    }

    [[nodiscard]] std::vector<double> all_energies() const
    {
        const int n = n_images();
        std::vector<double> out(static_cast<std::size_t>(n));
        if (n > 0) check(gpr_neb_result_all_energies(handle_, out.data(), n));
        return out;
    }

    [[nodiscard]] NebReport report() const
    {
        NebReport rep = make_neb_report();
        check(gpr_neb_result_report(handle_, &rep));
        return rep;
    }

private:
    gpr_neb_t handle_ = nullptr;
    bool owns_ = false;
};

inline void dimer_search(gpr_force_fn force_fn, void* user_data,
                         const Atoms& atoms, const double* R_init,
                         const double* orient_init, const DimerConfig& config,
                         const double* R_obs, const double* E_obs,
                         const double* G_obs, int n_init_obs, double* R_saddle,
                         double* E_saddle, double* orient_out = nullptr,
                         double* curvature = nullptr,
                         int* n_force_calls = nullptr,
                         int* n_gp_calls = nullptr)
{
    check(gpr_dimer_search(force_fn, user_data, atoms.handle(), R_init,
                           orient_init, &config, R_obs, E_obs, G_obs,
                           n_init_obs, R_saddle, E_saddle, orient_out,
                           curvature, n_force_calls, n_gp_calls));
}

inline void dimer_search_potential(
    const Potential& pot, const Atoms& atoms, const double* R_init,
    const double* orient_init, const DimerConfig& config, const double* R_obs,
    const double* E_obs, const double* G_obs, int n_init_obs, double* R_saddle,
    double* E_saddle, double* orient_out = nullptr, double* curvature = nullptr,
    int* n_force_calls = nullptr, int* n_gp_calls = nullptr)
{
    check(gpr_dimer_search_potential(pot.handle(), atoms.handle(), R_init,
                                     orient_init, &config, R_obs, E_obs, G_obs,
                                     n_init_obs, R_saddle, E_saddle, orient_out,
                                     curvature, n_force_calls, n_gp_calls));
}

inline void dimer_search_report(const Potential& pot, const Atoms& atoms,
                                const double* R_init, const double* orient_init,
                                const DimerConfig& config, const double* R_obs,
                                const double* E_obs, const double* G_obs,
                                int n_init_obs, double* R_saddle,
                                double* E_saddle, double* orient_out,
                                DimerReport& report)
{
    if (report.struct_size == 0) report.struct_size = sizeof(DimerReport);
    check(gpr_dimer_search_report(
        pot.handle(), atoms.handle(), R_init, orient_init, &config, R_obs,
        E_obs, G_obs, n_init_obs, R_saddle, E_saddle, orient_out, &report));
}

inline void neb_request_index_certificate(bool enable, double step = 0.0)
{
    check(gpr_neb_request_index_certificate(enable ? 1 : 0, step));
}

inline void neb_request_sidpp(bool enable)
{
    check(gpr_neb_request_sidpp(enable ? 1 : 0));
}

[[nodiscard]] inline NebResult neb_search(gpr_oracle_fn oracle, void* user_data,
                                          const double* R_initial,
                                          const double* R_final, int n_coords,
                                          int n_images, const NebConfig& config)
{
    gpr_neb_t h = gpr_neb_search(oracle, user_data, R_initial, R_final,
                                 n_coords, n_images, &config);
    if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
    return NebResult(h, adopt);
}

[[nodiscard]] inline NebResult neb_search_potential(
    const Potential& pot, const int* atomic_nrs, const double* box,
    const double* R_initial, const double* R_final, int n_coords, int n_images,
    const NebConfig& config)
{
    gpr_neb_t h =
        gpr_neb_search_potential(pot.handle(), atomic_nrs, box, R_initial,
                                 R_final, n_coords, n_images, &config);
    if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
    return NebResult(h, adopt);
}

[[nodiscard]] inline NebResult neb_search_gp(
    gpr_oracle_fn oracle, void* user_data, const Atoms& atoms,
    const ModelConfig* model, const double* R_initial, const double* R_final,
    int n_coords, int n_images, const NebConfig& config)
{
    gpr_neb_t h =
        gpr_neb_search_gp(oracle, user_data, atoms.handle(), model, R_initial,
                          R_final, n_coords, n_images, &config);
    if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
    return NebResult(h, adopt);
}

[[nodiscard]] inline NebResult neb_search_gp_potential(
    const Potential& pot, const Atoms& atoms, const double* box,
    const ModelConfig* model, const double* R_initial, const double* R_final,
    int n_coords, int n_images, const NebConfig& config)
{
    gpr_neb_t h = gpr_neb_search_gp_potential(pot.handle(), atoms.handle(), box,
                                              model, R_initial, R_final,
                                              n_coords, n_images, &config);
    if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
    return NebResult(h, adopt);
}

[[nodiscard]] inline NebResult neb_search_local(
    gpr_oracle_fn oracle, void* user_data, const Atoms* atoms,
    const double* box, const double* R_initial, const double* R_final,
    int n_coords, int n_images, const NebConfig* config = nullptr,
    const LocalBandConfig* local = nullptr)
{
    gpr_neb_t h = gpr_neb_search_local(
        oracle, user_data, atoms ? atoms->handle() : nullptr, box, R_initial,
        R_final, n_coords, n_images, config, local);
    if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
    return NebResult(h, adopt);
}

[[nodiscard]] inline NebResult neb_search_local_potential(
    const Potential& pot, const int* atomic_nrs, const double* box,
    const Atoms* atoms, const double* R_initial, const double* R_final,
    int n_coords, int n_images, const NebConfig* config = nullptr,
    const LocalBandConfig* local = nullptr)
{
    gpr_neb_t h = gpr_neb_search_local_potential(
        pot.handle(), atomic_nrs, box, atoms ? atoms->handle() : nullptr,
        R_initial, R_final, n_coords, n_images, config, local);
    if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
    return NebResult(h, adopt);
}

[[nodiscard]] inline NebResult neb_search_periodic(
    gpr_oracle_fn oracle, void* user_data, const Atoms* atoms,
    const double* box, const double* R_initial, const double* R_final,
    int n_coords, int n_images, const PeriodicBandConfig* periodic = nullptr,
    const LocalBandConfig* local = nullptr)
{
    gpr_neb_t h = gpr_neb_search_periodic(
        oracle, user_data, atoms ? atoms->handle() : nullptr, box, R_initial,
        R_final, n_coords, n_images, periodic, local);
    if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
    return NebResult(h, adopt);
}

[[nodiscard]] inline NebResult neb_search_periodic_potential(
    const Potential& pot, const int* atomic_nrs, const double* box,
    const Atoms* atoms, const double* R_initial, const double* R_final,
    int n_coords, int n_images, const PeriodicBandConfig* periodic = nullptr,
    const LocalBandConfig* local = nullptr)
{
    gpr_neb_t h = gpr_neb_search_periodic_potential(
        pot.handle(), atomic_nrs, box, atoms ? atoms->handle() : nullptr,
        R_initial, R_final, n_coords, n_images, periodic, local);
    if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
    return NebResult(h, adopt);
}

[[nodiscard]] inline NebResult ocineb_search(
    gpr_oracle_fn oracle, void* user_data, const Atoms& atoms,
    const ModelConfig* model, const double* R_initial, const double* R_final,
    int n_coords, int n_images, const NebConfig& config,
    const OcinebConfig* oci = nullptr)
{
    gpr_neb_t h =
        gpr_ocineb_search(oracle, user_data, atoms.handle(), model, R_initial,
                          R_final, n_coords, n_images, &config, oci);
    if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
    return NebResult(h, adopt);
}

inline void minimize(gpr_oracle_fn oracle, void* user_data,
                     const double* R_init, int n_coords, const Atoms& atoms,
                     const MinimizeConfig& config, double* R_final,
                     double* E_final, double* G_final, int* converged,
                     int* n_oracle_calls)
{
    check(gpr_minimize(oracle, user_data, R_init, n_coords, atoms.handle(),
                       &config, R_final, E_final, G_final, converged,
                       n_oracle_calls));
}

inline std::pair<double, std::vector<double>> potential_lj(
    const std::vector<double>& x, int n_atoms, double epsilon = 1.0,
    double sigma = 1.0)
{
    double e = 0.0;
    std::vector<double> g(static_cast<std::size_t>(3 * n_atoms));
    check(gpr_potential_lj(x.data(), n_atoms, epsilon, sigma, &e, g.data()));
    return {e, std::move(g)};
}

inline std::pair<double, std::vector<double>> potential_muller_brown(
    const std::vector<double>& xy)
{
    double e = 0.0;
    std::vector<double> g(2);
    check(gpr_potential_muller_brown(xy.data(), &e, g.data()));
    return {e, std::move(g)};
}

inline std::pair<double, std::vector<double>> potential_leps(
    const std::vector<double>& r)
{
    double e = 0.0;
    std::vector<double> g(2);
    check(gpr_potential_leps(r.data(), &e, g.data()));
    return {e, std::move(g)};
}

inline void oracle_lj(int n_coords, const double* positions, double* energy,
                      double* gradient, void* user_data)
{
    gpr_oracle_lj(n_coords, positions, energy, gradient, user_data);
}

inline void oracle_muller_brown(int n_coords, const double* positions,
                                double* energy, double* gradient,
                                void* user_data)
{
    gpr_oracle_muller_brown(n_coords, positions, energy, gradient, user_data);
}

inline void oracle_leps(int n_coords, const double* positions, double* energy,
                        double* gradient, void* user_data)
{
    gpr_oracle_leps(n_coords, positions, energy, gradient, user_data);
}

[[nodiscard]] inline std::string backend_name()
{
    return gpr_backend_name();
}

[[nodiscard]] inline bool backend_requires_mpi()
{
    return gpr_backend_requires_mpi() != 0;
}

[[nodiscard]] inline bool mpi_initialized()
{
    return gpr_mpi_initialized() != 0;
}

[[nodiscard]] inline int mpi_world_rank()
{
    return gpr_mpi_world_rank();
}

[[nodiscard]] inline int mpi_world_size()
{
    return gpr_mpi_world_size();
}

[[nodiscard]] inline int omp_max_threads()
{
    return gpr_omp_max_threads();
}

inline void set_linalg_mode(const std::string& mode)
{
    check(gpr_set_linalg_mode(mode.c_str()));
}

[[nodiscard]] inline std::string linalg_mode()
{
    return gpr_linalg_mode();
}

inline void set_linalg_threads(int threads)
{
    check(gpr_set_linalg_threads(threads));
}

inline void set_library_serial(bool enabled)
{
    check(gpr_set_library_serial(enabled ? 1 : 0));
}

inline void set_training_product(const std::string& spec)
{
    check(gpr_set_training_product(spec.c_str()));
}

[[nodiscard]] inline bool training_product_configured()
{
    return gpr_training_product_configured() != 0;
}

inline void check_model_package(const std::string& path)
{
    check(gpr_check_model_package(path.c_str()));
}

inline void train_phase_reset()
{
    gpr_train_phase_reset();
}

inline void train_phase_read(double* factor_s, double* solve_s, double* eigen_s,
                             double* kernel_s, double* hessian_s)
{
    gpr_train_phase_read(factor_s, solve_s, eigen_s, kernel_s, hessian_s);
}

inline void train_phase_read_leaves(double* setup_s, double* descriptor_s,
                                    double* posterior_s, double* subset_s,
                                    double* objective_s, double* condition_s,
                                    double* cache_s, double* curvature_s,
                                    double* energy_s, double* schedule_s)
{
    gpr_train_phase_read_leaves(setup_s, descriptor_s, posterior_s, subset_s,
                                objective_s, condition_s, cache_s, curvature_s,
                                energy_s, schedule_s);
}

enum class ExpertMerge : int {
    PoE = GPR_EXPERT_POE,
    GPoE = GPR_EXPERT_GPOE,
    BCM = GPR_EXPERT_BCM,
    RBCM = GPR_EXPERT_RBCM,
};

enum class KohKernel : int {
    SquaredExponential = GPR_KOH_KERNEL_SE,
    Matern52 = GPR_KOH_KERNEL_MATERN52,
};

class KernelHandle {
public:
    KernelHandle() = default;
    explicit KernelHandle(gpr_kernel_t handle) : handle_(handle)
    {
        if (!handle_) throw Error(last_status(), last_error_message());
    }
    ~KernelHandle()
    {
        gpr_kernel_destroy(handle_);
    }
    KernelHandle(const KernelHandle&) = delete;
    KernelHandle& operator=(const KernelHandle&) = delete;
    KernelHandle(KernelHandle&& other) noexcept : handle_(other.handle_)
    {
        other.handle_ = nullptr;
    }
    KernelHandle& operator=(KernelHandle&& other) noexcept
    {
        if (this != &other) {
            gpr_kernel_destroy(handle_);
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    [[nodiscard]] gpr_kernel_t raw() const noexcept
    {
        return handle_;
    }

    [[nodiscard]] static KernelHandle squared_exponential(
        const std::vector<double>& lengths, double variance = 1.0)
    {
        return KernelHandle(gpr_kernel_squared_exponential(
            lengths.data(), static_cast<int>(lengths.size()), variance));
    }

    [[nodiscard]] static KernelHandle matern52(
        const std::vector<double>& lengths, double variance = 1.0)
    {
        return KernelHandle(gpr_kernel_matern52(
            lengths.data(), static_cast<int>(lengths.size()), variance));
    }

    [[nodiscard]] static KernelHandle constant(double variance,
                                               int dimension = -1)
    {
        return KernelHandle(gpr_kernel_constant(variance, dimension));
    }

    [[nodiscard]] static KernelHandle linear(
        const std::vector<double>& variances,
        const std::vector<double>& offset = {})
    {
        return KernelHandle(gpr_kernel_linear(
            variances.data(), offset.empty() ? nullptr : offset.data(),
            static_cast<int>(variances.size())));
    }

    [[nodiscard]] static KernelHandle active_dims(KernelHandle&& inner,
                                                  const std::vector<int>& dims,
                                                  int ambient_dim = -1)
    {
        return KernelHandle(
            gpr_kernel_active_dims(inner.raw(), dims.data(),
                                   static_cast<int>(dims.size()), ambient_dim));
    }

    [[nodiscard]] static KernelHandle species_active_dims(
        const KernelHandle& inner, gpr_atoms_t atoms, int atomic_number)
    {
        return KernelHandle(
            gpr_kernel_species_active_dims(inner.raw(), atoms, atomic_number));
    }

    [[nodiscard]] static KernelHandle warp(const KernelHandle& inner,
                                           gpr_warp_fn fn, void* user = nullptr)
    {
        return KernelHandle(gpr_kernel_warp(inner.raw(), fn, user));
    }

    [[nodiscard]] static KernelHandle change_of_variables(
        const KernelHandle& feature_kernel, int n_in, int n_feat,
        gpr_feature_fn fn, void* user = nullptr)
    {
        return KernelHandle(gpr_kernel_change_of_variables(
            feature_kernel.raw(), n_in, n_feat, fn, user));
    }

    [[nodiscard]] static KernelHandle inverse_distance(
        const KernelHandle& feature_kernel, gpr_atoms_t atoms)
    {
        return KernelHandle(
            gpr_kernel_inverse_distance(feature_kernel.raw(), atoms));
    }

    [[nodiscard]] static KernelHandle invariant_swap(const KernelHandle& inner,
                                                     int i, int j,
                                                     int dimension)
    {
        return KernelHandle(
            gpr_kernel_invariant_swap(inner.raw(), i, j, dimension));
    }

    [[nodiscard]] static KernelHandle periodize(
        const KernelHandle& inner, const std::vector<double>& shifts,
        int n_shifts, int dimension)
    {
        return KernelHandle(gpr_kernel_periodize(inner.raw(), shifts.data(),
                                                 shifts.size(), n_shifts,
                                                 dimension));
    }

    [[nodiscard]] std::vector<double> covariance(
        const std::vector<double>& left, int n_left,
        const std::vector<double>& right, int n_right, int n_cols,
        int left_channel = -1, int right_channel = -1) const
    {
        std::vector<double> out(static_cast<std::size_t>(n_left) *
                                    static_cast<std::size_t>(n_right),
                                0.0);
        check(gpr_kernel_covariance_checked(
            handle_, left.data(), left.size(), n_left, right.data(),
            right.size(), n_right, n_cols, left_channel, right_channel,
            out.data(), out.size()));
        return out;
    }

    friend KernelHandle operator+(const KernelHandle& a, const KernelHandle& b)
    {
        return KernelHandle(gpr_kernel_sum(a.raw(), b.raw()));
    }

    friend KernelHandle operator*(const KernelHandle& a, const KernelHandle& b)
    {
        return KernelHandle(gpr_kernel_product(a.raw(), b.raw()));
    }

    friend KernelHandle operator*(double scale, const KernelHandle& k)
    {
        return KernelHandle(gpr_kernel_scale(scale, k.raw()));
    }

private:
    gpr_kernel_t handle_ = nullptr;
};

class PriorHandle {
public:
    PriorHandle() = default;
    explicit PriorHandle(gpr_prior_t handle) : handle_(handle)
    {
        if (!handle_) throw Error(last_status(), last_error_message());
    }
    ~PriorHandle()
    {
        gpr_prior_destroy(handle_);
    }
    PriorHandle(const PriorHandle&) = delete;
    PriorHandle& operator=(const PriorHandle&) = delete;
    PriorHandle(PriorHandle&& other) noexcept : handle_(other.handle_)
    {
        other.handle_ = nullptr;
    }
    PriorHandle& operator=(PriorHandle&& other) noexcept
    {
        if (this != &other) {
            gpr_prior_destroy(handle_);
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    [[nodiscard]] gpr_prior_t raw() const noexcept
    {
        return handle_;
    }

    [[nodiscard]] static PriorHandle mean_constant(double value)
    {
        return PriorHandle(gpr_prior_mean_constant(value));
    }

    [[nodiscard]] static PriorHandle mean_linear(
        const std::vector<double>& slope, double intercept = 0.0)
    {
        return PriorHandle(gpr_prior_mean_linear(
            slope.data(), static_cast<int>(slope.size()), intercept));
    }

    [[nodiscard]] static PriorHandle mean_rgpot(const std::string& backend,
                                                double scale = 1.0)
    {
        return PriorHandle(gpr_prior_mean_rgpot(backend.c_str(), scale));
    }

    [[nodiscard]] static PriorHandle mean_potential(gpr_potential_t pot,
                                                    gpr_atoms_t atoms,
                                                    double scale = 1.0)
    {
        return PriorHandle(gpr_prior_mean_potential(pot, atoms, scale));
    }

    [[nodiscard]] static PriorHandle multifidelity(double rho,
                                                   const KernelHandle& low,
                                                   const KernelHandle& delta)
    {
        return PriorHandle(
            gpr_prior_multifidelity(rho, low.raw(), delta.raw()));
    }

    [[nodiscard]] PriorHandle with_kernel(const KernelHandle& kernel) const
    {
        return PriorHandle(gpr_prior_with_kernel(handle_, kernel.raw()));
    }

    [[nodiscard]] std::vector<double> multifidelity_covariance(
        int left_fidelity, int right_fidelity, const std::vector<double>& left,
        int n_left, const std::vector<double>& right, int n_right, int n_cols,
        int left_channel = -1, int right_channel = -1) const
    {
        std::vector<double> out(static_cast<std::size_t>(n_left) *
                                    static_cast<std::size_t>(n_right),
                                0.0);
        check(gpr_prior_multifidelity_covariance_checked(
            handle_, left_fidelity, right_fidelity, left.data(), left.size(),
            n_left, right.data(), right.size(), n_right, n_cols, left_channel,
            right_channel, out.data(), out.size()));
        return out;
    }

private:
    gpr_prior_t handle_ = nullptr;
};

inline void model_set_prior(gpr_model_t model, const PriorHandle& prior)
{
    check(gpr_model_set_prior(model, prior.raw()));
}

inline void model_set_prior_merge(gpr_model_t model, const std::string& name)
{
    check(gpr_model_set_prior_merge(model, name.c_str()));
}

inline std::pair<double, double> merge_experts(
    ExpertMerge rule, const std::vector<double>& means,
    const std::vector<double>& variances, const std::vector<double>& beta = {},
    double prior_mean = 0.0, double prior_variance = 1.0)
{
    double m = 0.0;
    double v = 0.0;
    check(gpr_prior_merge_experts_checked(
        static_cast<int>(rule), means.data(), means.size(), variances.data(),
        variances.size(), beta.empty() ? nullptr : beta.data(), beta.size(),
        static_cast<int>(means.size()), prior_mean, prior_variance, &m, &v));
    return {m, v};
}

inline std::vector<double> learn_expert_weights(
    const std::vector<double>& targets, const std::vector<double>& expert_means,
    const std::vector<double>& expert_variances, int n_obs, int n_experts)
{
    std::vector<double> weights(static_cast<std::size_t>(n_experts), 0.0);
    check(gpr_prior_learn_expert_weights_checked(
        targets.data(), targets.size(), expert_means.data(),
        expert_means.size(), expert_variances.data(), expert_variances.size(),
        n_obs, n_experts, weights.data(), weights.size()));
    return weights;
}

[[nodiscard]] inline long long prior_evaluations() noexcept
{
    return gpr_prior_evaluations();
}

class KohHandle {
public:
    KohHandle(KohKernel low, KohKernel delta, bool ard = false,
              bool learn_rho = true, bool learn_noise = false, double rho = 1.0,
              double low_noise = 1e-8, double high_noise = 1e-8)
        : handle_(gpr_koh_create(static_cast<int>(low), static_cast<int>(delta),
                                 ard ? 1 : 0, learn_rho ? 1 : 0,
                                 learn_noise ? 1 : 0, rho, low_noise,
                                 high_noise))
    {
        if (!handle_) throw Error(last_status(), last_error_message());
    }
    ~KohHandle()
    {
        gpr_koh_destroy(handle_);
    }
    KohHandle(const KohHandle&) = delete;
    KohHandle& operator=(const KohHandle&) = delete;

    void fit_scalar(const std::vector<double>& x_low,
                    const std::vector<double>& e_low, int n_low,
                    const std::vector<double>& x_high,
                    const std::vector<double>& e_high, int n_high, int n_dims,
                    bool optimize = true)
    {
        check(gpr_koh_fit_checked(
            handle_, x_low.data(), x_low.size(), e_low.data(), e_low.size(),
            nullptr, 0, n_low, x_high.data(), x_high.size(), e_high.data(),
            e_high.size(), nullptr, 0, n_high, n_dims, optimize ? 1 : 0));
    }

    void fit_surface_scalar(const PriorHandle& low_prior, gpr_atoms_t atoms,
                            const std::vector<double>& x_high,
                            const std::vector<double>& e_high, int n_high,
                            int n_dims, bool optimize = true)
    {
        check(gpr_koh_fit_surface_checked(handle_, low_prior.raw(), atoms,
                                          x_high.data(), x_high.size(),
                                          e_high.data(), e_high.size(), nullptr,
                                          0, n_high, n_dims, optimize ? 1 : 0));
    }

    [[nodiscard]] std::pair<std::vector<double>, std::vector<double>>
    predict_scalar(const std::vector<double>& queries, int n_queries,
                   int n_dims) const
    {
        std::vector<double> mean(static_cast<std::size_t>(n_queries), 0.0);
        std::vector<double> var(static_cast<std::size_t>(n_queries), 0.0);
        check(gpr_koh_predict_checked(handle_, queries.data(), queries.size(),
                                      n_queries, n_dims, mean.data(),
                                      mean.size(), var.data(), var.size(),
                                      nullptr, 0, nullptr, 0));
        return {std::move(mean), std::move(var)};
    }

    [[nodiscard]] double rho() const
    {
        double r = 0.0;
        check(gpr_koh_get_rho(handle_, &r));
        return r;
    }

private:
    gpr_koh_t handle_ = nullptr;
};

class CommitteeHandle {
public:
    explicit CommitteeHandle(ExpertMerge rule = ExpertMerge::RBCM,
                             const std::vector<double>& weights = {})
        : handle_(gpr_committee_create(
              static_cast<int>(rule),
              weights.empty() ? nullptr : weights.data(), weights.size(),
              static_cast<int>(weights.size())))
    {
        if (!handle_) throw Error(last_status(), last_error_message());
    }
    ~CommitteeHandle()
    {
        gpr_committee_destroy(handle_);
    }
    CommitteeHandle(const CommitteeHandle&) = delete;
    CommitteeHandle& operator=(const CommitteeHandle&) = delete;

    void add_model(gpr_model_t model)
    {
        check(gpr_committee_add_model(handle_, model));
    }

    void predict(const std::vector<double>& query, double& e, double& e_var,
                 std::vector<double>& g, std::vector<double>& g_var) const
    {
        const int n_dims = static_cast<int>(query.size());
        g.resize(query.size());
        g_var.resize(query.size());
        check(gpr_committee_predict_checked(
            handle_, query.data(), query.size(), n_dims, &e, &e_var, g.data(),
            g.size(), g_var.data(), g_var.size()));
    }

private:
    gpr_committee_t handle_ = nullptr;
};

}  // namespace capi
}  // namespace gpr

#endif  // GPR_OPTIM_HPP
