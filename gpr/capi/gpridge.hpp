// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file gpridge.hpp
 * @brief Header-only C++17 RAII wrapper over the gpridge C API (ABI 2.1).
 */

#ifndef GPRIDGE_HPP
#define GPRIDGE_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gpridge_c.h"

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
    OutOfSupport = GPR_ERR_OUT_OF_SUPPORT,
    UnitMismatch = GPR_ERR_UNIT_MISMATCH,
};

enum class OptimAlg : int {
    Scg = GPR_OPT_SCG,
    Factorized = GPR_OPT_FACTORIZED,
};

enum class HssvdBackend : int {
    Default = GPR_HSSVD_BACKEND_DEFAULT,
    Hssvd = GPR_HSSVD_BACKEND_HSSVD,
    Cholesky = GPR_HSSVD_BACKEND_CHOLESKY,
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

enum class PsearchAxis : int {
    Linear = GPR_PSEARCH_AXIS_LINEAR,
    Log = GPR_PSEARCH_AXIS_LOG,
    Integer = GPR_PSEARCH_AXIS_INTEGER,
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
    MapLbfgs = GPR_HOPT_MAP_LBFGS,
    RgminScg = GPR_HOPT_RGMIN_SCG,
    RgminOpt = GPR_HOPT_RGMIN_OPT,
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

enum class EnergyUnit : int {
    Native = GPR_ENERGY_UNIT_NATIVE,
    Ev = GPR_ENERGY_UNIT_EV,
    Hartree = GPR_ENERGY_UNIT_HARTREE,
    KcalPerMol = GPR_ENERGY_UNIT_KCAL_PER_MOL,
    KjPerMol = GPR_ENERGY_UNIT_KJ_PER_MOL,
};

enum class LengthUnit : int {
    Native = GPR_LENGTH_UNIT_NATIVE,
    Angstrom = GPR_LENGTH_UNIT_ANGSTROM,
    Bohr = GPR_LENGTH_UNIT_BOHR,
    Nanometer = GPR_LENGTH_UNIT_NANOMETER,
};

enum class HtstMode : int {
    Refined = GPR_HTST_REFINED,
    Measured = GPR_HTST_MEASURED,
    Surrogate = GPR_HTST_SURROGATE,
};

enum class HtstKind : int {
    Minimum = GPR_HTST_MINIMUM,
    Saddle = GPR_HTST_SADDLE,
};

enum class HtstStatus : int {
    Ok = GPR_HTST_OK,
    NotConverged = GPR_HTST_NOT_CONVERGED,
    WrongIndex = GPR_HTST_WRONG_INDEX,
    Unavailable = GPR_HTST_UNAVAILABLE,
};

enum class HtstSource : int {
    Refined = GPR_HTST_SOURCE_REFINED,
    Measured = GPR_HTST_SOURCE_MEASURED,
    Stencil = GPR_HTST_SOURCE_STENCIL,
    Surrogate = GPR_HTST_SOURCE_SURROGATE,
    Conditioned = GPR_HTST_SOURCE_CONDITIONED,
};

enum class HtstPoint : int {
    Reactant = GPR_HTST_REACTANT,
    Transition = GPR_HTST_TRANSITION,
    Product = GPR_HTST_PRODUCT,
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
using FesConfig = gpr_fes_config_t;
using FesRateConfig = gpr_fes_rate_config_t;
using FesRateReport = gpr_fes_rate_report_t;
using DimerReport = gpr_dimer_report_t;
using TrainingConfig = gpr_training_config_t;
using NebReport = gpr_neb_report_t;
using OcinebConfig = gpr_ocineb_config_t;
using LjParams = gpr_lj_params_t;
using DerivativeOptions = gpr_derivative_options_t;
using DerivativeReport = gpr_derivative_report_t;
using HtstOptions = gpr_htst_options_t;
using HtstHalfInfo = gpr_htst_half_t;
using HvpFn = gpr_hvp_fn;

[[nodiscard]] inline DerivativeOptions derivative_options_defaults()
{
    return gpr_derivative_options_defaults();
}

[[nodiscard]] inline DerivativeReport make_derivative_report()
{
    DerivativeReport rep{};
    rep.struct_size = sizeof(rep);
    return rep;
}

[[nodiscard]] inline HtstOptions htst_options_defaults()
{
    return gpr_htst_options_defaults();
}

/// One HTST half with its per-mode frequencies and measured flags.
struct HtstHalf {
    HtstHalfInfo info = [] {
        HtstHalfInfo value{};
        value.struct_size = sizeof value;
        return value;
    }();
    std::vector<double> frequencies;
    std::vector<int> measured;
};

/// Posterior energy and gradient after Model::condition_fixed.
struct ConditionedPrediction {
    std::vector<double> energy;
    std::vector<double> gradient;
    std::vector<double> energy_variance;
    std::vector<double> gradient_variance;
};

class Error : public std::runtime_error {
public:
    Error(int status_code, std::string msg)
        : std::runtime_error(msg.empty()
                                 ? std::string(gpr_status_name(status_code))
                                 : std::move(msg)),
          status_(status_code)
    {
    }

    Error(int status_code, const char* msg)
        : Error(status_code, std::string(msg != nullptr ? msg : ""))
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

namespace detail {
inline void require_nonnegative_coords(int n_coords)
{
    if (n_coords < 0)
        throw Error(GPR_ERR_INVALID_ARG, "n_coords must not be negative");
}
}  // namespace detail

[[nodiscard]] inline std::string version()
{
    return gpr_version();
}

[[nodiscard]] inline std::string build_report()
{
    const char* text = gpr_build_report();
    return text != nullptr ? text : "";
}

inline void set_tile_threads(int threads)
{
    check(gpr_set_tile_threads(threads));
}

[[nodiscard]] inline int tile_threads()
{
    return gpr_tile_threads();
}

inline void neb_request_rgmin_method(const char* name)
{
    check(gpr_neb_request_rgmin_method(name));
}

inline void neb_request_restart(const char* path)
{
    check(gpr_neb_request_restart(path));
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
    const char* text = gpr_last_error();
    return text != nullptr ? text : "";
}

[[nodiscard]] inline std::string last_error_message()
{
    const char* text = gpr_last_error_message();
    return text != nullptr ? text : "";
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
        if (n_limits < 0 || n_draws < 0)
            throw Error(GPR_ERR_INVALID_ARG,
                        "n_limits and n_draws must not be negative");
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
        const auto n_scores = static_cast<std::size_t>(report.z_score_count);
        if (n_scores > z.size())
            throw Error(GPR_ERR_INTERNAL, "LOO z-score count exceeds buffer");
        z.resize(n_scores);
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

[[nodiscard]] inline FesConfig fes_config_defaults()
{
    FesConfig config{};
    check(gpr_fes_config_init(&config, sizeof(config)));
    return config;
}

[[nodiscard]] inline FesRateConfig fes_rate_config_defaults()
{
    FesRateConfig config{};
    check(gpr_fes_rate_config_init(&config, sizeof(config)));
    return config;
}

/// Noise variances from relative sample weights; see
/// gpr_fes_noise_from_weights_checked for the approximation it makes.
[[nodiscard]] inline std::vector<double> fes_noise_from_weights(
    const std::vector<double>& weights, double reference_variance,
    double min_relative_weight)
{
    std::vector<double> noise(weights.size());
    check(gpr_fes_noise_from_weights_checked(
        weights.data(), weights.size(), reference_variance, min_relative_weight,
        noise.data(), noise.size(), static_cast<int>(weights.size())));
    return noise;
}

/// Owner of a gpr_fes_t. Arrays are row-major, one row per point.
class FreeEnergySurrogate {
public:
    FreeEnergySurrogate() = default;
    FreeEnergySurrogate(gpr_fes_t h, adopt_t) noexcept : handle_(h) { }
    ~FreeEnergySurrogate()
    {
        reset();
    }

    FreeEnergySurrogate(const FreeEnergySurrogate&) = delete;
    FreeEnergySurrogate& operator=(const FreeEnergySurrogate&) = delete;
    FreeEnergySurrogate(FreeEnergySurrogate&& other) noexcept
        : handle_(other.handle_)
    {
        other.handle_ = nullptr;
    }
    FreeEnergySurrogate& operator=(FreeEnergySurrogate&& other) noexcept
    {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    [[nodiscard]] static FreeEnergySurrogate create(
        int dimension,
        const ModelConfig& model_config = model_config_defaults(),
        const FesConfig& config = fes_config_defaults(),
        const std::vector<double>& grad_noise_var = {})
    {
        gpr_fes_t h = gpr_fes_create(dimension, &model_config, &config,
                                     optional_data(grad_noise_var),
                                     grad_noise_var.size());
        if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
        return FreeEnergySurrogate(h, adopt);
    }

    void reset() noexcept
    {
        if (handle_) gpr_fes_destroy(handle_);
        handle_ = nullptr;
    }

    [[nodiscard]] gpr_fes_t handle() const noexcept
    {
        return handle_;
    }
    [[nodiscard]] explicit operator bool() const noexcept
    {
        return handle_ != nullptr;
    }

    [[nodiscard]] int dimension() const
    {
        const int value = gpr_fes_dimension(require_handle());
        if (value < 0) throw Error(gpr_last_status(), gpr_last_error_message());
        return value;
    }
    [[nodiscard]] int n_observations() const
    {
        const int value = gpr_fes_n_observations(require_handle());
        if (value < 0) throw Error(gpr_last_status(), gpr_last_error_message());
        return value;
    }

    /// Values only when grad_F is empty; otherwise grad_F, grad_noise_var
    /// and grad_present are all given.
    void train(const std::vector<double>& s, const std::vector<double>& F,
               const std::vector<double>& F_noise_var,
               const std::vector<double>& grad_F,
               const std::vector<double>& grad_noise_var,
               const std::vector<std::uint8_t>& grad_present, int n_obs)
    {
        check(gpr_fes_train_checked(
            require_handle(), s.data(), s.size(), F.data(), F.size(),
            optional_data(F_noise_var), F_noise_var.size(),
            optional_data(grad_F), grad_F.size(), optional_data(grad_noise_var),
            grad_noise_var.size(),
            grad_present.empty() ? nullptr : grad_present.data(),
            grad_present.size(), n_obs, dimension()));
    }

    struct Prediction {
        std::vector<double> F;
        std::vector<double> grad_F;
        std::vector<double> var_F;
    };

    [[nodiscard]] Prediction predict(const std::vector<double>& s_query,
                                     int n_queries, bool with_gradient,
                                     bool with_variance) const
    {
        const int d = dimension();
        Prediction out;
        out.F.resize(static_cast<std::size_t>(n_queries));
        if (with_gradient) {
            out.grad_F.resize(static_cast<std::size_t>(n_queries) *
                              static_cast<std::size_t>(d));
        }
        if (with_variance) out.var_F.resize(out.F.size());
        check(gpr_fes_predict_batch_checked(
            require_handle(), s_query.data(), s_query.size(), out.F.data(),
            out.F.size(), with_gradient ? out.grad_F.data() : nullptr,
            out.grad_F.size(), with_variance ? out.var_F.data() : nullptr,
            out.var_F.size(), n_queries, d));
        return out;
    }

    [[nodiscard]] FesRateReport rate_path(const std::vector<double>& path,
                                          int n_path, int reactant_index,
                                          int product_index,
                                          const std::vector<double>& diffusion,
                                          const FesRateConfig& config) const
    {
        FesRateReport report{};
        report.struct_size = sizeof(report);
        check(gpr_fes_rate_path_checked(
            require_handle(), path.data(), path.size(), n_path, dimension(),
            reactant_index, product_index, diffusion.data(), diffusion.size(),
            &config, &report));
        return report;
    }

private:
    template <class T>
    static const T* optional_data(const std::vector<T>& values)
    {
        return values.empty() ? nullptr : values.data();
    }

    gpr_fes_t require_handle() const
    {
        if (!handle_) {
            throw Error(GPR_ERR_NULL_HANDLE,
                        "FreeEnergySurrogate wrapper holds no handle");
        }
        return handle_;
    }

    gpr_fes_t handle_ = nullptr;
};

/// Owner of a gpr_sgp_t: a scalar GP for a noisy oracle. Arrays are
/// row-major, one row per point.
class ScalarSurrogate {
public:
    ScalarSurrogate() = default;
    ScalarSurrogate(gpr_sgp_t h, adopt_t, int dimension) noexcept
        : handle_(h), dimension_(dimension)
    {
    }
    ~ScalarSurrogate()
    {
        reset();
    }

    ScalarSurrogate(const ScalarSurrogate&) = delete;
    ScalarSurrogate& operator=(const ScalarSurrogate&) = delete;
    ScalarSurrogate(ScalarSurrogate&& other) noexcept
        : handle_(other.handle_), dimension_(other.dimension_)
    {
        other.handle_ = nullptr;
        other.dimension_ = 0;
    }
    ScalarSurrogate& operator=(ScalarSurrogate&& other) noexcept
    {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            dimension_ = other.dimension_;
            other.handle_ = nullptr;
            other.dimension_ = 0;
        }
        return *this;
    }

    [[nodiscard]] static ScalarSurrogate create(
        int dimension, BqKernel kernel = BqKernel::SquaredExponential)
    {
        gpr_sgp_t h = gpr_sgp_create(dimension, static_cast<int>(kernel));
        if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
        return ScalarSurrogate(h, adopt, dimension);
    }

    void reset() noexcept
    {
        if (handle_) gpr_sgp_destroy(handle_);
        handle_ = nullptr;
        dimension_ = 0;
    }

    [[nodiscard]] gpr_sgp_t handle() const noexcept
    {
        return handle_;
    }
    [[nodiscard]] explicit operator bool() const noexcept
    {
        return handle_ != nullptr;
    }
    [[nodiscard]] int dimension() const noexcept
    {
        return dimension_;
    }
    [[nodiscard]] int n_observations() const
    {
        const int value = gpr_sgp_n_observations(require_handle());
        if (value < 0) throw Error(gpr_last_status(), gpr_last_error_message());
        return value;
    }

    void set_kernel(BqKernel kernel)
    {
        check(gpr_sgp_set_kernel(require_handle(), static_cast<int>(kernel)));
    }
    void set_mean_basis(BqBasis basis)
    {
        check(
            gpr_sgp_set_mean_basis(require_handle(), static_cast<int>(basis)));
    }

    struct Hyperparameters {
        std::vector<double> length_scales;
        double signal_variance = 1.0;
        double noise_variance = 0.0;
    };

    void set_hyperparameters(const Hyperparameters& hyper)
    {
        check(gpr_sgp_set_hyperparameters_checked(
            require_handle(), hyper.length_scales.data(),
            hyper.length_scales.size(), hyper.signal_variance,
            hyper.noise_variance));
    }
    [[nodiscard]] Hyperparameters hyperparameters() const
    {
        Hyperparameters out;
        out.length_scales.resize(static_cast<std::size_t>(dimension_));
        check(gpr_sgp_get_hyperparameters_checked(
            require_handle(), out.length_scales.data(),
            out.length_scales.size(), &out.signal_variance,
            &out.noise_variance));
        return out;
    }

    /// noise_var is empty for rows that share the noise variance.
    void observe(const std::vector<double>& x, const std::vector<double>& y,
                 const std::vector<double>& noise_var, int n_obs)
    {
        check(gpr_sgp_observe_checked(
            require_handle(), x.data(), x.size(), y.data(), y.size(),
            noise_var.empty() ? nullptr : noise_var.data(), noise_var.size(),
            n_obs, dimension_));
    }

    /// Returns the log marginal likelihood of the conditioned surrogate.
    double fit(bool optimize = false, int n_starts = 8)
    {
        double likelihood = 0.0;
        check(gpr_sgp_fit_checked(require_handle(), optimize ? 1 : 0, n_starts,
                                  &likelihood));
        return likelihood;
    }

    struct Prediction {
        std::vector<double> mean;
        std::vector<double> std;
    };

    /// query_noise_var of zero gives the latent standard deviation.
    [[nodiscard]] Prediction predict(const std::vector<double>& x_queries,
                                     int n_queries,
                                     double query_noise_var = 0.0) const
    {
        Prediction out;
        out.mean.resize(static_cast<std::size_t>(n_queries));
        out.std.resize(static_cast<std::size_t>(n_queries));
        check(gpr_sgp_predict_checked(
            require_handle(), x_queries.data(), x_queries.size(), n_queries,
            dimension_, query_noise_var, out.mean.data(), out.mean.size(),
            out.std.data(), out.std.size()));
        return out;
    }

    /// Decrease in latent predictive variance at query for each row's
    /// observation noise reduction considered separately (ABI 1.27).
    [[nodiscard]] std::vector<double> noise_reduction(
        const std::vector<double>& query,
        const std::vector<double>& reductions) const
    {
        const int rows = n_observations();
        std::vector<double> gains(static_cast<std::size_t>(rows));
        check(gpr_sgp_noise_reduction_checked(
            require_handle(), query.data(), query.size(), reductions.data(),
            reductions.size(), gains.data(), gains.size()));
        return gains;
    }

private:
    gpr_sgp_t require_handle() const
    {
        if (!handle_) {
            throw Error(GPR_ERR_NULL_HANDLE,
                        "ScalarSurrogate wrapper holds no handle");
        }
        return handle_;
    }

    gpr_sgp_t handle_ = nullptr;
    int dimension_ = 0;
};

/// Owner of a gpr_hgp_t: a molecular GP that learns energies, gradients and
/// Hessians (ABI 1.30). Arrays are row-major, one row per geometry.
class HessianSurrogate {
public:
    HessianSurrogate() = default;
    HessianSurrogate(gpr_hgp_t h, adopt_t, int n_coords) noexcept
        : handle_(h), n_coords_(n_coords)
    {
    }
    ~HessianSurrogate()
    {
        reset();
    }

    HessianSurrogate(const HessianSurrogate&) = delete;
    HessianSurrogate& operator=(const HessianSurrogate&) = delete;
    HessianSurrogate(HessianSurrogate&& other) noexcept
        : handle_(other.handle_), n_coords_(other.n_coords_)
    {
        other.handle_ = nullptr;
        other.n_coords_ = 0;
    }
    HessianSurrogate& operator=(HessianSurrogate&& other) noexcept
    {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            n_coords_ = other.n_coords_;
            other.handle_ = nullptr;
            other.n_coords_ = 0;
        }
        return *this;
    }

    /// One label per atom, such as the atomic number.
    [[nodiscard]] static HessianSurrogate create(
        const std::vector<int>& atom_types)
    {
        gpr_hgp_t h = gpr_hgp_create(atom_types.data(), atom_types.size());
        if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
        return HessianSurrogate(h, adopt,
                                3 * static_cast<int>(atom_types.size()));
    }

    void reset() noexcept
    {
        if (handle_) gpr_hgp_destroy(handle_);
        handle_ = nullptr;
        n_coords_ = 0;
    }

    [[nodiscard]] gpr_hgp_t handle() const noexcept
    {
        return handle_;
    }
    [[nodiscard]] explicit operator bool() const noexcept
    {
        return handle_ != nullptr;
    }
    [[nodiscard]] int n_coords() const noexcept
    {
        return n_coords_;
    }
    [[nodiscard]] int n_observations() const
    {
        return gpr_hgp_n_observations(require_handle());
    }

    struct Hyperparameters {
        std::vector<double> length_scales;
        double signal_variance = 1.0;
    };
    [[nodiscard]] Hyperparameters hyperparameters() const
    {
        Hyperparameters out;
        int count = 0;
        check(gpr_hgp_get_hyperparameters_checked(require_handle(), nullptr, 0,
                                                  &count, nullptr));
        out.length_scales.resize(static_cast<std::size_t>(count));
        check(gpr_hgp_get_hyperparameters_checked(
            require_handle(), out.length_scales.data(),
            out.length_scales.size(), nullptr, &out.signal_variance));
        return out;
    }

    /// Standard deviations of the errors of the observed values.
    struct Noise {
        double energy = 0.0;
        double gradient = 0.0;
        double hessian = 0.0;
    };

    /// hessians is empty for geometries without one.
    void observe(const std::vector<double>& positions,
                 const std::vector<double>& energies,
                 const std::vector<double>& gradients,
                 const std::vector<double>& hessians, const Noise& noise)
    {
        check(gpr_hgp_observe_checked(
            require_handle(), positions.data(), positions.size(),
            energies.data(), energies.size(), gradients.data(),
            gradients.size(), hessians.empty() ? nullptr : hessians.data(),
            hessians.size(), static_cast<int>(energies.size()), n_coords_,
            noise.energy, noise.gradient, noise.hessian));
    }
    void observe(const std::vector<double>& positions,
                 const std::vector<double>& energies,
                 const std::vector<double>& gradients,
                 const std::vector<double>& hessians = {})
    {
        observe(positions, energies, gradients, hessians, Noise{});
    }

    /// Returns the log marginal likelihood of the conditioned surrogate.
    double fit(bool optimize = true)
    {
        double likelihood = 0.0;
        check(gpr_hgp_fit_checked(require_handle(), optimize ? 1 : 0,
                                  &likelihood));
        return likelihood;
    }

    struct Prediction {
        std::vector<double> energy;
        std::vector<double> gradient;
        std::vector<double> hessian;
        std::vector<double> energy_std;
    };
    [[nodiscard]] Prediction predict(const std::vector<double>& positions,
                                     int n_points) const
    {
        const auto points = static_cast<std::size_t>(n_points);
        const auto width = static_cast<std::size_t>(n_coords_);
        Prediction out;
        out.energy.resize(points);
        out.gradient.resize(points * width);
        out.hessian.resize(points * width * width);
        out.energy_std.resize(points);
        check(gpr_hgp_predict_checked(
            require_handle(), positions.data(), positions.size(), n_points,
            n_coords_, out.energy.data(), out.energy.size(),
            out.gradient.data(), out.gradient.size(), out.hessian.data(),
            out.hessian.size(), out.energy_std.data(), out.energy_std.size()));
        return out;
    }

private:
    gpr_hgp_t require_handle() const
    {
        if (!handle_) {
            throw Error(GPR_ERR_NULL_HANDLE,
                        "HessianSurrogate wrapper holds no handle");
        }
        return handle_;
    }

    gpr_hgp_t handle_ = nullptr;
    int n_coords_ = 0;
};

/// Owner of a gpr_psearch_t: ask-and-tell minimization over a box.
class ParameterSearch {
public:
    ParameterSearch() = default;
    ParameterSearch(gpr_psearch_t h, adopt_t, int dimension) noexcept
        : handle_(h), dimension_(dimension)
    {
    }
    ~ParameterSearch()
    {
        reset();
    }

    ParameterSearch(const ParameterSearch&) = delete;
    ParameterSearch& operator=(const ParameterSearch&) = delete;
    ParameterSearch(ParameterSearch&& other) noexcept
        : handle_(other.handle_), dimension_(other.dimension_)
    {
        other.handle_ = nullptr;
        other.dimension_ = 0;
    }
    ParameterSearch& operator=(ParameterSearch&& other) noexcept
    {
        if (this != &other) {
            reset();
            handle_ = other.handle_;
            dimension_ = other.dimension_;
            other.handle_ = nullptr;
            other.dimension_ = 0;
        }
        return *this;
    }

    /// axis_kind is empty for linear axes.
    [[nodiscard]] static ParameterSearch create(
        const std::vector<double>& lower, const std::vector<double>& upper,
        const std::vector<PsearchAxis>& axis_kind = {},
        BqKernel kernel = BqKernel::SquaredExponential, bool noisy = false)
    {
        std::vector<int> kinds;
        kinds.reserve(axis_kind.size());
        for (PsearchAxis kind: axis_kind) {
            kinds.push_back(static_cast<int>(kind));
        }
        const int dimension = static_cast<int>(lower.size());
        gpr_psearch_t h = gpr_psearch_create(
            lower.data(), lower.size(), upper.data(), upper.size(),
            kinds.empty() ? nullptr : kinds.data(), kinds.size(), dimension,
            static_cast<int>(kernel), noisy ? 1 : 0);
        if (!h) throw Error(gpr_last_status(), gpr_last_error_message());
        return ParameterSearch(h, adopt, dimension);
    }

    void reset() noexcept
    {
        if (handle_) gpr_psearch_destroy(handle_);
        handle_ = nullptr;
        dimension_ = 0;
    }

    [[nodiscard]] gpr_psearch_t handle() const noexcept
    {
        return handle_;
    }
    [[nodiscard]] explicit operator bool() const noexcept
    {
        return handle_ != nullptr;
    }
    [[nodiscard]] int dimension() const noexcept
    {
        return dimension_;
    }

    void set_allowed_values(int axis, const std::vector<double>& values,
                            bool categorical = false)
    {
        check(gpr_psearch_set_allowed_values_checked(
            require_handle(), axis, values.data(), values.size(),
            categorical ? 1 : 0));
    }

    /// noise_var and constraint are empty when not supplied.
    void observe(const std::vector<double>& x, const std::vector<double>& y,
                 const std::vector<double>& noise_var,
                 const std::vector<double>& constraint, int n_obs)
    {
        check(gpr_psearch_observe_checked(
            require_handle(), x.data(), x.size(), y.data(), y.size(),
            noise_var.empty() ? nullptr : noise_var.data(), noise_var.size(),
            constraint.empty() ? nullptr : constraint.data(), constraint.size(),
            n_obs, dimension_));
    }

    /// Row-major rows to evaluate next; at most q of them.
    [[nodiscard]] std::vector<double> propose(int q)
    {
        std::vector<double> out(static_cast<std::size_t>(q > 0 ? q : 0) *
                                static_cast<std::size_t>(dimension_));
        int proposed = 0;
        check(gpr_psearch_propose_checked(require_handle(), q, out.data(),
                                          out.size(), dimension_, &proposed));
        out.resize(static_cast<std::size_t>(proposed) *
                   static_cast<std::size_t>(dimension_));
        return out;
    }

    struct Best {
        std::vector<double> x;
        double loss = 0.0;
    };

    [[nodiscard]] Best best()
    {
        Best out;
        out.x.resize(static_cast<std::size_t>(dimension_));
        check(gpr_psearch_best_checked(require_handle(), out.x.data(),
                                       out.x.size(), &out.loss));
        return out;
    }

private:
    gpr_psearch_t require_handle() const
    {
        if (!handle_) {
            throw Error(GPR_ERR_NULL_HANDLE,
                        "ParameterSearch wrapper holds no handle");
        }
        return handle_;
    }

    gpr_psearch_t handle_ = nullptr;
    int dimension_ = 0;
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
        return checked_count(gpr_atoms_n_moving(require_handle()));
    }
    [[nodiscard]] int n_pairtypes() const
    {
        return checked_count(gpr_atoms_n_pairtypes(require_handle()));
    }

private:
    gpr_atoms_t require_handle() const
    {
        if (!handle_) {
            throw Error(GPR_ERR_NULL_HANDLE, "Atoms wrapper holds no handle");
        }
        return handle_;
    }

    static int checked_count(int value)
    {
        if (value < 0) throw Error(gpr_last_status(), gpr_last_error_message());
        return value;
    }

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

    /// A potential named in the registry. parameters is key=value text.
    [[nodiscard]] static Potential from_name(const char* name,
                                             const char* parameters = nullptr)
    {
        gpr_potential_t h = gpr_potential_from_name(name, parameters);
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
        if (R_query.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw Error(GPR_ERR_INVALID_ARG, "coordinate count exceeds int");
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
        if (R_query.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw Error(GPR_ERR_INVALID_ARG, "coordinate count exceeds int");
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

    void predict_hessian(const double* R_query, std::size_t R_len,
                         double* H_out, std::size_t H_len, int n_coords) const
    {
        check(gpr_model_predict_hessian_checked(handle_, R_query, R_len, H_out,
                                                H_len, n_coords));
    }

    [[nodiscard]] std::vector<double> predict_hessian(
        const std::vector<double>& R_query) const
    {
        if (R_query.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw Error(GPR_ERR_INVALID_ARG, "coordinate count exceeds int");
        const int n_coords = static_cast<int>(R_query.size());
        std::vector<double> H(static_cast<std::size_t>(n_coords) * n_coords);
        predict_hessian(R_query.data(), R_query.size(), H.data(), H.size(),
                        n_coords);
        return H;
    }

    void predict_hessian_unchecked(const double* R_query, double* H_out,
                                   int n_coords) const
    {
        check(gpr_model_predict_hessian(handle_, R_query, H_out, n_coords));
    }

    void predict_hessian_action(const double* R_query, std::size_t R_len,
                                const double* v, std::size_t v_len,
                                double* Hv_out, std::size_t Hv_len,
                                int n_coords) const
    {
        check(gpr_model_predict_hessian_action_checked(
            handle_, R_query, R_len, v, v_len, Hv_out, Hv_len, n_coords));
    }

    /// @brief Hessian action at `R_query` along the direction `v`.
    ///
    /// `v` must have the same length as `R_query`. A longer buffer is
    /// rejected: the C extent check would keep the leading coordinates and
    /// return success.
    [[nodiscard]] std::vector<double> predict_hessian_action(
        const std::vector<double>& R_query, const std::vector<double>& v) const
    {
        if (R_query.empty() || v.size() != R_query.size() ||
            R_query.size() >
                static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw Error(GPR_ERR_INVALID_ARG, "direction length mismatch");
        }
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
        if (n_coords <= 0 ||
            R_queries.size() % static_cast<std::size_t>(n_coords) != 0)
            throw Error(GPR_ERR_INVALID_ARG,
                        "point arrays must be a positive multiple of n_coords");
        const std::size_t nq =
            R_queries.size() / static_cast<std::size_t>(n_coords);
        if (nq > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw Error(GPR_ERR_INVALID_ARG, "point count exceeds int");
        const int n_queries = static_cast<int>(nq);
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
        if (R_query.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw Error(GPR_ERR_INVALID_ARG, "coordinate count exceeds int");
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

    /// Optimizer iterations of the last train: rgmin's SCG steps plus the
    /// L-BFGS fallback steps that finish a stalled rgmin SCG fit.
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

    /// Why the last train stopped: "budget" when an rgmin fit exhausts its
    /// iteration budget, "library" when it does not, "restored scg point"
    /// when a rejected L-BFGS fallback restores the SCG point, "wall-clock
    /// limit" when the wall is already spent, "non-finite marginal
    /// likelihood" when a failed fit keeps a non-finite input marginal
    /// likelihood, "unset" before any train, and "missing" for a NULL handle.
    [[nodiscard]] std::string fit_stop_reason() const
    {
        return gpr_model_fit_stop_reason(handle_);
    }

    /// A train that installed a posterior and kept its length scales.
    void fit_kept(int& failed, std::string& reason, double& likelihood,
                  std::vector<double>& scales) const
    {
        const int n = n_lengthscales();
        scales.assign(static_cast<std::size_t>(n > 0 ? n : 0), 0.0);
        const char* text = nullptr;
        check(gpr_model_fit_kept(handle_, &failed, &text, &likelihood,
                                 scales.empty() ? nullptr : scales.data(), n));
        reason = text != nullptr ? text : "";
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
        // An empty vector has no buffer. A non-null dummy lets
        // gpr_model_get_lengthscales reject an uninitialised model.
        double unused = 0.0;
        check(
            gpr_model_get_lengthscales(handle_, n == 0 ? &unused : out.data()));
        return out;
    }

    void set_lengthscales(const std::vector<double>& values)
    {
        if (values.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw Error(GPR_ERR_INVALID_ARG, "lengthscale count exceeds int");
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

    void set_rigid_null_deflation(bool enabled)
    {
        check(gpr_model_set_rigid_null_deflation(handle_, enabled ? 1 : 0));
    }

    [[nodiscard]] bool rigid_null_deflation() const
    {
        int out = 0;
        check(gpr_model_get_rigid_null_deflation(handle_, &out));
        return out != 0;
    }

    /// Observations the hyperparameter fit uses at most; 0 is every one.
    void set_fit_rows(int rows)
    {
        check(gpr_model_set_fit_rows(handle_, rows));
    }

    [[nodiscard]] int fit_rows() const
    {
        int out = 0;
        check(gpr_model_get_fit_rows(handle_, &out));
        return out;
    }

    /// Rgpot potential used as the residual prior mean. Empty clears it.
    void set_prior_mean_potential(const std::string& spec)
    {
        check(gpr_model_set_prior_mean_potential(handle_, spec.c_str()));
    }

    [[nodiscard]] double jitter() const
    {
        double out = 0.0;
        check(gpr_model_get_jitter(handle_, &out));
        return out;
    }

    void set_hssvd_backend(bool enabled)
    {
        check(gpr_model_set_hssvd_backend(
            handle_,
            enabled ? GPR_HSSVD_BACKEND_HSSVD : GPR_HSSVD_BACKEND_CHOLESKY));
    }

    [[nodiscard]] bool hssvd_backend() const
    {
        int out = 0;
        check(gpr_model_get_hssvd_backend(handle_, &out));
        return out != GPR_HSSVD_BACKEND_CHOLESKY;
    }

    [[nodiscard]] int n_observations() const
    {
        return gpr_model_n_observations(handle_);
    }

    [[nodiscard]] std::vector<double> alpha(int capacity) const
    {
        if (capacity < 0)
            throw Error(GPR_ERR_INVALID_ARG,
                        "alpha capacity must be non-negative");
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

    /// Posterior-mean Hessians at the n_points rows of R, point-major and
    /// row-major. residuals_out, when non-null, receives six rigid
    /// residual norms per point. report is written on success and on
    /// GPR_ERR_OUT_OF_SUPPORT.
    [[nodiscard]] std::vector<double> mean_hessian_batch(
        const std::vector<double>& R, int n_coords,
        const DerivativeOptions* options = nullptr,
        std::vector<double>* residuals_out = nullptr,
        DerivativeReport* report = nullptr) const
    {
        const int n = rows_of(R, n_coords);
        if (R.size() > std::numeric_limits<std::size_t>::max() /
                           static_cast<std::size_t>(n_coords))
            throw Error(GPR_ERR_INVALID_ARG, "hessian size overflows");
        std::vector<double> H(R.size() * static_cast<std::size_t>(n_coords));
        double* res = nullptr;
        std::size_t res_len = 0;
        if (residuals_out) {
            residuals_out->assign(static_cast<std::size_t>(n) * 6, 0.0);
            res = residuals_out->data();
            res_len = residuals_out->size();
        }
        check(gpr_model_mean_hessian_batch_checked(
            handle_, options, R.data(), R.size(), n, n_coords, H.data(),
            H.size(), res, res_len, report));
        return H;
    }

    void mean_hessian_batch_unchecked(const DerivativeOptions* options,
                                      const double* R, int n_points,
                                      int n_coords, double* H_out,
                                      double* residuals_out,
                                      DerivativeReport* report) const
    {
        check(gpr_model_mean_hessian_batch(handle_, options, R, n_points,
                                           n_coords, H_out, residuals_out,
                                           report));
    }

    /// H(x_b) v for the n_vectors rows of V at each point.
    [[nodiscard]] std::vector<double> mean_hessian_action_batch(
        const std::vector<double>& R, int n_coords,
        const std::vector<double>& V, int n_vectors,
        const DerivativeOptions* options = nullptr,
        DerivativeReport* report = nullptr) const
    {
        const int n = rows_of(R, n_coords);
        std::vector<double> Hv(V.size());
        check(gpr_model_mean_hessian_action_batch_checked(
            handle_, options, R.data(), R.size(), n, n_coords, V.data(),
            V.size(), n_vectors, Hv.data(), Hv.size(), report));
        return Hv;
    }

    void mean_hessian_action_batch_unchecked(const DerivativeOptions* options,
                                             const double* R, int n_points,
                                             int n_coords, const double* V,
                                             int n_vectors, double* Hv_out,
                                             DerivativeReport* report) const
    {
        check(gpr_model_mean_hessian_action_batch(handle_, options, R, n_points,
                                                  n_coords, V, n_vectors,
                                                  Hv_out, report));
    }

    /// Posterior covariance of v_i^T H w_j, one (n_left n_right)^2 matrix
    /// per point. A probabilistic estimate, not a bound.
    [[nodiscard]] std::vector<double> hessian_bilinear_covariance(
        const std::vector<double>& R, int n_coords,
        const std::vector<double>& V, int n_left, const std::vector<double>& W,
        int n_right, const DerivativeOptions* options = nullptr,
        DerivativeReport* report = nullptr) const
    {
        const int n = rows_of(R, n_coords);
        if (n_left < 0 || n_right < 0)
            throw Error(GPR_ERR_INVALID_ARG,
                        "direction counts must be non-negative");
        const std::size_t left = static_cast<std::size_t>(n_left);
        const std::size_t right = static_cast<std::size_t>(n_right);
        if (right != 0 &&
            left > std::numeric_limits<std::size_t>::max() / right)
            throw Error(GPR_ERR_INVALID_ARG, "covariance size overflows");
        const std::size_t pairs = left * right;
        if (pairs != 0 &&
            pairs > std::numeric_limits<std::size_t>::max() / pairs)
            throw Error(GPR_ERR_INVALID_ARG, "covariance size overflows");
        const std::size_t block = pairs * pairs;
        const std::size_t nn = static_cast<std::size_t>(n);
        if (block != 0 && nn > std::numeric_limits<std::size_t>::max() / block)
            throw Error(GPR_ERR_INVALID_ARG, "covariance size overflows");
        std::vector<double> cov(nn * block);
        check(gpr_model_hessian_bilinear_covariance_checked(
            handle_, options, R.data(), R.size(), n, n_coords, V.data(),
            V.size(), n_left, W.data(), W.size(), n_right, cov.data(),
            cov.size(), report));
        return cov;
    }

    void hessian_bilinear_covariance_unchecked(const DerivativeOptions* options,
                                               const double* R, int n_points,
                                               int n_coords, const double* V,
                                               int n_left, const double* W,
                                               int n_right, double* cov_out,
                                               DerivativeReport* report) const
    {
        check(gpr_model_hessian_bilinear_covariance(
            handle_, options, R, n_points, n_coords, V, n_left, W, n_right,
            cov_out, report));
    }

    /// Posterior variance of tr(A dH), one symmetric A per point.
    [[nodiscard]] std::vector<double> hessian_trace_variance(
        const std::vector<double>& R, int n_coords,
        const std::vector<double>& A,
        const DerivativeOptions* options = nullptr,
        DerivativeReport* report = nullptr) const
    {
        const int n = rows_of(R, n_coords);
        std::vector<double> var(static_cast<std::size_t>(n));
        check(gpr_model_hessian_trace_variance_checked(
            handle_, options, R.data(), R.size(), n, n_coords, A.data(),
            A.size(), var.data(), var.size(), report));
        return var;
    }

    void hessian_trace_variance_unchecked(const DerivativeOptions* options,
                                          const double* R, int n_points,
                                          int n_coords, const double* A,
                                          double* var_out,
                                          DerivativeReport* report) const
    {
        check(gpr_model_hessian_trace_variance(handle_, options, R, n_points,
                                               n_coords, A, var_out, report));
    }

    /// Posterior energy variances and gradient component variances.
    [[nodiscard]] std::pair<std::vector<double>, std::vector<double>>
    posterior_variance_batch(const std::vector<double>& R, int n_coords,
                             const DerivativeOptions* options = nullptr,
                             DerivativeReport* report = nullptr) const
    {
        const int n = rows_of(R, n_coords);
        std::vector<double> var_E(static_cast<std::size_t>(n));
        std::vector<double> var_G(R.size());
        check(gpr_model_posterior_variance_batch_checked(
            handle_, options, R.data(), R.size(), n, n_coords, var_E.data(),
            var_E.size(), var_G.data(), var_G.size(), report));
        return {std::move(var_E), std::move(var_G)};
    }

    void posterior_variance_batch_unchecked(const DerivativeOptions* options,
                                            const double* R, int n_points,
                                            int n_coords, double* var_E_out,
                                            double* var_G_out,
                                            DerivativeReport* report) const
    {
        check(gpr_model_posterior_variance_batch(handle_, options, R, n_points,
                                                 n_coords, var_E_out, var_G_out,
                                                 report));
    }

    /// Joint latent posterior covariance of the energy and gradient channels
    /// over the rows of R: row-major, order rows * (1 + n_coords), every
    /// energy first and then each gradient column. No observation noise and
    /// no calibration, unlike posterior_variance_batch.
    [[nodiscard]] std::vector<double> posterior_covariance_batch(
        const std::vector<double>& R, int n_coords,
        const DerivativeOptions* options = nullptr,
        DerivativeReport* report = nullptr) const
    {
        const int n = rows_of(R, n_coords);
        const std::size_t cols = static_cast<std::size_t>(n_coords) + 1U;
        const std::size_t nn = static_cast<std::size_t>(n);
        if (cols != 0 && nn > std::numeric_limits<std::size_t>::max() / cols)
            throw Error(GPR_ERR_INVALID_ARG, "covariance size overflows");
        const std::size_t order = nn * cols;
        if (order != 0 &&
            order > std::numeric_limits<std::size_t>::max() / order)
            throw Error(GPR_ERR_INVALID_ARG, "covariance size overflows");
        std::vector<double> cov(order * order);
        check(gpr_model_posterior_covariance_batch_checked(
            handle_, options, R.data(), R.size(), n, n_coords, cov.data(),
            cov.size(), report));
        return cov;
    }

    void posterior_covariance_batch_unchecked(const DerivativeOptions* options,
                                              const double* R, int n_points,
                                              int n_coords, double* cov_out,
                                              DerivativeReport* report) const
    {
        check(gpr_model_posterior_covariance_batch(
            handle_, options, R, n_points, n_coords, cov_out, report));
    }

    /// Condition on oracle rows (G_new = dE/dR) at the current
    /// hyperparameters and predict at the rows of R_query.
    [[nodiscard]] ConditionedPrediction condition_fixed(
        const std::vector<double>& R_new, const std::vector<double>& E_new,
        const std::vector<double>& G_new, const std::vector<double>& R_query,
        int n_coords, const DerivativeOptions* options = nullptr,
        DerivativeReport* report = nullptr)
    {
        const int n_new = rows_of(R_new, n_coords);
        const int n_query = rows_of(R_query, n_coords);
        ConditionedPrediction out;
        out.energy.resize(static_cast<std::size_t>(n_query));
        out.gradient.resize(R_query.size());
        out.energy_variance.resize(static_cast<std::size_t>(n_query));
        out.gradient_variance.resize(R_query.size());
        check(gpr_model_condition_fixed_checked(
            handle_, options, R_new.data(), R_new.size(), E_new.data(),
            E_new.size(), G_new.data(), G_new.size(), n_new, R_query.data(),
            R_query.size(), n_query, n_coords, out.energy.data(),
            out.energy.size(), out.gradient.data(), out.gradient.size(),
            out.energy_variance.data(), out.energy_variance.size(),
            out.gradient_variance.data(), out.gradient_variance.size(),
            report));
        return out;
    }

    void condition_fixed_unchecked(const DerivativeOptions* options,
                                   const double* R_new, const double* E_new,
                                   const double* G_new, int n_new,
                                   const double* R_query, int n_query,
                                   int n_coords, double* E_out, double* G_out,
                                   double* var_E_out, double* var_G_out,
                                   DerivativeReport* report)
    {
        check(gpr_model_condition_fixed(
            handle_, options, R_new, E_new, G_new, n_new, R_query, n_query,
            n_coords, E_out, G_out, var_E_out, var_G_out, report));
    }

    /// Condition on a fixed point with an optional exact Hessian or
    /// Hessian-vector-product callback and predict at R_query.
    [[nodiscard]] ConditionedPrediction condition_fixed_hessian(
        const std::vector<double>& R_new, const std::vector<double>& E_new,
        const std::vector<double>& G_new, const std::vector<double>* H_new,
        HvpFn hvp, void* user_data, const std::vector<double>& R_query,
        int n_coords, const DerivativeOptions* options = nullptr,
        DerivativeReport* report = nullptr)
    {
        const int n_new = rows_of(R_new, n_coords);
        const int n_query = rows_of(R_query, n_coords);
        ConditionedPrediction out;
        out.energy.resize(static_cast<std::size_t>(n_query));
        out.gradient.resize(R_query.size());
        out.energy_variance.resize(static_cast<std::size_t>(n_query));
        out.gradient_variance.resize(R_query.size());
        check(gpr_model_condition_fixed_hessian_checked(
            handle_, options, R_new.data(), R_new.size(), E_new.data(),
            E_new.size(), G_new.data(), G_new.size(), n_new,
            H_new ? H_new->data() : nullptr, H_new ? H_new->size() : 0, hvp,
            user_data, R_query.data(), R_query.size(), n_query, n_coords,
            out.energy.data(), out.energy.size(), out.gradient.data(),
            out.gradient.size(), out.energy_variance.data(),
            out.energy_variance.size(), out.gradient_variance.data(),
            out.gradient_variance.size(), report));
        return out;
    }

    [[nodiscard]] ConditionedPrediction condition_fixed(
        const std::vector<double>& R_new, const std::vector<double>& E_new,
        const std::vector<double>& G_new, const std::vector<double>& H_new,
        const std::vector<double>& R_query, int n_coords,
        const DerivativeOptions* options = nullptr,
        DerivativeReport* report = nullptr)
    {
        return condition_fixed_hessian(R_new, E_new, G_new, &H_new, nullptr,
                                       nullptr, R_query, n_coords, options,
                                       report);
    }

    void condition_fixed_hessian_unchecked(
        const DerivativeOptions* options, const double* R_new,
        const double* E_new, const double* G_new, int n_new,
        const double* H_new, HvpFn hvp, void* user_data, const double* R_query,
        int n_query, int n_coords, double* E_out, double* G_out,
        double* var_E_out, double* var_G_out, DerivativeReport* report)
    {
        check(gpr_model_condition_fixed_hessian(
            handle_, options, R_new, E_new, G_new, n_new, H_new, hvp, user_data,
            R_query, n_query, n_coords, E_out, G_out, var_E_out, var_G_out,
            report));
    }

private:
    static int rows_of(const std::vector<double>& R, int n_coords)
    {
        if (n_coords <= 0 || R.empty() ||
            R.size() % static_cast<std::size_t>(n_coords) != 0)
            throw Error(GPR_ERR_INVALID_ARG,
                        "point arrays must be a positive multiple of n_coords");
        const std::size_t rows = R.size() / static_cast<std::size_t>(n_coords);
        if (rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw Error(GPR_ERR_INVALID_ARG, "point count exceeds int");
        return static_cast<int>(rows);
    }

    gpr_model_t handle_ = nullptr;
    bool owns_ = false;
};

struct NebPosteriorFactorizations {
    long hssvd = 0;
    long cholesky = 0;
};

/// Factorizations performed by the band GP of a C-API NEB result.
/// Both are zero when result is null or the run did not train a GP.
[[nodiscard]] NebPosteriorFactorizations neb_posterior_factorizations(
    gpr_neb_t result);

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

    /// @brief Band oracle evaluations over all ranks, including validation.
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
        if (n_coords < 0)
            throw Error(GPR_ERR_INVALID_ARG, "n_coords must be non-negative");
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
        if (n < 0) throw Error(gpr_last_status(), gpr_last_error_message());
        std::vector<double> out(static_cast<std::size_t>(n));
        // An empty vector has no buffer. A non-null dummy lets
        // gpr_neb_result_all_energies reject a null or empty result.
        // The getter writes only while the image index is below n, so a
        // zero count does not store through the dummy.
        double unused = 0.0;
        check(gpr_neb_result_all_energies(handle_,
                                          n == 0 ? &unused : out.data(), n));
        return out;
    }

    [[nodiscard]] NebReport report() const
    {
        NebReport rep = make_neb_report();
        check(gpr_neb_result_report(handle_, &rep));
        return rep;
    }

    [[nodiscard]] NebPosteriorFactorizations posterior_factorizations() const
    {
        return neb_posterior_factorizations(handle_);
    }

    /// A prefactor half of this GP NEB; n_coords is the band's moving
    /// coordinates.
    [[nodiscard]] HtstHalf prefactor(HtstPoint point, int n_coords) const
    {
        detail::require_nonnegative_coords(n_coords);
        HtstHalf out;
        out.frequencies.resize(static_cast<std::size_t>(n_coords));
        out.measured.resize(static_cast<std::size_t>(n_coords));
        check(gpr_neb_result_prefactor_checked(
            handle_, static_cast<int>(point), &out.info, out.frequencies.data(),
            out.frequencies.size(), out.measured.data(), out.measured.size(),
            n_coords));
        return out;
    }

    void prefactor_unchecked(HtstPoint point, HtstHalfInfo* half,
                             double* frequencies_out, int* measured_out,
                             int n_coords) const
    {
        check(gpr_neb_result_prefactor(handle_, static_cast<int>(point), half,
                                       frequencies_out, measured_out,
                                       n_coords));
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

/// Defaults of gpr_training_config_t: no bound, no row selection.
inline TrainingConfig training_config_defaults()
{
    return gpr_training_config_defaults();
}

/// dimer_search_report with a training-set bound and a user row selection
/// (ABI 1.28); training may be null.
inline void dimer_search_training(
    const Potential& pot, const Atoms& atoms, const double* R_init,
    const double* orient_init, const DimerConfig& config,
    const TrainingConfig* training, const double* R_obs, const double* E_obs,
    const double* G_obs, int n_init_obs, double* R_saddle, double* E_saddle,
    double* orient_out, DimerReport& report)
{
    if (report.struct_size == 0) report.struct_size = sizeof(DimerReport);
    check(gpr_dimer_search_training(pot.handle(), atoms.handle(), R_init,
                                    orient_init, &config, training, R_obs,
                                    E_obs, G_obs, n_init_obs, R_saddle,
                                    E_saddle, orient_out, &report));
}

inline void neb_request_index_certificate(bool enable, double step = 0.0)
{
    check(gpr_neb_request_index_certificate(enable ? 1 : 0, step));
}

inline void neb_request_sidpp(bool enable)
{
    check(gpr_neb_request_sidpp(enable ? 1 : 0));
}

inline void neb_request_vibrational_stencil(int mode)
{
    check(gpr_neb_request_vibrational_stencil(mode));
}

inline void minimize_request_max_inner_steps(int max_inner_steps)
{
    check(gpr_minimize_request_max_inner_steps(max_inner_steps));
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

inline void minimize_potential(const Potential& pot, const int* atomic_nrs,
                               const double* box, const double* R_init,
                               int n_coords, const Atoms& atoms,
                               const MinimizeConfig& config, double* R_final,
                               double* E_final, double* G_final, int* converged,
                               int* n_oracle_calls)
{
    check(gpr_minimize_potential(pot.handle(), atomic_nrs, box, R_init,
                                 n_coords, atoms.handle(), &config, R_final,
                                 E_final, G_final, converged, n_oracle_calls));
}

/// The HTST half of a caller's row-major Hessian H at x.
[[nodiscard]] inline HtstHalf htst_half_from_hessian(
    const std::vector<double>& H, const std::vector<double>& x, HtstKind kind,
    const HtstOptions* options = nullptr,
    const std::vector<double>* masses = nullptr)
{
    if (x.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw Error(GPR_ERR_INVALID_ARG, "coordinate count exceeds int");
    if (masses && masses->size() >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw Error(GPR_ERR_INVALID_ARG, "mass count exceeds int");
    HtstHalf out;
    out.frequencies.resize(x.size());
    check(gpr_htst_half_from_hessian_checked(
        options, masses ? masses->data() : nullptr, masses ? masses->size() : 0,
        masses ? static_cast<int>(masses->size()) : 0, H.data(), H.size(),
        x.data(), x.size(), static_cast<int>(x.size()), static_cast<int>(kind),
        out.frequencies.data(), out.frequencies.size(), &out.info));
    // A Hessian measures every vibrational mode; flags follow the order of
    // frequencies, as in htst_half.
    out.measured.assign(x.size(), 0);
    const std::size_t flagged = std::min(
        x.size(), static_cast<std::size_t>(std::max(out.info.n_measured, 0)));
    std::fill_n(out.measured.begin(), flagged, 1);
    return out;
}

inline void htst_half_from_hessian_unchecked(const HtstOptions* options,
                                             const double* masses, int n_masses,
                                             const double* H, const double* x,
                                             int n_coords, HtstKind kind,
                                             double* frequencies_out,
                                             HtstHalfInfo* half)
{
    check(gpr_htst_half_from_hessian(options, masses, n_masses, H, x, n_coords,
                                     static_cast<int>(kind), frequencies_out,
                                     half));
}

/// The HTST half at x from a trained model (nullptr in MEASURED mode)
/// and an oracle (nullptr in SURROGATE mode).
[[nodiscard]] inline HtstHalf htst_half(
    const Model* model, gpr_oracle_fn oracle, void* user_data,
    const std::vector<double>& x, HtstKind kind,
    const HtstOptions* options = nullptr,
    const std::vector<double>* masses = nullptr)
{
    if (x.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw Error(GPR_ERR_INVALID_ARG, "coordinate count exceeds int");
    if (masses && masses->size() >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw Error(GPR_ERR_INVALID_ARG, "mass count exceeds int");
    HtstHalf out;
    out.frequencies.resize(x.size());
    out.measured.resize(x.size());
    check(gpr_htst_half_checked(
        model ? model->handle() : nullptr, oracle, user_data, options,
        masses ? masses->data() : nullptr, masses ? masses->size() : 0,
        masses ? static_cast<int>(masses->size()) : 0, x.data(), x.size(),
        static_cast<int>(x.size()), static_cast<int>(kind),
        out.frequencies.data(), out.frequencies.size(), out.measured.data(),
        out.measured.size(), &out.info));
    return out;
}

inline void htst_half_unchecked(const Model* model, gpr_oracle_fn oracle,
                                void* user_data, const HtstOptions* options,
                                const double* masses, int n_masses,
                                const double* x, int n_coords, HtstKind kind,
                                double* frequencies_out, int* measured_out,
                                HtstHalfInfo* half)
{
    check(gpr_htst_half(model ? model->handle() : nullptr, oracle, user_data,
                        options, masses, n_masses, x, n_coords,
                        static_cast<int>(kind), frequencies_out, measured_out,
                        half));
}

/// ln nu and its spread from a minimum and a saddle half.
[[nodiscard]] inline std::pair<double, double> htst_ln_prefactor(
    const HtstHalfInfo& minimum, const HtstHalfInfo& saddle)
{
    double ln_nu = 0.0, ln_nu_std = 0.0;
    check(gpr_htst_ln_prefactor(&minimum, &saddle, &ln_nu, &ln_nu_std));
    return {ln_nu, ln_nu_std};
}

/// Opt the searches started on this thread into prefactor halves.
/// Searches stay off until this call. nullptr sets enabled and SURROGATE.
inline void request_prefactor(const HtstOptions* options = nullptr,
                              const std::vector<double>* masses = nullptr)
{
    if (masses && masses->size() >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw Error(GPR_ERR_INVALID_ARG, "mass count exceeds int");
    check(gpr_request_prefactor(options, masses ? masses->data() : nullptr,
                                masses ? static_cast<int>(masses->size()) : 0));
}

/// A half of the last search on this thread.
[[nodiscard]] inline HtstHalf search_prefactor(HtstPoint point, int n_coords)
{
    detail::require_nonnegative_coords(n_coords);
    HtstHalf out;
    out.frequencies.resize(static_cast<std::size_t>(n_coords));
    out.measured.resize(static_cast<std::size_t>(n_coords));
    check(gpr_search_prefactor_checked(
        static_cast<int>(point), &out.info, out.frequencies.data(),
        out.frequencies.size(), out.measured.data(), out.measured.size(),
        n_coords));
    return out;
}

inline void search_prefactor_unchecked(HtstPoint point, HtstHalfInfo* half,
                                       double* frequencies_out,
                                       int* measured_out, int n_coords)
{
    check(gpr_search_prefactor(static_cast<int>(point), half, frequencies_out,
                               measured_out, n_coords));
}

inline std::pair<double, std::vector<double>> potential_lj(
    const std::vector<double>& x, int n_atoms, double epsilon = 1.0,
    double sigma = 1.0)
{
    if (n_atoms < 0 || n_atoms > std::numeric_limits<int>::max() / 3)
        throw Error(GPR_ERR_INVALID_ARG, "n_atoms out of range");
    const std::size_t need = static_cast<std::size_t>(n_atoms) * 3;
    if (x.size() < need)
        throw Error(GPR_ERR_INVALID_ARG, "LJ positions shorter than 3*n_atoms");
    double e = 0.0;
    std::vector<double> g(need);
    check(gpr_potential_lj(x.data(), n_atoms, epsilon, sigma, &e, g.data()));
    return {e, std::move(g)};
}

inline std::pair<double, std::vector<double>> potential_muller_brown(
    const std::vector<double>& xy)
{
    if (xy.size() < 2)
        throw Error(GPR_ERR_INVALID_ARG, "Muller-Brown expects 2 coordinates");
    double e = 0.0;
    std::vector<double> g(2);
    check(gpr_potential_muller_brown(xy.data(), &e, g.data()));
    return {e, std::move(g)};
}

inline std::pair<double, std::vector<double>> potential_leps(
    const std::vector<double>& r)
{
    if (r.size() < 2)
        throw Error(GPR_ERR_INVALID_ARG, "LEPS expects 2 coordinates");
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

inline void set_linalg_threads(int threads)
{
    check(gpr_set_linalg_threads(threads));
}

inline void set_training_product(const std::string& spec)
{
    check(gpr_set_training_product(spec.c_str()));
}

/// Thread-local rgpot potential used as the residual prior mean.
inline void set_prior_mean_potential(const std::string& spec)
{
    check(gpr_set_prior_mean_potential(spec.c_str()));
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

}  // namespace capi
}  // namespace gpr

#endif  // GPRIDGE_HPP
