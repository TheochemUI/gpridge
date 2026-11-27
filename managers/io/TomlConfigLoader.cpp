// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "TomlConfigLoader.h"

#ifdef USE_CAPNP
#include <capnp/dynamic.h>
#include <kj/exception.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <toml++/toml.hpp>
#include <type_traits>
#include <utility>
#include <vector>

#include "gpr/auxiliary/ForceNorm.h"
#include "gpr/ml/gp/RigidNullDeflation.h"
#include "gpr/neb/GPNEB.h"
#include "schema/params.capnp.h"

namespace gpr::io {

ConfigValueRangeError::ConfigValueRangeError(std::string path, Reason reason)
    : std::invalid_argument(
          std::string(reason == Reason::NotFinite     ? "Non-finite"
                      : reason == Reason::NotIntegral ? "Fractional"
                                                      : "Out-of-range") +
          " value for integer configuration key: " + path),
      key_(),
      path_(std::move(path)),
      reason_(reason)
{
    const auto pos = path_.rfind('.');
    key_ = (pos == std::string::npos) ? path_ : path_.substr(pos + 1);
}

namespace {

thread_local std::vector<std::string> g_key_context;

constexpr std::size_t kMaxSuggestionDistance = 3;
constexpr std::size_t kSuggestionCharsPerEdit = 3;

std::size_t suggestionDistanceLimit(std::size_t token_length)
{
    return std::max<std::size_t>(
        1, std::min(kMaxSuggestionDistance,
                    token_length / kSuggestionCharsPerEdit));
}

struct ScopedKeyContext {
    explicit ScopedKeyContext(std::string context)
    {
        g_key_context.push_back(std::move(context));
    }
    ~ScopedKeyContext()
    {
        g_key_context.pop_back();
    }
};

std::size_t editDistance(std::string_view left, std::string_view right)
{
    std::vector<std::size_t> previous(right.size() + 1);
    std::vector<std::size_t> current(right.size() + 1);
    for (std::size_t j = 0; j <= right.size(); ++j)
        previous[j] = j;
    for (std::size_t i = 1; i <= left.size(); ++i) {
        current[0] = i;
        for (std::size_t j = 1; j <= right.size(); ++j) {
            const std::size_t substitution =
                previous[j - 1] + (left[i - 1] == right[j - 1] ? 0 : 1);
            current[j] =
                std::min({previous[j] + 1, current[j - 1] + 1, substitution});
        }
        std::swap(previous, current);
    }
    return previous.back();
}

std::string keyPath(std::string_view key)
{
    if (g_key_context.empty()) return std::string(key);
    return g_key_context.back() + "." + std::string(key);
}

bool allowUnknownTomlKeys()
{
    const char* raw = std::getenv("GPR_TOML_ALLOW_UNKNOWN_KEYS");
    if (!raw) return false;
    std::string value(raw);
    std::transform(
        value.begin(), value.end(), value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

std::string joinQuoted(
    const std::vector<std::pair<std::size_t, std::string>>& names)
{
    std::ostringstream out;
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i) out << ", ";
        out << '\'' << names[i].second << '\'';
    }
    return out.str();
}

template <class T>
constexpr const char* expectedTomlType()
{
    if constexpr (std::is_same_v<T, bool>)
        return "bool";
    else if constexpr (std::is_same_v<T, std::string>)
        return "string";
    else if constexpr (std::is_floating_point_v<T>)
        return "float";
    else if constexpr (std::is_integral_v<T>)
        return "integer";
    else
        return "value";
}

const toml::table* tableAt(const toml::table& parent, std::string_view key)
{
    const auto node = parent[key];
    if (!node) return nullptr;
    if (const auto* table = node.as_table()) return table;
    throw std::invalid_argument("Expected a table for configuration key: " +
                                keyPath(key));
}

// The allow-list of each table must name exactly the keys that the populate
// function reads from it.
void rejectUnknownKeys(const toml::table& table,
                       std::initializer_list<std::string_view> allowed,
                       std::string_view context)
{
    for (const auto& entry: table) {
        const std::string_view key = entry.first.str();
        if (std::find(allowed.begin(), allowed.end(), key) != allowed.end())
            continue;
        std::vector<std::pair<std::size_t, std::string>> candidates;
        candidates.reserve(allowed.size());
        for (const auto name: allowed)
            candidates.emplace_back(editDistance(key, name), std::string(name));
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& left, const auto& right) {
                      if (left.first != right.first)
                          return left.first < right.first;
                      return left.second < right.second;
                  });
        const std::string full_key =
            (context.empty() ? std::string(key)
                             : std::string(context) + "." + std::string(key));
        // One edit per three characters of the shorter spelling, and at
        // least one so a single-character typo on a short key still matches.
        const std::size_t shorter =
            candidates.empty()
                ? 0
                : std::min(key.size(), candidates.front().second.size());
        const std::size_t suggestion_limit =
            std::max<std::size_t>(1, shorter / 3);
        const std::string suggestion =
            (!candidates.empty() &&
             candidates.front().first <= suggestion_limit)
                ? std::string(" Did you mean '") + candidates.front().second +
                      "'?"
                : "";
        const std::string valid =
            " Valid keys: " + joinQuoted(candidates) + ".";
        if (allowUnknownTomlKeys()) {
            std::cerr
                << "warning: ignoring unknown configuration key: " << full_key
                << "." << valid
                << " Set GPR_TOML_ALLOW_UNKNOWN_KEYS=false (or unset it) to "
                   "restore strict rejection.\n";
            continue;
        }
        throw std::invalid_argument("Unknown configuration key: " + full_key +
                                    "." + valid + suggestion);
    }
}

// toml++ converts a floating-point node to an integer through int64_t before
// it compares the value with the range of T, and that conversion is undefined
// outside [-2^63, 2^63). A number therefore reaches an integer type only after
// these checks.
template <class T>
std::optional<T> checkedValue(const toml::node& node, std::string_view key)
{
    if constexpr (!std::is_integral_v<T> || std::is_same_v<T, bool>) {
        return node.value<T>();
    } else {
        using Reason = ConfigValueRangeError::Reason;
        if (const auto* integer = node.as_integer()) {
            if (!std::in_range<T>(integer->get()))
                throw ConfigValueRangeError(std::string(key),
                                            Reason::OutOfRange);
            return static_cast<T>(integer->get());
        }
        if (const auto* floating = node.as_floating_point()) {
            const double value = floating->get();
            if (!std::isfinite(value))
                throw ConfigValueRangeError(std::string(key),
                                            Reason::NotFinite);
            if (std::trunc(value) != value)
                throw ConfigValueRangeError(std::string(key),
                                            Reason::NotIntegral);
            // lowest() is 0 or -2^digits and the first whole number above
            // max() is 2^digits, so both bounds are exact in binary64.
            if (value < static_cast<double>(std::numeric_limits<T>::lowest()) ||
                value >= std::ldexp(1.0, std::numeric_limits<T>::digits))
                throw ConfigValueRangeError(std::string(key),
                                            Reason::OutOfRange);
            return static_cast<T>(value);
        }
        return node.value<T>();
    }
}

template <class T, class Setter>
void setIfPresent(const toml::table& table, std::string_view key, Setter setter)
{
    const auto node = table[key];
    if (!node) return;
    const auto path = keyPath(key);
    const auto value = checkedValue<T>(*node.node(), path);
    if (!value) {
        throw std::invalid_argument(
            "Invalid type for configuration key: " + path + " (expected " +
            expectedTomlType<T>() + ")");
    }
    setter(*value);
}

template <class Enum>
Enum parseEnumValue(
    std::string_view key_path, const std::string& value,
    std::initializer_list<std::pair<std::string_view, Enum>> options)
{
    for (const auto& [token, parsed]: options)
        if (value == token) return parsed;
    std::vector<std::pair<std::size_t, std::string>> candidates;
    candidates.reserve(options.size());
    for (const auto& [token, parsed]: options) {
        (void)parsed;
        candidates.emplace_back(editDistance(value, token), std::string(token));
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& left, const auto& right) {
                  if (left.first != right.first)
                      return left.first < right.first;
                  return left.second < right.second;
              });
    const std::string suggestion =
        (!candidates.empty() &&
         candidates.front().first <= suggestionDistanceLimit(value.size()))
            ? std::string(" Did you mean '") + candidates.front().second + "'?"
            : "";
    throw std::invalid_argument(
        "Invalid value for configuration key: " + std::string(key_path) +
        " = '" + value + "'. Valid values: " + joinQuoted(candidates) + "." +
        suggestion);
}

gpr::schema::VibrationalStencil parseVibrationalStencilToml(
    const std::string& value)
{
    return parseEnumValue<gpr::schema::VibrationalStencil>(
        "band.vibrational_stencil", value,
        {{"full", gpr::schema::VibrationalStencil::FULL},
         {"vibrational", gpr::schema::VibrationalStencil::VIBRATIONAL}});
}

gpr::schema::NebMode parseNebModeToml(const std::string& s)
{
    return parseEnumValue<gpr::schema::NebMode>(
        "band.mode", s,
        {{"standard", gpr::schema::NebMode::STANDARD},
         {"aie", gpr::schema::NebMode::AIE},
         {"oie", gpr::schema::NebMode::OIE},
         {"gp_aie", gpr::schema::NebMode::GP_AIE},
         {"gp_oie", gpr::schema::NebMode::GP_OIE}});
}

gpr::schema::AcquisitionType parseAcquisitionToml(const std::string& s)
{
    return parseEnumValue<gpr::schema::AcquisitionType>(
        "acquisition.kind", s,
        {{"ucb", gpr::schema::AcquisitionType::UCB},
         {"imspe", gpr::schema::AcquisitionType::IMSPE},
         {"ei", gpr::schema::AcquisitionType::EXPECTED_IMPROVEMENT},
         {"max_variance", gpr::schema::AcquisitionType::MAX_VARIANCE},
         {"max_force", gpr::schema::AcquisitionType::MAX_FORCE},
         {"thompson", gpr::schema::AcquisitionType::THOMPSON_SAMPLING},
         {"priorityCascade", gpr::schema::AcquisitionType::PRIORITY_CASCADE},
         {"priority_cascade", gpr::schema::AcquisitionType::PRIORITY_CASCADE},
         {"tpe", gpr::schema::AcquisitionType::TPE},
         {"psbax", gpr::schema::AcquisitionType::PSBAX}});
}

gpr::schema::UncertaintyMode parseUncertaintyModeToml(const std::string& s)
{
    return parseEnumValue<gpr::schema::UncertaintyMode>(
        "uncertainty.mode", s,
        {{"laplace", gpr::schema::UncertaintyMode::LAPLACE},
         {"laplace-slice", gpr::schema::UncertaintyMode::LAPLACE_SLICE},
         {"laplace_slice", gpr::schema::UncertaintyMode::LAPLACE_SLICE},
         {"eb", gpr::schema::UncertaintyMode::EB},
         {"svgd", gpr::schema::UncertaintyMode::SVGD},
         {"bma", gpr::schema::UncertaintyMode::BMA},
         {"map", gpr::schema::UncertaintyMode::MAP}});
}

// Collapses the --use-psis-laplace / --use-psis-deterministic /
// --use-delta-method triplet into the VarianceArm enum. Mirrors the
// CLI vocabulary: "psis" (random draws) / "psis-deterministic"
// (default) / "delta" / "none".
gpr::schema::VarianceArm parseVarianceArmToml(const std::string& s)
{
    return parseEnumValue<gpr::schema::VarianceArm>(
        "uncertainty.variance_arm", s,
        {{"psis", gpr::schema::VarianceArm::PSIS_RANDOM},
         {"psis-random", gpr::schema::VarianceArm::PSIS_RANDOM},
         {"psis_random", gpr::schema::VarianceArm::PSIS_RANDOM},
         {"delta", gpr::schema::VarianceArm::DELTA_METHOD},
         {"delta-method", gpr::schema::VarianceArm::DELTA_METHOD},
         {"delta_method", gpr::schema::VarianceArm::DELTA_METHOD},
         {"none", gpr::schema::VarianceArm::NONE},
         {"psis-deterministic", gpr::schema::VarianceArm::PSIS_DETERMINISTIC},
         {"psis_deterministic", gpr::schema::VarianceArm::PSIS_DETERMINISTIC}});
}

gpr::schema::HyperparameterWorkflowMode parseHyperparameterModeToml(
    const std::string& s)
{
    return parseEnumValue<gpr::schema::HyperparameterWorkflowMode>(
        "gp.hyperparameter_mode", s,
        {{"map_lbfgs", gpr::schema::HyperparameterWorkflowMode::MAP_LBFGS},
         {"lbfgs", gpr::schema::HyperparameterWorkflowMode::MAP_LBFGS},
         {"bb", gpr::schema::HyperparameterWorkflowMode::MAP_LBFGS},
         {"scg", gpr::schema::HyperparameterWorkflowMode::SCG},
         {"inla", gpr::schema::HyperparameterWorkflowMode::INLA}});
}

gpr::schema::HyperparameterObjective parseHyperparameterObjectiveToml(
    const std::string& s)
{
    return parseEnumValue<gpr::schema::HyperparameterObjective>(
        "gp.hyperparameter_objective", s,
        {{"loo", gpr::schema::HyperparameterObjective::LOO},
         {"loocv", gpr::schema::HyperparameterObjective::LOO},
         {"loo_cv", gpr::schema::HyperparameterObjective::LOO},
         {"blockLoo", gpr::schema::HyperparameterObjective::BLOCK_LOO},
         {"block_loo", gpr::schema::HyperparameterObjective::BLOCK_LOO},
         {"local-loo", gpr::schema::HyperparameterObjective::BLOCK_LOO},
         {"local_loo", gpr::schema::HyperparameterObjective::BLOCK_LOO},
         {"nlml", gpr::schema::HyperparameterObjective::NLML}});
}

gpr::schema::DistanceMetric parseDistanceMetricToml(const std::string& s)
{
    return parseEnumValue<gpr::schema::DistanceMetric>(
        "trust.metric", s,
        {{"max1dlog", gpr::schema::DistanceMetric::MAX1_D_LOG},
         {"max_1d_log", gpr::schema::DistanceMetric::MAX1_D_LOG},
         {"rmsd", gpr::schema::DistanceMetric::RMSD},
         {"emd", gpr::schema::DistanceMetric::EMD}});
}

gpr::schema::MetatomicSo3Policy parseSo3PolicyToml(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return parseEnumValue<gpr::schema::MetatomicSo3Policy>(
        "oracle.metatomic.so3_policy", s,
        {{"raw", gpr::schema::MetatomicSo3Policy::RAW},
         {"always", gpr::schema::MetatomicSo3Policy::ALWAYS},
         {"adaptive", gpr::schema::MetatomicSo3Policy::ADAPTIVE}});
}

void populateBand(const toml::table& root, gpr::schema::NebParams::Builder neb)
{
    const auto* band = tableAt(root, "band");
    if (!band) return;
    const ScopedKeyContext band_context("band");
    rejectUnknownKeys(*band,
                      {"nimages",
                       "mode",
                       "converged_force",
                       "convergence_force_norm",
                       "max_iterations",
                       "max_inner_iter",
                       "spring_constant",
                       "spring_constant_min",
                       "geometric_spring",
                       "climbing_image",
                       "climbing_image_converged_only",
                       "ci_activation_tol",
                       "ci_activation_factor",
                       "idpp",
                       "sidpp",
                       "sidpp_alpha",
                       "sidpp_geodesic",
                       "geodesic_image_prior",
                       "endpoint_assign",
                       "endpoint_assign_kmax",
                       "midrun_realign",
                       "reparam_period",
                       "reparam_tol",
                       "eon_inner_mode",
                       "irc_saddle_hessian",
                       "vibrational_stencil",
                       "lbfgs",
                       "mmf"},
                      "band");
    setIfPresent<int32_t>(*band, "nimages",
                          [&](const auto& value) { neb.setNImages(value); });
    setIfPresent<std::string>(*band, "mode", [&](const auto& value) {
        neb.setMode(parseNebModeToml(value));
    });
    setIfPresent<std::string>(
        *band, "irc_saddle_hessian", [&](const auto& value) {
            neb.setIrcSaddleHessian(
                parseEnumValue<gpr::schema::IrcSaddleHessian>(
                    "band.irc_saddle_hessian", value,
                    {{"measured", gpr::schema::IrcSaddleHessian::MEASURED},
                     {"model", gpr::schema::IrcSaddleHessian::MODEL}}));
        });
    setIfPresent<std::string>(
        *band, "vibrational_stencil", [&](const auto& value) {
            neb.setVibrationalStencil(parseVibrationalStencilToml(value));
        });
    setIfPresent<double>(*band, "converged_force", [&](const auto& value) {
        neb.setConvergedForce(value);
    });
    setIfPresent<std::string>(
        *band, "convergence_force_norm", [&](const auto& value) {
            const auto norm = gpr::parseForceNorm(value);
            auto field = neb.initForceNorm();
            if (!norm) {
                field.setAutomatic();
                return;
            }
            switch (*norm) {
                case ConvergenceNormType::L2_NORM:
                    field.setSelected(
                        gpr::schema::ConvergenceForceNorm::L2_NORM);
                    break;
                case ConvergenceNormType::LINF_NORM:
                    field.setSelected(
                        gpr::schema::ConvergenceForceNorm::LINF_NORM);
                    break;
                case ConvergenceNormType::MAX_FORCE_ON_ATOM:
                    field.setSelected(
                        gpr::schema::ConvergenceForceNorm::MAX_FORCE_ON_ATOM);
                    break;
            }
        });
    setIfPresent<int32_t>(*band, "max_iterations", [&](const auto& value) {
        neb.setMaxIterations(value);
    });
    setIfPresent<int32_t>(*band, "max_inner_iter", [&](const auto& value) {
        neb.setMaxInnerIter(value);
    });
    setIfPresent<double>(*band, "spring_constant", [&](const auto& value) {
        neb.setSpringConstant(value);
    });
    setIfPresent<double>(*band, "spring_constant_min", [&](const auto& value) {
        neb.setSpringConstantMin(value);
    });
    setIfPresent<bool>(*band, "geometric_spring", [&](const auto& value) {
        neb.setGeometricSpring(value);
    });
    setIfPresent<bool>(*band, "climbing_image",
                       [&](const auto& value) { neb.setClimbingImage(value); });
    setIfPresent<bool>(
        *band, "climbing_image_converged_only",
        [&](const auto& value) { neb.setClimbingImageConvergedOnly(value); });
    setIfPresent<double>(*band, "ci_activation_tol", [&](const auto& value) {
        neb.setCiActivationTol(value);
    });
    setIfPresent<double>(*band, "ci_activation_factor", [&](const auto& value) {
        neb.setCiActivationFactor(value);
    });
    setIfPresent<bool>(*band, "idpp",
                       [&](const auto& value) { neb.setIdpp(value); });
    setIfPresent<bool>(*band, "sidpp",
                       [&](const auto& value) { neb.setSidpp(value); });
    setIfPresent<double>(*band, "sidpp_alpha",
                         [&](const auto& value) { neb.setSidppAlpha(value); });
    setIfPresent<bool>(*band, "sidpp_geodesic",
                       [&](const auto& value) { neb.setSidppGeodesic(value); });
    // Each seeding key selects its initializer on its own: sidpp = true
    // and sidpp_geodesic = true turn on the IDPP gate the band builder
    // reads, and the geodesic key also selects the sequential variant.
    setIfPresent<bool>(*band, "sidpp", [&](const auto& value) {
        if (value) neb.setIdpp(true);
    });
    setIfPresent<bool>(*band, "sidpp_geodesic", [&](const auto& value) {
        if (value) {
            neb.setSidpp(true);
            neb.setIdpp(true);
        }
    });
    setIfPresent<bool>(*band, "geodesic_image_prior", [&](const auto& value) {
        neb.setGeodesicImagePrior(value);
    });
    setIfPresent<bool>(*band, "endpoint_assign", [&](const auto& value) {
        neb.setEndpointAssign(value);
    });
    setIfPresent<double>(*band, "endpoint_assign_kmax", [&](const auto& value) {
        neb.setEndpointAssignKmax(value);
    });
    setIfPresent<bool>(*band, "midrun_realign",
                       [&](const auto& value) { neb.setMidrunRealign(value); });
    setIfPresent<int32_t>(*band, "reparam_period", [&](const auto& value) {
        neb.setReparamPeriod(value);
    });
    setIfPresent<double>(*band, "reparam_tol",
                         [&](const auto& value) { neb.setReparamTol(value); });
    setIfPresent<bool>(*band, "eon_inner_mode",
                       [&](const auto& value) { neb.setEonInnerMode(value); });
    if (const auto* table = tableAt(*band, "lbfgs")) {
        const ScopedKeyContext lbfgs_context("band.lbfgs");
        rejectUnknownKeys(
            *table,
            {"max_move", "memory", "inverse_curvature", "finite_difference",
             "auto_scale", "angle_reset", "distance_reset", "newton_agreement",
             "sketch_history", "sketch_seed", "sketch_h0_rank",
             "sketch_h0_eps"},
            "band.lbfgs");
        auto options = neb.getLbfgs();
        setIfPresent<double>(*table, "max_move", [&](const auto& value) {
            options.setMaxMove(value);
        });
        setIfPresent<int32_t>(*table, "memory", [&](const auto& value) {
            options.setMemory(value);
        });
        setIfPresent<double>(
            *table, "inverse_curvature",
            [&](const auto& value) { options.setInverseCurvature(value); });
        setIfPresent<double>(
            *table, "finite_difference",
            [&](const auto& value) { options.setFiniteDifference(value); });
        setIfPresent<bool>(*table, "auto_scale", [&](const auto& value) {
            options.setAutoScale(value);
        });
        setIfPresent<bool>(*table, "angle_reset", [&](const auto& value) {
            options.setAngleReset(value);
        });
        setIfPresent<bool>(*table, "distance_reset", [&](const auto& value) {
            options.setDistanceReset(value);
        });
        setIfPresent<int32_t>(*table, "sketch_history", [&](const auto& value) {
            options.setSketchHistory(value);
        });
        setIfPresent<uint64_t>(*table, "sketch_seed", [&](const auto& value) {
            options.setSketchSeed(value);
        });
        setIfPresent<int32_t>(*table, "sketch_h0_rank", [&](const auto& value) {
            options.setSketchH0Rank(value);
        });
        setIfPresent<double>(*table, "sketch_h0_eps", [&](const auto& value) {
            options.setSketchH0Eps(value);
        });
        setIfPresent<double>(
            *table, "newton_agreement", [&](const auto& value) {
                gpr::neb::GPNEBConfig::requireLbfgsNewtonAgreement(value);
                options.setNewtonAgreement(value);
            });
    }
    if (const auto* table = tableAt(*band, "mmf")) {
        const ScopedKeyContext mmf_context("band.mmf");
        rejectUnknownKeys(
            *table,
            {"use_mmf", "rg_minmode_dimer", "trigger_force", "trigger_factor",
             "max_steps", "ci_stability_count", "angle_tol", "max_phases",
             "max_inner_iter", "max_rot_iter", "eval_image1", "perturb",
             "keep_improving", "imspe_soft_threshold"},
            "band.mmf");
        auto options = neb.getMmf();
        setIfPresent<bool>(*table, "use_mmf", [&](const auto& value) {
            options.setUseMmf(value);
        });
        setIfPresent<bool>(*table, "rg_minmode_dimer", [&](const auto& value) {
            options.setRgMinmodeDimer(value);
        });
        setIfPresent<double>(*table, "trigger_force", [&](const auto& value) {
            options.setTriggerForce(value);
        });
        setIfPresent<double>(*table, "trigger_factor", [&](const auto& value) {
            options.setTriggerFactor(value);
        });
        setIfPresent<int64_t>(*table, "max_steps", [&](const auto& value) {
            options.setMaxSteps(value);
        });
        setIfPresent<int64_t>(
            *table, "ci_stability_count",
            [&](const auto& value) { options.setCiStabilityCount(value); });
        setIfPresent<double>(*table, "angle_tol", [&](const auto& value) {
            options.setAngleTol(value);
        });
        setIfPresent<int32_t>(*table, "max_phases", [&](const auto& value) {
            options.setMaxPhases(value);
        });
        setIfPresent<int32_t>(*table, "max_inner_iter", [&](const auto& value) {
            options.setMaxInnerIter(value);
        });
        setIfPresent<int32_t>(*table, "max_rot_iter", [&](const auto& value) {
            options.setMaxRotIter(value);
        });
        setIfPresent<bool>(*table, "eval_image1", [&](const auto& value) {
            options.setEvalImage1(value);
        });
        setIfPresent<double>(*table, "perturb", [&](const auto& value) {
            options.setPerturb(value);
        });
        setIfPresent<bool>(*table, "keep_improving", [&](const auto& value) {
            options.setKeepImproving(value);
        });
        setIfPresent<double>(
            *table, "imspe_soft_threshold",
            [&](const auto& value) { options.setImspeSoftThreshold(value); });
    }
}

void populateGp(const toml::table& root,
                gpr::schema::InputParameters::Builder params)
{
    const auto* table = tableAt(root, "gp");
    if (!table) return;
    const ScopedKeyContext gp_context("gp");
    rejectUnknownKeys(*table,
                      {"gp_sigma2",
                       "jitter_sigma2",
                       "noise_sigma2",
                       "no_output_norm",
                       "zbl_prior_mean",
                       "use_rigid_null_deflation",
                       "profile_predict_mean",
                       "profile_energy_split",
                       "profile_gradient_split",
                       "hyperparameter_mode",
                       "hyperparameter_objective",
                       "max_iter",
                       "tol_func",
                       "tol_sol",
                       "ls_prior",
                       "principled_nugget",
                       "kappa_max",
                       "hssvd",
                       "scalapack_block_size",
                       "scalapack_nprow"},
                      "gp");
    auto model = params.getGpr();
    setIfPresent<double>(*table, "gp_sigma2",
                         [&](const auto& value) { model.setGpSigma2(value); });
    setIfPresent<double>(*table, "jitter_sigma2", [&](const auto& value) {
        model.setJitterSigma2(value);
    });
    setIfPresent<double>(*table, "noise_sigma2", [&](const auto& value) {
        model.setNoiseSigma2(value);
    });
    setIfPresent<bool>(*table, "no_output_norm", [&](const auto& value) {
        model.setDisableOutputNormalization(value);
    });
    setIfPresent<bool>(*table, "zbl_prior_mean", [&](const auto& value) {
        model.setUseZblPriorMean(value);
    });
    setIfPresent<bool>(
        *table, "use_rigid_null_deflation",
        [&](const auto& value) { model.setUseRigidNullDeflation(value); });
    setIfPresent<bool>(*table, "profile_predict_mean", [&](const auto& value) {
        model.setProfilePredictMean(value);
    });
    setIfPresent<bool>(*table, "profile_energy_split", [&](const auto& value) {
        model.setProfileEnergySplit(value);
    });
    setIfPresent<bool>(
        *table, "profile_gradient_split",
        [&](const auto& value) { model.setProfileGradientSplit(value); });
    auto optimizer = params.getOptimizer();
    optimizer.setWorkflowModeExplicit(!!(*table)["hyperparameter_mode"]);
    optimizer.setObjectiveExplicit(!!(*table)["hyperparameter_objective"]);
    setIfPresent<std::string>(
        *table, "hyperparameter_mode", [&](const auto& value) {
            optimizer.setWorkflowMode(parseHyperparameterModeToml(value));
        });
    setIfPresent<std::string>(
        *table, "hyperparameter_objective", [&](const auto& value) {
            optimizer.setObjective(parseHyperparameterObjectiveToml(value));
        });
    setIfPresent<int32_t>(*table, "max_iter", [&](const auto& value) {
        optimizer.setMaxIter(value);
    });
    setIfPresent<double>(*table, "tol_func", [&](const auto& value) {
        optimizer.setTolFunc(value);
    });
    setIfPresent<double>(*table, "tol_sol", [&](const auto& value) {
        optimizer.setTolSol(value);
    });
    auto priors = optimizer.getLengthScalePriors();
    setIfPresent<bool>(*table, "ls_prior", [&](const auto& value) {
        priors.setLengthScalePrior(value);
    });
    auto hssvd = params.getHsSvd();
    setIfPresent<bool>(*table, "principled_nugget", [&](const auto& value) {
        hssvd.setPrincipledNugget(value);
    });
    setIfPresent<double>(*table, "kappa_max",
                         [&](const auto& value) { hssvd.setKappaMax(value); });
    if (const auto* options = tableAt(*table, "hssvd")) {
        const ScopedKeyContext hssvd_context("gp.hssvd");
        rejectUnknownKeys(
            *options,
            {"use_solver", "use_objective_contractions", "dual_chop_tol",
             "dual_randomized_sketch", "dual_lapack_rrr",
             "local_active_set_size", "local_posterior_active_set_size"},
            "gp.hssvd");
        setIfPresent<bool>(*options, "use_solver", [&](const auto& value) {
            hssvd.setUseSolver(value);
        });
        setIfPresent<bool>(*options, "use_objective_contractions",
                           [&](const auto& value) {
                               hssvd.setUseObjectiveContractions(value);
                           });
        setIfPresent<double>(*options, "dual_chop_tol", [&](const auto& value) {
            hssvd.setDualChopTol(value);
        });
        setIfPresent<int32_t>(
            *options, "dual_randomized_sketch",
            [&](const auto& value) { hssvd.setDualRandomizedSketch(value); });
        setIfPresent<bool>(*options, "dual_lapack_rrr", [&](const auto& value) {
            hssvd.setDualLapackRrr(value);
        });
        setIfPresent<int32_t>(
            *options, "local_active_set_size",
            [&](const auto& value) { hssvd.setLocalActiveSetSize(value); });
        setIfPresent<int32_t>(*options, "local_posterior_active_set_size",
                              [&](const auto& value) {
                                  hssvd.setLocalPosteriorActiveSetSize(value);
                              });
    }
    using Field = gpr::schema::GpInitializationField;
    std::vector<Field> configured_fields;
    for (const auto& entry: {std::pair{"gp_sigma2", Field::COVARIANCE_NOISE},
                             std::pair{"jitter_sigma2", Field::JITTER},
                             std::pair{"noise_sigma2", Field::LIKELIHOOD_NOISE},
                             std::pair{"max_iter", Field::MAX_ITERATIONS},
                             std::pair{"tol_func", Field::FUNCTION_TOLERANCE},
                             std::pair{"tol_sol", Field::SOLUTION_TOLERANCE}}) {
        if ((*table)[entry.first]) configured_fields.push_back(entry.second);
    }
    auto fields = params.initGpInitializationFields(configured_fields.size());
    for (std::size_t i = 0; i < configured_fields.size(); ++i)
        fields.set(i, configured_fields[i]);

    auto linalg = params.getLinearAlgebra();
    setIfPresent<int32_t>(
        *table, "scalapack_block_size",
        [&](const auto& value) { linalg.setScalapackBlockSize(value); });
    setIfPresent<int32_t>(*table, "scalapack_nprow", [&](const auto& value) {
        linalg.setScalapackNprow(value);
    });
}

void populateUncertainty(const toml::table& root,
                         gpr::schema::InputParameters::Builder params)
{
    const auto* table = tableAt(root, "uncertainty");
    if (!table) return;
    const ScopedKeyContext uncertainty_context("uncertainty");
    rejectUnknownKeys(
        *table,
        {"mode", "variance_arm", "rff_features", "rff_force_tol_fraction",
         "accept_tau", "accept_tau_relative", "inner_unc_relative",
         "stable_posterior_variance"},
        "uncertainty");
    auto options = params.getUncertainty();
    setIfPresent<std::string>(*table, "mode", [&](const auto& value) {
        options.setMode(parseUncertaintyModeToml(value));
    });
    setIfPresent<std::string>(*table, "variance_arm", [&](const auto& value) {
        options.setVarianceArm(parseVarianceArmToml(value));
    });
    if (const auto node = (*table)["rff_features"]) {
        if (const auto* text = node.as_string()) {
            if (text->get() != "auto") {
                throw std::invalid_argument(
                    "uncertainty.rff_features must be a non-negative integer "
                    "or \"auto\"");
            }
            options.setRffFeatures(-1);
        } else {
            setIfPresent<int32_t>(
                *table, "rff_features", [&](const auto& value) {
                    if (value < 0) {
                        throw std::invalid_argument(
                            "uncertainty.rff_features must be a non-negative "
                            "integer or \"auto\"");
                    }
                    options.setRffFeatures(value);
                });
        }
    }
    setIfPresent<double>(
        *table, "rff_force_tol_fraction", [&](const auto& value) {
            if (!std::isfinite(value) || value < 0.0 || value >= 1.0) {
                throw std::invalid_argument(
                    "uncertainty.rff_force_tol_fraction must be in [0, 1)");
            }
            options.setRffForceTolFraction(value);
        });
    setIfPresent<double>(*table, "accept_tau", [&](const auto& value) {
        options.setAcceptTau(value);
    });
    setIfPresent<double>(*table, "accept_tau_relative", [&](const auto& value) {
        options.setAcceptTauRelative(value);
    });
    setIfPresent<double>(*table, "inner_unc_relative", [&](const auto& value) {
        options.setInnerUncRelative(value);
    });
    setIfPresent<bool>(
        *table, "stable_posterior_variance",
        [&](const auto& value) { options.setStablePosteriorVariance(value); });
}

void populateAcquisition(const toml::table& root,
                         gpr::schema::NebParams::Builder neb)
{
    const auto* table = tableAt(root, "acquisition");
    if (!table) return;
    const ScopedKeyContext acquisition_context("acquisition");
    rejectUnknownKeys(*table,
                      {"kind", "three_phase_picker", "seed_full_chain",
                       "oie_evals", "per_image_min_train", "per_image_knn",
                       "imspe_refit_skip_relative_tol", "theta_shift_skip_tol",
                       "theta_shift_skip_auto"},
                      "acquisition");
    setIfPresent<std::string>(*table, "kind", [&](const auto& value) {
        neb.setAcquisition(parseAcquisitionToml(value));
    });
    setIfPresent<bool>(*table, "three_phase_picker", [&](const auto& value) {
        neb.setThreePhasePicker(value);
    });
    setIfPresent<bool>(*table, "seed_full_chain",
                       [&](const auto& value) { neb.setSeedFullChain(value); });
    setIfPresent<int32_t>(*table, "oie_evals",
                          [&](const auto& value) { neb.setOieEvals(value); });
    setIfPresent<int32_t>(
        *table, "per_image_min_train",
        [&](const auto& value) { neb.setPerImageMinTrain(value); });
    setIfPresent<int32_t>(*table, "per_image_knn", [&](const auto& value) {
        neb.setPerImageKnn(value);
    });
    setIfPresent<double>(
        *table, "imspe_refit_skip_relative_tol",
        [&](const auto& value) { neb.setImspeRefitSkipRelativeTol(value); });
    setIfPresent<double>(
        *table, "theta_shift_skip_tol",
        [&](const auto& value) { neb.setThetaShiftSkipTol(value); });
    setIfPresent<bool>(*table, "theta_shift_skip_auto", [&](const auto& value) {
        neb.setThetaShiftSkipAuto(value);
    });
}

void populateTrust(const toml::table& root, gpr::schema::NebParams::Builder neb)
{
    const auto* table = tableAt(root, "trust");
    if (!table) return;
    const ScopedKeyContext trust_context("trust");
    rejectUnknownKeys(*table,
                      {"metric", "use_adaptive", "radius", "adaptive_A",
                       "adaptive_floor", "t_min", "delta_explore", "half_life",
                       "ratio_at_limit", "scalefree_trust", "scalefree_tau"},
                      "trust");
    auto options = neb.getTrust();
    setIfPresent<std::string>(*table, "metric", [&](const auto& value) {
        options.setMetric(parseDistanceMetricToml(value));
    });
    setIfPresent<bool>(*table, "use_adaptive", [&](const auto& value) {
        options.setUseAdaptive(value);
    });
    setIfPresent<double>(*table, "radius",
                         [&](const auto& value) { options.setRadius(value); });
    setIfPresent<double>(*table, "adaptive_A", [&](const auto& value) {
        options.setAdaptiveA(value);
    });
    setIfPresent<double>(*table, "adaptive_floor", [&](const auto& value) {
        options.setAdaptiveFloor(value);
    });
    setIfPresent<double>(*table, "t_min",
                         [&](const auto& value) { options.setTMin(value); });
    setIfPresent<double>(*table, "delta_explore", [&](const auto& value) {
        options.setDeltaExplore(value);
    });
    setIfPresent<int32_t>(*table, "half_life", [&](const auto& value) {
        options.setHalfLife(value);
    });
    setIfPresent<double>(*table, "ratio_at_limit", [&](const auto& value) {
        options.setRatioAtLimit(value);
    });
    setIfPresent<bool>(*table, "scalefree_trust", [&](const auto& value) {
        neb.setScalefreeTrust(value);
    });
    setIfPresent<double>(*table, "scalefree_tau", [&](const auto& value) {
        neb.setScalefreeTau(value);
    });
}

// TOML is an input notation for the schema. Unknown fields and mismatched
// value types are rejected by the schema rather than silently discarded.
std::string snakeCase(std::string_view camel)
{
    std::string snake;
    snake.reserve(camel.size() + camel.size() / 4);
    for (std::size_t i = 0; i < camel.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(camel[i]);
        if (std::isupper(c)) {
            if (i != 0) snake.push_back('_');
            snake.push_back(static_cast<char>(std::tolower(c)));
        } else {
            snake.push_back(static_cast<char>(c));
        }
    }
    return snake;
}

std::string capnpTypeName(capnp::Type type)
{
    using T = capnp::schema::Type;
    switch (type.which()) {
        case T::VOID:
            return "void";
        case T::BOOL:
            return "bool";
        case T::INT8:
        case T::INT16:
        case T::INT32:
        case T::INT64:
        case T::UINT8:
        case T::UINT16:
        case T::UINT32:
        case T::UINT64:
            return "integer";
        case T::FLOAT32:
        case T::FLOAT64:
            return "float";
        case T::TEXT:
            return "string";
        case T::ENUM:
            return "enumerant name";
        case T::LIST:
            return "array";
        case T::STRUCT:
            return "table";
        default:
            return "value";
    }
}

bool tomlKindMatches(const toml::node& node, capnp::Type type)
{
    using T = capnp::schema::Type;
    switch (type.which()) {
        case T::BOOL:
            return node.is_boolean();
        case T::INT8:
        case T::INT16:
        case T::INT32:
        case T::INT64:
        case T::UINT8:
        case T::UINT16:
        case T::UINT32:
        case T::UINT64:
        case T::FLOAT32:
        case T::FLOAT64:
            return node.is_number();
        case T::TEXT:
        case T::ENUM:
            return node.is_string();
        case T::LIST:
            return node.is_array();
        case T::STRUCT:
            return node.is_table();
        default:
            return false;
    }
}

// Cap'n Proto states why it refused a value (no such enumerant, out of range,
// type mismatch); the message keeps that reason after the key path.
[[noreturn]] void throwPotentialValueError(const toml::node& node,
                                           capnp::Type type,
                                           const std::string& path,
                                           const kj::Exception& error)
{
    throw std::invalid_argument(
        std::string(tomlKindMatches(node, type) ? "Invalid value"
                                                : "Invalid type") +
        " for configuration key: " + path + " (expected " +
        capnpTypeName(type) + "): " + error.getDescription().cStr());
}

std::vector<std::pair<std::size_t, std::string>> schemaCandidates(
    std::string_view token, capnp::DynamicStruct::Builder output)
{
    std::vector<std::pair<std::size_t, std::string>> candidates;
    for (const auto field: output.getSchema().getFields()) {
        std::string name = snakeCase(field.getProto().getName().cStr());
        candidates.emplace_back(editDistance(token, name), std::move(name));
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& left, const auto& right) {
                  if (left.first != right.first)
                      return left.first < right.first;
                  return left.second < right.second;
              });
    return candidates;
}

void populatePotentialStruct(const toml::table& table,
                             capnp::DynamicStruct::Builder output,
                             std::string path_prefix = {});

// Cap'n Proto 1.4.0 compares a double with the maximum of a 64-bit integer
// field after rounding that maximum to binary64, so 2^63 or 2^64 reaches an
// undefined conversion. A number for an integer field therefore goes through
// checkedValue first. A TOML integer is an int64; giving that to
// DynamicStruct::set lets a float field drop bits past its mantissa, which
// node::value<double>() rejects.
capnp::DynamicValue::Reader potentialScalar(const toml::node& node,
                                            capnp::Type type,
                                            std::string_view key_path)
{
    if (const auto* value = node.as_boolean()) return value->get();
    const auto held = [&](auto value) -> capnp::DynamicValue::Reader {
        if (!value) {
            throw std::invalid_argument(
                "Invalid type or range for configuration key: " +
                std::string(key_path));
        }
        return *value;
    };
    switch (type.which()) {
        case capnp::schema::Type::INT8:
            return held(checkedValue<int8_t>(node, key_path));
        case capnp::schema::Type::INT16:
            return held(checkedValue<int16_t>(node, key_path));
        case capnp::schema::Type::INT32:
            return held(checkedValue<int32_t>(node, key_path));
        case capnp::schema::Type::INT64:
            return held(checkedValue<int64_t>(node, key_path));
        case capnp::schema::Type::UINT8:
            return held(checkedValue<uint8_t>(node, key_path));
        case capnp::schema::Type::UINT16:
            return held(checkedValue<uint16_t>(node, key_path));
        case capnp::schema::Type::UINT32:
            return held(checkedValue<uint32_t>(node, key_path));
        case capnp::schema::Type::UINT64:
            return held(checkedValue<uint64_t>(node, key_path));
        case capnp::schema::Type::FLOAT32:
        case capnp::schema::Type::FLOAT64:
            if (const auto* integer = node.as_integer()) {
                const auto number = integer->get();
                const int digits = type.which() == capnp::schema::Type::FLOAT32
                                       ? std::numeric_limits<float>::digits
                                       : std::numeric_limits<double>::digits;
                const auto limit = std::int64_t{1} << digits;
                if (number < -limit || number > limit) {
                    throw std::invalid_argument(
                        "Invalid type or range for configuration key: " +
                        std::string(key_path));
                }
                return static_cast<double>(number);
            }
            if (const auto* floating = node.as_floating_point())
                return floating->get();
            break;
        default:
            break;
    }
    if (const auto* value = node.as_integer()) return value->get();
    if (const auto* value = node.as_floating_point()) return value->get();
    if (const auto* value = node.as_string())
        return capnp::Text::Reader(value->get());
    throw std::invalid_argument(
        "Invalid type for configuration key: " + std::string(key_path) +
        " (expected scalar value)");
}

void populatePotentialList(const toml::array& values,
                           std::string_view path_prefix,
                           capnp::DynamicList::Builder output)
{
    for (std::size_t i = 0; i < values.size(); ++i) {
        const std::string path =
            std::string(path_prefix) + "[" + std::to_string(i) + "]";
        const auto& value = values[i];
        const auto element_type = output.getSchema().getElementType();
        try {
            if (const auto* table = value.as_table())
                populatePotentialStruct(
                    *table, output[i].as<capnp::DynamicStruct>(), path);
            else if (const auto* list = value.as_array())
                populatePotentialList(
                    *list, path,
                    output.init(i, list->size()).as<capnp::DynamicList>());
            else
                output.set(i, potentialScalar(value, element_type, path));
        } catch (const kj::Exception& error) {
            throwPotentialValueError(value, element_type, path, error);
        }
    }
}

void populatePotentialStruct(const toml::table& table,
                             capnp::DynamicStruct::Builder output,
                             std::string path_prefix)
{
    bool union_selected = false;
    for (const auto& [key, value]: table) {
        const std::string key_text = std::string(key.str());
        const std::string path =
            path_prefix.empty() ? key_text : path_prefix + "." + key_text;
        std::string field_name;
        bool upper = false;
        for (char c: key.str()) {
            if (c == '_') {
                upper = true;
                continue;
            }
            field_name += upper ? static_cast<char>(std::toupper(
                                      static_cast<unsigned char>(c)))
                                : c;
            upper = false;
        }
        capnp::StructSchema::Field field;
        KJ_IF_MAYBE (found,
                     output.getSchema().findFieldByName(field_name.c_str())) {
            field = *found;
        } else {
            const auto candidates = schemaCandidates(key_text, output);
            const std::string suggestion =
                (!candidates.empty() &&
                 candidates.front().first <=
                     suggestionDistanceLimit(key_text.size()))
                    ? std::string(" Did you mean '") +
                          candidates.front().second + "'?"
                    : "";
            const std::string valid =
                " Valid keys: " + joinQuoted(candidates) + ".";
            if (allowUnknownTomlKeys()) {
                std::cerr
                    << "warning: ignoring unknown configuration key: " << path
                    << "." << valid
                    << " Set GPR_TOML_ALLOW_UNKNOWN_KEYS=false (or unset it) "
                       "to restore strict rejection.\n";
                continue;
            }
            throw std::invalid_argument("Unknown configuration key: " + path +
                                        "." + valid + suggestion);
        }
        if (field.getProto().getDiscriminantValue() !=
            capnp::schema::Field::NO_DISCRIMINANT) {
            if (union_selected)
                throw std::invalid_argument(
                    "Select one potential configuration arm");
            union_selected = true;
        }
        try {
            if (const auto* nested = value.as_table())
                populatePotentialStruct(
                    *nested, output.init(field).as<capnp::DynamicStruct>(),
                    path);
            else if (const auto* list = value.as_array())
                populatePotentialList(
                    *list, path,
                    output.init(field, list->size()).as<capnp::DynamicList>());
            else
                output.set(field,
                           potentialScalar(value, field.getType(), path));
        } catch (const kj::Exception& error) {
            throwPotentialValueError(value, field.getType(), path, error);
        }
    }
}

void populateOracle(const toml::table& root,
                    gpr::schema::InputParameters::Builder params)
{
    const auto* oracle = tableAt(root, "oracle");
    if (!oracle) return;
    const ScopedKeyContext oracle_context("oracle");
    rejectUnknownKeys(
        *oracle, {"potential", "parameters", "metatomic", "plugin"}, "oracle");
    setIfPresent<std::string>(*oracle, "potential", [&](const auto& value) {
        params.setPotential(value.c_str());
    });
    if (const auto* parameters = tableAt(*oracle, "parameters")) {
        const ScopedKeyContext parameters_context("oracle.parameters");
        populatePotentialStruct(*parameters,
                                capnp::toDynamic(params.initPotentialConfig()),
                                "oracle.parameters");
    }
    if (const auto* plugin = tableAt(*oracle, "plugin")) {
        const ScopedKeyContext plugin_context("oracle.plugin");
        rejectUnknownKeys(*plugin,
                          {"plugin_name", "library_path", "params_path"},
                          "oracle.plugin");
        auto fields = params.initOraclePlugin();
        setIfPresent<std::string>(
            *plugin, "plugin_name",
            [&](const auto& value) { fields.setPluginName(value.c_str()); });
        setIfPresent<std::string>(
            *plugin, "library_path",
            [&](const auto& value) { fields.setLibraryPath(value.c_str()); });
        setIfPresent<std::string>(
            *plugin, "params_path",
            [&](const auto& value) { fields.setParamsPath(value.c_str()); });
        if (fields.getLibraryPath().size() == 0)
            throw std::invalid_argument("oracle.plugin needs library_path");
    }
    const auto* table = tableAt(*oracle, "metatomic");
    if (!table) return;
    const ScopedKeyContext metatomic_context("oracle.metatomic");
    rejectUnknownKeys(*table,
                      {"model", "device", "rotations", "so3_probe",
                       "so3_policy", "uncertainty_threshold"},
                      "oracle.metatomic");
    setIfPresent<std::string>(*table, "model", [&](const auto& value) {
        params.setModel(value.c_str());
    });
    setIfPresent<std::string>(*table, "device", [&](const auto& value) {
        params.setDevice(value.c_str());
    });
    auto options = params.getMetatomic();
    setIfPresent<int32_t>(*table, "rotations", [&](const auto& value) {
        options.setRotations(value);
    });
    setIfPresent<bool>(*table, "so3_probe",
                       [&](const auto& value) { options.setSo3Probe(value); });
    setIfPresent<std::string>(*table, "so3_policy", [&](const auto& value) {
        options.setSo3Policy(parseSo3PolicyToml(value));
    });
    setIfPresent<double>(
        *table, "uncertainty_threshold",
        [&](const auto& value) { options.setUncertaintyThreshold(value); });
}

void populateRun(const toml::table& root,
                 gpr::schema::InputParameters::Builder params,
                 gpr::schema::NebParams::Builder neb)
{
    const auto* table = tableAt(root, "run");
    if (!table) return;
    const ScopedKeyContext run_context("run");
    rejectUnknownKeys(*table,
                      {"reactant", "product", "output", "con_output", "seed",
                       "max_iterations", "converged_force",
                       "trace_band_history", "trace_con_output", "use_prune"},
                      "run");
    setIfPresent<std::string>(*table, "reactant", [&](const auto& value) {
        params.setReactant(value.c_str());
    });
    setIfPresent<std::string>(*table, "product", [&](const auto& value) {
        params.setProduct(value.c_str());
    });
    setIfPresent<std::string>(*table, "output", [&](const auto& value) {
        params.setOutput(value.c_str());
    });
    setIfPresent<std::string>(*table, "con_output", [&](const auto& value) {
        params.setConOutput(value.c_str());
    });
    setIfPresent<uint32_t>(*table, "seed",
                           [&](const auto& value) { params.setSeed(value); });
    setIfPresent<int32_t>(*table, "max_iterations", [&](const auto& value) {
        neb.setMaxIterations(value);
    });
    setIfPresent<double>(*table, "converged_force", [&](const auto& value) {
        neb.setConvergedForce(value);
    });
    auto trace = params.getTrace();
    setIfPresent<bool>(*table, "trace_band_history",
                       [&](const auto& value) { trace.setBandHistory(value); });
    setIfPresent<std::string>(*table, "trace_con_output",
                              [&](const auto& value) {
                                  trace.setTraceConPath(value.c_str());
                                  trace.setGeometriesConV2(!value.empty());
                              });
    setIfPresent<bool>(*table, "use_prune", [&](bool value) {
        (void)value;
        params.getPruning().setUsePrune(false);
        std::cerr << "warning: run.use_prune is deprecated and ignored; "
                     "use --gp-adaptive-prune for bounded active sets\n";
    });
}

// [linalg]: the gprn --linalg-mode, --linalg-threads and
// --training-product-library options.
void populateLinalg(const toml::table& root,
                    gpr::schema::InputParameters::Builder params)
{
    const auto* table = tableAt(root, "linalg");
    if (!table) return;
    const ScopedKeyContext linalg_context("linalg");
    rejectUnknownKeys(*table, {"mode", "threads", "training_product"},
                      "linalg");
    auto linalg = params.getLinearAlgebra();
    setIfPresent<std::string>(*table, "mode", [&](const auto& value) {
        linalg.setMode(parseEnumValue<gpr::schema::LinalgMode>(
            "linalg.mode", value,
            {{"reproducible", gpr::schema::LinalgMode::REPRODUCIBLE},
             {"library", gpr::schema::LinalgMode::LIBRARY}}));
    });
    setIfPresent<int32_t>(*table, "threads", [&](const auto& value) {
        if (value < 1)
            throw std::invalid_argument("linalg.threads must be at least 1");
        linalg.setThreads(value);
    });
    setIfPresent<std::string>(
        *table, "training_product", [&](const auto& value) {
            linalg.setTrainingProductLibrary(value.c_str());
        });
}

}  // namespace

void loadInputParametersFromToml(const std::string& path,
                                 capnp::MallocMessageBuilder& message)
{
    toml::table root;
    try {
        root = toml::parse_file(path);
    } catch (const toml::parse_error& error) {
        throw std::runtime_error("Could not parse TOML configuration '" + path +
                                 "': " + std::string(error.description()));
    }
    rejectUnknownKeys(root,
                      {"band", "gp", "uncertainty", "acquisition", "trust",
                       "oracle", "run", "linalg"},
                      "");
    auto params = message.initRoot<gpr::schema::InputParameters>();
    params.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION);
    auto neb = params.getMethod().initNeb();
    populateLinalg(root, params);
    populateBand(root, neb);
    populateGp(root, params);
    populateUncertainty(root, params);
    populateAcquisition(root, neb);
    populateTrust(root, neb);
    populateOracle(root, params);
    populateRun(root, params, neb);
}

}  // namespace gpr::io
#endif
