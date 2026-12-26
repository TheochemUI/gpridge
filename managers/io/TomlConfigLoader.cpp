// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "TomlConfigLoader.h"

#ifdef USE_CAPNP
#include <capnp/dynamic.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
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

#ifdef GPRN_HAS_RGCONF
#include <rgconf.h>

#include <nlohmann/json.hpp>
#endif

#include "ForceNormCodec.h"
#include "gpr/ml/gp/RigidNullDeflation.h"
#include "gpr/neb/GPNEB.h"
#include "schema/params.capnp.h"

namespace gpr::io {

ConfigValueRangeError::ConfigValueRangeError(std::string key, Reason reason)
    : std::invalid_argument(
          std::string(reason == Reason::NotFinite     ? "Non-finite"
                      : reason == Reason::NotIntegral ? "Fractional"
                                                      : "Out-of-range") +
          " value for integer configuration key: " + key),
      key_(std::move(key)),
      reason_(reason)
{
}

namespace {

const toml::table* tableAt(const toml::table& parent, std::string_view key)
{
    const auto node = parent[key];
    if (!node) return nullptr;
    if (const auto* table = node.as_table()) return table;
    throw std::invalid_argument("Expected a table for configuration key: " +
                                std::string(key));
}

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
        const auto closest = std::min_element(
            allowed.begin(), allowed.end(),
            [&](const auto& left, const auto& right) {
                return editDistance(key, left) < editDistance(key, right);
            });
        // One edit per three characters of the shorter spelling, and at
        // least one so a single-character typo on a short key still matches.
        const std::size_t shorter =
            closest == allowed.end()
                ? 0
                : std::min(key.size(), std::string(*closest).size());
        const std::size_t suggestion_limit =
            std::max<std::size_t>(1, shorter / 3);
        const auto hint =
            closest != allowed.end() &&
                    editDistance(key, *closest) <= suggestion_limit
                ? std::string("; did you mean '") + std::string(*closest) + "'?"
                : "";
        throw std::invalid_argument(
            "Unknown configuration key: " +
            (context.empty() ? std::string() : std::string(context) + ".") +
            std::string(key) + hint);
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
        auto value = node.value<T>();
        if constexpr (std::is_floating_point_v<T>) {
            // newton_agreement validates finiteness and sign via
            // requireLbfgsNewtonAgreement so both errors share one contract.
            if (value && !std::isfinite(*value) && key != "newton_agreement") {
                throw std::invalid_argument(
                    "Non-finite value for configuration key: " +
                    std::string(key));
            }
        }
        return value;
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
    const auto value = checkedValue<T>(*node.node(), key);
    if (!value) {
        throw std::invalid_argument(
            "Invalid type or range for configuration key: " + std::string(key));
    }
    setter(*value);
}

template <class T>
void rejectNegative(T value, std::string_view key)
{
    if (value < T{0}) {
        throw std::invalid_argument(
            "Out-of-range value for configuration key: " + std::string(key));
    }
}

// rgconf v0.6.0 writes this wire field from the detailed envelope. The
// assignment repeats that write. Domain checks stay on the caller side:
// unknown keys, ConfigValueRangeError, and exact invalid_argument text.
#ifdef GPRN_HAS_RGCONF
template <class Store>
void storeUnlessRgconf(Store&&)
{
}
#else
template <class Store>
void storeUnlessRgconf(Store&& store)
{
    std::forward<Store>(store)();
}
#endif

void setBandForceNorm(gpr::schema::NebParams::Builder neb,
                      std::string_view name)
{
    auto field = neb.initForceNorm();
    if (const auto norm = gpr::parseForceNorm(name))
        field.setSelected(encodeForceNorm(*norm));
    else
        field.setAutomatic();
}

gpr::schema::VibrationalStencil parseVibrationalStencilToml(
    const std::string& value)
{
    if (value == "full") return gpr::schema::VibrationalStencil::FULL;
    if (value == "vibrational")
        return gpr::schema::VibrationalStencil::VIBRATIONAL;
    throw std::invalid_argument("Unknown band.vibrational_stencil: " + value);
}

gpr::schema::NebMode parseNebModeToml(const std::string& s)
{
    if (s == "standard") return gpr::schema::NebMode::STANDARD;
    if (s == "aie") return gpr::schema::NebMode::AIE;
    if (s == "oie") return gpr::schema::NebMode::OIE;
    if (s == "gp_aie") return gpr::schema::NebMode::GP_AIE;
    if (s == "gp_oie") return gpr::schema::NebMode::GP_OIE;
    throw std::invalid_argument("Unknown band.mode: " + s);
}

gpr::schema::AcquisitionType parseAcquisitionToml(const std::string& s)
{
    if (s == "ucb") return gpr::schema::AcquisitionType::UCB;
    if (s == "imspe") return gpr::schema::AcquisitionType::IMSPE;
    if (s == "ei") return gpr::schema::AcquisitionType::EXPECTED_IMPROVEMENT;
    if (s == "max_variance") return gpr::schema::AcquisitionType::MAX_VARIANCE;
    if (s == "max_force") return gpr::schema::AcquisitionType::MAX_FORCE;
    if (s == "thompson") return gpr::schema::AcquisitionType::THOMPSON_SAMPLING;
    if (s == "priorityCascade" || s == "priority_cascade")
        return gpr::schema::AcquisitionType::PRIORITY_CASCADE;
    if (s == "tpe") return gpr::schema::AcquisitionType::TPE;
    if (s == "psbax") return gpr::schema::AcquisitionType::PSBAX;
    throw std::invalid_argument("Unknown acquisition.kind: " + s);
}

gpr::schema::UncertaintyMode parseUncertaintyModeToml(const std::string& s)
{
    if (s == "laplace") return gpr::schema::UncertaintyMode::LAPLACE;
    if (s == "laplace-slice" || s == "laplace_slice")
        return gpr::schema::UncertaintyMode::LAPLACE_SLICE;
    if (s == "eb") return gpr::schema::UncertaintyMode::EB;
    if (s == "svgd") return gpr::schema::UncertaintyMode::SVGD;
    if (s == "bma") return gpr::schema::UncertaintyMode::BMA;
    if (s == "map") return gpr::schema::UncertaintyMode::MAP;
    throw std::invalid_argument("Unknown uncertainty.mode: " + s);
}

// Collapses the --use-psis-laplace / --use-psis-deterministic /
// --use-delta-method triplet into the VarianceArm enum. Mirrors the
// CLI vocabulary: "psis" (random draws) / "psis-deterministic"
// (default) / "delta" / "none".
gpr::schema::VarianceArm parseVarianceArmToml(const std::string& s)
{
    if (s == "psis" || s == "psis-random" || s == "psis_random")
        return gpr::schema::VarianceArm::PSIS_RANDOM;
    if (s == "delta" || s == "delta-method" || s == "delta_method")
        return gpr::schema::VarianceArm::DELTA_METHOD;
    if (s == "none") return gpr::schema::VarianceArm::NONE;
    if (s == "psis-deterministic" || s == "psis_deterministic")
        return gpr::schema::VarianceArm::PSIS_DETERMINISTIC;
    throw std::invalid_argument("Unknown uncertainty.variance_arm: " + s);
}

gpr::schema::HyperparameterWorkflowMode parseHyperparameterModeToml(
    const std::string& s)
{
    if (s == "map_lbfgs" || s == "lbfgs" || s == "bb")
        return gpr::schema::HyperparameterWorkflowMode::MAP_LBFGS;
    if (s == "scg") return gpr::schema::HyperparameterWorkflowMode::SCG;
    if (s == "inla") return gpr::schema::HyperparameterWorkflowMode::INLA;
    throw std::invalid_argument("Unknown gp.hyperparameter_mode: " + s);
}

gpr::schema::HyperparameterObjective parseHyperparameterObjectiveToml(
    const std::string& s)
{
    if (s == "loo" || s == "loocv" || s == "loo_cv")
        return gpr::schema::HyperparameterObjective::LOO;
    if (s == "blockLoo" || s == "block_loo" || s == "local-loo" ||
        s == "local_loo")
        return gpr::schema::HyperparameterObjective::BLOCK_LOO;
    if (s == "nlml") return gpr::schema::HyperparameterObjective::NLML;
    throw std::invalid_argument("Unknown gp.hyperparameter_objective: " + s);
}

gpr::schema::DistanceMetric parseDistanceMetricToml(const std::string& s)
{
    if (s == "max1dlog" || s == "max_1d_log")
        return gpr::schema::DistanceMetric::MAX1_D_LOG;
    if (s == "rmsd") return gpr::schema::DistanceMetric::RMSD;
    if (s == "emd") return gpr::schema::DistanceMetric::EMD;
    throw std::invalid_argument("Unknown trust.metric: " + s);
}

std::string lowerCase(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return s;
}

gpr::schema::MetatomicSo3Policy parseSo3PolicyToml(const std::string& name)
{
    const auto s = lowerCase(name);
    if (s == "raw") return gpr::schema::MetatomicSo3Policy::RAW;
    if (s == "always") return gpr::schema::MetatomicSo3Policy::ALWAYS;
    if (s == "adaptive") return gpr::schema::MetatomicSo3Policy::ADAPTIVE;
    throw std::invalid_argument("Unknown oracle.metatomic.so3_policy: " + s);
}

void populateBand(const toml::table& root, gpr::schema::NebParams::Builder neb)
{
    const auto* band = tableAt(root, "band");
    if (!band) return;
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
    setIfPresent<int32_t>(*band, "nimages", [&](const auto& value) {
    // imageCount = nimages + 2, catalog [3, 1000]. Outside that, sanitize
    // drops the key and this int32 wire value has to stay.
#ifdef GPRN_HAS_RGCONF
        if (value < 1 || value > 998) neb.setNImages(value);
#else
        neb.setNImages(value);
#endif
    });
    setIfPresent<std::string>(*band, "mode", [&](const auto& value) {
        const auto parsed = parseNebModeToml(value);
        storeUnlessRgconf([&] { neb.setMode(parsed); });
    });
    setIfPresent<std::string>(
        *band, "irc_saddle_hessian", [&](const auto& value) {
            auto parsed = gpr::schema::IrcSaddleHessian::MEASURED;
            if (value == "measured")
                parsed = gpr::schema::IrcSaddleHessian::MEASURED;
            else if (value == "model")
                parsed = gpr::schema::IrcSaddleHessian::MODEL;
            else
                throw std::invalid_argument(
                    "Unknown band.irc_saddle_hessian: " + value);
            storeUnlessRgconf([&] { neb.setIrcSaddleHessian(parsed); });
        });
    setIfPresent<std::string>(
        *band, "vibrational_stencil", [&](const auto& value) {
            const auto parsed = parseVibrationalStencilToml(value);
            storeUnlessRgconf([&] { neb.setVibrationalStencil(parsed); });
        });
    setIfPresent<double>(*band, "converged_force", [&](const auto& value) {
        rejectNegative(value, "band.converged_force");
        storeUnlessRgconf([&] { neb.setConvergedForce(value); });
    });
    setIfPresent<std::string>(
        *band, "convergence_force_norm", [&](const auto& value) {
            storeUnlessRgconf([&] { setBandForceNorm(neb, value); });
        });
    setIfPresent<int32_t>(*band, "max_iterations", [&](const auto& value) {
        rejectNegative(value, "band.max_iterations");
        storeUnlessRgconf([&] { neb.setMaxIterations(value); });
    });
    setIfPresent<int32_t>(*band, "max_inner_iter", [&](const auto& value) {
        rejectNegative(value, "band.max_inner_iter");
        storeUnlessRgconf([&] { neb.setMaxInnerIter(value); });
    });
    setIfPresent<double>(*band, "spring_constant", [&](const auto& value) {
        rejectNegative(value, "band.spring_constant");
        storeUnlessRgconf([&] { neb.setSpringConstant(value); });
    });
    setIfPresent<double>(*band, "spring_constant_min", [&](const auto& value) {
    // negative_as_unset. A negative sentinel stays on the wire.
#ifdef GPRN_HAS_RGCONF
        if (value < 0.0) neb.setSpringConstantMin(value);
#else
        neb.setSpringConstantMin(value);
#endif
    });
    setIfPresent<bool>(*band, "geometric_spring", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setGeometricSpring(value); });
    });
    setIfPresent<bool>(*band, "climbing_image", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setClimbingImage(value); });
    });
    setIfPresent<bool>(
        *band, "climbing_image_converged_only", [&](const auto& value) {
            storeUnlessRgconf(
                [&] { neb.setClimbingImageConvergedOnly(value); });
        });
    setIfPresent<double>(*band, "ci_activation_tol", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setCiActivationTol(value); });
    });
    setIfPresent<double>(*band, "ci_activation_factor", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setCiActivationFactor(value); });
    });
    setIfPresent<bool>(*band, "idpp",
                       [&](const auto& value) { neb.setIdpp(value); });
    setIfPresent<bool>(*band, "sidpp",
                       [&](const auto& value) { neb.setSidpp(value); });
    setIfPresent<double>(*band, "sidpp_alpha", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setSidppAlpha(value); });
    });
    setIfPresent<bool>(*band, "sidpp_geodesic", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setSidppGeodesic(value); });
    });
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
        storeUnlessRgconf([&] { neb.setGeodesicImagePrior(value); });
    });
    setIfPresent<bool>(*band, "endpoint_assign", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setEndpointAssign(value); });
    });
    setIfPresent<double>(*band, "endpoint_assign_kmax", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setEndpointAssignKmax(value); });
    });
    setIfPresent<bool>(*band, "midrun_realign", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setMidrunRealign(value); });
    });
    setIfPresent<int32_t>(*band, "reparam_period", [&](const auto& value) {
        rejectNegative(value, "band.reparam_period");
        storeUnlessRgconf([&] { neb.setReparamPeriod(value); });
    });
    setIfPresent<double>(*band, "reparam_tol", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setReparamTol(value); });
    });
    setIfPresent<bool>(*band, "eon_inner_mode", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setEonInnerMode(value); });
    });
    if (const auto* table = tableAt(*band, "lbfgs")) {
        rejectUnknownKeys(
            *table,
            {"max_move", "memory", "inverse_curvature", "finite_difference",
             "auto_scale", "angle_reset", "distance_reset", "newton_agreement",
             "sketch_history", "sketch_seed", "sketch_h0_rank",
             "sketch_h0_eps"},
            "band.lbfgs");
        auto options = neb.getLbfgs();
        setIfPresent<double>(*table, "max_move", [&](const auto& value) {
            rejectNegative(value, "band.lbfgs.max_move");
            storeUnlessRgconf([&] { options.setMaxMove(value); });
        });
        setIfPresent<int32_t>(*table, "memory", [&](const auto& value) {
            rejectNegative(value, "band.lbfgs.memory");
            storeUnlessRgconf([&] { options.setMemory(value); });
        });
        setIfPresent<double>(
            *table, "inverse_curvature", [&](const auto& value) {
                storeUnlessRgconf([&] { options.setInverseCurvature(value); });
            });
        setIfPresent<double>(
            *table, "finite_difference", [&](const auto& value) {
                storeUnlessRgconf([&] { options.setFiniteDifference(value); });
            });
        setIfPresent<bool>(*table, "auto_scale", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setAutoScale(value); });
        });
        setIfPresent<bool>(*table, "angle_reset", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setAngleReset(value); });
        });
        setIfPresent<bool>(*table, "distance_reset", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setDistanceReset(value); });
        });
        setIfPresent<int32_t>(*table, "sketch_history", [&](const auto& value) {
            rejectNegative(value, "band.lbfgs.sketch_history");
            storeUnlessRgconf([&] { options.setSketchHistory(value); });
        });
        setIfPresent<uint64_t>(*table, "sketch_seed", [&](const auto& value) {
        // Whole floats above 2^53 are erased before resolve.
#ifdef GPRN_HAS_RGCONF
            if (value > 9007199254740992ull) options.setSketchSeed(value);
#else
            options.setSketchSeed(value);
#endif
        });
        setIfPresent<int32_t>(*table, "sketch_h0_rank", [&](const auto& value) {
            rejectNegative(value, "band.lbfgs.sketch_h0_rank");
            storeUnlessRgconf([&] { options.setSketchH0Rank(value); });
        });
        setIfPresent<double>(*table, "sketch_h0_eps", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setSketchH0Eps(value); });
        });
        setIfPresent<double>(
            *table, "newton_agreement", [&](const auto& value) {
                gpr::neb::GPNEBConfig::requireLbfgsNewtonAgreement(value);
                storeUnlessRgconf([&] { options.setNewtonAgreement(value); });
            });
    }
    if (const auto* table = tableAt(*band, "mmf")) {
        rejectUnknownKeys(
            *table,
            {"use_mmf", "rg_minmode_dimer", "trigger_force", "trigger_factor",
             "max_steps", "ci_stability_count", "angle_tol", "max_phases",
             "max_inner_iter", "max_rot_iter", "eval_image1", "perturb",
             "keep_improving", "imspe_soft_threshold"},
            "band.mmf");
        auto options = neb.getMmf();
        setIfPresent<bool>(*table, "use_mmf", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setUseMmf(value); });
        });
        setIfPresent<bool>(*table, "rg_minmode_dimer", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setRgMinmodeDimer(value); });
        });
        setIfPresent<double>(*table, "trigger_force", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setTriggerForce(value); });
        });
        setIfPresent<double>(*table, "trigger_factor", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setTriggerFactor(value); });
        });
        setIfPresent<int64_t>(*table, "max_steps", [&](const auto& value) {
        // applyCount stores an int32. Negatives and values above uint32
        // are erased before resolve; anything above int32 stays here.
#ifdef GPRN_HAS_RGCONF
            constexpr auto kInt32Max =
                static_cast<int64_t>(std::numeric_limits<int32_t>::max());
            if (value < 0 || value > kInt32Max) options.setMaxSteps(value);
#else
            options.setMaxSteps(value);
#endif
        });
        // Deprecated alias: the envelope status is not user provenance.
        setIfPresent<int64_t>(
            *table, "ci_stability_count",
            [&](const auto& value) { options.setCiStabilityCount(value); });
        setIfPresent<double>(*table, "angle_tol", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setAngleTol(value); });
        });
        setIfPresent<int32_t>(*table, "max_phases", [&](const auto& value) {
            rejectNegative(value, "band.mmf.max_phases");
            storeUnlessRgconf([&] { options.setMaxPhases(value); });
        });
        setIfPresent<int32_t>(*table, "max_inner_iter", [&](const auto& value) {
            rejectNegative(value, "band.mmf.max_inner_iter");
            storeUnlessRgconf([&] { options.setMaxInnerIter(value); });
        });
        setIfPresent<int32_t>(*table, "max_rot_iter", [&](const auto& value) {
            rejectNegative(value, "band.mmf.max_rot_iter");
            storeUnlessRgconf([&] { options.setMaxRotIter(value); });
        });
        setIfPresent<bool>(*table, "eval_image1", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setEvalImage1(value); });
        });
        setIfPresent<double>(*table, "perturb", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setPerturb(value); });
        });
        setIfPresent<bool>(*table, "keep_improving", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setKeepImproving(value); });
        });
        setIfPresent<double>(
            *table, "imspe_soft_threshold", [&](const auto& value) {
                storeUnlessRgconf(
                    [&] { options.setImspeSoftThreshold(value); });
            });
    }
}

void populateGp(const toml::table& root,
                gpr::schema::InputParameters::Builder params)
{
    const auto* table = tableAt(root, "gp");
    if (!table) return;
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
    setIfPresent<double>(*table, "gp_sigma2", [&](const auto& value) {
        rejectNegative(value, "gp.gp_sigma2");
        storeUnlessRgconf([&] { model.setGpSigma2(value); });
    });
    setIfPresent<double>(*table, "jitter_sigma2", [&](const auto& value) {
        rejectNegative(value, "gp.jitter_sigma2");
        storeUnlessRgconf([&] { model.setJitterSigma2(value); });
    });
    setIfPresent<double>(*table, "noise_sigma2", [&](const auto& value) {
        rejectNegative(value, "gp.noise_sigma2");
        storeUnlessRgconf([&] { model.setNoiseSigma2(value); });
    });
    setIfPresent<bool>(*table, "no_output_norm", [&](const auto& value) {
        storeUnlessRgconf([&] { model.setDisableOutputNormalization(value); });
    });
    setIfPresent<bool>(*table, "zbl_prior_mean", [&](const auto& value) {
        storeUnlessRgconf([&] { model.setUseZblPriorMean(value); });
    });
    setIfPresent<bool>(
        *table, "use_rigid_null_deflation", [&](const auto& value) {
            storeUnlessRgconf([&] { model.setUseRigidNullDeflation(value); });
        });
    setIfPresent<bool>(*table, "profile_predict_mean", [&](const auto& value) {
        storeUnlessRgconf([&] { model.setProfilePredictMean(value); });
    });
    setIfPresent<bool>(*table, "profile_energy_split", [&](const auto& value) {
        storeUnlessRgconf([&] { model.setProfileEnergySplit(value); });
    });
    setIfPresent<bool>(
        *table, "profile_gradient_split", [&](const auto& value) {
            storeUnlessRgconf([&] { model.setProfileGradientSplit(value); });
        });
    auto optimizer = params.getOptimizer();
    // Omitted keys leave the caller's profile choice. The envelope does not
    // carry these presence bits.
    optimizer.setWorkflowModeExplicit(!!(*table)["hyperparameter_mode"]);
    optimizer.setObjectiveExplicit(!!(*table)["hyperparameter_objective"]);
    setIfPresent<std::string>(
        *table, "hyperparameter_mode", [&](const auto& value) {
            const auto parsed = parseHyperparameterModeToml(value);
            storeUnlessRgconf([&] { optimizer.setWorkflowMode(parsed); });
        });
    setIfPresent<std::string>(
        *table, "hyperparameter_objective", [&](const auto& value) {
            const auto parsed = parseHyperparameterObjectiveToml(value);
            storeUnlessRgconf([&] { optimizer.setObjective(parsed); });
        });
    setIfPresent<int32_t>(*table, "max_iter", [&](const auto& value) {
        rejectNegative(value, "gp.max_iter");
        storeUnlessRgconf([&] { optimizer.setMaxIter(value); });
    });
    setIfPresent<double>(*table, "tol_func", [&](const auto& value) {
        rejectNegative(value, "gp.tol_func");
        storeUnlessRgconf([&] { optimizer.setTolFunc(value); });
    });
    setIfPresent<double>(*table, "tol_sol", [&](const auto& value) {
        rejectNegative(value, "gp.tol_sol");
        storeUnlessRgconf([&] { optimizer.setTolSol(value); });
    });
    auto priors = optimizer.getLengthScalePriors();
    setIfPresent<bool>(*table, "ls_prior", [&](const auto& value) {
        storeUnlessRgconf([&] { priors.setLengthScalePrior(value); });
    });
    auto hssvd = params.getHsSvd();
    setIfPresent<bool>(*table, "principled_nugget", [&](const auto& value) {
        storeUnlessRgconf([&] { hssvd.setPrincipledNugget(value); });
    });
    setIfPresent<double>(*table, "kappa_max", [&](const auto& value) {
        storeUnlessRgconf([&] { hssvd.setKappaMax(value); });
    });
    if (const auto* options = tableAt(*table, "hssvd")) {
        rejectUnknownKeys(
            *options,
            {"use_solver", "use_objective_contractions", "dual_chop_tol",
             "dual_randomized_sketch", "dual_lapack_rrr",
             "local_active_set_size", "local_posterior_active_set_size"},
            "gp.hssvd");
        setIfPresent<bool>(*options, "use_solver", [&](const auto& value) {
            storeUnlessRgconf([&] { hssvd.setUseSolver(value); });
        });
        setIfPresent<bool>(
            *options, "use_objective_contractions", [&](const auto& value) {
                storeUnlessRgconf(
                    [&] { hssvd.setUseObjectiveContractions(value); });
            });
        setIfPresent<double>(*options, "dual_chop_tol", [&](const auto& value) {
            storeUnlessRgconf([&] { hssvd.setDualChopTol(value); });
        });
        setIfPresent<int32_t>(
            *options, "dual_randomized_sketch", [&](const auto& value) {
                rejectNegative(value, "gp.hssvd.dual_randomized_sketch");
                storeUnlessRgconf(
                    [&] { hssvd.setDualRandomizedSketch(value); });
            });
        setIfPresent<bool>(*options, "dual_lapack_rrr", [&](const auto& value) {
            storeUnlessRgconf([&] { hssvd.setDualLapackRrr(value); });
        });
        setIfPresent<int32_t>(
            *options, "local_active_set_size", [&](const auto& value) {
                rejectNegative(value, "gp.hssvd.local_active_set_size");
                storeUnlessRgconf([&] { hssvd.setLocalActiveSetSize(value); });
            });
        setIfPresent<int32_t>(
            *options, "local_posterior_active_set_size",
            [&](const auto& value) {
                rejectNegative(value,
                               "gp.hssvd.local_posterior_active_set_size");
                storeUnlessRgconf(
                    [&] { hssvd.setLocalPosteriorActiveSetSize(value); });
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
        *table, "scalapack_block_size", [&](const auto& value) {
            rejectNegative(value, "gp.scalapack_block_size");
            storeUnlessRgconf([&] { linalg.setScalapackBlockSize(value); });
        });
    setIfPresent<int32_t>(*table, "scalapack_nprow", [&](const auto& value) {
        rejectNegative(value, "gp.scalapack_nprow");
        storeUnlessRgconf([&] { linalg.setScalapackNprow(value); });
    });
}

void populateUncertainty(const toml::table& root,
                         gpr::schema::InputParameters::Builder params)
{
    const auto* table = tableAt(root, "uncertainty");
    if (!table) return;
    rejectUnknownKeys(
        *table,
        {"mode", "variance_arm", "rff_features", "rff_force_tol_fraction",
         "accept_tau", "accept_tau_relative", "inner_unc_relative",
         "stable_posterior_variance"},
        "uncertainty");
    auto options = params.getUncertainty();
    setIfPresent<std::string>(*table, "mode", [&](const auto& value) {
        const auto parsed = parseUncertaintyModeToml(value);
        storeUnlessRgconf([&] { options.setMode(parsed); });
    });
    setIfPresent<std::string>(*table, "variance_arm", [&](const auto& value) {
        const auto parsed = parseVarianceArmToml(value);
        storeUnlessRgconf([&] { options.setVarianceArm(parsed); });
    });
    if (const auto node = (*table)["rff_features"]) {
        if (const auto* text = node.as_string()) {
            if (text->get() != "auto") {
                throw std::invalid_argument(
                    "uncertainty.rff_features must be a non-negative integer "
                    "or \"auto\"");
            }
            storeUnlessRgconf([&] { options.setRffFeatures(-1); });
        } else {
            setIfPresent<int32_t>(
                *table, "rff_features", [&](const auto& value) {
                    if (value < 0) {
                        throw std::invalid_argument(
                            "uncertainty.rff_features must be a non-negative "
                            "integer or \"auto\"");
                    }
                    storeUnlessRgconf([&] { options.setRffFeatures(value); });
                });
        }
    }
    setIfPresent<double>(
        *table, "rff_force_tol_fraction", [&](const auto& value) {
            if (!std::isfinite(value) || value < 0.0 || value >= 1.0) {
                throw std::invalid_argument(
                    "uncertainty.rff_force_tol_fraction must be in [0, 1)");
            }
            storeUnlessRgconf([&] { options.setRffForceTolFraction(value); });
        });
    setIfPresent<double>(*table, "accept_tau", [&](const auto& value) {
        storeUnlessRgconf([&] { options.setAcceptTau(value); });
    });
    setIfPresent<double>(*table, "accept_tau_relative", [&](const auto& value) {
    // negative_as_unset. A negative sentinel stays on the wire.
#ifdef GPRN_HAS_RGCONF
        if (value < 0.0) options.setAcceptTauRelative(value);
#else
        options.setAcceptTauRelative(value);
#endif
    });
    setIfPresent<double>(*table, "inner_unc_relative", [&](const auto& value) {
        storeUnlessRgconf([&] { options.setInnerUncRelative(value); });
    });
    setIfPresent<bool>(
        *table, "stable_posterior_variance", [&](const auto& value) {
            storeUnlessRgconf(
                [&] { options.setStablePosteriorVariance(value); });
        });
}

void populateAcquisition(const toml::table& root,
                         gpr::schema::NebParams::Builder neb)
{
    const auto* table = tableAt(root, "acquisition");
    if (!table) return;
    rejectUnknownKeys(*table,
                      {"kind", "three_phase_picker", "seed_full_chain",
                       "oie_evals", "per_image_min_train", "per_image_knn",
                       "imspe_refit_skip_relative_tol", "theta_shift_skip_tol",
                       "theta_shift_skip_auto"},
                      "acquisition");
    setIfPresent<std::string>(*table, "kind", [&](const auto& value) {
        const auto parsed = parseAcquisitionToml(value);
        storeUnlessRgconf([&] { neb.setAcquisition(parsed); });
    });
    setIfPresent<bool>(*table, "three_phase_picker", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setThreePhasePicker(value); });
    });
    setIfPresent<bool>(*table, "seed_full_chain", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setSeedFullChain(value); });
    });
    setIfPresent<int32_t>(*table, "oie_evals", [&](const auto& value) {
        rejectNegative(value, "acquisition.oie_evals");
        storeUnlessRgconf([&] { neb.setOieEvals(value); });
    });
    setIfPresent<int32_t>(
        *table, "per_image_min_train", [&](const auto& value) {
            rejectNegative(value, "acquisition.per_image_min_train");
            storeUnlessRgconf([&] { neb.setPerImageMinTrain(value); });
        });
    setIfPresent<int32_t>(*table, "per_image_knn", [&](const auto& value) {
        rejectNegative(value, "acquisition.per_image_knn");
        storeUnlessRgconf([&] { neb.setPerImageKnn(value); });
    });
    setIfPresent<double>(
        *table, "imspe_refit_skip_relative_tol", [&](const auto& value) {
            storeUnlessRgconf([&] { neb.setImspeRefitSkipRelativeTol(value); });
        });
    setIfPresent<double>(
        *table, "theta_shift_skip_tol", [&](const auto& value) {
            storeUnlessRgconf([&] { neb.setThetaShiftSkipTol(value); });
        });
    setIfPresent<bool>(*table, "theta_shift_skip_auto", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setThetaShiftSkipAuto(value); });
    });
}

void populateTrust(const toml::table& root, gpr::schema::NebParams::Builder neb)
{
    const auto* table = tableAt(root, "trust");
    if (!table) return;
    rejectUnknownKeys(*table,
                      {"metric", "use_adaptive", "radius", "adaptive_A",
                       "adaptive_floor", "t_min", "delta_explore", "half_life",
                       "ratio_at_limit", "scalefree_trust", "scalefree_tau"},
                      "trust");
    auto options = neb.getTrust();
    setIfPresent<std::string>(*table, "metric", [&](const auto& value) {
        const auto parsed = parseDistanceMetricToml(value);
        storeUnlessRgconf([&] { options.setMetric(parsed); });
    });
    setIfPresent<bool>(*table, "use_adaptive", [&](const auto& value) {
        storeUnlessRgconf([&] { options.setUseAdaptive(value); });
    });
    setIfPresent<double>(*table, "radius", [&](const auto& value) {
        storeUnlessRgconf([&] { options.setRadius(value); });
    });
    setIfPresent<double>(*table, "adaptive_A", [&](const auto& value) {
        storeUnlessRgconf([&] { options.setAdaptiveA(value); });
    });
    setIfPresent<double>(*table, "adaptive_floor", [&](const auto& value) {
        storeUnlessRgconf([&] { options.setAdaptiveFloor(value); });
    });
    setIfPresent<double>(*table, "t_min", [&](const auto& value) {
        storeUnlessRgconf([&] { options.setTMin(value); });
    });
    setIfPresent<double>(*table, "delta_explore", [&](const auto& value) {
        storeUnlessRgconf([&] { options.setDeltaExplore(value); });
    });
    setIfPresent<int32_t>(*table, "half_life", [&](const auto& value) {
        rejectNegative(value, "trust.half_life");
        storeUnlessRgconf([&] { options.setHalfLife(value); });
    });
    setIfPresent<double>(*table, "ratio_at_limit", [&](const auto& value) {
        storeUnlessRgconf([&] { options.setRatioAtLimit(value); });
    });
    setIfPresent<bool>(*table, "scalefree_trust", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setScalefreeTrust(value); });
    });
    setIfPresent<double>(*table, "scalefree_tau", [&](const auto& value) {
        storeUnlessRgconf([&] { neb.setScalefreeTau(value); });
    });
}

// TOML is an input notation for the schema. Unknown fields and mismatched
// value types are rejected by the schema rather than silently discarded.
void populatePotentialStruct(const toml::table& table,
                             capnp::DynamicStruct::Builder output);

// Cap'n Proto 1.4.0 compares a double with the maximum of a 64-bit integer
// field after rounding that maximum to binary64, so 2^63 or 2^64 reaches an
// undefined conversion. A number for an integer field therefore goes through
// checkedValue first. A TOML integer is an int64; giving that to
// DynamicStruct::set lets a float field drop bits past its mantissa, which
// node::value<double>() rejects.
capnp::DynamicValue::Reader potentialScalar(const toml::node& node,
                                            capnp::Type type,
                                            std::string_view key)
{
    if (const auto* value = node.as_boolean()) {
        if (type.which() != capnp::schema::Type::BOOL) {
            throw std::invalid_argument(
                "Invalid type or range for configuration key: " +
                std::string(key));
        }
        return value->get();
    }
    const auto held = [&](auto value) -> capnp::DynamicValue::Reader {
        if (!value) {
            throw std::invalid_argument(
                "Invalid type or range for configuration key: " +
                std::string(key));
        }
        return *value;
    };
    switch (type.which()) {
        case capnp::schema::Type::INT8:
            return held(checkedValue<int8_t>(node, key));
        case capnp::schema::Type::INT16:
            return held(checkedValue<int16_t>(node, key));
        case capnp::schema::Type::INT32:
            return held(checkedValue<int32_t>(node, key));
        case capnp::schema::Type::INT64:
            return held(checkedValue<int64_t>(node, key));
        case capnp::schema::Type::UINT8:
            return held(checkedValue<uint8_t>(node, key));
        case capnp::schema::Type::UINT16:
            return held(checkedValue<uint16_t>(node, key));
        case capnp::schema::Type::UINT32:
            return held(checkedValue<uint32_t>(node, key));
        case capnp::schema::Type::UINT64:
            return held(checkedValue<uint64_t>(node, key));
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
                        std::string(key));
                }
                return static_cast<double>(number);
            }
            if (const auto* floating = node.as_floating_point()) {
                const double number = floating->get();
                if (!std::isfinite(number)) {
                    throw std::invalid_argument(
                        "Non-finite value for configuration key: " +
                        std::string(key));
                }
                if (type.which() == capnp::schema::Type::FLOAT32) {
                    const double limit =
                        static_cast<double>(std::numeric_limits<float>::max());
                    if (number < -limit || number > limit) {
                        throw std::invalid_argument(
                            "Invalid type or range for configuration key: " +
                            std::string(key));
                    }
                }
                return number;
            }
            break;
        default:
            break;
    }
    if (const auto* value = node.as_integer()) {
        if (type.which() != capnp::schema::Type::ENUM) {
            throw std::invalid_argument(
                "Invalid type or range for configuration key: " +
                std::string(key));
        }
        return value->get();
    }
    if (node.is_floating_point()) {
        throw std::invalid_argument(
            "Invalid type or range for configuration key: " + std::string(key));
    }
    if (const auto* value = node.as_string()) {
        const auto which = type.which();
        if (which != capnp::schema::Type::TEXT &&
            which != capnp::schema::Type::ENUM) {
            throw std::invalid_argument(
                "Invalid type or range for configuration key: " +
                std::string(key));
        }
        return capnp::Text::Reader(value->get());
    }
    throw std::invalid_argument(
        "Potential settings require scalar values, tables or arrays");
}

void populatePotentialList(const toml::array& values, std::string_view key,
                           capnp::DynamicList::Builder output)
{
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& value = values[i];
        if (const auto* table = value.as_table())
            populatePotentialStruct(*table,
                                    output[i].as<capnp::DynamicStruct>());
        else if (const auto* list = value.as_array())
            populatePotentialList(
                *list, key,
                output.init(i, list->size()).as<capnp::DynamicList>());
        else
            output.set(i, potentialScalar(
                              value, output.getSchema().getElementType(), key));
    }
}

void populatePotentialStruct(const toml::table& table,
                             capnp::DynamicStruct::Builder output)
{
    bool union_selected = false;
    for (const auto& [key, value]: table) {
        std::string field_name;
        bool upper = false;
        const std::string key_text(key.str());
        if (key_text.empty() || key_text.front() == '_' ||
            key_text.back() == '_' ||
            key_text.find("__") != std::string::npos) {
            throw std::invalid_argument(
                "Unknown potential configuration key: " + key_text);
        }
        for (char c: key_text) {
            if (c == '_') {
                upper = true;
                continue;
            }
            field_name += upper ? static_cast<char>(std::toupper(
                                      static_cast<unsigned char>(c)))
                                : c;
            upper = false;
        }
        KJ_IF_MAYBE (found,
                     output.getSchema().findFieldByName(field_name.c_str())) {
            const auto field = *found;
            if (field.getProto().getDiscriminantValue() !=
                capnp::schema::Field::NO_DISCRIMINANT) {
                if (union_selected)
                    throw std::invalid_argument(
                        "Select one potential configuration arm");
                union_selected = true;
            }
            if (const auto* nested = value.as_table()) {
                populatePotentialStruct(
                    *nested, output.init(field).as<capnp::DynamicStruct>());
            } else if (const auto* list = value.as_array()) {
                populatePotentialList(
                    *list, key.str(),
                    output.init(field, list->size()).as<capnp::DynamicList>());
            } else {
                output.set(field,
                           potentialScalar(value, field.getType(), key.str()));
            }
        } else {
            throw std::invalid_argument(
                "Unknown potential configuration key: " + key_text);
        }
    }
}

void populateOracle(const toml::table& root,
                    gpr::schema::InputParameters::Builder params)
{
    const auto* oracle = tableAt(root, "oracle");
    if (!oracle) return;
    rejectUnknownKeys(
        *oracle, {"potential", "parameters", "metatomic", "plugin"}, "oracle");
    // potential.arm is not copied onto the job-file string. Plugin labels
    // stay verbatim; sanitize rewrites only the rgconf copy.
    setIfPresent<std::string>(*oracle, "potential", [&](const auto& value) {
        params.setPotential(value.c_str());
    });
    if (const auto* parameters = tableAt(*oracle, "parameters"))
        populatePotentialStruct(*parameters,
                                capnp::toDynamic(params.initPotentialConfig()));
    if (const auto* plugin = tableAt(*oracle, "plugin")) {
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
    rejectUnknownKeys(*table,
                      {"model", "device", "rotations", "so3_probe",
                       "so3_policy", "uncertainty_threshold"},
                      "oracle.metatomic");
    setIfPresent<std::string>(*table, "model", [&](const auto& value) {
        storeUnlessRgconf([&] { params.setModel(value.c_str()); });
    });
    setIfPresent<std::string>(*table, "device", [&](const auto& value) {
        storeUnlessRgconf([&] { params.setDevice(value.c_str()); });
    });
    auto options = params.getMetatomic();
    setIfPresent<int32_t>(*table, "rotations", [&](const auto& value) {
        rejectNegative(value, "oracle.metatomic.rotations");
        storeUnlessRgconf([&] { options.setRotations(value); });
    });
    setIfPresent<bool>(*table, "so3_probe", [&](const auto& value) {
        storeUnlessRgconf([&] { options.setSo3Probe(value); });
    });
    setIfPresent<std::string>(*table, "so3_policy", [&](const auto& value) {
        const auto parsed = parseSo3PolicyToml(value);
        storeUnlessRgconf([&] { options.setSo3Policy(parsed); });
    });
    setIfPresent<double>(
        *table, "uncertainty_threshold", [&](const auto& value) {
            storeUnlessRgconf([&] { options.setUncertaintyThreshold(value); });
        });
}

void populateRun(const toml::table& root,
                 gpr::schema::InputParameters::Builder params,
                 gpr::schema::NebParams::Builder neb)
{
    const auto* table = tableAt(root, "run");
    if (!table) return;
    rejectUnknownKeys(
        *table,
        {"reactant", "product", "output", "con_output", "seed",
         "max_iterations", "converged_force", "trace_band_history",
         "trace_con_output", "use_prune", "gp_init"},
        "run");
    setIfPresent<std::string>(*table, "reactant", [&](const auto& value) {
        storeUnlessRgconf([&] { params.setReactant(value.c_str()); });
    });
    setIfPresent<std::string>(*table, "product", [&](const auto& value) {
        storeUnlessRgconf([&] { params.setProduct(value.c_str()); });
    });
    setIfPresent<std::string>(*table, "output", [&](const auto& value) {
        storeUnlessRgconf([&] { params.setOutput(value.c_str()); });
    });
    setIfPresent<std::string>(*table, "gp_init", [&](const auto& value) {
        storeUnlessRgconf([&] { params.setGpInit(value.c_str()); });
    });
    setIfPresent<std::string>(*table, "con_output", [&](const auto& value) {
        storeUnlessRgconf([&] { params.setConOutput(value.c_str()); });
    });
    setIfPresent<uint32_t>(*table, "seed", [&](const auto& value) {
        storeUnlessRgconf([&] { params.setSeed(value); });
    });
    setIfPresent<int32_t>(*table, "max_iterations", [&](const auto& value) {
        rejectNegative(value, "run.max_iterations");
        storeUnlessRgconf([&] { neb.setMaxIterations(value); });
    });
    setIfPresent<double>(*table, "converged_force", [&](const auto& value) {
        rejectNegative(value, "run.converged_force");
        storeUnlessRgconf([&] { neb.setConvergedForce(value); });
    });
    auto trace = params.getTrace();
    setIfPresent<bool>(*table, "trace_band_history", [&](const auto& value) {
        storeUnlessRgconf([&] { trace.setBandHistory(value); });
    });
    setIfPresent<std::string>(*table, "trace_con_output",
                              [&](const auto& value) {
                                  storeUnlessRgconf([&] {
                                      trace.setTraceConPath(value.c_str());
                                      trace.setGeometriesConV2(!value.empty());
                                  });
                              });
    setIfPresent<bool>(*table, "use_prune", [&](bool value) {
        (void)value;
        params.getPruning().setUsePrune(false);
        std::cerr << "warning: run.use_prune is deprecated and ignored\n";
    });
}

// [linalg]: the gprn --linalg-mode, --linalg-threads and
// --training-product-library options.
void populateLinalg(const toml::table& root,
                    gpr::schema::InputParameters::Builder params)
{
    const auto* table = tableAt(root, "linalg");
    if (!table) return;
    rejectUnknownKeys(*table, {"mode", "threads", "training_product"},
                      "linalg");
    auto linalg = params.getLinearAlgebra();
    setIfPresent<std::string>(*table, "mode", [&](const auto& value) {
        auto parsed = gpr::schema::LinalgMode::REPRODUCIBLE;
        if (value == "reproducible")
            parsed = gpr::schema::LinalgMode::REPRODUCIBLE;
        else if (value == "library")
            parsed = gpr::schema::LinalgMode::LIBRARY;
        else
            throw std::invalid_argument("Unknown linalg.mode: " + value);
        storeUnlessRgconf([&] { linalg.setMode(parsed); });
    });
    setIfPresent<int32_t>(*table, "threads", [&](const auto& value) {
        if (value < 1)
            throw std::invalid_argument("linalg.threads must be at least 1");
        storeUnlessRgconf([&] { linalg.setThreads(value); });
    });
    setIfPresent<std::string>(
        *table, "training_product", [&](const auto& value) {
            storeUnlessRgconf(
                [&] { linalg.setTrainingProductLibrary(value.c_str()); });
        });
}

#ifdef GPRN_HAS_RGCONF

toml::table* childTable(toml::table& parent, std::string_view key)
{
    if (auto* table = parent.get_as<toml::table>(key)) return table;
    return nullptr;
}

// rgconf v0.6.0 accepts the historical enum tokens, bool use_mmf, and
// convergence_force_norm = "auto". This copy only hides tables and wire
// sentinels that are outside the physical schema. The gpridge message is
// filled from the original table before this copy.
void sanitizeForRgconf(toml::table& root)
{
    auto numericValue = [](const toml::table& tbl,
                           std::string_view key) -> std::optional<double> {
        if (const auto* i = tbl.get_as<std::int64_t>(key))
            return static_cast<double>(i->get());
        if (const auto* d = tbl.get_as<double>(key)) return d->get();
        return std::nullopt;
    };

    if (auto* oracle = childTable(root, "oracle")) {
        oracle->erase("parameters");
        if (childTable(*oracle, "plugin")) {
            // [oracle.plugin] selects an external shared-library engine whose
            // [oracle].potential label is caller-defined (e.g. "harmonic" or
            // "lj-plugin"), not an rgconf PotentialKind enumerant.
            // populateOracle() already captured the exact potential string and
            // plugin metadata; present "plugin" to rgconf so schema validation
            // accepts custom plugin names.
            if (auto* pot = oracle->get_as<std::string>("potential")) {
                pot->get() = "plugin";
            }
            oracle->erase("plugin");
        }
    }
    if (auto* band = childTable(root, "band")) {
        // The driver accepts the empty string as an automatic selection.
        // rgconf uses the explicit token for its auto_as_unset transform.
        if (auto* norm = band->get_as<std::string>("convergence_force_norm");
            norm && norm->get().empty())
            norm->get() = "auto";
        // imageCount = nimages + 2, and the catalog bounds it to [3, 1000].
        // Out-of-band wire values (already checked against int32_t) stay on
        // the gpridge message without tripping rgconf's physical band limit.
        if (auto images = numericValue(*band, "nimages")) {
            if (*images < 1.0 || *images > 998.0) band->erase("nimages");
        }
        if (auto* mmf = childTable(*band, "mmf")) {
            const double u32Max =
                static_cast<double>(std::numeric_limits<std::uint32_t>::max());
            if (auto steps = numericValue(*mmf, "max_steps")) {
                if (*steps < 0.0 || *steps > u32Max) mmf->erase("max_steps");
            }
            if (auto stable = numericValue(*mmf, "ci_stability_count")) {
                if (*stable < 0.0 || *stable > u32Max)
                    mmf->erase("ci_stability_count");
            }
        }
        if (auto* lbfgs = childTable(*band, "lbfgs")) {
            // Whole floats above 2^53 (up to 2^64 - 2048) are already checked
            // against uint64_t on the original table; TOML integers are signed
            // int64_t so rgconf cannot represent values above INT64_MAX.
            if (auto* seed = lbfgs->get_as<double>("sketch_seed")) {
                if (seed->get() > 9007199254740992.0)
                    lbfgs->erase("sketch_seed");
            }
        }
    }
    if (auto* run = childTable(root, "run")) {
        if (auto* seed = run->get_as<double>("seed")) {
            const double val = seed->get();
            if (val >= 0.0 &&
                val <= static_cast<double>(
                           std::numeric_limits<std::uint32_t>::max())) {
                run->erase("seed");
                run->insert("seed", static_cast<std::int64_t>(val));
            }
        }
    }
}

bool userProvenance(const std::string& status)
{
    return status == "explicitlySet" || status == "layeredOverride" ||
           status == "mutatedMidRun";
}

std::optional<double> jsonFloat(const nlohmann::json& value)
{
    if (value.is_number()) return value.get<double>();
    return std::nullopt;
}

template <class T>
std::optional<T> jsonInteger(const nlohmann::json& value)
{
    if (value.is_number_unsigned()) {
        const auto raw = value.get<std::uint64_t>();
        if (raw > static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
            return std::nullopt;
        return static_cast<T>(raw);
    }
    if (value.is_number_integer()) {
        const auto raw = value.get<std::int64_t>();
        if (!std::in_range<T>(raw)) return std::nullopt;
        return static_cast<T>(raw);
    }
    if (value.is_number_float()) {
        const double raw = value.get<double>();
        if (!std::isfinite(raw) || std::trunc(raw) != raw) return std::nullopt;
        if (raw < static_cast<double>(std::numeric_limits<T>::lowest()) ||
            raw >= std::ldexp(1.0, std::numeric_limits<T>::digits))
            return std::nullopt;
        return static_cast<T>(raw);
    }
    if (value.is_string()) {
        const std::string& text = value.get_ref<const std::string&>();
        if (text.empty()) return std::nullopt;
        std::size_t used = 0;
        try {
            if constexpr (std::is_signed_v<T>) {
                const auto raw = std::stoll(text, &used, 10);
                if (used != text.size() || !std::in_range<T>(raw))
                    return std::nullopt;
                return static_cast<T>(raw);
            } else {
                if (text[0] == '-') return std::nullopt;
                const auto raw = std::stoull(text, &used, 10);
                if (used != text.size() ||
                    raw > static_cast<unsigned long long>(
                              std::numeric_limits<T>::max()))
                    return std::nullopt;
                return static_cast<T>(raw);
            }
        } catch (const std::exception&) {
            return std::nullopt;
        }
    }
    return std::nullopt;
}

std::string legacyOf(
    const std::string& canonical,
    std::initializer_list<std::pair<const char*, const char*>> pairs)
{
    for (const auto& pair: pairs) {
        if (canonical == pair.first) return pair.second;
    }
    return canonical;
}

// CountLimit and FeatureCount travel as text in the detailed envelope.
void applyCount(const nlohmann::json& value, auto&& setter)
{
    if (auto number = jsonInteger<int32_t>(value)) setter(*number);
}

bool isBandNorm(std::string_view key)
{
    return key == "band.convergence.norm" ||
           key == "band.optimizer.convergence.norm";
}

void applyExplicitField(const std::string& key, const nlohmann::json& value,
                        gpr::schema::InputParameters::Builder params,
                        gpr::schema::NebParams::Builder neb)
{
    // idpp/sidpp share one canonical method and turn the other flag on.
    // The TOML walk already applied that side effect. potential.arm is the
    // renamed selection (morse_pt -> morse); the job file string stays.
    if (key == "band.pathInit.method" || key == "potential.arm" ||
        key.rfind("gpridge.deprecated.", 0) == 0 || key.rfind("ext.", 0) == 0)
        return;

    auto setFloat = [&](auto&& setter) {
        if (auto number = jsonFloat(value)) {
            if (!std::isfinite(*number)) {
                throw std::invalid_argument(
                    "Non-finite value for configuration key: " + key);
            }
            setter(*number);
        }
    };
    auto setBool = [&](auto&& setter) {
        if (value.is_boolean()) setter(value.get<bool>());
    };
    auto setText = [&](auto&& setter) {
        if (value.is_string()) setter(value.get_ref<const std::string&>());
    };

    if (key == "band.imageCount") {
        if (auto count = jsonInteger<std::uint32_t>(value)) {
            if (*count >= 2) neb.setNImages(static_cast<int32_t>(*count - 2));
        }
        return;
    }
    if (key == "band.spring.kind") {
        setText([&](const std::string& name) {
            if (name == "geometric")
                neb.setGeometricSpring(true);
            else if (name == "uniform")
                neb.setGeometricSpring(false);
        });
        return;
    }
    if (key == "band.spring.constantEvPerAngstrom2") {
        setFloat([&](double number) { neb.setSpringConstant(number); });
        return;
    }
    if (key == "band.spring.ewKMinEvPerAngstrom2") {
        setFloat([&](double number) { neb.setSpringConstantMin(number); });
        return;
    }
    if (key == "band.convergence.maxIterations" ||
        key == "band.optimizer.convergence.maxIterations") {
        applyCount(value,
                   [&](int32_t number) { neb.setMaxIterations(number); });
        return;
    }
    if (key == "band.convergence.forceToleranceEvPerAngstrom" ||
        key == "band.optimizer.convergence.forceToleranceEvPerAngstrom") {
        setFloat([&](double number) { neb.setConvergedForce(number); });
        return;
    }
    if (isBandNorm(key)) {
        setText([&](const std::string& name) { setBandForceNorm(neb, name); });
        return;
    }
    if (key == "band.climbingImage.enabled") {
        setBool([&](bool bit) { neb.setClimbingImage(bit); });
        return;
    }
    if (key == "band.climbingImage.triggerForceEvPerAngstrom") {
        setFloat([&](double number) { neb.setCiActivationTol(number); });
        return;
    }
    if (key == "band.climbingImage.triggerRelativeFactor") {
        setFloat([&](double number) { neb.setCiActivationFactor(number); });
        return;
    }
    if (key == "band.climbingImage.convergedOnlyOnClimbingImage") {
        setBool([&](bool bit) { neb.setClimbingImageConvergedOnly(bit); });
        return;
    }
    if (key == "band.pathInit.sidppAlphaGrow") {
        setFloat([&](double number) { neb.setSidppAlpha(number); });
        return;
    }
    if (key == "band.pathInit.sidppGeodesic") {
        setBool([&](bool bit) { neb.setSidppGeodesic(bit); });
        return;
    }
    if (key == "band.pathInit.geodesicImagePrior") {
        setBool([&](bool bit) { neb.setGeodesicImagePrior(bit); });
        return;
    }
    if (key == "gpridge.bandExtensions.mode") {
        setText([&](const std::string& name) {
            const auto legacy =
                legacyOf(name, {{"gpOie", "gp_oie"}, {"gpAie", "gp_aie"}});
            if (legacy == "gpLocal") return;
            neb.setMode(parseNebModeToml(legacy));
        });
        return;
    }
    if (key == "gpridge.bandExtensions.ircSaddleHessian") {
        setText([&](const std::string& name) {
            if (name == "measured")
                neb.setIrcSaddleHessian(
                    gpr::schema::IrcSaddleHessian::MEASURED);
            else if (name == "model")
                neb.setIrcSaddleHessian(gpr::schema::IrcSaddleHessian::MODEL);
        });
        return;
    }
    if (key == "gpridge.bandExtensions.vibrationalStencil") {
        setText([&](const std::string& name) {
            neb.setVibrationalStencil(parseVibrationalStencilToml(name));
        });
        return;
    }
    if (key == "gpridge.bandExtensions.maxInnerIterations") {
        applyCount(value, [&](int32_t number) { neb.setMaxInnerIter(number); });
        return;
    }
    if (key == "gpridge.bandExtensions.endpointAssign") {
        setBool([&](bool bit) { neb.setEndpointAssign(bit); });
        return;
    }
    if (key == "gpridge.bandExtensions.endpointAssignKmax") {
        setFloat([&](double number) { neb.setEndpointAssignKmax(number); });
        return;
    }
    if (key == "gpridge.bandExtensions.midrunRealign") {
        setBool([&](bool bit) { neb.setMidrunRealign(bit); });
        return;
    }
    if (key == "gpridge.bandExtensions.reparamPeriod") {
        applyCount(value,
                   [&](int32_t number) { neb.setReparamPeriod(number); });
        return;
    }
    if (key == "gpridge.bandExtensions.reparamTolerance") {
        setFloat([&](double number) { neb.setReparamTol(number); });
        return;
    }
    if (key == "gpridge.bandExtensions.eonInnerMode") {
        setBool([&](bool bit) { neb.setEonInnerMode(bit); });
        return;
    }
    if (key == "gpridge.bandExtensions.metatomicSo3Policy") {
        setText([&](const std::string& name) {
            params.getMetatomic().setSo3Policy(parseSo3PolicyToml(name));
        });
        return;
    }
    if (key == "band.optimizer.maxAtomMoveAngstrom") {
        setFloat([&](double number) { neb.getLbfgs().setMaxMove(number); });
        return;
    }
    if (key == "band.optimizer.lbfgs.memory") {
        applyCount(value,
                   [&](int32_t number) { neb.getLbfgs().setMemory(number); });
        return;
    }
    if (key == "band.optimizer.lbfgs.inverseCurvature") {
        setFloat(
            [&](double number) { neb.getLbfgs().setInverseCurvature(number); });
        return;
    }
    if (key == "band.optimizer.lbfgs.finiteDifferenceStep") {
        setFloat(
            [&](double number) { neb.getLbfgs().setFiniteDifference(number); });
        return;
    }
    if (key == "band.optimizer.lbfgs.autoScale") {
        setBool([&](bool bit) { neb.getLbfgs().setAutoScale(bit); });
        return;
    }
    if (key == "band.optimizer.lbfgs.angleReset") {
        setBool([&](bool bit) { neb.getLbfgs().setAngleReset(bit); });
        return;
    }
    if (key == "band.optimizer.lbfgs.distanceReset") {
        setBool([&](bool bit) { neb.getLbfgs().setDistanceReset(bit); });
        return;
    }
    if (key == "band.optimizer.lbfgs.newtonAgreement") {
        setFloat(
            [&](double number) { neb.getLbfgs().setNewtonAgreement(number); });
        return;
    }
    if (key == "band.optimizer.lbfgs.sketchHistory") {
        applyCount(value, [&](int32_t number) {
            neb.getLbfgs().setSketchHistory(number);
        });
        return;
    }
    if (key == "band.optimizer.lbfgs.sketchSeed") {
        if (auto number = jsonInteger<std::uint64_t>(value))
            neb.getLbfgs().setSketchSeed(*number);
        return;
    }
    if (key == "band.optimizer.lbfgs.sketchH0Rank") {
        applyCount(value, [&](int32_t number) {
            neb.getLbfgs().setSketchH0Rank(number);
        });
        return;
    }
    if (key == "band.optimizer.lbfgs.sketchH0Epsilon") {
        setFloat([&](double number) { neb.getLbfgs().setSketchH0Eps(number); });
        return;
    }
    if (key == "band.refine.ociNeb.mode") {
        setText([&](const std::string& name) {
            neb.getMmf().setUseMmf(name != "disabled");
        });
        return;
    }
    if (key == "gpridge.bandExtensions.rgMinmodeDimer") {
        setBool([&](bool bit) { neb.getMmf().setRgMinmodeDimer(bit); });
        return;
    }
    if (key == "band.refine.ociNeb.triggerForceEvPerAngstrom") {
        setFloat([&](double number) { neb.getMmf().setTriggerForce(number); });
        return;
    }
    if (key == "band.refine.ociNeb.triggerRelativeFactor") {
        setFloat([&](double number) { neb.getMmf().setTriggerFactor(number); });
        return;
    }
    if (key == "band.refine.ociNeb.maxSteps") {
        applyCount(value,
                   [&](int32_t number) { neb.getMmf().setMaxSteps(number); });
        return;
    }
    if (key == "band.refine.ociNeb.angleToleranceCos") {
        setFloat([&](double number) { neb.getMmf().setAngleTol(number); });
        return;
    }
    if (key == "band.refine.ociNeb.maxPhases") {
        applyCount(value,
                   [&](int32_t number) { neb.getMmf().setMaxPhases(number); });
        return;
    }
    if (key == "band.refine.ociNeb.maxInnerIterations") {
        applyCount(value, [&](int32_t number) {
            neb.getMmf().setMaxInnerIter(number);
        });
        return;
    }
    if (key == "band.refine.ociNeb.maxRotationIterations") {
        applyCount(value,
                   [&](int32_t number) { neb.getMmf().setMaxRotIter(number); });
        return;
    }
    if (key == "band.refine.ociNeb.evaluateImage1") {
        setBool([&](bool bit) { neb.getMmf().setEvalImage1(bit); });
        return;
    }
    if (key == "band.refine.ociNeb.perturbationAngstrom") {
        setFloat([&](double number) { neb.getMmf().setPerturb(number); });
        return;
    }
    if (key == "band.refine.ociNeb.keepImproving") {
        setBool([&](bool bit) { neb.getMmf().setKeepImproving(bit); });
        return;
    }
    if (key == "band.refine.ociNeb.imspeSoftThreshold") {
        setFloat(
            [&](double number) { neb.getMmf().setImspeSoftThreshold(number); });
        return;
    }

    auto model = params.getGpr();
    auto optimizer = params.getOptimizer();
    auto hssvd = params.getHsSvd();
    if (key == "surrogateGp.covarianceNoiseVariance") {
        setFloat([&](double number) { model.setGpSigma2(number); });
        return;
    }
    if (key == "surrogateGp.jitterVariance") {
        setFloat([&](double number) { model.setJitterSigma2(number); });
        return;
    }
    if (key == "surrogateGp.likelihoodNoiseVariance") {
        setFloat([&](double number) { model.setNoiseSigma2(number); });
        return;
    }
    if (key == "surrogateGp.disableOutputNormalization") {
        setBool([&](bool bit) { model.setDisableOutputNormalization(bit); });
        return;
    }
    if (key == "surrogateGp.useZblPriorMean") {
        setBool([&](bool bit) { model.setUseZblPriorMean(bit); });
        return;
    }
    if (key == "surrogateGp.useRigidNullDeflation") {
        setBool([&](bool bit) { model.setUseRigidNullDeflation(bit); });
        return;
    }
    if (key == "surrogateGp.profilePredictMean") {
        setBool([&](bool bit) { model.setProfilePredictMean(bit); });
        return;
    }
    if (key == "surrogateGp.profileEnergySplit") {
        setBool([&](bool bit) { model.setProfileEnergySplit(bit); });
        return;
    }
    if (key == "surrogateGp.profileGradientSplit") {
        setBool([&](bool bit) { model.setProfileGradientSplit(bit); });
        return;
    }
    if (key == "surrogateGp.hyperparameterWorkflow") {
        setText([&](const std::string& name) {
            const auto legacy = legacyOf(name, {{"mapLbfgs", "map_lbfgs"}});
            optimizer.setWorkflowMode(parseHyperparameterModeToml(legacy));
        });
        return;
    }
    if (key == "surrogateGp.hyperparameterObjective") {
        setText([&](const std::string& name) {
            optimizer.setObjective(parseHyperparameterObjectiveToml(name));
        });
        return;
    }
    if (key == "surrogateGp.maxIterations") {
        applyCount(value,
                   [&](int32_t number) { optimizer.setMaxIter(number); });
        return;
    }
    if (key == "surrogateGp.functionTolerance") {
        setFloat([&](double number) { optimizer.setTolFunc(number); });
        return;
    }
    if (key == "surrogateGp.solutionTolerance") {
        setFloat([&](double number) { optimizer.setTolSol(number); });
        return;
    }
    if (key == "surrogateGp.lengthScalePrior") {
        setBool([&](bool bit) {
            optimizer.getLengthScalePriors().setLengthScalePrior(bit);
        });
        return;
    }
    if (key == "surrogateGp.principledNugget") {
        setBool([&](bool bit) { hssvd.setPrincipledNugget(bit); });
        return;
    }
    if (key == "surrogateGp.kappaMax") {
        setFloat([&](double number) { hssvd.setKappaMax(number); });
        return;
    }
    if (key == "surrogateGp.hsSvd.useSolver") {
        setBool([&](bool bit) { hssvd.setUseSolver(bit); });
        return;
    }
    if (key == "surrogateGp.hsSvd.useObjectiveContractions") {
        setBool([&](bool bit) { hssvd.setUseObjectiveContractions(bit); });
        return;
    }
    if (key == "surrogateGp.hsSvd.dualChopTolerance") {
        setFloat([&](double number) { hssvd.setDualChopTol(number); });
        return;
    }
    if (key == "surrogateGp.hsSvd.dualRandomizedSketch") {
        applyCount(value, [&](int32_t number) {
            hssvd.setDualRandomizedSketch(number);
        });
        return;
    }
    if (key == "surrogateGp.hsSvd.dualLapackRrr") {
        setBool([&](bool bit) { hssvd.setDualLapackRrr(bit); });
        return;
    }
    if (key == "surrogateGp.hsSvd.localActiveSetSize") {
        applyCount(value, [&](int32_t number) {
            hssvd.setLocalActiveSetSize(number);
        });
        return;
    }
    if (key == "surrogateGp.hsSvd.localPosteriorActiveSetSize") {
        applyCount(value, [&](int32_t number) {
            hssvd.setLocalPosteriorActiveSetSize(number);
        });
        return;
    }

    auto uncertainty = params.getUncertainty();
    if (key == "uncertainty.mode") {
        setText([&](const std::string& name) {
            const auto legacy =
                legacyOf(name, {{"laplaceSlice", "laplace_slice"}});
            uncertainty.setMode(parseUncertaintyModeToml(legacy));
        });
        return;
    }
    if (key == "uncertainty.varianceArm") {
        setText([&](const std::string& name) {
            const auto legacy =
                legacyOf(name, {{"psisRandom", "psis_random"},
                                {"psisDeterministic", "psis_deterministic"},
                                {"deltaMethod", "delta_method"}});
            uncertainty.setVarianceArm(parseVarianceArmToml(legacy));
        });
        return;
    }
    if (key == "uncertainty.rffFeatures") {
        auto applyFeatureCount = [&](const std::string* name) {
            if (name != nullptr && (*name == "auto" || *name == "autoSelect")) {
                uncertainty.setRffFeatures(-1);
                return;
            }
            if (name != nullptr && *name == "disabled") {
                uncertainty.setRffFeatures(0);
                return;
            }
            if (auto number = jsonInteger<int32_t>(value)) {
                if (*number < 0) {
                    throw std::invalid_argument(
                        "uncertainty.rff_features must be a non-negative "
                        "integer or \"auto\"");
                }
                uncertainty.setRffFeatures(*number);
            }
        };
        if (value.is_string()) {
            const auto& name = value.get_ref<const std::string&>();
            applyFeatureCount(&name);
        } else {
            applyFeatureCount(nullptr);
        }
        return;
    }
    if (key == "uncertainty.rffForceToleranceFraction") {
        setFloat(
            [&](double number) { uncertainty.setRffForceTolFraction(number); });
        return;
    }
    if (key == "uncertainty.acceptTau") {
        setFloat([&](double number) { uncertainty.setAcceptTau(number); });
        return;
    }
    if (key == "uncertainty.acceptTauRelative") {
        setFloat(
            [&](double number) { uncertainty.setAcceptTauRelative(number); });
        return;
    }
    if (key == "uncertainty.innerUncertaintyRelative") {
        setFloat(
            [&](double number) { uncertainty.setInnerUncRelative(number); });
        return;
    }
    if (key == "uncertainty.stablePosteriorVariance") {
        setBool([&](bool bit) { uncertainty.setStablePosteriorVariance(bit); });
        return;
    }
    if (key == "acquisition.kind") {
        setText([&](const std::string& name) {
            const auto legacy =
                legacyOf(name, {{"expectedImprovement", "ei"},
                                {"thompsonSampling", "thompson"},
                                {"maxVariance", "max_variance"},
                                {"maxForce", "max_force"},
                                {"priorityCascade", "priorityCascade"}});
            neb.setAcquisition(parseAcquisitionToml(legacy));
        });
        return;
    }
    if (key == "acquisition.threePhasePicker") {
        setBool([&](bool bit) { neb.setThreePhasePicker(bit); });
        return;
    }
    if (key == "acquisition.seedFullChain") {
        setBool([&](bool bit) { neb.setSeedFullChain(bit); });
        return;
    }
    if (key == "acquisition.evaluationsPerIteration") {
        applyCount(value, [&](int32_t number) { neb.setOieEvals(number); });
        return;
    }
    if (key == "acquisition.perImageMinimumTrainingRows") {
        applyCount(value,
                   [&](int32_t number) { neb.setPerImageMinTrain(number); });
        return;
    }
    if (key == "acquisition.perImageKnn") {
        applyCount(value, [&](int32_t number) { neb.setPerImageKnn(number); });
        return;
    }
    if (key == "acquisition.imspeRefitSkipRelativeTolerance") {
        setFloat(
            [&](double number) { neb.setImspeRefitSkipRelativeTol(number); });
        return;
    }
    if (key == "acquisition.thetaShiftSkipTolerance") {
        setFloat([&](double number) { neb.setThetaShiftSkipTol(number); });
        return;
    }
    if (key == "acquisition.thetaShiftSkipAutomatic") {
        setBool([&](bool bit) { neb.setThetaShiftSkipAuto(bit); });
        return;
    }

    auto trust = neb.getTrust();
    if (key == "trust.metric") {
        setText([&](const std::string& name) {
            const auto legacy = legacyOf(name, {{"max1DLog", "max1dlog"}});
            trust.setMetric(parseDistanceMetricToml(legacy));
        });
        return;
    }
    if (key == "trust.useAdaptive") {
        setBool([&](bool bit) { trust.setUseAdaptive(bit); });
        return;
    }
    if (key == "trust.radius") {
        setFloat([&](double number) { trust.setRadius(number); });
        return;
    }
    if (key == "trust.adaptiveA") {
        setFloat([&](double number) { trust.setAdaptiveA(number); });
        return;
    }
    if (key == "trust.adaptiveFloor") {
        setFloat([&](double number) { trust.setAdaptiveFloor(number); });
        return;
    }
    if (key == "trust.minimumRadius") {
        setFloat([&](double number) { trust.setTMin(number); });
        return;
    }
    if (key == "trust.explorationDelta") {
        setFloat([&](double number) { trust.setDeltaExplore(number); });
        return;
    }
    if (key == "trust.halfLifeRows") {
        applyCount(value, [&](int32_t number) { trust.setHalfLife(number); });
        return;
    }
    if (key == "trust.ratioAtLimit") {
        setFloat([&](double number) { trust.setRatioAtLimit(number); });
        return;
    }
    if (key == "trust.scaleFree") {
        setBool([&](bool bit) { neb.setScalefreeTrust(bit); });
        return;
    }
    if (key == "trust.scaleFreeTau") {
        setFloat([&](double number) { neb.setScalefreeTau(number); });
        return;
    }

    auto linalg = params.getLinearAlgebra();
    if (key == "linearAlgebra.mode") {
        setText([&](const std::string& name) {
            if (name == "reproducible")
                linalg.setMode(gpr::schema::LinalgMode::REPRODUCIBLE);
            else if (name == "library")
                linalg.setMode(gpr::schema::LinalgMode::LIBRARY);
        });
        return;
    }
    if (key == "linearAlgebra.threads") {
        applyCount(value, [&](int32_t number) { linalg.setThreads(number); });
        return;
    }
    if (key == "linearAlgebra.trainingProductLibrary") {
        setText([&](const std::string& name) {
            linalg.setTrainingProductLibrary(name.c_str());
        });
        return;
    }
    if (key == "linearAlgebra.scalapackBlockSize") {
        applyCount(value, [&](int32_t number) {
            linalg.setScalapackBlockSize(number);
        });
        return;
    }
    if (key == "linearAlgebra.scalapackNprow") {
        applyCount(value,
                   [&](int32_t number) { linalg.setScalapackNprow(number); });
        return;
    }

    if (key == "conIo.reactantPath") {
        setText(
            [&](const std::string& name) { params.setReactant(name.c_str()); });
        return;
    }
    if (key == "conIo.productPath") {
        setText(
            [&](const std::string& name) { params.setProduct(name.c_str()); });
        return;
    }
    if (key == "gpridge.run.outputPath") {
        setText(
            [&](const std::string& name) { params.setOutput(name.c_str()); });
        return;
    }
    if (key == "gpridge.run.gpInit") {
        setText(
            [&](const std::string& name) { params.setGpInit(name.c_str()); });
        return;
    }
    if (key == "gpridge.run.conOutputPath") {
        setText([&](const std::string& name) {
            params.setConOutput(name.c_str());
        });
        return;
    }
    if (key == "gpridge.run.traceBandHistory") {
        setBool([&](bool bit) { params.getTrace().setBandHistory(bit); });
        return;
    }
    if (key == "gpridge.run.traceConOutputPath") {
        setText([&](const std::string& name) {
            auto trace = params.getTrace();
            trace.setTraceConPath(name.c_str());
            trace.setGeometriesConV2(!name.empty());
        });
        return;
    }
    if (key == "runtime.randomSeed") {
        if (auto number = jsonInteger<std::uint32_t>(value))
            params.setSeed(*number);
        return;
    }
    if (key == "potential.metatomic.modelPath") {
        setText(
            [&](const std::string& name) { params.setModel(name.c_str()); });
        return;
    }
    if (key == "potential.metatomic.device") {
        setText(
            [&](const std::string& name) { params.setDevice(name.c_str()); });
        return;
    }
    if (key == "potential.metatomic.nSymmetryRotations") {
        applyCount(value, [&](int32_t number) {
            params.getMetatomic().setRotations(number);
        });
        return;
    }
    if (key == "potential.metatomic.so3ProbeScatter") {
        setBool([&](bool bit) { params.getMetatomic().setSo3Probe(bit); });
        return;
    }
    if (key == "potential.metatomic.uncertaintyThreshold") {
        setFloat([&](double number) {
            params.getMetatomic().setUncertaintyThreshold(number);
        });
    }
}

struct RgconfBuffer {
    char* pointer = nullptr;
    RgconfBuffer() = default;
    ~RgconfBuffer()
    {
        if (pointer) rgconf_free(pointer);
    }
    RgconfBuffer(const RgconfBuffer&) = delete;
    RgconfBuffer& operator=(const RgconfBuffer&) = delete;
};

nlohmann::json resolveExplicitFields(const char* text, const char* path,
                                     int argc = 0, const char* const* argv = nullptr)
{
    RgconfBuffer buffer;
    const int status = rgconf_resolve_toml_with_cli_json(
        "gpridgeLegacyToml", text, path, argc, argv, &buffer.pointer);
    if (status != 0 || buffer.pointer == nullptr) {
        const char* message = rgconf_last_error();
        throw std::invalid_argument(std::string("rgconf: ") +
                                    (message ? message : "resolve failed"));
    }
    nlohmann::json envelope;
    try {
        envelope = nlohmann::json::parse(buffer.pointer);
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument(std::string("rgconf: ") + error.what());
    }
    const auto fields = envelope.find("fields");
    if (fields == envelope.end() || !fields->is_object()) {
        throw std::invalid_argument(
            "rgconf: detailed envelope has no fields object");
    }
    auto values = nlohmann::json::object();
    for (auto& [key, slot]: fields->items()) {
        if (!slot.is_object() || !slot.contains("status") ||
            !slot["status"].is_string())
            continue;
        if (!userProvenance(slot["status"].get_ref<const std::string&>()))
            continue;
        if (!slot.contains("value") || slot["value"].is_null()) continue;
        values[key] = std::move(slot["value"]);
    }
    return values;
}

void resolveWithRgconf(const toml::table& root, const std::string& path,
                       gpr::schema::InputParameters::Builder params,
                       gpr::schema::NebParams::Builder neb)
{
    toml::table sanitized = root;
    sanitizeForRgconf(sanitized);
    std::ostringstream formatted;
    formatted << toml::toml_formatter{sanitized};
    const auto values = resolveExplicitFields(formatted.str().c_str(), path.c_str());
    for (const auto& [key, value]: values.items())
        applyExplicitField(key, value, params, neb);
}

#endif  // GPRN_HAS_RGCONF

}  // namespace

std::optional<ConvergenceNormType> parseForceNormOption(std::string_view value)
{
#ifdef GPRN_HAS_RGCONF
    // The TOML alias treats auto as absent. Preserve the file setting when
    // either driver receives the same instruction on the command line.
    const std::string name(value);
    if (name.empty() || lowerCase(name) == "auto") return std::nullopt;
    if (name.find('\0') == std::string::npos && !name.starts_with("--")) {
        const char* args[] = {"--convergence-force-norm", name.c_str()};
        try {
            const auto fields = resolveExplicitFields(nullptr, nullptr, 2, args);
            for (const auto& [key, field]: fields.items()) {
                if (isBandNorm(key) && field.is_string())
                    return gpr::parseForceNorm(field.get_ref<const std::string&>());
            }
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument("unknown convergence force norm: " +
                                        name + " (" + error.what() + ")");
        }
    }
    throw std::invalid_argument("unknown convergence force norm: " + name);
#else
    return gpr::parseForceNorm(value);
#endif
}

bool rgconfBridgeActive()
{
#ifdef GPRN_HAS_RGCONF
    return true;
#else
    return false;
#endif
}

void loadInputParametersFromToml(const std::string& path,
                                 capnp::MallocMessageBuilder& message)
{
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Could not parse TOML configuration '" + path +
                                 "': cannot open file");
    }
    std::string toml_text;
    try {
        toml_text.assign(std::istreambuf_iterator<char>(input),
                         std::istreambuf_iterator<char>());
    } catch (const std::ios_base::failure& error) {
        throw std::runtime_error("Could not parse TOML configuration '" + path +
                                 "': " + error.what());
    }
    toml::table root;
    try {
        root = toml::parse(toml_text, path);
    } catch (const toml::parse_error& error) {
        throw std::runtime_error(
            "Could not parse TOML configuration '" + path +
            "': " + std::string(error.description()) + " (line " +
            std::to_string(error.source().begin.line) + ", column " +
            std::to_string(error.source().begin.column) + ")");
    }
    rejectUnknownKeys(root,
                      {"band", "gp", "uncertainty", "acquisition", "trust",
                       "oracle", "run", "linalg"},
                      "");
    auto params = message.initRoot<gpr::schema::InputParameters>();
    params.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION);
    auto neb = params.getMethod().initNeb();
    // Unknown-key text, ConfigValueRangeError, oracle.parameters,
    // oracle.plugin, idpp/sidpp side effects, explicit-optimizer bits, the
    // gp initialization list, use_prune, and wire sentinels stay in this
    // walk. Scalar stores the detailed envelope repeats are skipped when
    // rgconf is linked.
    populateLinalg(root, params);
    populateBand(root, neb);
    populateGp(root, params);
    populateUncertainty(root, params);
    populateAcquisition(root, neb);
    populateTrust(root, neb);
    populateOracle(root, params);
    populateRun(root, params, neb);
#ifdef GPRN_HAS_RGCONF
    resolveWithRgconf(root, path, params, neb);
#endif
}

}  // namespace gpr::io
#endif
