// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "TomlConfigLoader.h"

#ifdef USE_CAPNP
#include <capnp/dynamic.h>
#include <rgconf.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <toml++/toml.hpp>
#include <type_traits>
#include <utility>
#include <vector>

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

template <class T>
std::optional<T> readSetting(const toml::table& table, std::string_view key)
{
    const auto node = table[key];
    if (!node) return std::nullopt;
    const auto value = checkedValue<T>(*node.node(), key);
    if (!value) {
        throw std::invalid_argument(
            "Invalid type or range for configuration key: " + std::string(key));
    }
    return value;
}

template <class T, class Setter>
void setIfPresent(const toml::table& table, std::string_view key, Setter setter)
{
    if (auto value = readSetting<T>(table, key)) setter(*value);
}

template <class T>
void rejectNegative(T value, std::string_view key)
{
    if (value < T{0}) {
        throw std::invalid_argument(
            "Out-of-range value for configuration key: " + std::string(key));
    }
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

// The legacy input still supplies the key spelling and the diagnostic. Only
// explicit rgconf values reach the wire. A builder is a handle into the
// message, so each registered setter captures its builder by value.
class WireBindings {
public:
    template <class T, class Store>
    void setIfPresent(const toml::table& table, std::string_view key,
                      std::string_view field, Store store)
    {
        if (readSetting<T>(table, key)) bind<T>(field, std::move(store));
    }

    template <class T, class Validate, class Store>
    void setIfPresent(const toml::table& table, std::string_view key,
                      std::string_view field, Validate validate, Store store)
    {
        if (auto value = readSetting<T>(table, key)) {
            validate(*value);
            bind<T>(field, std::move(store));
        }
    }

    template <class T, class Store>
    void bind(std::string_view field, Store store)
    {
        stores_[field] = [field, store = std::move(store)](
                             const nlohmann::json& value) mutable {
            if constexpr (std::is_same_v<T, nlohmann::json>) {
                return store(value);
            } else if constexpr (std::is_same_v<T, bool>) {
                if (value.is_boolean()) return store(value.get<bool>());
            } else if constexpr (std::is_integral_v<T>) {
                if (auto number = jsonInteger<T>(value)) return store(*number);
            } else if constexpr (std::is_floating_point_v<T>) {
                if (auto number = jsonFloat(value);
                    number && std::isfinite(*number))
                    return store(*number);
            } else {
                static_assert(std::is_same_v<T, std::string>);
                if (value.is_string())
                    return store(value.get_ref<const std::string&>());
            }
            throw std::invalid_argument("rgconf: invalid value for " +
                                        std::string(field));
        };
    }

    void apply(std::string_view field, const nlohmann::json& value) const
    {
        const auto store = stores_.find(field);
        if (store != stores_.end()) store->second(value);
    }

private:
    std::map<std::string_view, std::function<void(const nlohmann::json&)>>
        stores_;
};

auto nonnegative(std::string_view name)
{
    return [name](auto value) { rejectNegative(value, name); };
}

void setBandForceNorm(gpr::schema::NebParams::Builder neb,
                      std::string_view name)
{
    auto field = neb.initForceNorm();
    if (const auto norm = gpr::parseForceNorm(name))
        field.setSelected(encodeForceNorm(*norm));
    else
        field.setAutomatic();
}

// rgconf normalizes legacy spellings. Look up the normalized name in the
// receiving schema because its ordinal need not match the catalog's.
template <class Enum>
Enum wireEnum(const std::string& name)
{
    const auto schema = capnp::Schema::from<Enum>();
    KJ_IF_MAYBE (item, schema.findEnumerantByName(
                           kj::StringPtr(name.c_str(), name.size()))) {
        return static_cast<Enum>(item->getOrdinal());
    }
    throw std::invalid_argument("No wire enumerant for rgconf value: " + name);
}

// The catalog exposes the same three band settings through the optimizer.
std::string_view bandField(std::string_view field)
{
    if (field == "band.optimizer.convergence.norm")
        return "band.convergence.norm";
    if (field == "band.optimizer.convergence.forceToleranceEvPerAngstrom")
        return "band.convergence.forceToleranceEvPerAngstrom";
    if (field == "band.optimizer.convergence.maxIterations")
        return "band.convergence.maxIterations";
    return field;
}

std::string lowerCase(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return s;
}

void populateBand(const toml::table& root, WireBindings& bindings,
                  gpr::schema::NebParams::Builder neb)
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
    setIfPresent<int32_t>(*band, "nimages", [&](int32_t value) {
        // rgconf counts both endpoints. Keep host counts outside its range.
        if (value < 1 || value > 998) {
            neb.setNImages(value);
            return;
        }
        bindings.bind<int32_t>("band.imageCount", [neb](int32_t count) mutable {
            neb.setNImages(count - 2);
        });
    });
    bindings.setIfPresent<std::string>(
        *band, "mode", "gpridge.bandExtensions.mode",
        [neb](const auto& name) mutable {
            neb.setMode(wireEnum<gpr::schema::NebMode>(name));
        });
    bindings.setIfPresent<std::string>(
        *band, "irc_saddle_hessian", "gpridge.bandExtensions.ircSaddleHessian",
        [neb](const auto& name) mutable {
            neb.setIrcSaddleHessian(
                wireEnum<gpr::schema::IrcSaddleHessian>(name));
        });
    setIfPresent<std::string>(*band, "vibrational_stencil", [&](const std::string& raw) {
        if (lowerCase(raw) == "lanczos") {
            neb.setVibrationalStencil(
                gpr::schema::VibrationalStencil::LANCZOS);
            return;
        }
        bindings.bind<std::string>(
            "gpridge.bandExtensions.vibrationalStencil",
            [neb](const auto& name) mutable {
                neb.setVibrationalStencil(
                    wireEnum<gpr::schema::VibrationalStencil>(name));
            });
    });
    bindings.setIfPresent<double>(
        *band, "converged_force",
        "band.convergence.forceToleranceEvPerAngstrom",
        nonnegative("band.converged_force"),
        [neb](const auto& value) mutable { neb.setConvergedForce(value); });
    bindings.setIfPresent<std::string>(
        *band, "convergence_force_norm", "band.convergence.norm",
        [neb](const auto& name) mutable { setBandForceNorm(neb, name); });
    bindings.setIfPresent<int32_t>(
        *band, "max_iterations", "band.convergence.maxIterations",
        nonnegative("band.max_iterations"),
        [neb](const auto& value) mutable { neb.setMaxIterations(value); });
    bindings.setIfPresent<int32_t>(
        *band, "max_inner_iter", "gpridge.bandExtensions.maxInnerIterations",
        nonnegative("band.max_inner_iter"),
        [neb](const auto& value) mutable { neb.setMaxInnerIter(value); });
    bindings.setIfPresent<double>(
        *band, "spring_constant", "band.spring.constantEvPerAngstrom2",
        nonnegative("band.spring_constant"),
        [neb](const auto& value) mutable { neb.setSpringConstant(value); });
    setIfPresent<double>(*band, "spring_constant_min", [&](auto value) {
        if (value < 0.0) {
            neb.setSpringConstantMin(value);
            return;
        }
        bindings.bind<double>(
            "band.spring.ewKMinEvPerAngstrom2",
            [neb](auto number) mutable { neb.setSpringConstantMin(number); });
    });
    setIfPresent<bool>(*band, "geometric_spring", [&](bool) {
        bindings.bind<std::string>(
            "band.spring.kind", [neb](const auto& name) mutable {
                neb.setGeometricSpring(name == "geometric");
            });
    });
    bindings.setIfPresent<bool>(
        *band, "climbing_image", "band.climbingImage.enabled",
        [neb](const auto& value) mutable { neb.setClimbingImage(value); });
    bindings.setIfPresent<bool>(
        *band, "climbing_image_converged_only",
        "band.climbingImage.convergedOnlyOnClimbingImage",
        [neb](const auto& value) mutable {
            neb.setClimbingImageConvergedOnly(value);
        });
    bindings.setIfPresent<double>(
        *band, "ci_activation_tol",
        "band.climbingImage.triggerForceEvPerAngstrom",
        [neb](const auto& value) mutable { neb.setCiActivationTol(value); });
    bindings.setIfPresent<double>(
        *band, "ci_activation_factor",
        "band.climbingImage.triggerRelativeFactor",
        [neb](const auto& value) mutable { neb.setCiActivationFactor(value); });
    setIfPresent<bool>(*band, "idpp",
                       [&](const auto& value) { neb.setIdpp(value); });
    setIfPresent<bool>(*band, "sidpp",
                       [&](const auto& value) { neb.setSidpp(value); });
    bindings.setIfPresent<double>(
        *band, "sidpp_alpha", "band.pathInit.sidppAlphaGrow",
        [neb](const auto& value) mutable { neb.setSidppAlpha(value); });
    bindings.setIfPresent<bool>(
        *band, "sidpp_geodesic", "band.pathInit.sidppGeodesic",
        [neb](const auto& value) mutable { neb.setSidppGeodesic(value); });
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
    bindings.setIfPresent<bool>(
        *band, "geodesic_image_prior", "band.pathInit.geodesicImagePrior",
        [neb](const auto& value) mutable { neb.setGeodesicImagePrior(value); });
    bindings.setIfPresent<bool>(
        *band, "endpoint_assign", "gpridge.bandExtensions.endpointAssign",
        [neb](const auto& value) mutable { neb.setEndpointAssign(value); });
    bindings.setIfPresent<double>(
        *band, "endpoint_assign_kmax",
        "gpridge.bandExtensions.endpointAssignKmax",
        [neb](const auto& value) mutable { neb.setEndpointAssignKmax(value); });
    bindings.setIfPresent<bool>(
        *band, "midrun_realign", "gpridge.bandExtensions.midrunRealign",
        [neb](const auto& value) mutable { neb.setMidrunRealign(value); });
    bindings.setIfPresent<int32_t>(
        *band, "reparam_period", "gpridge.bandExtensions.reparamPeriod",
        nonnegative("band.reparam_period"),
        [neb](const auto& value) mutable { neb.setReparamPeriod(value); });
    bindings.setIfPresent<double>(
        *band, "reparam_tol", "gpridge.bandExtensions.reparamTolerance",
        [neb](const auto& value) mutable { neb.setReparamTol(value); });
    bindings.setIfPresent<bool>(
        *band, "eon_inner_mode", "gpridge.bandExtensions.eonInnerMode",
        [neb](const auto& value) mutable { neb.setEonInnerMode(value); });
    if (const auto* table = tableAt(*band, "lbfgs")) {
        rejectUnknownKeys(
            *table,
            {"max_move", "memory", "inverse_curvature", "finite_difference",
             "auto_scale", "angle_reset", "distance_reset", "newton_agreement",
             "sketch_history", "sketch_seed", "sketch_h0_rank",
             "sketch_h0_eps"},
            "band.lbfgs");
        auto options = neb.getLbfgs();
        bindings.setIfPresent<double>(*table, "max_move",
                                      "band.optimizer.maxAtomMoveAngstrom",
                                      nonnegative("band.lbfgs.max_move"),
                                      [options](const auto& value) mutable {
                                          options.setMaxMove(value);
                                      });
        bindings.setIfPresent<int32_t>(
            *table, "memory", "band.optimizer.lbfgs.memory",
            nonnegative("band.lbfgs.memory"),
            [options](const auto& value) mutable { options.setMemory(value); });
        bindings.setIfPresent<double>(*table, "inverse_curvature",
                                      "band.optimizer.lbfgs.inverseCurvature",
                                      [options](const auto& value) mutable {
                                          options.setInverseCurvature(value);
                                      });
        bindings.setIfPresent<double>(
            *table, "finite_difference",
            "band.optimizer.lbfgs.finiteDifferenceStep",
            [options](const auto& value) mutable {
                options.setFiniteDifference(value);
            });
        bindings.setIfPresent<bool>(*table, "auto_scale",
                                    "band.optimizer.lbfgs.autoScale",
                                    [options](const auto& value) mutable {
                                        options.setAutoScale(value);
                                    });
        bindings.setIfPresent<bool>(*table, "angle_reset",
                                    "band.optimizer.lbfgs.angleReset",
                                    [options](const auto& value) mutable {
                                        options.setAngleReset(value);
                                    });
        bindings.setIfPresent<bool>(*table, "distance_reset",
                                    "band.optimizer.lbfgs.distanceReset",
                                    [options](const auto& value) mutable {
                                        options.setDistanceReset(value);
                                    });
        bindings.setIfPresent<int32_t>(*table, "sketch_history",
                                       "band.optimizer.lbfgs.sketchHistory",
                                       nonnegative("band.lbfgs.sketch_history"),
                                       [options](const auto& value) mutable {
                                           options.setSketchHistory(value);
                                       });
        setIfPresent<uint64_t>(*table, "sketch_seed", [&](auto value) {
            if (value > 9007199254740992ull) {
                options.setSketchSeed(value);
                return;
            }
            bindings.bind<uint64_t>("band.optimizer.lbfgs.sketchSeed",
                                    [options](auto number) mutable {
                                        options.setSketchSeed(number);
                                    });
        });
        bindings.setIfPresent<int32_t>(*table, "sketch_h0_rank",
                                       "band.optimizer.lbfgs.sketchH0Rank",
                                       nonnegative("band.lbfgs.sketch_h0_rank"),
                                       [options](const auto& value) mutable {
                                           options.setSketchH0Rank(value);
                                       });
        bindings.setIfPresent<double>(*table, "sketch_h0_eps",
                                      "band.optimizer.lbfgs.sketchH0Epsilon",
                                      [options](const auto& value) mutable {
                                          options.setSketchH0Eps(value);
                                      });
        bindings.setIfPresent<double>(
            *table, "newton_agreement", "band.optimizer.lbfgs.newtonAgreement",
            [](auto value) {
                gpr::neb::GPNEBConfig::requireLbfgsNewtonAgreement(value);
            },
            [options](const auto& value) mutable {
                options.setNewtonAgreement(value);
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
        setIfPresent<bool>(*table, "use_mmf", [&](bool) {
            bindings.bind<std::string>(
                "band.refine.ociNeb.mode", [options](const auto& name) mutable {
                    options.setUseMmf(name != "disabled");
                });
        });
        bindings.setIfPresent<bool>(*table, "rg_minmode_dimer",
                                    "gpridge.bandExtensions.rgMinmodeDimer",
                                    [options](const auto& value) mutable {
                                        options.setRgMinmodeDimer(value);
                                    });
        bindings.setIfPresent<double>(
            *table, "trigger_force",
            "band.refine.ociNeb.triggerForceEvPerAngstrom",
            [options](const auto& value) mutable {
                options.setTriggerForce(value);
            });
        bindings.setIfPresent<double>(
            *table, "trigger_factor",
            "band.refine.ociNeb.triggerRelativeFactor",
            [options](const auto& value) mutable {
                options.setTriggerFactor(value);
            });
        setIfPresent<int64_t>(*table, "max_steps", [&](auto value) {
            if (value < 0 ||
                value > std::numeric_limits<std::uint32_t>::max()) {
                options.setMaxSteps(value);
                return;
            }
            bindings.bind<int64_t>("band.refine.ociNeb.maxSteps",
                                   [options](auto number) mutable {
                                       options.setMaxSteps(number);
                                   });
        });
        // Deprecated alias: the envelope status is not user provenance.
        setIfPresent<int64_t>(
            *table, "ci_stability_count",
            [&](const auto& value) { options.setCiStabilityCount(value); });
        bindings.setIfPresent<double>(*table, "angle_tol",
                                      "band.refine.ociNeb.angleToleranceCos",
                                      [options](const auto& value) mutable {
                                          options.setAngleTol(value);
                                      });
        bindings.setIfPresent<int32_t>(*table, "max_phases",
                                       "band.refine.ociNeb.maxPhases",
                                       nonnegative("band.mmf.max_phases"),
                                       [options](const auto& value) mutable {
                                           options.setMaxPhases(value);
                                       });
        bindings.setIfPresent<int32_t>(*table, "max_inner_iter",
                                       "band.refine.ociNeb.maxInnerIterations",
                                       nonnegative("band.mmf.max_inner_iter"),
                                       [options](const auto& value) mutable {
                                           options.setMaxInnerIter(value);
                                       });
        bindings.setIfPresent<int32_t>(
            *table, "max_rot_iter", "band.refine.ociNeb.maxRotationIterations",
            nonnegative("band.mmf.max_rot_iter"),
            [options](const auto& value) mutable {
                options.setMaxRotIter(value);
            });
        bindings.setIfPresent<bool>(*table, "eval_image1",
                                    "band.refine.ociNeb.evaluateImage1",
                                    [options](const auto& value) mutable {
                                        options.setEvalImage1(value);
                                    });
        bindings.setIfPresent<double>(*table, "perturb",
                                      "band.refine.ociNeb.perturbationAngstrom",
                                      [options](const auto& value) mutable {
                                          options.setPerturb(value);
                                      });
        bindings.setIfPresent<bool>(*table, "keep_improving",
                                    "band.refine.ociNeb.keepImproving",
                                    [options](const auto& value) mutable {
                                        options.setKeepImproving(value);
                                    });
        bindings.setIfPresent<double>(*table, "imspe_soft_threshold",
                                      "band.refine.ociNeb.imspeSoftThreshold",
                                      [options](const auto& value) mutable {
                                          options.setImspeSoftThreshold(value);
                                      });
    }
}

void populateGp(const toml::table& root, WireBindings& bindings,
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
    bindings.setIfPresent<double>(
        *table, "gp_sigma2", "surrogateGp.covarianceNoiseVariance",
        nonnegative("gp.gp_sigma2"),
        [model](const auto& value) mutable { model.setGpSigma2(value); });
    bindings.setIfPresent<double>(
        *table, "jitter_sigma2", "surrogateGp.jitterVariance",
        nonnegative("gp.jitter_sigma2"),
        [model](const auto& value) mutable { model.setJitterSigma2(value); });
    bindings.setIfPresent<double>(
        *table, "noise_sigma2", "surrogateGp.likelihoodNoiseVariance",
        nonnegative("gp.noise_sigma2"),
        [model](const auto& value) mutable { model.setNoiseSigma2(value); });
    bindings.setIfPresent<bool>(*table, "no_output_norm",
                                "surrogateGp.disableOutputNormalization",
                                [model](const auto& value) mutable {
                                    model.setDisableOutputNormalization(value);
                                });
    bindings.setIfPresent<bool>(*table, "zbl_prior_mean",
                                "surrogateGp.useZblPriorMean",
                                [model](const auto& value) mutable {
                                    model.setUseZblPriorMean(value);
                                });
    bindings.setIfPresent<bool>(*table, "use_rigid_null_deflation",
                                "surrogateGp.useRigidNullDeflation",
                                [model](const auto& value) mutable {
                                    model.setUseRigidNullDeflation(value);
                                });
    bindings.setIfPresent<bool>(*table, "profile_predict_mean",
                                "surrogateGp.profilePredictMean",
                                [model](const auto& value) mutable {
                                    model.setProfilePredictMean(value);
                                });
    bindings.setIfPresent<bool>(*table, "profile_energy_split",
                                "surrogateGp.profileEnergySplit",
                                [model](const auto& value) mutable {
                                    model.setProfileEnergySplit(value);
                                });
    bindings.setIfPresent<bool>(*table, "profile_gradient_split",
                                "surrogateGp.profileGradientSplit",
                                [model](const auto& value) mutable {
                                    model.setProfileGradientSplit(value);
                                });
    auto optimizer = params.getOptimizer();
    // Omitted keys leave the caller's profile choice. The envelope does not
    // carry these presence bits.
    optimizer.setWorkflowModeExplicit(!!(*table)["hyperparameter_mode"]);
    optimizer.setObjectiveExplicit(!!(*table)["hyperparameter_objective"]);
    bindings.setIfPresent<std::string>(
        *table, "hyperparameter_mode", "surrogateGp.hyperparameterWorkflow",
        [optimizer](const auto& name) mutable {
            optimizer.setWorkflowMode(
                wireEnum<gpr::schema::HyperparameterWorkflowMode>(name));
        });
    bindings.setIfPresent<std::string>(
        *table, "hyperparameter_objective",
        "surrogateGp.hyperparameterObjective",
        [optimizer](const auto& name) mutable {
            optimizer.setObjective(
                wireEnum<gpr::schema::HyperparameterObjective>(name));
        });
    bindings.setIfPresent<int32_t>(
        *table, "max_iter", "surrogateGp.maxIterations",
        nonnegative("gp.max_iter"), [optimizer](const auto& value) mutable {
            optimizer.setMaxIter(value);
        });
    bindings.setIfPresent<double>(
        *table, "tol_func", "surrogateGp.functionTolerance",
        nonnegative("gp.tol_func"), [optimizer](const auto& value) mutable {
            optimizer.setTolFunc(value);
        });
    bindings.setIfPresent<double>(
        *table, "tol_sol", "surrogateGp.solutionTolerance",
        nonnegative("gp.tol_sol"),
        [optimizer](const auto& value) mutable { optimizer.setTolSol(value); });
    auto priors = optimizer.getLengthScalePriors();
    bindings.setIfPresent<bool>(*table, "ls_prior",
                                "surrogateGp.lengthScalePrior",
                                [priors](const auto& value) mutable {
                                    priors.setLengthScalePrior(value);
                                });
    auto hssvd = params.getHsSvd();
    bindings.setIfPresent<bool>(*table, "principled_nugget",
                                "surrogateGp.principledNugget",
                                [hssvd](const auto& value) mutable {
                                    hssvd.setPrincipledNugget(value);
                                });
    bindings.setIfPresent<double>(
        *table, "kappa_max", "surrogateGp.kappaMax",
        [hssvd](const auto& value) mutable { hssvd.setKappaMax(value); });
    if (const auto* options = tableAt(*table, "hssvd")) {
        rejectUnknownKeys(
            *options,
            {"use_solver", "use_objective_contractions", "dual_chop_tol",
             "dual_randomized_sketch", "dual_lapack_rrr",
             "local_active_set_size", "local_posterior_active_set_size"},
            "gp.hssvd");
        bindings.setIfPresent<bool>(
            *options, "use_solver", "surrogateGp.hsSvd.useSolver",
            [hssvd](const auto& value) mutable { hssvd.setUseSolver(value); });
        bindings.setIfPresent<bool>(
            *options, "use_objective_contractions",
            "surrogateGp.hsSvd.useObjectiveContractions",
            [hssvd](const auto& value) mutable {
                hssvd.setUseObjectiveContractions(value);
            });
        bindings.setIfPresent<double>(*options, "dual_chop_tol",
                                      "surrogateGp.hsSvd.dualChopTolerance",
                                      [hssvd](const auto& value) mutable {
                                          hssvd.setDualChopTol(value);
                                      });
        bindings.setIfPresent<int32_t>(
            *options, "dual_randomized_sketch",
            "surrogateGp.hsSvd.dualRandomizedSketch",
            nonnegative("gp.hssvd.dual_randomized_sketch"),
            [hssvd](const auto& value) mutable {
                hssvd.setDualRandomizedSketch(value);
            });
        bindings.setIfPresent<bool>(*options, "dual_lapack_rrr",
                                    "surrogateGp.hsSvd.dualLapackRrr",
                                    [hssvd](const auto& value) mutable {
                                        hssvd.setDualLapackRrr(value);
                                    });
        bindings.setIfPresent<int32_t>(
            *options, "local_active_set_size",
            "surrogateGp.hsSvd.localActiveSetSize",
            nonnegative("gp.hssvd.local_active_set_size"),
            [hssvd](const auto& value) mutable {
                hssvd.setLocalActiveSetSize(value);
            });
        bindings.setIfPresent<int32_t>(
            *options, "local_posterior_active_set_size",
            "surrogateGp.hsSvd.localPosteriorActiveSetSize",
            nonnegative("gp.hssvd.local_posterior_active_set_size"),
            [hssvd](const auto& value) mutable {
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
    bindings.setIfPresent<int32_t>(*table, "scalapack_block_size",
                                   "linearAlgebra.scalapackBlockSize",
                                   nonnegative("gp.scalapack_block_size"),
                                   [linalg](const auto& value) mutable {
                                       linalg.setScalapackBlockSize(value);
                                   });
    bindings.setIfPresent<int32_t>(
        *table, "scalapack_nprow", "linearAlgebra.scalapackNprow",
        nonnegative("gp.scalapack_nprow"), [linalg](const auto& value) mutable {
            linalg.setScalapackNprow(value);
        });
}

void populateUncertainty(const toml::table& root, WireBindings& bindings,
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
    bindings.setIfPresent<std::string>(
        *table, "mode", "uncertainty.mode",
        [options](const auto& name) mutable {
            options.setMode(wireEnum<gpr::schema::UncertaintyMode>(name));
        });
    bindings.setIfPresent<std::string>(
        *table, "variance_arm", "uncertainty.varianceArm",
        [options](const auto& name) mutable {
            options.setVarianceArm(wireEnum<gpr::schema::VarianceArm>(name));
        });
    if (const auto node = (*table)["rff_features"]) {
        constexpr auto error =
            "uncertainty.rff_features must be a non-negative integer or "
            "\"auto\"";
        if (const auto* text = node.as_string()) {
            if (text->get() != "auto") throw std::invalid_argument(error);
            bindings.bind<std::string>(
                "uncertainty.rffFeatures",
                [options, error](const auto& name) mutable {
                    if (name != "auto" && name != "autoSelect")
                        throw std::invalid_argument(error);
                    options.setRffFeatures(-1);
                });
        } else {
            setIfPresent<int32_t>(*table, "rff_features", [&](int32_t value) {
                if (value < 0) throw std::invalid_argument(error);
                bindings.bind<nlohmann::json>(
                    "uncertainty.rffFeatures",
                    [options, error](const auto& resolved) mutable {
                        if (resolved == "disabled")
                            options.setRffFeatures(0);
                        else if (auto count = jsonInteger<int32_t>(resolved);
                                 count && *count >= 0)
                            options.setRffFeatures(*count);
                        else
                            throw std::invalid_argument(error);
                    });
            });
        }
    }
    bindings.setIfPresent<double>(
        *table, "rff_force_tol_fraction",
        "uncertainty.rffForceToleranceFraction",
        [](auto value) {
            if (!std::isfinite(value) || value < 0.0 || value >= 1.0) {
                throw std::invalid_argument(
                    "uncertainty.rff_force_tol_fraction must be in [0, 1)");
            }
        },
        [options](const auto& value) mutable {
            options.setRffForceTolFraction(value);
        });
    bindings.setIfPresent<double>(
        *table, "accept_tau", "uncertainty.acceptTau",
        [options](const auto& value) mutable { options.setAcceptTau(value); });
    setIfPresent<double>(*table, "accept_tau_relative", [&](auto value) {
        if (value < 0.0) {
            options.setAcceptTauRelative(value);
            return;
        }
        bindings.bind<double>("uncertainty.acceptTauRelative",
                              [options](auto number) mutable {
                                  options.setAcceptTauRelative(number);
                              });
    });
    bindings.setIfPresent<double>(*table, "inner_unc_relative",
                                  "uncertainty.innerUncertaintyRelative",
                                  [options](const auto& value) mutable {
                                      options.setInnerUncRelative(value);
                                  });
    bindings.setIfPresent<bool>(*table, "stable_posterior_variance",
                                "uncertainty.stablePosteriorVariance",
                                [options](const auto& value) mutable {
                                    options.setStablePosteriorVariance(value);
                                });
}

void populateAcquisition(const toml::table& root, WireBindings& bindings,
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
    bindings.setIfPresent<std::string>(
        *table, "kind", "acquisition.kind", [neb](const auto& name) mutable {
            neb.setAcquisition(wireEnum<gpr::schema::AcquisitionType>(name));
        });
    bindings.setIfPresent<bool>(
        *table, "three_phase_picker", "acquisition.threePhasePicker",
        [neb](const auto& value) mutable { neb.setThreePhasePicker(value); });
    bindings.setIfPresent<bool>(
        *table, "seed_full_chain", "acquisition.seedFullChain",
        [neb](const auto& value) mutable { neb.setSeedFullChain(value); });
    bindings.setIfPresent<int32_t>(
        *table, "oie_evals", "acquisition.evaluationsPerIteration",
        nonnegative("acquisition.oie_evals"),
        [neb](const auto& value) mutable { neb.setOieEvals(value); });
    bindings.setIfPresent<int32_t>(
        *table, "per_image_min_train",
        "acquisition.perImageMinimumTrainingRows",
        nonnegative("acquisition.per_image_min_train"),
        [neb](const auto& value) mutable { neb.setPerImageMinTrain(value); });
    bindings.setIfPresent<int32_t>(
        *table, "per_image_knn", "acquisition.perImageKnn",
        nonnegative("acquisition.per_image_knn"),
        [neb](const auto& value) mutable { neb.setPerImageKnn(value); });
    bindings.setIfPresent<double>(*table, "imspe_refit_skip_relative_tol",
                                  "acquisition.imspeRefitSkipRelativeTolerance",
                                  [neb](const auto& value) mutable {
                                      neb.setImspeRefitSkipRelativeTol(value);
                                  });
    bindings.setIfPresent<double>(
        *table, "theta_shift_skip_tol", "acquisition.thetaShiftSkipTolerance",
        [neb](const auto& value) mutable { neb.setThetaShiftSkipTol(value); });
    bindings.setIfPresent<bool>(
        *table, "theta_shift_skip_auto", "acquisition.thetaShiftSkipAutomatic",
        [neb](const auto& value) mutable { neb.setThetaShiftSkipAuto(value); });
}

void populateTrust(const toml::table& root, WireBindings& bindings,
                   gpr::schema::NebParams::Builder neb)
{
    const auto* table = tableAt(root, "trust");
    if (!table) return;
    rejectUnknownKeys(*table,
                      {"metric", "use_adaptive", "radius", "adaptive_A",
                       "adaptive_floor", "t_min", "delta_explore", "half_life",
                       "ratio_at_limit", "scalefree_trust", "scalefree_tau"},
                      "trust");
    auto options = neb.getTrust();
    bindings.setIfPresent<std::string>(
        *table, "metric", "trust.metric", [options](const auto& name) mutable {
            options.setMetric(wireEnum<gpr::schema::DistanceMetric>(name));
        });
    bindings.setIfPresent<bool>(*table, "use_adaptive", "trust.useAdaptive",
                                [options](const auto& value) mutable {
                                    options.setUseAdaptive(value);
                                });
    bindings.setIfPresent<double>(
        *table, "radius", "trust.radius",
        [options](const auto& value) mutable { options.setRadius(value); });
    bindings.setIfPresent<double>(
        *table, "adaptive_A", "trust.adaptiveA",
        [options](const auto& value) mutable { options.setAdaptiveA(value); });
    bindings.setIfPresent<double>(*table, "adaptive_floor",
                                  "trust.adaptiveFloor",
                                  [options](const auto& value) mutable {
                                      options.setAdaptiveFloor(value);
                                  });
    bindings.setIfPresent<double>(
        *table, "t_min", "trust.minimumRadius",
        [options](const auto& value) mutable { options.setTMin(value); });
    bindings.setIfPresent<double>(*table, "delta_explore",
                                  "trust.explorationDelta",
                                  [options](const auto& value) mutable {
                                      options.setDeltaExplore(value);
                                  });
    bindings.setIfPresent<int32_t>(
        *table, "half_life", "trust.halfLifeRows",
        nonnegative("trust.half_life"),
        [options](const auto& value) mutable { options.setHalfLife(value); });
    bindings.setIfPresent<double>(*table, "ratio_at_limit",
                                  "trust.ratioAtLimit",
                                  [options](const auto& value) mutable {
                                      options.setRatioAtLimit(value);
                                  });
    bindings.setIfPresent<bool>(
        *table, "scalefree_trust", "trust.scaleFree",
        [neb](const auto& value) mutable { neb.setScalefreeTrust(value); });
    bindings.setIfPresent<double>(
        *table, "scalefree_tau", "trust.scaleFreeTau",
        [neb](const auto& value) mutable { neb.setScalefreeTau(value); });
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

void populateOracle(const toml::table& root, WireBindings& bindings,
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
    bindings.setIfPresent<std::string>(*table, "model",
                                       "potential.metatomic.modelPath",
                                       [params](const auto& value) mutable {
                                           params.setModel(value.c_str());
                                       });
    bindings.setIfPresent<std::string>(*table, "device",
                                       "potential.metatomic.device",
                                       [params](const auto& value) mutable {
                                           params.setDevice(value.c_str());
                                       });
    auto options = params.getMetatomic();
    bindings.setIfPresent<int32_t>(
        *table, "rotations", "potential.metatomic.nSymmetryRotations",
        nonnegative("oracle.metatomic.rotations"),
        [options](const auto& value) mutable { options.setRotations(value); });
    bindings.setIfPresent<bool>(
        *table, "so3_probe", "potential.metatomic.so3ProbeScatter",
        [options](const auto& value) mutable { options.setSo3Probe(value); });
    bindings.setIfPresent<std::string>(
        *table, "so3_policy", "gpridge.bandExtensions.metatomicSo3Policy",
        [options](const auto& name) mutable {
            options.setSo3Policy(
                wireEnum<gpr::schema::MetatomicSo3Policy>(name));
        });
    bindings.setIfPresent<double>(*table, "uncertainty_threshold",
                                  "potential.metatomic.uncertaintyThreshold",
                                  [options](const auto& value) mutable {
                                      options.setUncertaintyThreshold(value);
                                  });
}

void populateRun(const toml::table& root, WireBindings& bindings,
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
    bindings.setIfPresent<std::string>(*table, "reactant", "conIo.reactantPath",
                                       [params](const auto& value) mutable {
                                           params.setReactant(value.c_str());
                                       });
    bindings.setIfPresent<std::string>(*table, "product", "conIo.productPath",
                                       [params](const auto& value) mutable {
                                           params.setProduct(value.c_str());
                                       });
    bindings.setIfPresent<std::string>(*table, "output",
                                       "gpridge.run.outputPath",
                                       [params](const auto& value) mutable {
                                           params.setOutput(value.c_str());
                                       });
    bindings.setIfPresent<std::string>(*table, "gp_init", "gpridge.run.gpInit",
                                       [params](const auto& value) mutable {
                                           params.setGpInit(value.c_str());
                                       });
    bindings.setIfPresent<std::string>(*table, "con_output",
                                       "gpridge.run.conOutputPath",
                                       [params](const auto& value) mutable {
                                           params.setConOutput(value.c_str());
                                       });
    bindings.setIfPresent<uint32_t>(
        *table, "seed", "runtime.randomSeed",
        [params](const auto& value) mutable { params.setSeed(value); });
    bindings.setIfPresent<int32_t>(
        *table, "max_iterations", "band.convergence.maxIterations",
        nonnegative("run.max_iterations"),
        [neb](const auto& value) mutable { neb.setMaxIterations(value); });
    bindings.setIfPresent<double>(
        *table, "converged_force",
        "band.convergence.forceToleranceEvPerAngstrom",
        nonnegative("run.converged_force"),
        [neb](const auto& value) mutable { neb.setConvergedForce(value); });
    auto trace = params.getTrace();
    bindings.setIfPresent<bool>(
        *table, "trace_band_history", "gpridge.run.traceBandHistory",
        [trace](const auto& value) mutable { trace.setBandHistory(value); });
    bindings.setIfPresent<std::string>(
        *table, "trace_con_output", "gpridge.run.traceConOutputPath",
        [trace](const auto& value) mutable {
            trace.setTraceConPath(value.c_str());
            trace.setGeometriesConV2(!value.empty());
        });
    setIfPresent<bool>(*table, "use_prune", [&](bool value) {
        (void)value;
        params.getPruning().setUsePrune(false);
        std::cerr << "warning: run.use_prune is deprecated and ignored\n";
    });
}

// [linalg] selects the worker budget and training product.
void populateLinalg(const toml::table& root, WireBindings& bindings,
                    gpr::schema::InputParameters::Builder params)
{
    const auto* table = tableAt(root, "linalg");
    if (!table) return;
    rejectUnknownKeys(*table, {"threads", "training_product"}, "linalg");
    auto linalg = params.getLinearAlgebra();
    bindings.setIfPresent<int32_t>(
        *table, "threads", "linearAlgebra.threads",
        [](auto value) {
            if (value < 1)
                throw std::invalid_argument(
                    "linalg.threads must be at least 1");
        },
        [linalg](const auto& value) mutable { linalg.setThreads(value); });
    bindings.setIfPresent<std::string>(
        *table, "training_product", "linearAlgebra.trainingProductLibrary",
        [linalg](const auto& value) mutable {
            linalg.setTrainingProductLibrary(value.c_str());
        });
}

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
        // rgconf's bandExtensions.vibrationalStencil catalog knows full and
        // vibrational; erase lanczos before rgconf validation and keep the
        // host wire value set directly above.
        if (auto* stencil = band->get_as<std::string>("vibrational_stencil");
            stencil && lowerCase(stencil->get()) == "lanczos")
            band->erase("vibrational_stencil");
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
                                     int argc = 0,
                                     const char* const* argv = nullptr)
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
                       const WireBindings& bindings)
{
    toml::table sanitized = root;
    sanitizeForRgconf(sanitized);
    std::ostringstream formatted;
    formatted << toml::toml_formatter{sanitized};
    const auto values =
        resolveExplicitFields(formatted.str().c_str(), path.c_str());
    for (const auto& [key, value]: values.items())
        bindings.apply(bandField(key), value);
}

}  // namespace

std::optional<ConvergenceNormType> parseForceNormOption(std::string_view value)
{
    // The TOML alias treats auto as absent. Preserve the file setting when
    // either driver receives the same instruction on the command line.
    const std::string name(value);
    if (name.empty() || lowerCase(name) == "auto") return std::nullopt;
    if (name.find('\0') == std::string::npos && !name.starts_with("--")) {
        const char* args[] = {"--convergence-force-norm", name.c_str()};
        try {
            const auto fields =
                resolveExplicitFields(nullptr, nullptr, 2, args);
            for (const auto& [key, field]: fields.items()) {
                if (bandField(key) == "band.convergence.norm" &&
                    field.is_string())
                    return gpr::parseForceNorm(
                        field.get_ref<const std::string&>());
            }
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument("unknown convergence force norm: " +
                                        name + " (" + error.what() + ")");
        }
    }
    throw std::invalid_argument("unknown convergence force norm: " + name);
}

bool rgconfBridgeActive()
{
    return true;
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
    // Validate the original TOML and register only supplied fields. Host-only
    // values (plugin payloads, wire sentinels and presence bits) stay local.
    WireBindings bindings;
    populateLinalg(root, bindings, params);
    populateBand(root, bindings, neb);
    populateGp(root, bindings, params);
    populateUncertainty(root, bindings, params);
    populateAcquisition(root, bindings, neb);
    populateTrust(root, bindings, neb);
    populateOracle(root, bindings, params);
    populateRun(root, bindings, params, neb);
    resolveWithRgconf(root, path, bindings);
}

}  // namespace gpr::io
#endif
