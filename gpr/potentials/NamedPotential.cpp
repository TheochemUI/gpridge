// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "NamedPotential.h"

#include <memory>
#include <stdexcept>
#include <utility>

#include "EnginePotential.h"
#include "EngineRegistry.h"
#include "RgpotFactory.h"

namespace pot {

std::map<std::string, std::string> parsePotentialParameters(
    std::string_view text)
{
    constexpr std::string_view separators = " \t\r\n\v\f,;";
    constexpr auto end = std::string_view::npos;
    std::map<std::string, std::string> parameters;
    std::size_t at = text.find_first_not_of(separators);
    while (at != end) {
        const std::string_view rest = text.substr(at);
        const auto refused = [&](const char* why) {
            return std::invalid_argument(
                "potential parameter '" +
                std::string(rest.substr(0, rest.find_first_of(separators))) +
                "' " + why);
        };
        const std::size_t equals = rest.find('=');
        if (equals == 0 || equals == end ||
            equals > rest.find_first_of(separators))
            throw refused("is not of the form key=value");
        const std::string key(rest.substr(0, equals));
        std::size_t length = 0;
        std::string_view value = rest.substr(equals + 1);
        if (value.starts_with('"')) {
            const std::size_t close = value.find('"', 1);
            if (close == end) throw refused("has an open quote");
            length = equals + 1 + close + 1;
            value = value.substr(1, close - 1);
            if (length < rest.size() &&
                separators.find(rest[length]) == end)
                throw refused("continues after its closing quote");
        } else {
            value = value.substr(0, value.find_first_of(separators));
            length = equals + 1 + value.size();
        }
        if (value.empty()) throw refused("has no value");
        if (!parameters.emplace(key, value).second)
            throw refused("repeats a key");
        at = text.find_first_not_of(separators, at + length);
    }
    return parameters;
}

PotentialWrapper makeNamedPotential(const PotentialSelection& selection)
{
    auto parameters = selection.parameters;
    std::string route;
    if (const auto oracle = parameters.extract("oracle"); !oracle.empty()) {
        route = oracle.mapped();
        if (route != "engine" && route != "direct")
            throw std::invalid_argument(
                "potential parameter 'oracle' expects engine or direct, got '" +
                route + "'");
    }
    const bool names_engine =
        parameters.contains("library") || parameters.contains("params_path");
    if (selectOraclePath(route, selection.name, names_engine).engine) {
        std::string error;
        auto engine = openEngine(
            engineRequestFromSettings(selection.name, parameters), error);
        if (!engine)
            throw PotentialUnavailable("the engine of '" + selection.name +
                                       "' did not open: " + error);
        return EnginePotential::wrap(std::move(engine));
    }
    RgpotRequest request;
    request.potential = selection.name;
    request.parameters = std::move(parameters);
    return PotentialWrapper::from_rgpot(makeRgpotPotential(request));
}

}  // namespace pot
