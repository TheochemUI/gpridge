// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>

#include "gpr/potentials/RgpotFactory.h"
#include "thirdparty/argum.h"

namespace gpr::cli {

inline std::string modelPath(const std::string& value)
{
    return value;
}
inline std::string modelPath(const char* value)
{
    return value ? value : "";
}

/// Register the shared oracle interface with the same parser as the driver.
/// store owns text for drivers whose geometry arguments use C strings.
template <class Args, class Store>
void addPotentialOptions(Argum::Parser& parser, Args& args, Store store)
{
    using Argum::Option;
    auto text = [&](const char* flag, const char* help, std::string& target,
                    const char* parameter = "") {
        parser.add(Option(flag).argName("VALUE").help(help).handler(
            [&args, &target, parameter](std::string_view value) {
                target = value;
                if (*parameter) args.potential_overrides.insert(parameter);
            }));
    };
    auto integer = [&](const char* flag, const char* help, int& target,
                       const char* parameter = "",
                       int minimum = std::numeric_limits<int>::min()) {
        parser.add(Option(flag).argName("N").help(help).handler(
            [&args, &target, parameter, flag, minimum](std::string_view value) {
                const int parsed = Argum::parseIntegral<int>(value);
                if (parsed < minimum)
                    throw std::invalid_argument(std::string(flag) +
                                                " must be at least " +
                                                std::to_string(minimum));
                target = parsed;
                if (*parameter) args.potential_overrides.insert(parameter);
            }));
    };
    parser.add(
        Option("--potential")
            .argName("NAME")
            .help("rgpot backend; --list-potentials shows compiled support")
            .handler([&args](std::string_view value) {
                args.potential = value;
                args.potential_set = true;
            }));
    parser.add(Option("--list-potentials")
                   .help("list rgpot backends and build requirements")
                   .handler([] {
                       std::cout << pot::formatPotentialCatalog();
                       std::exit(0);
                   }));
    parser.add(
        Option("--potential-config")
            .argName("FILE")
            .help("rgpot PotentialConfig as an unpacked Cap'n Proto message")
            .handler([&args](std::string_view value) {
                args.potential_config = value;
                args.potential_set = true;
            }));
    parser.add(Option("--model")
                   .argName("PATH")
                   .help("metatomic .pt or UMA .pt2 model")
                   .handler([&args, store](std::string_view value) {
                       if constexpr (std::is_same_v<decltype(args.model_path),
                                                    std::string>)
                           args.model_path = value;
                       else
                           args.model_path = store(value);
                       args.potential_overrides.insert("model_path");
                   }));
    text("--device", "model device: cpu or cuda", args.device, "device");
    text("--task-name", "UMA task head (default omol)", args.task_name,
         "task_name");
    integer("--uma-charge", "UMA total charge", args.uma_charge, "uma_charge");
    integer("--uma-spin", "UMA spin multiplicity", args.uma_spin, "uma_spin",
            1);
    integer("--mopac-charge", "OpenMOPAC total charge", args.mopac_charge,
            "mopac_charge");
    integer("--mopac-spin", "OpenMOPAC spin excitations, not multiplicity",
            args.mopac_spin, "mopac_spin", 0);
    integer("--mopac-model", "OpenMOPAC model (4 = AM1)", args.mopac_model,
            "mopac_model", 0);
    text("--potential-library", "explicit engine library path",
         args.potential_library);
    text("--potential-params",
         "engine parameters message passed unread to the engine library; "
         "loads any engine plugin without a table entry",
         args.potential_params);
    text("--engine-dir", "directory containing engine libraries",
         args.engine_dir);
    text("--lammps-params", "LAMMPS pair style, coefficients and atom types",
         args.lammps_params);
    integer("--cpmd-scf-max-iter", "maximum CPMD SCF steps per evaluation",
            args.cpmd_scf_max_iter, "", 1);
    parser.add(
        Option("--cpmd-scf-convergence")
            .argName("TOL")
            .help("CPMD orbital convergence threshold")
            .handler([&args](std::string_view value) {
                args.cpmd_scf_convergence =
                    Argum::parseFloatingPoint<double>(value);
                if (!(args.cpmd_scf_convergence > 0) ||
                    !std::isfinite(args.cpmd_scf_convergence))
                    throw std::invalid_argument(
                        "--cpmd-scf-convergence must be finite and positive");
            }));
    integer("--cp2k-max-scf", "maximum CP2K inner SCF steps per OT cycle",
            args.cp2k_max_scf, "", 1);
    parser.add(Option("--cp2k-eps-scf")
                   .argName("TOL")
                   .help("CP2K EPS_SCF convergence threshold")
                   .handler([&args](std::string_view value) {
                       args.cp2k_eps_scf =
                           Argum::parseFloatingPoint<double>(value);
                       if (!(args.cp2k_eps_scf > 0) ||
                           !std::isfinite(args.cp2k_eps_scf))
                           throw std::invalid_argument(
                               "--cp2k-eps-scf must be finite and positive");
                   }));
    parser.add(Option("--oracle-path")
                   .argName("engine|direct")
                   .help("engine plugin or compiled rgpot backend; default "
                         "selects the available route")
                   .handler([&args](std::string_view value) {
                       if (value != "engine" && value != "direct")
                           throw std::invalid_argument(
                               "--oracle-path must be engine or direct");
                       args.oracle_path = value;
                   }));
}

template <class Args>
pot::RgpotRequest potentialRequest(const Args& args)
{
    pot::RgpotRequest request;
    request.potential = args.potential;
    request.config = args.potential_config.empty()
                         ? args.potential_parameters
                         : pot::readPotentialConfig(args.potential_config);
    auto overrides = args.potential_overrides;
    const auto promote = [&](const char* from, const char* to) {
        if (overrides.erase(from) > 0) overrides.insert(to);
    };
    const std::string& backend = args.potential;
    if (backend == "mopac") {
        promote("mopac_charge", "charge");
        promote("mopac_spin", "spin");
        promote("mopac_model", "model");
    } else if (backend == "uma" || backend == "omol" ||
               backend == "metatomic") {
        promote("uma_charge", "charge");
        promote("uma_spin", "spin");
    }
    request.overrides = std::move(overrides);
    request.model_path = modelPath(args.model_path);
    request.device = args.device;
    request.task_name = args.task_name;
    request.charge = args.uma_charge;
    request.spin = args.uma_spin;
    request.mopac_charge = args.mopac_charge;
    request.mopac_spin = args.mopac_spin;
    request.mopac_model = args.mopac_model;
    request.basis = args.nwchem_basis;
    request.xc = args.nwchem_dft_xc;
    request.molecular_charge = args.nwchem_charge;
    request.multiplicity = args.nwchem_multiplicity;
    request.thread_count = args.linalg_threads;
    pot::applyRgpotConfig(request);
    return request;
}

}  // namespace gpr::cli
