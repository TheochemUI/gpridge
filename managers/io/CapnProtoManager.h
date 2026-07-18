// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#pragma once

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>

#include "structures/Structures.h"

namespace gpr::neb {
struct GPNEBConfig;
struct OCINEBConfig;
}  // namespace gpr::neb

namespace gpr::io {

/**
 * @brief Loads parameters by reading a memory-mapped Cap'n Proto binary file.
 *
 * This function replaces the manual text parsing of FileManager::readInputFile.
 * It opens the binary file, maps it to memory, and populates the legacy
 * gpr::InputParameters struct.
 *
 * @param binary_filename The path to the Cap'n Proto binary file (e.g.,
 * "capnp_params.bin").
 * @param parameters The legacy C++ parameters struct to be filled.
 */
void loadParametersFromCapnp(const std::string& binary_filename,
                             gpr::InputParameters& parameters);

/**
 * @brief Load the NEB-chain knobs from a unified-schema (params.capnp)
 *        Cap'n Proto binary into a gpr::neb::GPNEBConfig.
 *
 * Reads the InputParameters.method.neb branch (NebParams) plus the shared
 * GP conditioning blocks (HsSvd.principledNugget/kappaMax,
 * optimizer.lengthScalePriors.lengthScalePrior) and maps them onto the
 * GP-OIE config. The 9-way acquisition switch mirrors the DistMetric /
 * ScgCurvatureMode switch pattern in loadParametersFromCapnp. Fields absent
 * from the message keep their GPNEBConfig defaults (capnp supplies schema
 * defaults). This is the gprn (NEB) counterpart to loadParametersFromCapnp,
 * which serves the dimer driver via the legacy gprd_params.capnp schema.
 *
 * @param binary_filename Path to the unified-schema Cap'n Proto binary.
 * @param config The GP-NEB config to populate (NEB knobs only).
 * @throws std::runtime_error if the file is missing/empty or carries no
 *         NebParams (method union not set to neb).
 */
void loadNebConfigFromCapnp(const std::string& binary_filename,
                            gpr::neb::GPNEBConfig& config);

/**
 * Apply the NebMmf block of a unified-schema Cap'n Proto binary onto an
 * OCINEB config. Called after the CLI wiring so the config file is
 * authoritative for the MMF knobs, mirroring loadNebConfigFromCapnp's
 * precedence for the NEB knobs.
 */
void loadOciMmfConfigFromCapnp(const std::string& binary_filename,
                               gpr::neb::OCINEBConfig& oci_config);
}  // namespace gpr::io
