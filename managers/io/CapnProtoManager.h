// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <capnp/message.h>
#include <capnp/serialize.h>

#include <optional>
#include <string>

#include "gpr/neb/MetatomicSO3Policy.h"
#include "schema/params.capnp.h"
#include "structures/Structures.h"

namespace gpr::neb {
struct GPNEBConfig;
struct OCINEBConfig;
}  // namespace gpr::neb

namespace gpr::io {

/// Explicit GP initialization values; omitted fields preserve the caller's
/// defaults.
struct GpInitializationOverrides {
    std::optional<double> gp_sigma2;
    std::optional<double> jitter_sigma2;
    std::optional<double> sigma2;
    std::optional<int> max_iter;
    std::optional<double> tolerance_func;
    std::optional<double> tolerance_sol;

    void apply(gpr::InputParameters& parameters) const;
};

GpInitializationOverrides readGpInitializationOverrides(
    gpr::schema::InputParameters::Reader params);

/// Metatomic oracle knobs read from a unified-schema config (capnp or TOML).
/// Keeps the schema adapter independent of optional potential dependencies.
struct MetatomicConfigFields {
    std::string model_path;
    std::string device = "cpu";
    double uncertainty_threshold = 1.0;
    long n_symmetry_rotations = 0;
    bool so3_probe_scatter = false;
    gpr::neb::MetatomicSO3Policy so3_policy =
        gpr::neb::MetatomicSO3Policy::Adaptive;
};

/// Driver-level knobs that live outside GPNEBConfig/OCINEBConfig/
/// MetatomicConfigFields: endpoint paths, run I/O, and the pre-GP endpoint
/// assignment / pruning switches main_neb.cpp resolves before building the
/// GP-NEB configs.
struct NebDriverConfig {
    std::string reactant;
    std::string product;
    std::string potential = "lj";
    std::string output = "gpr_neb_out.h5";
    std::string con_output;
    std::string trace_con_output;
    int n_images = 8;
    unsigned int seed = 42;
    bool endpoint_assign = true;
    double endpoint_assign_kmax = 1.8;
    bool midrun_realign = false;
    bool use_prune = false;
    bool trace_band_history = false;
    /// Dense linear-algebra threads; 0 leaves the CLI default.
    int linalg_threads = 0;
    /// Scheme II specification or product library path; empty for native.
    std::string training_product_library;
    /// IRC saddle step: "measured" or "model".
    std::string irc_saddle_hessian = "measured";
    /// gp-state.npz to load before the search. Empty starts from no seed.
    std::string gp_init;
    /// Oracle stencil: "full" or "vibrational".
    std::string vibrational_stencil = "full";
};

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
 * @brief Project the dimer arm of a unified configuration into the runtime
 *        parameter record.
 *
 * The reader may be backed by either a params.capnp binary or TOML through
 * UnifiedConfigMessage. The message must select InputParameters.method.dimer.
 */
void applyDimerConfigFromCapnp(gpr::schema::InputParameters::Reader params,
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
 * @brief Materialize a gpr::neb::GPNEBConfig from an already-open
 *        unified-schema message. Reader-based counterpart of
 *        loadNebConfigFromCapnp with additional driver, GP and uncertainty
 *        controls for a file baseline. The filename-based adapter retains
 *        the established binary override subset.
 *        Unset scalar fields use the unified schema defaults.
 *
 * @throws std::runtime_error if the message carries no NebParams (method
 *         union not set to neb).
 */
void applyNebConfigFromCapnp(gpr::schema::InputParameters::Reader params,
                             gpr::neb::GPNEBConfig& config,
                             bool validate_rigid_deflation = true);

/**
 * @brief Materialize a gpr::neb::OCINEBConfig (the --use-mmf / --mmf-*
 *        family, plus the dimer posterior-variance accept-tau gate carried
 *        on Uncertainty) from an already-open unified-schema message.
 *
 * @throws std::runtime_error if the message carries no NebParams.
 */
void applyOciConfigFromCapnp(gpr::schema::InputParameters::Reader params,
                             gpr::neb::OCINEBConfig& config);

/**
 * @brief Materialize the metatomic oracle knobs (model/device live on the
 *        top-level InputParameters; rotations/so3-policy/uncertainty
 *        threshold live on InputParameters.metatomic) from an already-open
 *        unified-schema message.
 */
void applyMetatomicConfigFromCapnp(gpr::schema::InputParameters::Reader params,
                                   MetatomicConfigFields& metatomic);

/**
 * @brief Materialize the driver-level knobs (endpoint paths, run I/O,
 *        image count, seed, endpoint assignment / pruning switches) from an
 *        already-open unified-schema message.
 */
void applyDriverConfigFromCapnp(gpr::schema::InputParameters::Reader params,
                                NebDriverConfig& driver);

/** @brief Load the binary MMF override subset, preserving uncertainty controls.
 */
void loadOciMmfConfigFromCapnp(const std::string& filename,
                               gpr::neb::OCINEBConfig& config);

/**
 * @brief Whether `reader` is a gprd_params.capnp message rather than a
 *        params.capnp message.
 *
 * Cap'n Proto does not store the schema id, so the size of the root's data
 * and pointer sections decides. A gprd_params.capnp message has the root of
 * one of that schema's revisions since its field numbers settled. A
 * params.capnp message has one data word and between the 20 pointers of
 * that schema's first revision and its current count; no root is both. A
 * root between two gprd_params.capnp revisions is refused, since no writer
 * emitted it. A root at least as large as the current params.capnp root is a
 * newer params.capnp message when its schema version is newer than this
 * build, and the caller checks that version. The same size stamped with a
 * version this build knows matches no revision and throws
 * std::runtime_error naming the version and the size. Any other root throws
 * std::runtime_error naming its size.
 */
bool readerIsLegacyDimer(capnp::MessageReader& reader);

/**
 * @brief Copy a gprd_params.capnp reader onto a unified builder.
 *
 * The builder's dimer arm must already be initialized. Strings and lists
 * are copied into the builder, so the legacy reader can be destroyed
 * afterwards. Schema defaults of fields the legacy message left unset
 * overwrite the builder, matching loadParametersFromCapnp.
 */
void overlayLegacyDimerReader(capnp::MessageReader& reader,
                              gpr::schema::InputParameters::Builder unified);

}  // namespace gpr::io
