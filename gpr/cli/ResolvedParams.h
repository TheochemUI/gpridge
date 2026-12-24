// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace gpr::cli {

/// One resolved driver parameter and the stage that set it.
struct ResolvedField {
    std::string key;
    std::string value;
    /// One of default, config, profile, cli, params.
    std::string origin;
};

/// The record written beside a driver run.
struct ResolvedRun {
    std::string command;
    std::vector<std::string> argv;
    std::vector<ResolvedField> fields;
    std::map<std::string, std::string> versions;
    std::map<std::string, std::string> digests;
    std::string seed;
    std::string seed_origin;
    std::string oracle_calls;
};

/// @brief Write the resolved record. The file is replaced as a whole.
void writeResolvedParams(const std::string& path, const ResolvedRun& run);

/// @brief Read a record written by writeResolvedParams.
ResolvedRun readResolvedParams(const std::string& path);

/// @brief Check a record against the schema file.
///
/// The schema is the subset this record uses: a required object, string
/// fields, a string array, and string maps. The error text names the first
/// mismatch.
bool validateResolvedParams(const std::string& record_path,
                            const std::string& schema_path, std::string& error);

}  // namespace gpr::cli
