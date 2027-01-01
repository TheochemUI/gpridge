// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <functional>
#include <map>
#include <set>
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

/// @brief Record which command-line arguments supplied the resolved fields.
std::set<std::string> explicitFields(int argc, char** argv);

/// @brief Attach an origin to each sorted key=value driver setting.
std::vector<ResolvedField> resolveFields(
    const std::vector<std::string>& lines,
    const std::vector<std::string>& defaults,
    const std::set<std::string>& supplied, bool replay, bool preset = false);

/// @brief Compare a same-name prior to the oracle once per driver invocation.
void checkResidualMean(const std::string& spec, const std::string& oracle,
                       const std::function<bool()>& agrees);

/// @brief Retain the replay arguments and a snapshot taken before the search.
class DriverRecord {
public:
    DriverRecord(const std::string& driver, int& argc, char**& argv);
    DriverRecord(const DriverRecord&) = delete;
    DriverRecord& operator=(const DriverRecord&) = delete;

    [[nodiscard]] bool replaying() const noexcept
    {
        return !saved_.argv.empty();
    }
    /// @brief Verify replay inputs and effective parameters before any search.
    void prepare(const std::string& output, std::vector<ResolvedField> fields,
                 const std::vector<std::string>& inputs, bool writer);
    /// @brief Publish the total reported by the driver on the writing rank.
    [[nodiscard]] bool write(long oracle_calls) const;

private:
    ResolvedRun saved_, run_;
    std::vector<char*> pointers_;
    std::string destination_, error_;
};

}  // namespace gpr::cli
