// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <atomic>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <thread>
#include <vector>

#include "gpr/auxiliary/Sha256.h"
#include "gpr/potentials/NwchemGradientOracle.h"

namespace gpr::quantum::bench {
struct NativeValue {
    PotentialEvaluation value;
    Eigen::MatrixXd hessian;
};

// Exact Cartesian ownership preserves the force frame and Hamiltonian.
// Imported records have their own provenance and never count as fresh calls.
class NwchemNativeStore {
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    using Json = nlohmann::json;
    using Path = std::filesystem::path;
    gpr::potentials::NwchemGradientOracle oracle_;
    Path executable_, output_, records_;
    std::size_t workers_;
    struct Entry {
        V x;
        NativeValue data;
        bool imported = false, used = false, hessianUsed = false;
    };
    std::vector<Entry> cache_;
    std::mutex mutex_;
    std::atomic<std::size_t> requests_{}, cacheHits_{}, importedHits_{};
    std::size_t importedRecords_{}, importedHessians_{}, importedUsed_{},
        importedHessiansUsed_{};
    Json importRecord_ = Json::object();

    static Json vectorJson(const V& x)
    {
        return std::vector<double>(x.data(), x.data() + x.size());
    }
    static Json matrixJson(const M& matrix)
    {
        Json result = Json::array();
        for (Eigen::Index row = 0; row < matrix.rows(); ++row)
            result.push_back(vectorJson(V(matrix.row(row).transpose())));
        return result;
    }
    static V vectorFromJson(const Json& value, Eigen::Index size)
    {
        const auto values = value.get<std::vector<double>>();
        if (values.size() != static_cast<std::size_t>(size))
            throw std::invalid_argument(
                "Imported native vector dimensions differ");
        V result = Eigen::Map<const V>(values.data(), size);
        if (!result.allFinite())
            throw std::invalid_argument(
                "Imported native vector must be finite");
        return result;
    }
    static std::string bytes(const Path& path)
    {
        std::ifstream input(path, std::ios::binary);
        if (!input)
            throw std::runtime_error("Cannot read retained native file: " +
                                     path.string());
        return std::string(std::istreambuf_iterator<char>(input), {});
    }
    static void writeJson(const Path& path, const Json& record)
    {
        const Path pending = path.string() + ".tmp";
        std::ofstream output(pending);
        output << std::setprecision(17) << record.dump(2) << '\n';
        output.close();
        if (!output)
            throw std::runtime_error("Cannot retain native return record");
        std::filesystem::rename(pending, path);
    }
    static std::string number(std::size_t n)
    {
        std::ostringstream output;
        output << std::setfill('0') << std::setw(6) << n;
        return output.str();
    }
    static bool sameValue(const NativeValue& a, const NativeValue& b)
    {
        return a.value.energy == b.value.energy &&
               a.value.gradient.size() == b.value.gradient.size() &&
               (a.value.gradient.array() == b.value.gradient.array()).all() &&
               a.hessian.rows() == b.hessian.rows() &&
               a.hessian.cols() == b.hessian.cols() &&
               (a.hessian.array() == b.hessian.array()).all();
    }
    // Standard sha256sum records resolve relative paths beside the manifest.
    // The caller supplies a manifest covering the native executable, launcher,
    // basis data and native dependencies; all listed files remain pinned.
    Json verifyRuntime(const Path& manifest) const
    {
        const Path absolute = std::filesystem::canonical(manifest);
        std::istringstream input(bytes(absolute));
        Json files = Json::array();
        const auto launcherDigest = gpr::sha256File(executable_.string());
        bool launcherFound = false;
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty()) continue;
            if (line.size() < 67 || line[64] != ' ' ||
                (line[65] != ' ' && line[65] != '*') ||
                line.substr(0, 64).find_first_not_of("0123456789abcdef") !=
                    std::string::npos)
                throw std::invalid_argument(
                    "Expected unescaped SHA-256 manifest records");
            const auto digest = line.substr(0, 64);
            Path file = line.substr(66);
            if (file.is_relative()) file = absolute.parent_path() / file;
            file = std::filesystem::canonical(file);
            if (gpr::sha256File(file.string()) != digest)
                throw std::invalid_argument(
                    "Native cache runtime digest differs: " + file.string());
            launcherFound = launcherFound || digest == launcherDigest;
            files.push_back({{"path", file.string()}, {"sha256", digest}});
        }
        if (files.empty() || !launcherFound)
            throw std::invalid_argument(
                "Native cache manifest must include the matching launcher");
        return files;
    }

public:
    NwchemNativeStore(const Path& executable, const Path& output,
                      const std::vector<std::string>& elements, bool dispersion,
                      std::size_t workers)
        : oracle_(executable, output / "native", elements, dispersion),
          executable_(std::filesystem::absolute(executable)),
          output_(std::filesystem::absolute(output)),
          records_(output_ / "native-returns"),
          workers_(workers)
    {
        if (!workers_ || !std::filesystem::create_directory(records_))
            throw std::runtime_error(
                "Positive workers and a new native return directory required");
    }

    // Import before concurrent evaluations. A returned=true record establishes
    // task completion; matching native output independently supplies every
    // value. Request numbers and native point numbers are deliberately not
    // associated.
    void importClosedReturns(const Path& source, const Path& runtimeManifest)
    {
        if (calls() || importedRecords_ || !cache_.empty())
            throw std::invalid_argument(
                "Native import requires an unused store");
        const Path root = std::filesystem::canonical(source);
        if (root == std::filesystem::canonical(output_) ||
            !std::filesystem::is_directory(root / "native-returns") ||
            !std::filesystem::is_directory(root / "native"))
            throw std::invalid_argument(
                "Separate retained native return and point directories "
                "required");
        const Path manifest = std::filesystem::canonical(runtimeManifest);
        const auto runtime = verifyRuntime(manifest);
        const auto manifestBytes = bytes(manifest);
        const auto frozen = output_ / "native-import";
        if (!std::filesystem::create_directory(frozen))
            throw std::runtime_error(
                "Native import evidence directory must be new");
        std::filesystem::copy_file(manifest, frozen / "runtime.sha256");
        if (bytes(frozen / "runtime.sha256") != manifestBytes)
            throw std::runtime_error(
                "Native runtime manifest changed during import");
        std::map<std::string, std::vector<Path>> pointInputs;
        for (const auto& point:
             std::filesystem::directory_iterator(root / "native")) {
            if (point.is_directory() &&
                std::filesystem::is_regular_file(point.path() / "point.nw"))
                pointInputs[bytes(point.path() / "point.nw")].push_back(
                    point.path());
        }
        for (auto& [input, points]: pointInputs)
            std::sort(points.begin(), points.end());
        std::vector<Path> returns;
        for (const auto& item:
             std::filesystem::directory_iterator(root / "native-returns"))
            if (item.is_regular_file() &&
                item.path().filename().string().rfind("return-", 0) == 0 &&
                item.path().extension() == ".json")
                returns.push_back(item.path());
        std::sort(returns.begin(), returns.end());
        std::vector<Entry> pending;
        Json accepted = Json::array();
        std::size_t failed = 0, hessians = 0;
        for (const auto& path: returns) {
            const auto recordBytes = bytes(path);
            const auto record = Json::parse(recordBytes);
            if (!record.at("returned").get<bool>()) {
                ++failed;
                continue;
            }
            if (record.contains("failure"))
                throw std::invalid_argument(
                    "A failed native return cannot establish completion");
            const auto dimension = record.at("positions_bohr").size();
            if (!dimension || dimension % 3)
                throw std::invalid_argument(
                    "Native import requires Cartesian molecular vectors");
            V x = vectorFromJson(record.at("positions_bohr"), dimension);
            const bool curvature =
                record.at("analytic_hessian_requested").get<bool>();
            NativeValue value{
                {record.at("energy_Ha").get<double>(),
                 vectorFromJson(record.at("gradient_Ha_Bohr"), dimension)},
                {}};
            if (!std::isfinite(value.value.energy))
                throw std::invalid_argument(
                    "Imported native energy must be finite");
            if (curvature) {
                const auto& h = record.at("physical_hessian_Ha_Bohr2");
                if (h.size() != dimension)
                    throw std::invalid_argument(
                        "Imported native Hessian dimensions differ");
                value.hessian.resize(dimension, dimension);
                for (Eigen::Index row = 0; row < value.hessian.rows(); ++row)
                    value.hessian.row(row) =
                        vectorFromJson(h.at(row), dimension).transpose();
                if (!(value.hessian.array() ==
                      value.hessian.transpose().array())
                         .all())
                    throw std::invalid_argument(
                        "Imported native Hessian must be symmetric");
            } else if (record.contains("physical_hessian_Ha_Bohr2")) {
                throw std::invalid_argument(
                    "Native Hessian ownership requires its task request");
            }
            const auto expectedInput = oracle_.inputText(x, curvature);
            const auto found = pointInputs.find(expectedInput);
            if (found == pointInputs.end())
                throw std::invalid_argument(
                    "No exact native input matches the retained return");
            Path matched;
            for (const auto& point: found->second) {
                try {
                    auto parsed = oracle_.readRetained(point, x, curvature);
                    if (sameValue(value, {std::move(parsed.first),
                                          std::move(parsed.second)})) {
                        matched = point;
                        break;
                    }
                } catch (const std::exception&) {
                    // A matching input can belong to a separate unfinished
                    // task.
                }
            }
            if (matched.empty())
                throw std::invalid_argument(
                    "Native output does not reproduce the retained E/G/H "
                    "return");
            const auto retained = frozen / ("record-" + number(pending.size()));
            std::filesystem::create_directory(retained);
            {
                std::ofstream output(retained / "return.json",
                                     std::ios::binary);
                output << recordBytes;
                if (!output)
                    throw std::runtime_error(
                        "Cannot freeze native return evidence");
            }
            Json files = Json::object();
            std::vector<std::string> names{"point.nw", "point.out",
                                           "point.ecce"};
            if (curvature) names.push_back("point.hess");
            for (const auto& name: names) {
                std::filesystem::copy_file(matched / name, retained / name);
                files[name] = gpr::sha256File((retained / name).string());
            }
            auto parsed = oracle_.readRetained(retained, x, curvature);
            if (!sameValue(value,
                           {std::move(parsed.first), std::move(parsed.second)}))
                throw std::runtime_error(
                    "Native output changed while freezing import evidence");
            files["return.json"] =
                gpr::sha256File((retained / "return.json").string());
            accepted.push_back(
                {{"source_return", path.string()},
                 {"source_native_point", matched.string()},
                 {"frozen_directory", retained.filename().string()},
                 {"analytic_hessian", curvature},
                 {"sha256", files}});
            pending.push_back({std::move(x), std::move(value), true});
            hessians += curvature;
        }
        if (pending.empty())
            throw std::invalid_argument(
                "Native cache contains no verified closed returns");
        if (verifyRuntime(manifest) != runtime ||
            bytes(manifest) != manifestBytes)
            throw std::runtime_error(
                "Native runtime changed during cache import");
        importRecord_ = {
            {"source", root.string()},
            {"runtime_manifest_source", manifest.string()},
            {"runtime_manifest_sha256",
             gpr::sha256File((frozen / "runtime.sha256").string())},
            {"runtime_files", runtime},
            {"records", accepted},
            {"coordinate_units", "bohr"},
            {"energy_units", "hartree"},
            {"gradient_units", "hartree/bohr"},
            {"hessian_units", "hartree/bohr^2"},
            {"closed_energy_gradient_records", pending.size()},
            {"closed_analytic_hessian_records", hessians},
            {"failed_records_excluded", failed},
            {"identity",
             "exact Cartesian coordinates and canonical native input"},
            {"fresh_native_calls", 0}};
        writeJson(frozen / "manifest.json", importRecord_);
        importedRecords_ = pending.size();
        importedHessians_ = hessians;
        cache_ = std::move(pending);
    }

    NativeValue compute(const V& x, bool curvature, bool allowImported = true)
    {
        {
            std::lock_guard lock(mutex_);
            for (auto& entry: cache_)
                if ((allowImported || !entry.imported) &&
                    (!curvature || entry.data.hessian.size()) &&
                    entry.x.size() == x.size() &&
                    (entry.x.array() == x.array()).all()) {
                    ++cacheHits_;
                    if (entry.imported) {
                        ++importedHits_;
                        if (!entry.used) {
                            entry.used = true;
                            ++importedUsed_;
                        }
                        if (curvature && !entry.hessianUsed) {
                            entry.hessianUsed = true;
                            ++importedHessiansUsed_;
                        }
                    }
                    return entry.data;
                }
        }
        const auto request = requests_++;
        const auto path = records_ / ("return-" + number(request) + ".json");
        Json record{{"request", request},
                    {"positions_bohr", vectorJson(x)},
                    {"analytic_hessian_requested", curvature},
                    {"returned", false}};
        try {
            auto computed = oracle_.compute(x, curvature);
            NativeValue result{std::move(computed.first),
                               std::move(computed.second)};
            record["returned"] = true;
            record["energy_Ha"] = result.value.energy;
            record["gradient_Ha_Bohr"] = vectorJson(result.value.gradient);
            if (curvature)
                record["physical_hessian_Ha_Bohr2"] =
                    matrixJson(result.hessian);
            writeJson(path, record);
            std::lock_guard lock(mutex_);
            cache_.push_back({x, result});
            return result;
        } catch (const std::exception& error) {
            record["failure"] = error.what();
            writeJson(path, record);
            throw;
        }
    }
    std::vector<NativeValue> batch(const std::vector<V>& points, bool curvature,
                                   bool allowImported = true)
    {
        return batch(points, std::vector<bool>(points.size(), curvature),
                     allowImported);
    }
    // Each flag requests an analytic Hessian at the corresponding geometry;
    // every request returns its energy and gradient through the same pool.
    std::vector<NativeValue> batch(const std::vector<V>& points,
                                   const std::vector<bool>& curvature,
                                   bool allowImported = true)
    {
        if (points.size() != curvature.size())
            throw std::invalid_argument(
                "Native batch derivative requests and coordinates differ in "
                "count");
        std::vector<NativeValue> result(points.size());
        std::vector<std::exception_ptr> failures(points.size());
        std::atomic<std::size_t> next{};
        std::vector<std::jthread> threads;
        for (std::size_t worker = 0; worker < std::min(workers_, points.size());
             ++worker)
            threads.emplace_back([&] {
                while (true) {
                    const auto index = next++;
                    if (index >= points.size()) break;
                    try {
                        result[index] = compute(points[index], curvature[index],
                                                allowImported);
                    } catch (...) {
                        failures[index] = std::current_exception();
                    }
                }
            });
        threads.clear();
        for (const auto& failure: failures)
            if (failure) std::rethrow_exception(failure);
        return result;
    }
    std::size_t calls() const
    {
        return oracle_.calls();
    }
    std::size_t hessianCalls() const
    {
        return oracle_.hessianCalls();
    }
    std::size_t cacheHits() const
    {
        return cacheHits_.load();
    }
    Json accounting()
    {
        std::lock_guard lock(mutex_);
        return {
            {"total_native_calls", calls()},
            {"total_analytic_hessian_calls", hessianCalls()},
            {"exact_geometry_cache_hits", cacheHits()},
            {"imported_energy_gradient_records", importedRecords_},
            {"imported_analytic_hessian_records", importedHessians_},
            {"imported_exact_geometry_cache_hits", importedHits_.load()},
            {"distinct_imported_records_used", importedUsed_},
            {"distinct_imported_hessian_records_used", importedHessiansUsed_},
            {"native_calls_including_all_imported_records",
             calls() + importedRecords_},
            {"analytic_hessian_calls_including_all_imported_records",
             hessianCalls() + importedHessians_},
            {"native_calls_including_used_imported_records",
             calls() + importedUsed_},
            {"analytic_hessian_calls_including_used_imported_records",
             hessianCalls() + importedHessiansUsed_}};
    }
};
}  // namespace gpr::quantum::bench
