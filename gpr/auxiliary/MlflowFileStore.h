// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_AUXILIARY_MLFLOW_FILE_STORE_H_
#define GPR_AUXILIARY_MLFLOW_FILE_STORE_H_

#include <Eigen/Dense>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace gpr {
namespace track {

/// A JSON object assembled field by field; one line of a record stream.
class JsonRecord {
public:
    JsonRecord& add(std::string_view key, double value);
    JsonRecord& add(std::string_view key, long value);
    JsonRecord& add(std::string_view key, int value)
    {
        return add(key, static_cast<long>(value));
    }
    JsonRecord& add(std::string_view key, bool value);
    JsonRecord& add(std::string_view key, std::string_view value);
    JsonRecord& add(std::string_view key, const char* value)
    {
        return add(key, std::string_view(value));
    }
    JsonRecord& add(std::string_view key, const Eigen::VectorXd& value);
    JsonRecord& add(std::string_view key, const Eigen::MatrixXd& value);
    /// A nested object, already rendered.
    JsonRecord& addRaw(std::string_view key, std::string_view json);
    [[nodiscard]] std::string str() const;

private:
    void separator(std::string_view key);
    std::ostringstream out_;
    bool first_ = true;
};

/// A plain HTTP/1.1 client over a POSIX socket for the MLflow REST API
/// (`http://host:port[/prefix]`). No TLS: a tracking server on a login
/// node or a tunnel is reached in the clear, which is how `mlflow server`
/// listens by default.
class MlflowRestClient {
public:
    struct Response {
        int status = 0;
        std::string body;
    };
    /// Throws std::invalid_argument on a URI that is not plain http.
    MlflowRestClient(std::string_view tracking_uri, double timeout_seconds);
    [[nodiscard]] Response post(const std::string& path,
                                const std::string& json) const;
    [[nodiscard]] Response put(const std::string& path, const std::string& body,
                               const std::string& content_type) const;
    [[nodiscard]] Response get(const std::string& path) const;
    [[nodiscard]] const std::string& host() const noexcept
    {
        return host_;
    }
    [[nodiscard]] int port() const noexcept
    {
        return port_;
    }
    [[nodiscard]] const std::string& prefix() const noexcept
    {
        return prefix_;
    }

private:
    Response request(const std::string& method, const std::string& path,
                     const std::string& body,
                     const std::string& content_type) const;
    std::string host_;
    int port_ = 80;
    std::string prefix_;
    double timeout_seconds_ = 0.0;
};

/// One MLflow run. It is written directly in the tracking file-store
/// layout under a store directory (mlruns/EXPERIMENT_ID/RUN_ID/{meta.yaml,
/// params,metrics,tags,artifacts}, readable by `mlflow ui
/// --backend-store-uri file://<store>`), and streamed to a running
/// tracking server when a tracking URI is given: the run is created there
/// with the same id, metrics/params/tags go out in log-batch requests on
/// flush(), and the record streams are uploaded as artifacts at finish()
/// when the server proxies artifacts. Metrics carry a step; records are
/// JSON lines appended to a named stream under artifacts/, for the
/// vectors a post-mortem of the surrogate needs.
class MlflowRun {
public:
    struct Options {
        std::filesystem::path store;  ///< local file store (mlruns)
        std::string tracking_uri;     ///< http://host:port of `mlflow server`
        std::string experiment;
        std::string run_name;
        std::map<std::string, std::string> tags;
        double timeout_seconds = 10.0;  ///< per REST request
    };
    enum class Status { Running = 1, Finished = 3, Failed = 4, Killed = 5 };

    /// Nullptr when neither a store nor a tracking URI is given. Throws on
    /// an unwritable store; a server that cannot be reached disables
    /// streaming with a warning and the local store continues.
    static std::unique_ptr<MlflowRun> start(const Options& options);
    ~MlflowRun();
    MlflowRun(const MlflowRun&) = delete;
    MlflowRun& operator=(const MlflowRun&) = delete;

    void logParam(std::string_view key, std::string_view value);
    void logParam(std::string_view key, double value);
    void logParam(std::string_view key, long value);
    void logMetric(std::string_view key, double value, long step = 0);
    void setTag(std::string_view key, std::string_view value);
    /// Copy a file into artifacts/ (optionally under a relative name).
    void logArtifact(const std::filesystem::path& file,
                     const std::string& name = "");
    /// Append one JSON line to artifacts/STREAM_NAME.jsonl.
    void appendRecord(std::string_view stream, const JsonRecord& record);
    /// Send buffered metrics, params and tags to the tracking server.
    void flush();
    void finish(Status status);

    [[nodiscard]] const std::string& runId() const noexcept
    {
        return run_id_;
    }
    [[nodiscard]] const std::string& experimentId() const noexcept
    {
        return experiment_id_;
    }
    [[nodiscard]] const std::filesystem::path& runDirectory() const noexcept
    {
        return run_dir_;
    }
    [[nodiscard]] bool streaming() const noexcept
    {
        return rest_ != nullptr;
    }
    /// The run's identity as JSON, for a caller that attaches later
    /// (the validation stage of a campaign runner).
    [[nodiscard]] std::string identityJson() const;

private:
    struct PendingMetric {
        std::string key;
        double value;
        long timestamp;
        long step;
    };
    MlflowRun() = default;
    void writeMeta(Status status, long end_time_ms) const;
    void connectRemote(const Options& options);
    void disableStreaming(const std::string& why);
    void uploadRecordStreams();
    void appendLocal(const std::filesystem::path& file,
                     const std::string& text);
    void flushIfRoom(std::size_t add_metrics, std::size_t add_params,
                     std::size_t add_tags);
    std::filesystem::path store_;
    std::filesystem::path run_dir_;
    std::string experiment_id_;
    std::string remote_experiment_id_;
    std::string run_id_;
    std::string run_name_;
    std::string tracking_uri_;
    std::string remote_artifact_uri_;
    long start_time_ms_ = 0;
    bool finished_ = false;
    std::unique_ptr<MlflowRestClient> rest_;
    std::vector<PendingMetric> pending_metrics_;
    std::vector<std::pair<std::string, std::string>> pending_params_;
    std::vector<std::pair<std::string, std::string>> pending_tags_;
    std::vector<std::string> record_streams_;
    // One writer owns each append stream for the lifetime of the run.
    std::map<std::filesystem::path, std::ofstream> append_streams_;
};

/// The process-wide run the search components log to; nullptr when
/// tracking is off.
void setActiveRun(MlflowRun* run) noexcept;
[[nodiscard]] MlflowRun* activeRun() noexcept;

/// MLflow key alphabet: alphanumerics, underscore, dash, dot, space, slash.
[[nodiscard]] std::string sanitizeKey(std::string_view key);

/// Extract a string field from a flat JSON response (`"key":"value"`);
/// empty when absent.
[[nodiscard]] std::string jsonStringField(std::string_view json,
                                          std::string_view key);

}  // namespace track
}  // namespace gpr

#endif  // GPR_AUXILIARY_MLFLOW_FILE_STORE_H_
