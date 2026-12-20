// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "MlflowFileStore.h"

#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace gpr {
namespace track {

namespace {

MlflowRun* g_active_run = nullptr;

long nowMilliseconds()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string jsonEscape(std::string_view text)
{
    std::string out;
    out.reserve(text.size() + 2);
    for (const char c: text) {
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                                  static_cast<unsigned>(c));
                    out += buffer;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

/// The shortest decimal that round-trips the double (0.05 stays "0.05").
std::string shortestDecimal(double value)
{
    char buffer[32];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    return std::string(buffer, result.ptr);
}

std::string jsonNumber(double value)
{
    if (!std::isfinite(value)) return "null";
    return shortestDecimal(value);
}

/// A YAML scalar in single quotes.
std::string yamlQuoted(std::string_view text)
{
    std::string out = "'";
    for (const char c: text) {
        if (c == '\'')
            out += "''";
        else
            out += c;
    }
    out += "'";
    return out;
}

/// A deterministic experiment id from the name: every task of a board
/// derives the same id and writes the same experiment record, so no
/// registry is needed to agree on it.
std::string experimentIdFor(std::string_view name)
{
    // FNV-1a, 64-bit offset basis and prime.
    unsigned long long hash = 14695981039346656037ULL;
    for (const unsigned char c: name) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }
    return std::to_string(hash % 1000000000000000ULL);
}

std::string newRunId()
{
    std::random_device device;
    auto word = [&device]() {
        const unsigned long long hi =
            static_cast<unsigned long long>(device()) & 0xffffffffULL;
        const unsigned long long lo =
            static_cast<unsigned long long>(device()) & 0xffffffffULL;
        return (hi << 32) | lo;
    };
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << word()
        << std::setw(16) << word();
    return out.str();
}

std::string fileUri(const std::filesystem::path& path)
{
    return "file://" + std::filesystem::absolute(path).string();
}

void writeText(const std::filesystem::path& file, const std::string& text)
{
    static std::atomic<unsigned> sequence{0};
    const std::filesystem::path tmp =
        file.parent_path() /
        (file.filename().string() + "." + std::to_string(::getpid()) + "." +
         std::to_string(sequence.fetch_add(1)) + ".tmp");
    std::error_code ignored;
    try {
        {
            std::ofstream out(tmp, std::ios::trunc);
            if (!out) throw std::runtime_error("cannot write " + file.string());
            out << text;
            out.flush();
            if (!out) throw std::runtime_error("cannot write " + file.string());
        }
        std::filesystem::rename(tmp, file);
    } catch (...) {
        std::filesystem::remove(tmp, ignored);
        throw std::runtime_error("cannot write " + file.string());
    }
}

bool containedIn(const std::filesystem::path& root,
                 const std::filesystem::path& candidate)
{
    const std::filesystem::path base = root.lexically_normal();
    const std::filesystem::path path = candidate.lexically_normal();
    auto path_it = path.begin();
    for (auto base_it = base.begin(); base_it != base.end(); ++base_it) {
        if (base_it->empty() || *base_it == ".") continue;
        if (path_it == path.end() || *path_it != *base_it) return false;
        ++path_it;
    }
    return true;
}

std::filesystem::path keyPath(const std::filesystem::path& dir,
                              std::string_view key)
{
    const std::filesystem::path relative(sanitizeKey(key));
    if (relative.empty() || relative.is_absolute() ||
        relative.has_root_name() || relative.has_root_directory())
        throw std::invalid_argument("key escapes the run directory");
    const std::filesystem::path file = dir / relative;
    const std::filesystem::path name = file.filename();
    if (!containedIn(dir, file) || name.empty() || name == "." || name == "..")
        throw std::invalid_argument("key escapes the run directory");
    return file;
}

std::string urlEncode(std::string_view text)
{
    std::string encoded;
    encoded.reserve(text.size());
    for (const unsigned char c: text) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' ||
            c == '/') {
            encoded += static_cast<char>(c);
        } else {
            char buffer[4];
            std::snprintf(buffer, sizeof(buffer), "%%%02X", c);
            encoded += buffer;
        }
    }
    return encoded;
}

bool acceptableRunId(std::string_view id)
{
    if (id.size() != 32) return false;
    if (!std::isalnum(static_cast<unsigned char>(id.front()))) return false;
    for (const unsigned char c: id) {
        if (!(std::isalnum(c) || c == '_' || c == '-')) return false;
    }
    return true;
}

}  // namespace

std::string sanitizeKey(std::string_view key)
{
    std::string out;
    out.reserve(key.size());
    std::string component;
    auto flush = [&]() {
        if (component.empty())
            component = "_";
        else if (component == "." || component == "..")
            component = "_" + component + "_";
        if (!out.empty()) out.push_back('/');
        out += component;
        component.clear();
    };
    for (const unsigned char uc: key) {
        const char c = static_cast<char>(uc);
        if (c == '/') {
            flush();
            continue;
        }
        const bool ok =
            std::isalnum(uc) || c == '_' || c == '-' || c == '.' || c == ' ';
        component.push_back(ok ? c : '_');
    }
    flush();
    return out;
}

std::string jsonStringField(std::string_view json, std::string_view key)
{
    const std::string needle = "\"" + std::string(key) + "\"";
    std::size_t at = json.find(needle);
    while (at != std::string_view::npos) {
        std::size_t p = at + needle.size();
        while (p < json.size() &&
               std::isspace(static_cast<unsigned char>(json[p])))
            ++p;
        if (p < json.size() && json[p] == ':') {
            ++p;
            while (p < json.size() &&
                   std::isspace(static_cast<unsigned char>(json[p])))
                ++p;
            if (p < json.size() && json[p] == '"') {
                std::string out;
                for (++p; p < json.size() && json[p] != '"'; ++p) {
                    if (json[p] == '\\' && p + 1 < json.size()) ++p;
                    out += json[p];
                }
                return out;
            }
            return "";
        }
        at = json.find(needle, at + 1);
    }
    return "";
}

MlflowRestClient::MlflowRestClient(std::string_view tracking_uri,
                                   double timeout_seconds)
    : timeout_seconds_(timeout_seconds)
{
    const std::string_view scheme = "http://";
    if (tracking_uri.substr(0, scheme.size()) != scheme)
        throw std::invalid_argument(
            "mlflow tracking uri must be plain http://host:port: " +
            std::string(tracking_uri));
    std::string_view rest = tracking_uri.substr(scheme.size());
    const std::size_t slash = rest.find('/');
    std::string_view authority = rest.substr(0, slash);
    if (slash != std::string_view::npos) {
        prefix_ = std::string(rest.substr(slash));
        while (!prefix_.empty() && prefix_.back() == '/')
            prefix_.pop_back();
    }
    auto parse_port = [](std::string_view text, int& port) {
        if (text.empty()) return false;
        int value = 0;
        for (const unsigned char c: text) {
            if (c < '0' || c > '9') return false;
            value = value * 10 + (c - '0');
            if (value > 65535) return false;
        }
        if (value <= 0) return false;
        port = value;
        return true;
    };
    if (!authority.empty() && authority.front() == '[') {
        const std::size_t end = authority.find(']');
        if (end == std::string_view::npos)
            throw std::invalid_argument(
                "mlflow tracking uri has no host:port: " +
                std::string(tracking_uri));
        host_ = std::string(authority.substr(1, end - 1));
        if (end + 1 < authority.size()) {
            if (authority[end + 1] != ':' ||
                !parse_port(authority.substr(end + 2), port_))
                throw std::invalid_argument(
                    "mlflow tracking uri has no host:port: " +
                    std::string(tracking_uri));
        }
    } else {
        const std::size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos) {
            host_ = std::string(authority.substr(0, colon));
            if (!parse_port(authority.substr(colon + 1), port_))
                throw std::invalid_argument(
                    "mlflow tracking uri has no host:port: " +
                    std::string(tracking_uri));
        } else {
            host_ = std::string(authority);
        }
    }
    const auto illegal = [](std::string_view text) {
        for (const unsigned char c: text)
            if (c <= 0x20 || c == 0x7f) return true;
        return false;
    };
    if (host_.empty() || port_ <= 0 || port_ > 65535 || illegal(host_) ||
        illegal(prefix_))
        throw std::invalid_argument("mlflow tracking uri has no host:port: " +
                                    std::string(tracking_uri));
}

MlflowRestClient::Response MlflowRestClient::post(const std::string& path,
                                                  const std::string& json) const
{
    return request("POST", path, json, "application/json");
}

MlflowRestClient::Response MlflowRestClient::put(
    const std::string& path, const std::string& body,
    const std::string& content_type) const
{
    return request("PUT", path, body, content_type);
}

MlflowRestClient::Response MlflowRestClient::get(const std::string& path) const
{
    return request("GET", path, "", "");
}

MlflowRestClient::Response MlflowRestClient::request(
    const std::string& method, const std::string& path, const std::string& body,
    const std::string& content_type) const
{
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* info = nullptr;
    const std::string port = std::to_string(port_);
    if (getaddrinfo(host_.c_str(), port.c_str(), &hints, &info) != 0 ||
        info == nullptr)
        throw std::runtime_error("cannot resolve " + host_);
    int fd = -1;
    for (addrinfo* a = info; a != nullptr; a = a->ai_next) {
        fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        timeval tv{};
        tv.tv_sec = static_cast<long>(timeout_seconds_);
        tv.tv_usec = static_cast<long>((timeout_seconds_ - tv.tv_sec) * 1e6);
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, a->ai_addr, a->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(info);
    if (fd < 0)
        throw std::runtime_error("cannot connect to " + host_ + ":" + port);
    std::ostringstream req;
    req << method << ' ' << prefix_ << path << " HTTP/1.1\r\nHost: " << host_
        << ':' << port
        << "\r\nConnection: close\r\nAccept: application/json\r\n";
    if (!content_type.empty())
        req << "Content-Type: " << content_type << "\r\n";
    req << "Content-Length: " << body.size() << "\r\n\r\n" << body;
    const std::string wire = req.str();
    std::size_t sent = 0;
    while (sent < wire.size()) {
        const ssize_t n = send(fd, wire.data() + sent, wire.size() - sent, 0);
        if (n <= 0) {
            close(fd);
            throw std::runtime_error("send failed to " + host_);
        }
        sent += static_cast<std::size_t>(n);
    }
    std::string raw;
    char buffer[4096];
    for (;;) {
        const ssize_t n = recv(fd, buffer, sizeof(buffer), 0);
        if (n < 0) {
            close(fd);
            throw std::runtime_error("receive timed out from " + host_);
        }
        if (n == 0) break;
        raw.append(buffer, static_cast<std::size_t>(n));
    }
    close(fd);
    Response response;
    const std::size_t header_end = raw.find("\r\n\r\n");
    if (raw.size() < 12 || raw.compare(0, 5, "HTTP/") != 0 ||
        header_end == std::string::npos)
        throw std::runtime_error("malformed HTTP response from " + host_);
    response.status = std::atoi(raw.c_str() + 9);
    std::string headers = raw.substr(0, header_end);
    for (auto& c: headers)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::string payload = raw.substr(header_end + 4);
    if (headers.find("transfer-encoding: chunked") != std::string::npos) {
        std::string decoded;
        std::size_t p = 0;
        while (p < payload.size()) {
            const std::size_t line_end = payload.find("\r\n", p);
            if (line_end == std::string::npos) break;
            const std::size_t length = std::strtoul(
                payload.substr(p, line_end - p).c_str(), nullptr, 16);
            if (length == 0) break;
            decoded += payload.substr(line_end + 2, length);
            p = line_end + 2 + length + 2;
        }
        payload = decoded;
    }
    response.body = payload;
    return response;
}

void JsonRecord::separator(std::string_view key)
{
    out_ << (first_ ? "{" : ",") << '"' << jsonEscape(key) << "\":";
    first_ = false;
}

JsonRecord& JsonRecord::add(std::string_view key, double value)
{
    separator(key);
    out_ << jsonNumber(value);
    return *this;
}

JsonRecord& JsonRecord::add(std::string_view key, long value)
{
    separator(key);
    out_ << value;
    return *this;
}

JsonRecord& JsonRecord::add(std::string_view key, bool value)
{
    separator(key);
    out_ << (value ? "true" : "false");
    return *this;
}

JsonRecord& JsonRecord::add(std::string_view key, std::string_view value)
{
    separator(key);
    out_ << '"' << jsonEscape(value) << '"';
    return *this;
}

JsonRecord& JsonRecord::add(std::string_view key, const Eigen::VectorXd& value)
{
    separator(key);
    out_ << '[';
    for (Eigen::Index i = 0; i < value.size(); ++i)
        out_ << (i ? "," : "") << jsonNumber(value(i));
    out_ << ']';
    return *this;
}

JsonRecord& JsonRecord::add(std::string_view key, const Eigen::MatrixXd& value)
{
    separator(key);
    out_ << '[';
    for (Eigen::Index r = 0; r < value.rows(); ++r) {
        out_ << (r ? ",[" : "[");
        for (Eigen::Index c = 0; c < value.cols(); ++c)
            out_ << (c ? "," : "") << jsonNumber(value(r, c));
        out_ << ']';
    }
    out_ << ']';
    return *this;
}

JsonRecord& JsonRecord::addRaw(std::string_view key, std::string_view json)
{
    separator(key);
    out_ << json;
    return *this;
}

std::string JsonRecord::str() const
{
    return first_ ? std::string("{}") : out_.str() + "}";
}

std::unique_ptr<MlflowRun> MlflowRun::start(const Options& options)
{
    if (options.store.empty() && options.tracking_uri.empty()) return nullptr;
    std::unique_ptr<MlflowRun> run(new MlflowRun());
    // Streaming without a local store still needs somewhere for the
    // record streams before they are uploaded: a scratch store.
    run->store_ = std::filesystem::absolute(
        options.store.empty()
            ? std::filesystem::temp_directory_path() / "gpr_mlflow_scratch"
            : options.store);
    run->experiment_id_ = experimentIdFor(
        options.experiment.empty() ? "Default" : options.experiment);
    run->run_id_ = newRunId();
    run->run_name_ = options.run_name;
    run->start_time_ms_ = nowMilliseconds();
    run->tracking_uri_ = options.tracking_uri;
    // The server assigns the run id; the local layout then uses the same
    // id, so the two views of one run coincide.
    if (!options.tracking_uri.empty()) run->connectRemote(options);
    const std::filesystem::path experiment_dir =
        run->store_ / run->experiment_id_;
    run->run_dir_ = experiment_dir / run->run_id_;
    std::filesystem::create_directories(run->run_dir_ / "artifacts");
    std::filesystem::create_directories(run->run_dir_ / "metrics");
    std::filesystem::create_directories(run->run_dir_ / "params");
    std::filesystem::create_directories(run->run_dir_ / "tags");
    std::filesystem::create_directories(run->store_ / ".trash");
    if (!std::filesystem::exists(experiment_dir / "meta.yaml")) {
        std::ostringstream meta;
        meta << "artifact_location: " << yamlQuoted(fileUri(experiment_dir))
             << "\ncreation_time: " << run->start_time_ms_
             << "\nexperiment_id: " << yamlQuoted(run->experiment_id_)
             << "\nlast_update_time: " << run->start_time_ms_
             << "\nlifecycle_stage: active\nname: "
             << yamlQuoted(options.experiment.empty() ? "Default"
                                                      : options.experiment)
             << "\n";
        writeText(experiment_dir / "meta.yaml", meta.str());
    }
    run->writeMeta(Status::Running, 0);
    run->setTag("mlflow.runName", options.run_name);
    run->setTag("mlflow.source.type", "LOCAL");
    if (const char* user = std::getenv("USER"))
        run->setTag("mlflow.user", user);
    for (const auto& [key, value]: options.tags)
        run->setTag(key, value);
    run->flush();
    return run;
}

void MlflowRun::connectRemote(const Options& options)
{
    try {
        rest_ = std::make_unique<MlflowRestClient>(options.tracking_uri,
                                                   options.timeout_seconds);
        const std::string name =
            options.experiment.empty() ? "Default" : options.experiment;
        JsonRecord create_experiment;
        create_experiment.add("name", name);
        auto created = rest_->post("/api/2.0/mlflow/experiments/create",
                                   create_experiment.str());
        remote_experiment_id_ = jsonStringField(created.body, "experiment_id");
        if (remote_experiment_id_.empty()) {
            std::string encoded;
            for (const unsigned char c: name) {
                if (std::isalnum(c) || c == '-' || c == '_' || c == '.') {
                    encoded += static_cast<char>(c);
                } else {
                    char buffer[4];
                    std::snprintf(buffer, sizeof(buffer), "%%%02X", c);
                    encoded += buffer;
                }
            }
            auto found = rest_->get(
                "/api/2.0/mlflow/experiments/get-by-name?experiment_name=" +
                encoded);
            remote_experiment_id_ =
                jsonStringField(found.body, "experiment_id");
        }
        if (remote_experiment_id_.empty())
            throw std::runtime_error("server returned no experiment id for " +
                                     name);
        std::ostringstream tags;
        tags << "[{\"key\":\"mlflow.runName\",\"value\":\""
             << jsonEscape(options.run_name) << "\"}";
        for (const auto& [key, value]: options.tags)
            tags << ",{\"key\":\"" << jsonEscape(key) << "\",\"value\":\""
                 << jsonEscape(value) << "\"}";
        tags << ']';
        JsonRecord create_run;
        create_run.add("experiment_id", remote_experiment_id_)
            .add("start_time", start_time_ms_)
            .add("run_name", options.run_name)
            .addRaw("tags", tags.str());
        auto run = rest_->post("/api/2.0/mlflow/runs/create", create_run.str());
        const std::string remote_id = jsonStringField(run.body, "run_id");
        if (run.status / 100 != 2 || !acceptableRunId(remote_id))
            throw std::runtime_error("runs/create failed with status " +
                                     std::to_string(run.status) + ": " +
                                     run.body.substr(0, 200));
        run_id_ = remote_id;
        remote_artifact_uri_ = jsonStringField(run.body, "artifact_uri");
    } catch (const std::exception& error) {
        disableStreaming(error.what());
    }
}

void MlflowRun::disableStreaming(const std::string& why)
{
    std::cerr << "[mlflow] streaming to " << tracking_uri_
              << " disabled: " << why << " (the local store continues)\n";
    rest_.reset();
    pending_metrics_.clear();
    pending_params_.clear();
    pending_tags_.clear();
}

void MlflowRun::flush()
{
    if (!rest_) return;
    if (pending_metrics_.empty() && pending_params_.empty() &&
        pending_tags_.empty())
        return;
    try {
        std::ostringstream body;
        body << "{\"run_id\":\"" << run_id_ << "\",\"metrics\":[";
        for (std::size_t i = 0; i < pending_metrics_.size(); ++i) {
            const auto& m = pending_metrics_[i];
            body << (i ? "," : "") << "{\"key\":\"" << jsonEscape(m.key)
                 << "\",\"value\":" << jsonNumber(m.value)
                 << ",\"timestamp\":" << m.timestamp << ",\"step\":" << m.step
                 << '}';
        }
        body << "],\"params\":[";
        for (std::size_t i = 0; i < pending_params_.size(); ++i)
            body << (i ? "," : "") << "{\"key\":\""
                 << jsonEscape(pending_params_[i].first) << "\",\"value\":\""
                 << jsonEscape(pending_params_[i].second) << "\"}";
        body << "],\"tags\":[";
        for (std::size_t i = 0; i < pending_tags_.size(); ++i)
            body << (i ? "," : "") << "{\"key\":\""
                 << jsonEscape(pending_tags_[i].first) << "\",\"value\":\""
                 << jsonEscape(pending_tags_[i].second) << "\"}";
        body << "]}";
        const auto response =
            rest_->post("/api/2.0/mlflow/runs/log-batch", body.str());
        if (response.status / 100 != 2)
            throw std::runtime_error("runs/log-batch failed with status " +
                                     std::to_string(response.status) + ": " +
                                     response.body.substr(0, 200));
        pending_metrics_.clear();
        pending_params_.clear();
        pending_tags_.clear();
    } catch (const std::exception& error) {
        disableStreaming(error.what());
    }
}

void MlflowRun::uploadRecordStreams()
{
    if (!rest_) return;
    // Only a server that proxies its artifact store accepts uploads over
    // the REST surface (`mlflow server --serve-artifacts`); the run's
    // artifact_uri says so. Otherwise the streams stay in the local store.
    const std::string scheme = "mlflow-artifacts:";
    if (remote_artifact_uri_.compare(0, scheme.size(), scheme) != 0) return;
    std::string base = remote_artifact_uri_.substr(scheme.size());
    while (!base.empty() && base.front() == '/')
        base.erase(base.begin());
    try {
        for (const auto& stream: record_streams_) {
            const std::filesystem::path file =
                run_dir_ / "artifacts" / (stream + ".jsonl");
            std::ifstream in(file, std::ios::binary);
            std::stringstream contents;
            contents << in.rdbuf();
            const auto response = rest_->put(
                "/api/2.0/mlflow-artifacts/artifacts/" + urlEncode(base) + "/" +
                    urlEncode(stream) + ".jsonl",
                contents.str(), "application/octet-stream");
            if (response.status / 100 != 2)
                throw std::runtime_error("artifact upload of " + stream +
                                         " failed with status " +
                                         std::to_string(response.status));
        }
    } catch (const std::exception& error) {
        disableStreaming(error.what());
    }
}

MlflowRun::~MlflowRun()
{
    if (!finished_) {
        try {
            finish(Status::Failed);
        } catch (...) {
        }
    }
    if (g_active_run == this) g_active_run = nullptr;
}

void MlflowRun::writeMeta(Status status, long end_time_ms) const
{
    const char* user = std::getenv("USER");
    std::ostringstream meta;
    meta << "artifact_uri: " << yamlQuoted(fileUri(run_dir_ / "artifacts"))
         << "\nend_time: ";
    if (end_time_ms > 0)
        meta << end_time_ms;
    else
        meta << "null";
    meta
        << "\nentry_point_name: ''\nexperiment_id: "
        << yamlQuoted(experiment_id_)
        << "\nlifecycle_stage: active\nrun_id: " << yamlQuoted(run_id_)
        << "\nrun_name: " << yamlQuoted(run_name_)
        << "\nrun_uuid: " << yamlQuoted(run_id_)
        << "\nsource_name: ''\nsource_type: 4\nsource_version: ''\nstart_time: "
        << start_time_ms_ << "\nstatus: " << static_cast<int>(status)
        << "\ntags: []\nuser_id: " << yamlQuoted(user ? user : "unknown")
        << "\n";
    writeText(run_dir_ / "meta.yaml", meta.str());
}

void MlflowRun::flushIfRoom(std::size_t add_metrics, std::size_t add_params,
                            std::size_t add_tags)
{
    if (!rest_) return;
    const std::size_t metrics = pending_metrics_.size();
    const std::size_t params = pending_params_.size();
    const std::size_t tags = pending_tags_.size();
    if (metrics + params + tags == 0) return;
    if (metrics + add_metrics > 1000 || params + add_params > 100 ||
        tags + add_tags > 100 ||
        metrics + params + tags + add_metrics + add_params + add_tags > 1000)
        flush();
}

void MlflowRun::logParam(std::string_view key, std::string_view value)
{
    const std::string safe = sanitizeKey(key);
    const std::filesystem::path file = keyPath(run_dir_ / "params", safe);
    std::filesystem::create_directories(file.parent_path());
    writeText(file, std::string(value));
    if (rest_) {
        flushIfRoom(0, 1, 0);
        if (rest_) pending_params_.emplace_back(safe, std::string(value));
    }
}

void MlflowRun::logParam(std::string_view key, double value)
{
    logParam(key, jsonNumber(value));
}

void MlflowRun::logParam(std::string_view key, long value)
{
    logParam(key, std::to_string(value));
}

void MlflowRun::appendLocal(const std::filesystem::path& file,
                            const std::string& text)
{
    auto [entry, inserted] = append_streams_.try_emplace(file);
    if (inserted) {
        std::filesystem::create_directories(file.parent_path());
        entry->second.open(file, std::ios::app);
    }
    auto& stream = entry->second;
    stream << text;
    // Readers observe each complete record without reopening its writer.
    stream.flush();
    if (!stream) {
        append_streams_.erase(entry);
        throw std::runtime_error("cannot append " + file.string());
    }
}

void MlflowRun::logMetric(std::string_view key, double value, long step)
{
    if (!std::isfinite(value)) return;
    const std::string safe = sanitizeKey(key);
    const std::filesystem::path file = keyPath(run_dir_ / "metrics", safe);
    std::ostringstream line;
    line << nowMilliseconds() << ' ' << shortestDecimal(value) << ' ' << step
         << '\n';
    appendLocal(file, line.str());
    if (rest_) {
        flushIfRoom(1, 0, 0);
        if (!rest_) return;
        pending_metrics_.push_back({safe, value, nowMilliseconds(), step});
    }
}

void MlflowRun::setTag(std::string_view key, std::string_view value)
{
    const std::string safe = sanitizeKey(key);
    const std::filesystem::path file = keyPath(run_dir_ / "tags", safe);
    std::filesystem::create_directories(file.parent_path());
    writeText(file, std::string(value));
    if (rest_) {
        flushIfRoom(0, 0, 1);
        if (rest_) pending_tags_.emplace_back(safe, std::string(value));
    }
}

void MlflowRun::logArtifact(const std::filesystem::path& file,
                            const std::string& name)
{
    if (!std::filesystem::is_regular_file(file)) return;
    const std::filesystem::path relative =
        name.empty() ? file.filename() : std::filesystem::path(name);
    if (relative.empty() || relative.is_absolute() ||
        relative.has_root_name() || relative.has_root_directory())
        throw std::invalid_argument("artifact name escapes the run directory");
    for (const std::filesystem::path& part: relative) {
        if (part.empty() || part == "." || part == "..")
            throw std::invalid_argument(
                "artifact name escapes the run directory");
    }
    const std::filesystem::path artifacts = run_dir_ / "artifacts";
    const std::filesystem::path target = artifacts / relative;
    if (!containedIn(artifacts, target))
        throw std::invalid_argument("artifact name escapes the run directory");
    std::filesystem::path ancestor = target.parent_path();
    while (!ancestor.empty() &&
           std::filesystem::symlink_status(ancestor).type() ==
               std::filesystem::file_type::not_found)
        ancestor = ancestor.parent_path();
    const std::filesystem::path canon_root =
        std::filesystem::weakly_canonical(artifacts);
    if (ancestor.empty() ||
        !containedIn(canon_root, std::filesystem::weakly_canonical(ancestor)))
        throw std::invalid_argument("artifact name escapes the run directory");
    std::filesystem::create_directories(target.parent_path());
    const std::filesystem::path landed =
        std::filesystem::weakly_canonical(target.parent_path()) /
        target.filename();
    if (!containedIn(canon_root, landed))
        throw std::invalid_argument("artifact name escapes the run directory");
    std::filesystem::copy_file(
        file, target, std::filesystem::copy_options::overwrite_existing);
}

void MlflowRun::appendRecord(std::string_view stream, const JsonRecord& record)
{
    const std::string name = sanitizeKey(stream);
    const std::filesystem::path file =
        keyPath(run_dir_ / "artifacts", name + ".jsonl");
    appendLocal(file, record.str() + "\n");
    if (std::find(record_streams_.begin(), record_streams_.end(), name) ==
        record_streams_.end())
        record_streams_.push_back(name);
}

void MlflowRun::finish(Status status)
{
    if (finished_) return;
    append_streams_.clear();
    const long end_time_ms = nowMilliseconds();
    writeMeta(status, end_time_ms);
    finished_ = true;
    flush();
    uploadRecordStreams();
    if (rest_) {
        try {
            const char* name = status == Status::Finished ? "FINISHED"
                               : status == Status::Failed ? "FAILED"
                               : status == Status::Killed ? "KILLED"
                                                          : "RUNNING";
            JsonRecord update;
            update.add("run_id", run_id_)
                .add("status", name)
                .add("end_time", end_time_ms);
            const auto response =
                rest_->post("/api/2.0/mlflow/runs/update", update.str());
            if (response.status / 100 != 2)
                throw std::runtime_error("runs/update failed with status " +
                                         std::to_string(response.status));
        } catch (const std::exception& error) {
            disableStreaming(error.what());
        }
    }
}

std::string MlflowRun::identityJson() const
{
    JsonRecord record;
    record.add("store", store_.string())
        .add("experiment_id", experiment_id_)
        .add("run_id", run_id_)
        .add("run_name", run_name_)
        .add("run_dir", run_dir_.string())
        .add("tracking_uri", tracking_uri_)
        .add("remote_experiment_id", remote_experiment_id_)
        .add("streaming", rest_ != nullptr);
    return record.str();
}

void setActiveRun(MlflowRun* run) noexcept
{
    g_active_run = run;
}

MlflowRun* activeRun() noexcept
{
    return g_active_run;
}

}  // namespace track
}  // namespace gpr
