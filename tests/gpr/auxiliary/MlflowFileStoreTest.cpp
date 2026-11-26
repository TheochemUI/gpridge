// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../../../gpr/auxiliary/MlflowFileStore.h"

namespace {

std::string slurp(const std::filesystem::path& file)
{
    std::ifstream in(file);
    std::stringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

/// A one-thread HTTP/1.1 server that records every request and answers
/// the MLflow REST calls with canned bodies.
class CannedTrackingServer {
public:
    CannedTrackingServer()
    {
        fd_ = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = 0;
        if (bind(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) !=
            0)
            throw std::runtime_error("bind failed");
        socklen_t length = sizeof(address);
        getsockname(fd_, reinterpret_cast<sockaddr*>(&address), &length);
        port_ = ntohs(address.sin_port);
        listen(fd_, 8);
        thread_ = std::thread([this] { serve(); });
    }
    ~CannedTrackingServer()
    {
        stop_ = true;
        shutdown(fd_, SHUT_RDWR);
        close(fd_);
        thread_.join();
    }
    [[nodiscard]] int port() const
    {
        return port_;
    }
    [[nodiscard]] std::vector<std::string> requests()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return requests_;
    }

private:
    void serve()
    {
        while (!stop_) {
            const int client = accept(fd_, nullptr, nullptr);
            if (client < 0) break;
            std::string raw;
            char buffer[4096];
            std::size_t expected = std::string::npos;
            for (;;) {
                const ssize_t n = recv(client, buffer, sizeof(buffer), 0);
                if (n <= 0) break;
                raw.append(buffer, static_cast<std::size_t>(n));
                const std::size_t header_end = raw.find("\r\n\r\n");
                if (header_end == std::string::npos) continue;
                if (expected == std::string::npos) {
                    const std::size_t at = raw.find("Content-Length: ");
                    expected =
                        at == std::string::npos
                            ? 0
                            : std::strtoul(raw.c_str() + at + 16, nullptr, 10);
                }
                if (raw.size() - header_end - 4 >= expected) break;
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                requests_.push_back(raw);
            }
            std::string body = "{}";
            if (raw.find("/experiments/create") != std::string::npos)
                body = "{\"error_code\":\"RESOURCE_ALREADY_EXISTS\"}";
            else if (raw.find("/experiments/get-by-name") != std::string::npos)
                body =
                    "{\"experiment\":{\"experiment_id\":\"7\",\"name\":\"x\"}}";
            else if (raw.find("/runs/create") != std::string::npos)
                body =
                    "{\"run\":{\"info\":{\"run_id\":"
                    "\"0123456789abcdef0123456789abcdef\",\"artifact_uri\":"
                    "\"mlflow-artifacts:/7/0123456789abcdef0123456789abcdef/"
                    "artifacts\"}}}";
            const std::string status =
                raw.find("/experiments/create") != std::string::npos
                    ? "400 Bad Request"
                    : "200 OK";
            const std::string response =
                "HTTP/1.1 " + status +
                "\r\nContent-Type: application/json\r\n" +
                "Content-Length: " + std::to_string(body.size()) +
                "\r\nConnection: close\r\n\r\n" + body;
            send(client, response.data(), response.size(), 0);
            close(client);
        }
    }
    int fd_ = -1;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread thread_;
    std::mutex mutex_;
    std::vector<std::string> requests_;
};

}  // namespace

TEST(MlflowFileStore, StreamsTheRunToATrackingServer)
{
    CannedTrackingServer server;
    const std::filesystem::path store =
        std::filesystem::temp_directory_path() /
        ("gpr_mlflow_stream_" + std::to_string(::getpid()));
    std::filesystem::remove_all(store);
    gpr::track::MlflowRun::Options options;
    options.store = store;
    options.tracking_uri = "http://127.0.0.1:" + std::to_string(server.port());
    options.experiment = "board: stream";
    options.run_name = "cell";
    options.tags = {{"cell", "01"}};
    options.timeout_seconds = 5.0;
    auto run = gpr::track::MlflowRun::start(options);
    ASSERT_NE(run, nullptr);
    EXPECT_TRUE(run->streaming());
    // The server's id names the run locally too.
    EXPECT_EQ(run->runId(), "0123456789abcdef0123456789abcdef");
    EXPECT_TRUE(std::filesystem::exists(run->runDirectory() / "meta.yaml"));
    run->logMetric("band.ci_true_force", 0.5, 1);
    run->logParam("conv_tol", 0.05);
    run->appendRecord("band/outer", gpr::track::JsonRecord().add("outer", 1L));
    run->flush();
    run->finish(gpr::track::MlflowRun::Status::Finished);
    const auto requests = server.requests();
    ASSERT_GE(requests.size(), 6u);
    EXPECT_NE(requests[0].find("POST /api/2.0/mlflow/experiments/create"),
              std::string::npos);
    EXPECT_NE(requests[1].find("GET /api/2.0/mlflow/experiments/get-by-name?"
                               "experiment_name=board%3A%20stream"),
              std::string::npos);
    EXPECT_NE(requests[2].find("POST /api/2.0/mlflow/runs/create"),
              std::string::npos);
    EXPECT_NE(requests[2].find("\"experiment_id\":\"7\""), std::string::npos);
    EXPECT_NE(requests[2].find("\"key\":\"cell\",\"value\":\"01\""),
              std::string::npos);
    bool saw_metric = false, saw_param = false, saw_artifact = false,
         saw_update = false;
    for (const auto& request: requests) {
        if (request.find("/runs/log-batch") != std::string::npos) {
            if (request.find("\"key\":\"band.ci_true_force\",\"value\":0.5,") !=
                    std::string::npos &&
                request.find("\"step\":1") != std::string::npos)
                saw_metric = true;
            if (request.find("\"key\":\"conv_tol\",\"value\":\"0.05\"") !=
                std::string::npos)
                saw_param = true;
        }
        if (request.find("PUT /api/2.0/mlflow-artifacts/artifacts/7/"
                         "0123456789abcdef0123456789abcdef/artifacts/"
                         "band/outer.jsonl") != std::string::npos &&
            request.find("{\"outer\":1}") != std::string::npos)
            saw_artifact = true;
        if (request.find("/runs/update") != std::string::npos &&
            request.find("\"status\":\"FINISHED\"") != std::string::npos)
            saw_update = true;
    }
    EXPECT_TRUE(saw_metric);
    EXPECT_TRUE(saw_param);
    EXPECT_TRUE(saw_artifact);
    EXPECT_TRUE(saw_update);
    std::filesystem::remove_all(store);
}

TEST(MlflowFileStore, AnUnreachableServerLeavesTheLocalStoreRunning)
{
    const std::filesystem::path store =
        std::filesystem::temp_directory_path() /
        ("gpr_mlflow_offline_" + std::to_string(::getpid()));
    std::filesystem::remove_all(store);
    gpr::track::MlflowRun::Options options;
    options.store = store;
    options.tracking_uri = "http://127.0.0.1:1";  // nothing listens there
    options.experiment = "offline";
    options.run_name = "cell";
    options.timeout_seconds = 1.0;
    auto run = gpr::track::MlflowRun::start(options);
    ASSERT_NE(run, nullptr);
    EXPECT_FALSE(run->streaming());
    run->logMetric("band.ci_true_force", 0.5, 1);
    EXPECT_TRUE(std::filesystem::exists(run->runDirectory() / "metrics" /
                                        "band.ci_true_force"));
    run->finish(gpr::track::MlflowRun::Status::Finished);
    std::filesystem::remove_all(store);
}

TEST(MlflowFileStore, WritesTheTrackingLayoutForARun)
{
    const std::filesystem::path store =
        std::filesystem::temp_directory_path() /
        ("gpr_mlflow_store_" + std::to_string(::getpid()));
    std::filesystem::remove_all(store);
    gpr::track::MlflowRun::Options options;
    options.store = store;
    options.experiment = "board: test";
    options.run_name = "01_cell band";
    options.tags = {{"cell", "01_cell"}, {"stage", "band"}};
    auto run = gpr::track::MlflowRun::start(options);
    ASSERT_NE(run, nullptr);
    const auto dir = run->runDirectory();
    ASSERT_TRUE(std::filesystem::exists(dir / "meta.yaml"));
    ASSERT_TRUE(std::filesystem::exists(dir.parent_path() / "meta.yaml"));
    EXPECT_NE(
        slurp(dir.parent_path() / "meta.yaml").find("name: 'board: test'"),
        std::string::npos);
    EXPECT_EQ(run->runId().size(), 32u);
    run->logParam("conv_tol", 0.0514221);
    run->logParam("engine", "rg-lbfgs");
    run->logMetric("band.ci_true_fmax", 0.25, 3);
    run->logMetric("band.ci_true_fmax", 0.05, 4);
    run->logMetric("band.skip", std::numeric_limits<double>::quiet_NaN(), 5);
    run->setTag("stage", "band");
    Eigen::VectorXd theta(2);
    theta << -1.5, 0.25;
    gpr::track::JsonRecord record;
    record.add("outer", 3)
        .add("force", 0.25)
        .add("theta", theta)
        .add("arm", "current_ci")
        .add("accepted", true);
    run->appendRecord("band/acquisitions", record);
    run->appendRecord("band/acquisitions",
                      gpr::track::JsonRecord().add("outer", 4L));
    EXPECT_EQ(slurp(dir / "params" / "conv_tol"), "0.0514221");
    EXPECT_EQ(slurp(dir / "params" / "engine"), "rg-lbfgs");
    EXPECT_EQ(slurp(dir / "tags" / "cell"), "01_cell");
    EXPECT_EQ(slurp(dir / "tags" / "mlflow.runName"), "01_cell band");
    const std::string metric = slurp(dir / "metrics" / "band.ci_true_fmax");
    EXPECT_NE(metric.find(" 0.25 3\n"), std::string::npos);
    EXPECT_NE(metric.find(" 0.05 4\n"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(dir / "metrics" / "band.skip"));
    const std::string lines =
        slurp(dir / "artifacts" / "band/acquisitions.jsonl");
    EXPECT_EQ(lines,
              "{\"outer\":3,\"force\":0.25,\"theta\":[-1.5,0.25],"
              "\"arm\":\"current_ci\",\"accepted\":true}\n{\"outer\":4}\n");
    EXPECT_NE(slurp(dir / "meta.yaml").find("status: 1"), std::string::npos);
    run->finish(gpr::track::MlflowRun::Status::Finished);
    const std::string meta = slurp(dir / "meta.yaml");
    EXPECT_NE(meta.find("status: 3"), std::string::npos);
    EXPECT_EQ(meta.find("end_time: null"), std::string::npos);
    EXPECT_NE(run->identityJson().find("\"run_id\":\"" + run->runId() + "\""),
              std::string::npos);
    // A second run of the same experiment shares the experiment record.
    auto second = gpr::track::MlflowRun::start(options);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second->experimentId(), run->experimentId());
    EXPECT_NE(second->runId(), run->runId());
    second->finish(gpr::track::MlflowRun::Status::Failed);
    EXPECT_NE(slurp(second->runDirectory() / "meta.yaml").find("status: 4"),
              std::string::npos);
    EXPECT_EQ(gpr::track::activeRun(), nullptr);
    gpr::track::setActiveRun(run.get());
    EXPECT_EQ(gpr::track::activeRun(), run.get());
    run.reset();
    EXPECT_EQ(gpr::track::activeRun(), nullptr);
    std::filesystem::remove_all(store);
}

// The experiment id is FNV-1a 64 of the name modulo 10^15, the rule the
// campaign runner shares: "a" hashes to 0xaf63dc4c8601ec8c.
TEST(MlflowFileStore, ExperimentIdIsTheSharedHashOfTheName)
{
    const std::filesystem::path store =
        std::filesystem::temp_directory_path() /
        ("gpr_mlflow_hash_" + std::to_string(::getpid()));
    std::filesystem::remove_all(store);
    gpr::track::MlflowRun::Options options;
    options.store = store;
    options.experiment = "a";
    auto run = gpr::track::MlflowRun::start(options);
    ASSERT_NE(run, nullptr);
    EXPECT_EQ(run->experimentId(),
              std::to_string(0xaf63dc4c8601ec8cULL % 1000000000000000ULL));
    run->finish(gpr::track::MlflowRun::Status::Finished);
    std::filesystem::remove_all(store);
}

TEST(MlflowFileStore, EmptyStoreMeansNoRunAndKeysAreSanitized)
{
    gpr::track::MlflowRun::Options options;
    EXPECT_EQ(gpr::track::MlflowRun::start(options), nullptr);
    EXPECT_EQ(gpr::track::sanitizeKey("band:ci_true_Fmax(eV/A)"),
              "band_ci_true_Fmax_eV/A_");
}
