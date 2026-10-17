// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "UnifiedConfigMessage.h"

#ifdef USE_CAPNP
#include <capnp/serialize.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#include "TomlConfigLoader.h"

namespace gpr::io {

bool isTomlConfigPath(const std::string& path)
{
    constexpr std::string_view extension = ".toml";
    if (path.size() < extension.size()) return false;
    std::string tail = path.substr(path.size() - extension.size());
    std::transform(tail.begin(), tail.end(), tail.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return tail == extension;
}

struct UnifiedConfigMessage::BinaryStorage {
    int fd = -1;
    void* mapped = nullptr;
    std::size_t size = 0;
    std::unique_ptr<capnp::FlatArrayMessageReader> message;

    ~BinaryStorage()
    {
        message.reset();
        if (mapped != nullptr) munmap(mapped, size);
        if (fd >= 0) close(fd);
    }
};

UnifiedConfigMessage::UnifiedConfigMessage(const std::string& path)
{
    if (isTomlConfigPath(path)) {
        toml_message_ = std::make_unique<capnp::MallocMessageBuilder>();
        loadInputParametersFromToml(path, *toml_message_);
        return;
    }

    // The member owns each resource as it is acquired, including when
    // parsing throws before this object's constructor returns.
    binary_ = std::make_unique<BinaryStorage>();
    auto& storage = *binary_;
    storage.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (storage.fd < 0) {
        throw std::runtime_error("Could not open configuration: " + path);
    }
    struct stat file_stats;
    if (fstat(storage.fd, &file_stats) < 0) {
        throw std::runtime_error("Could not stat configuration: " + path);
    }
    if (file_stats.st_size <= 0 ||
        static_cast<std::uintmax_t>(file_stats.st_size) >
            std::numeric_limits<std::size_t>::max() ||
        file_stats.st_size % sizeof(capnp::word) != 0) {
        throw std::runtime_error(
            "Configuration must contain complete Cap'n Proto words: " + path);
    }
    storage.size = static_cast<std::size_t>(file_stats.st_size);
    void* mapped =
        mmap(nullptr, storage.size, PROT_READ, MAP_PRIVATE, storage.fd, 0);
    if (mapped == MAP_FAILED) {
        throw std::runtime_error("Could not map configuration: " + path);
    }
    storage.mapped = mapped;
    const auto words = kj::ArrayPtr<const capnp::word>(
        static_cast<const capnp::word*>(storage.mapped),
        storage.size / sizeof(capnp::word));
    storage.message = std::make_unique<capnp::FlatArrayMessageReader>(words);
    const auto version =
        storage.message->getRoot<gpr::schema::InputParameters>()
            .getSchemaVersion();
    if (version > gpr::schema::CURRENT_SCHEMA_VERSION) {
        throw std::runtime_error(
            "Configuration " + path + " uses schema version " +
            std::to_string(version) + "; this build reads up to " +
            std::to_string(gpr::schema::CURRENT_SCHEMA_VERSION));
    }
}

UnifiedConfigMessage::~UnifiedConfigMessage() = default;

gpr::schema::InputParameters::Reader UnifiedConfigMessage::reader() const
{
    if (toml_message_) {
        return toml_message_->getRoot<gpr::schema::InputParameters>()
            .asReader();
    }
    return binary_->message->getRoot<gpr::schema::InputParameters>();
}

}  // namespace gpr::io
#endif
