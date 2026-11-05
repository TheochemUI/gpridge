// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <capnp/message.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <string>
#include <system_error>
#include <vector>

#include "managers/io/TomlConfigLoader.h"
#include "managers/io/UnifiedConfigMessage.h"

#if defined(GPR_FUZZ_TOML) == defined(GPR_FUZZ_BINARY)
#error "define exactly one of GPR_FUZZ_TOML and GPR_FUZZ_BINARY"
#endif

namespace {

// The parsers under test take a file path, so each input goes through a file.
class TemporaryInput {
public:
    TemporaryInput(const uint8_t* data, std::size_t size, const char* suffix)
    {
        const std::filesystem::path base =
            std::filesystem::temp_directory_path() /
            (std::string("gpridge-config-fuzz-XXXXXX") + suffix);
        const std::string pattern = base.string();
        std::vector<char> writable(pattern.begin(), pattern.end());
        writable.push_back('\0');
        const auto suffix_length = static_cast<int>(std::string(suffix).size());
        const int fd = mkstemps(writable.data(), suffix_length);
        if (fd < 0) return;
        path_ = writable.data();
        std::size_t written = 0;
        while (written < size) {
            const ssize_t count = write(fd, data + written, size - written);
            if (count <= 0) break;
            written += static_cast<std::size_t>(count);
        }
        close(fd);
        complete_ = written == size;
    }

    ~TemporaryInput()
    {
        if (path_.empty()) return;
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }

    TemporaryInput(const TemporaryInput&) = delete;
    TemporaryInput& operator=(const TemporaryInput&) = delete;

    [[nodiscard]] bool complete() const noexcept
    {
        return complete_;
    }
    [[nodiscard]] const std::string& path() const noexcept
    {
        return path_;
    }

private:
    std::string path_;
    bool complete_ = false;
};

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size)
{
#ifdef GPR_FUZZ_TOML
    TemporaryInput input(data, size, ".toml");
#else
    TemporaryInput input(data, size, ".bin");
#endif
    if (!input.complete()) return 0;
    try {
#ifdef GPR_FUZZ_TOML
        capnp::MallocMessageBuilder message;
        gpr::io::loadInputParametersFromToml(input.path(), message);
#else
        gpr::io::UnifiedConfigMessage message(input.path());
        capnp::MallocMessageBuilder copy;
        copy.setRoot(message.reader());
#endif
    } catch (const std::bad_alloc&) {
        // An allocation failure is not a rejection of the input, so the
        // exception leaves this function and libFuzzer reports a crash.
        throw;
    } catch (...) {
        // Rejecting invalid input is the expected outcome. The sanitizers
        // report an error where it happens, and libFuzzer checks for leaks
        // after each input, so this handler hides neither.
    }
    return 0;
}
