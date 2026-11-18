// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <fcntl.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <new>
#include <string>
#include <system_error>
#include <vector>

#include "managers/io/ReadConLoader.h"

namespace {

class TemporaryInput {
public:
    TemporaryInput(const std::uint8_t* data, std::size_t size,
                   const char* suffix)
    {
        const std::filesystem::path base =
            std::filesystem::temp_directory_path() /
            (std::string("gpridge-structure-fuzz-XXXXXX") + suffix);
        const std::string pattern = base.string();
        std::vector<char> writable(pattern.begin(), pattern.end());
        writable.push_back('\0');
        const int suffix_length = static_cast<int>(std::string(suffix).size());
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

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data,
                                      std::size_t size)
{
#ifdef USE_READCON
    TemporaryInput input(data, size, ".con");
    if (!input.complete()) return 0;

    readcon::RKRConFrame* frame =
        readcon::rkr_read_first_frame(input.path().c_str());
    if (frame == nullptr) return 0;
    readcon::CFrame* parsed = readcon::rkr_frame_to_c_frame(frame);
    if (parsed == nullptr) {
        readcon::free_rkr_frame(frame);
        return 0;
    }

    try {
        gpr::AtomsConfiguration atoms;
        gpr::Coord R_init;
        gpr::InputParameters parameters;
        std::vector<int> reactive_atoms;
        gpr::io::loadAtomsConfigurationFromFrame(
            *parsed, atoms, R_init, parameters, nullptr, &reactive_atoms);
    } catch (const std::bad_alloc&) {
        readcon::free_c_frame(parsed);
        readcon::free_rkr_frame(frame);
        throw;
    } catch (...) {
        // A parser rejection is expected for malformed structures.
    }
    readcon::free_c_frame(parsed);
    readcon::free_rkr_frame(frame);
#else
    (void)data;
    (void)size;
#endif
    return 0;
}
