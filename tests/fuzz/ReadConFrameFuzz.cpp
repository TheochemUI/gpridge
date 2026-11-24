// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// libFuzzer driver for .con input.
//
// Byte 0 selects the mode:
//   0  synthetic CFrame. Byte 1 selects the shape:
//        0  one declared atom and a null atom pointer
//        1  an atom count whose 3N does not fit in int
//        2  zero atoms
//        3  one or two atoms filled from the remaining bytes
//        4  one atom with out-of-range atomic_number and atom_id
//   1  the remaining bytes are a file for rkr_read_first_frame, and a
//      parsed frame is handed to loadAtomsConfigurationFromFrame.
//
// A rejected frame throws. A parsed frame must load or throw. Neither
// path may crash inside gpridge. A crash inside readcon-core is a bug in
// that library, not something this tree reimplements.

#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#include <string>
#include <system_error>
#include <vector>

#include "managers/io/ReadConLoader.h"
#include "readcon-core.h"

namespace {

class Input {
public:
    Input(const uint8_t* data, std::size_t size) : data_(data), size_(size) { }

    [[nodiscard]] uint8_t u8()
    {
        if (index_ >= size_) return 0;
        return data_[index_++];
    }

    [[nodiscard]] double number()
    {
        unsigned long long bits = 0;
        for (int byte = 0; byte < 8; ++byte)
            bits = (bits << 8) | u8();
        double value = 0.0;
        static_assert(sizeof(value) == sizeof(bits));
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

private:
    const uint8_t* data_;
    std::size_t size_;
    std::size_t index_ = 0;
};

void load_frame(const readcon::CFrame& frame)
{
    gpr::AtomsConfiguration atoms;
    gpr::Coord positions;
    gpr::InputParameters parameters;
    gpr::io::loadAtomsConfigurationFromFrame(frame, atoms, positions,
                                             parameters);
    (void)gpr::io::frameEnergyForces(nullptr, frame);
}

void synthetic(Input& input)
{
    readcon::CFrame frame{};
    frame.cell[0] = frame.cell[1] = frame.cell[2] = 10.0;
    frame.angles[0] = frame.angles[1] = frame.angles[2] = 90.0;
    const uint8_t kind = input.u8();
    std::vector<readcon::CAtom> atoms;
    switch (kind % 5) {
        case 0:
            frame.num_atoms = 1;
            frame.atoms = nullptr;
            break;
        case 1:
            frame.num_atoms =
                static_cast<uintptr_t>(std::numeric_limits<int>::max() / 3 + 1);
            frame.atoms = nullptr;
            break;
        case 2:
            frame.num_atoms = 0;
            frame.atoms = nullptr;
            break;
        case 3: {
            atoms.resize(1);
            atoms[0].atomic_number =
                static_cast<uint64_t>(
                    std::numeric_limits<gpr::Index_t>::max()) +
                1ULL;
            atoms[0].atom_id = static_cast<uint64_t>(
                                   std::numeric_limits<gpr::Index_t>::max()) +
                               1ULL;
            atoms[0].x = atoms[0].y = atoms[0].z = 0.0;
            atoms[0].mass = 1.0;
            frame.atoms = atoms.data();
            frame.num_atoms = 1;
            break;
        }
        default: {
            const int count = 1 + static_cast<int>(input.u8() % 2);
            atoms.resize(static_cast<std::size_t>(count));
            for (auto& atom: atoms) {
                atom.atomic_number = 1 + (input.u8() % 8);
                atom.x = input.number();
                atom.y = input.number();
                atom.z = input.number();
                atom.mass = 1.0;
                atom.atom_id = input.u8();
            }
            frame.atoms = atoms.data();
            frame.num_atoms = static_cast<uintptr_t>(atoms.size());
            if (input.u8() & 1U) {
                frame.angles[0] = input.number();
                frame.cell[0] = input.number();
            }
            break;
        }
    }
    load_frame(frame);
}

class TemporaryFile {
public:
    explicit TemporaryFile(const uint8_t* data, std::size_t size)
    {
        std::string pattern = (std::filesystem::temp_directory_path() /
                               "gpridge-readcon-fuzz-XXXXXX.con")
                                  .string();
        std::vector<char> writable(pattern.begin(), pattern.end());
        writable.push_back('\0');
        const int fd = mkstemps(writable.data(), 4);
        if (fd < 0) return;
        path_ = writable.data();
        std::size_t written = 0;
        while (written < size) {
            const ssize_t count = write(fd, data + written, size - written);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) break;
            written += static_cast<std::size_t>(count);
        }
        if (close(fd) != 0) written = 0;
        complete_ = written == size;
    }

    ~TemporaryFile()
    {
        if (path_.empty()) return;
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }

    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;

    [[nodiscard]] bool complete() const
    {
        return complete_;
    }
    [[nodiscard]] const std::string& path() const
    {
        return path_;
    }

private:
    std::string path_;
    bool complete_ = false;
};

void from_file(const uint8_t* data, std::size_t size)
{
    TemporaryFile file(data, size);
    if (!file.complete()) return;
    readcon::RKRConFrame* parsed =
        readcon::rkr_read_first_frame(file.path().c_str());
    if (parsed == nullptr) return;
    readcon::CFrame* view = readcon::rkr_frame_to_c_frame(parsed);
    if (view != nullptr) {
        load_frame(*view);
        readcon::free_c_frame(view);
    }
    readcon::free_rkr_frame(parsed);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size)
{
    constexpr std::size_t kMaxBytes = 1 << 16;
    if (size > kMaxBytes) size = kMaxBytes;
    if (size == 0) return 0;
    try {
        if (data[0] == 0) {
            Input input(data + 1, size - 1);
            synthetic(input);
        } else {
            from_file(data + 1, size - 1);
        }
    } catch (const std::bad_alloc&) {
        throw;
    } catch (...) {
    }
    return 0;
}
