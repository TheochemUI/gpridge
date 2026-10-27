// SPDX-License-Identifier: MIT
#include <exception>
#include <fstream>
#include <iostream>
#include <thread>

#include "ReadconMolecules.h"

namespace {
using gpr::quantum::bench::Molecule;
constexpr double bohrToAngstrom = 0.529177210903;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

Molecule expectedGeometry(std::size_t index)
{
    Molecule molecule;
    molecule.numbers = {8, 1, 6, 7};
    molecule.ids = {0, 1, 2, 3};
    molecule.positions.resize(12);
    molecule.masses.resize(12);
    const std::array<double, 4> masses{
        15.999 + index * 0.0003, 1.008 + index * 0.0001,
        12.011 + index * 0.0002, 14.007 + index * 0.0004};
    for (std::size_t atom = 0; atom < 4; ++atom) {
        for (int axis = 0; axis < 3; ++axis)
            molecule.positions[3 * atom + axis] =
                3.0 + 0.13 * index + 1.2 * atom + 0.07 * axis * (atom + 1);
        molecule.masses.segment<3>(3 * atom).setConstant(masses[atom]);
    }
    molecule.cell = {60.0 + 0.01 * index, 61.0 + 0.02 * index,
                     62.0 + 0.03 * index};
    molecule.angles = {84.0, 95.0, 110.0};
    return molecule;
}

void checkGeometry(const Molecule& actual, std::size_t index)
{
    const auto expected = expectedGeometry(index);
    require(actual.numbers == expected.numbers, "Atomic order changed");
    require(actual.ids == expected.ids, "Atomic identifiers changed");
    require((actual.positions - expected.positions).norm() < 1e-11,
            "Coordinates changed");
    require((actual.masses - expected.masses).norm() < 1e-12, "Masses changed");
    for (int axis = 0; axis < 3; ++axis) {
        require(std::abs(actual.cell[axis] - expected.cell[axis]) < 1e-11,
                "Cell changed");
        require(std::abs(actual.angles[axis] - expected.angles[axis]) < 1e-12,
                "Cell angles changed");
    }
}

void roundTrip(const std::string& library, const std::filesystem::path& output,
               std::size_t index)
{
    auto geometry = expectedGeometry(index);
    const auto path = output / ("frame-" + std::to_string(index) + ".con");
    gpr::quantum::bench::writeIsolatedMoleculeCon(library.c_str(), path,
                                                  geometry, bohrToAngstrom);
    // Mutate the caller's object to distinguish an owned reread from an alias.
    geometry.positions.setConstant(-999.0);
    geometry.masses.setConstant(999.0);
    const auto frames = gpr::quantum::bench::readMolecules(
        library.c_str(), path.c_str(), 1.0 / bohrToAngstrom);
    require(frames.size() == 1, "CON frame count changed");
    checkGeometry(frames.front(), index);
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        if (argc != 3)
            throw std::invalid_argument(
                "Expected READCON NEW_OUTPUT_DIRECTORY");
        const auto library = std::filesystem::canonical(argv[1]);
        const auto output = std::filesystem::absolute(argv[2]);
        require(std::filesystem::create_directory(output),
                "Output must be new");
        const auto alias = output / "readcon-alias.so";
        std::filesystem::create_symlink(library, alias);
        std::array<std::thread, 8> workers;
        std::array<std::exception_ptr, 8> failures{};
        std::array<std::shared_ptr<void>, 8> handles{};
        for (std::size_t worker = 0; worker < workers.size(); ++worker) {
            workers[worker] = std::thread([&, worker] {
                try {
                    const auto source =
                        worker % 2 ? alias.string() : library.string();
                    handles[worker] =
                        gpr::quantum::bench::detail::readconLibrary(
                            source.c_str());
                    for (std::size_t step = 0; step < 8; ++step)
                        roundTrip(source, output, worker * 8 + step);
                } catch (...) {
                    failures[worker] = std::current_exception();
                }
            });
        }
        for (auto& worker: workers)
            worker.join();
        for (const auto& failure: failures)
            if (failure) std::rethrow_exception(failure);
        for (const auto& handle: handles)
            require(handle.get() == handles.front().get(),
                    "Canonical aliases acquired distinct library handles");
        for (std::size_t index = 64; index < 128; ++index)
            roundTrip(library.string(), output, index);
        // Retain and reread the first frame after all other independent frames.
        const auto first = gpr::quantum::bench::readMolecules(
            alias.c_str(), (output / "frame-0.con").c_str(),
            1.0 / bohrToAngstrom);
        require(first.size() == 1, "Retained first frame count changed");
        checkGeometry(first.front(), 0);
        const auto invalid = output / "invalid-library.so";
        {
            std::ofstream file(invalid);
            file << "Invalid native library\n";
        }
        bool diagnosed = false;
        try {
            gpr::quantum::bench::detail::readconLibrary(invalid.c_str());
        } catch (const std::runtime_error& error) {
            const std::string diagnostic = error.what();
            diagnosed =
                diagnostic.find("Cannot load readcon geometry library '") !=
                    std::string::npos &&
                diagnostic.find(invalid.string() + "': ") != std::string::npos;
        }
        require(diagnosed,
                "Library load failure omitted its path or diagnostic");
        std::cout << "128 independent CON round trips passed: 64 concurrent, "
                     "64 serial; canonical aliases share one native handle; "
                     "coordinates, masses, identities, cells and loader "
                     "diagnostics checked.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
