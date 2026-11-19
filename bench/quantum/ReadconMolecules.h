// SPDX-License-Identifier: MIT
#pragma once
#include <dlfcn.h>
#include <readcon-core.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
// The sanitizer runtimes do not follow a dlmopen namespace. Under
// AddressSanitizer the first allocation after a call into a library loaded
// with dlmopen(LM_ID_NEWLM) faults in __sanitizer::BufferedStackTrace::
// UnwindImpl with a null current-thread object. dlopen of the same library
// runs the whole test cleanly, so a sanitized build loads it with dlopen.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define GPR_READCON_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer)
#define GPR_READCON_SANITIZED 1
#endif
#endif
namespace gpr::quantum::bench {
namespace detail {
struct ReadconLibrary {
    explicit ReadconLibrary(void* nativeHandle) : handle(nativeHandle) { }
    ~ReadconLibrary()
    {
        dlclose(handle);
    }
    void* handle;
    std::recursive_mutex transactionMutex;
};
// Each canonical library owns one namespace for the process lifetime, except
// in a sanitized build, which loads it into the main namespace.
// Every operation retains its handle until all native objects are released.
inline std::shared_ptr<ReadconLibrary> readconLibrary(const char* library)
{
    if (!library || !*library)
        throw std::invalid_argument("A readcon library path is required");
    const auto canonical = std::filesystem::canonical(library).string();
    static std::mutex mutex;
    static std::unordered_map<std::string, std::shared_ptr<ReadconLibrary>>
        libraries;
    const std::lock_guard<std::mutex> lock(mutex);
    if (const auto found = libraries.find(canonical); found != libraries.end())
        return found->second;
    dlerror();
#if defined(__GLIBC__) && !defined(GPR_READCON_SANITIZED)
    void* handle =
        dlmopen(LM_ID_NEWLM, canonical.c_str(), RTLD_NOW | RTLD_LOCAL);
#else
    void* handle = dlopen(canonical.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    if (!handle) {
        const char* error = dlerror();
        throw std::runtime_error(
            "Cannot load readcon geometry library '" + canonical +
            "': " + (error ? error : "dynamic loader supplied no diagnostic"));
    }
    auto owner = std::make_shared<ReadconLibrary>(handle);
    libraries.emplace(canonical, owner);
    return owner;
}
}  // namespace detail
struct Molecule {
    Eigen::VectorXd positions, masses;
    std::vector<int> numbers;
    std::vector<std::uint64_t> ids;
    std::array<double, 3> cell{}, angles{90., 90., 90.};
};
// readcon owns file-format parsing and atomic identity. The caller supplies
// the explicit coordinate conversion because XYZ comments have varied units.
inline std::vector<Molecule> readMolecules(const char* library,
                                           const char* path,
                                           double coordinateScale)
{
    const auto libraryOwner = detail::readconLibrary(library);
    // A transaction retains all native objects under the same library lock.
    // The writer's verification read recursively enters this transaction.
    const std::lock_guard<std::recursive_mutex> transaction(
        libraryOwner->transactionMutex);
    void* handle = libraryOwner->handle;
    auto read =
        reinterpret_cast<decltype(&readcon::rkr_read_all_frames_n_threads)>(
            dlsym(handle, "rkr_read_all_frames_n_threads"));
    auto readOther = reinterpret_cast<decltype(&readcon::rkr_read_chemfiles)>(
        dlsym(handle, "rkr_read_chemfiles"));
    auto hasOther =
        reinterpret_cast<decltype(&readcon::rkr_has_chemfiles_support)>(
            dlsym(handle, "rkr_has_chemfiles_support"));
    auto release = reinterpret_cast<decltype(&readcon::free_rkr_frame_array)>(
        dlsym(handle, "free_rkr_frame_array"));
    auto view = reinterpret_cast<decltype(&readcon::rkr_frame_to_c_frame)>(
        dlsym(handle, "rkr_frame_to_c_frame"));
    auto freeView = reinterpret_cast<decltype(&readcon::free_c_frame)>(
        dlsym(handle, "free_c_frame"));
    if (!read || !release || !view || !freeView)
        throw std::runtime_error("Incomplete readcon geometry interface");
    const bool con = std::filesystem::path(path).extension() == ".con";
    if (!con && (!readOther || !hasOther || !hasOther()))
        throw std::runtime_error(
            "readcon requires native chemfiles support for this geometry "
            "format");
    std::uintptr_t count = 0;
    auto frames = con ? read(path, &count, 1) : readOther(path, &count);
    if (!frames || count == 0)
        throw std::runtime_error("Cannot read molecular geometry");
    struct Frames {
        decltype(frames) p;
        std::uintptr_t n;
        decltype(release) free;
        ~Frames()
        {
            free(p, n);
        }
    } owner{frames, count, release};
    std::vector<Molecule> result;
    for (std::uintptr_t j = 0; j < count; ++j) {
        auto* frame = view(frames[j]);
        if (!frame)
            throw std::runtime_error("Cannot export molecular geometry");
        struct View {
            decltype(frame) p;
            decltype(freeView) free;
            ~View()
            {
                free(p);
            }
        } copy{frame, freeView};
        Molecule molecule;
        molecule.positions.resize(3 * frame->num_atoms);
        molecule.masses.resize(3 * frame->num_atoms);
        molecule.numbers.resize(frame->num_atoms);
        molecule.ids.resize(frame->num_atoms);
        for (int axis = 0; axis < 3; ++axis) {
            molecule.cell[axis] = coordinateScale * frame->cell[axis];
            molecule.angles[axis] = frame->angles[axis];
        }
        bool permutation = true;
        std::vector<bool> identities(frame->num_atoms, false);
        for (std::size_t atom = 0; atom < frame->num_atoms; ++atom) {
            const auto id = frame->atoms[atom].atom_id;
            if (id >= frame->num_atoms || identities[id])
                permutation = false;
            else
                identities[id] = true;
        }
        std::vector<bool> assigned(frame->num_atoms, false);
        for (std::size_t atom = 0; atom < frame->num_atoms; ++atom) {
            const auto& a = frame->atoms[atom];
            // Chemfiles import groups CON species while retaining each
            // trajectory index in atom_id. Restore that original ordering.
            const std::size_t index = (!con || permutation) ? a.atom_id : atom;
            if (index >= frame->num_atoms || assigned[index])
                throw std::runtime_error(
                    "Invalid molecular trajectory atom identity");
            assigned[index] = true;
            molecule.numbers[index] = a.atomic_number;
            molecule.ids[index] = a.atom_id;
            molecule.positions.segment<3>(3 * index) =
                coordinateScale * Eigen::Vector3d(a.x, a.y, a.z);
            molecule.masses.segment<3>(3 * index).setConstant(a.mass);
        }
        if (!molecule.positions.allFinite() || !molecule.masses.allFinite() ||
            !(molecule.masses.array() > 0).all())
            throw std::runtime_error("Invalid molecular coordinates or masses");
        result.push_back(std::move(molecule));
    }
    return result;
}
// CON transports an isolated molecule with explicit Angstrom/amu units.
// An inferred transport box keeps every intramolecular distance below half
// its box length. It does not change the isolated oracle's Hamiltonian.
inline void writeIsolatedMoleculeCon(const char* library,
                                     const std::filesystem::path& path,
                                     const Molecule& molecule,
                                     double toAngstrom)
{
    if (path.extension() != ".con" || molecule.numbers.empty() ||
        molecule.positions.size() !=
            3 * static_cast<Eigen::Index>(molecule.numbers.size()) ||
        molecule.masses.size() != molecule.positions.size() ||
        !molecule.positions.allFinite() || !molecule.masses.allFinite() ||
        !(molecule.masses.array() > 0).all() || !(toAngstrom > 0) ||
        !std::isfinite(toAngstrom))
        throw std::invalid_argument(
            "Finite isolated molecular CON input required");
    const auto libraryOwner = detail::readconLibrary(library);
    // A transaction retains all native objects under the same library lock.
    // The writer's verification read recursively enters this transaction.
    const std::lock_guard<std::recursive_mutex> transaction(
        libraryOwner->transactionMutex);
    void* handle = libraryOwner->handle;
    auto make = reinterpret_cast<decltype(&readcon::rkr_frame_new)>(
        dlsym(handle, "rkr_frame_new"));
    auto add = reinterpret_cast<decltype(&readcon::rkr_frame_add_atom_full)>(
        dlsym(handle, "rkr_frame_add_atom_full"));
    auto metadata = reinterpret_cast<
        decltype(&readcon::rkr_frame_builder_set_metadata_json)>(
        dlsym(handle, "rkr_frame_builder_set_metadata_json"));
    auto build = reinterpret_cast<decltype(&readcon::rkr_frame_builder_build)>(
        dlsym(handle, "rkr_frame_builder_build"));
    auto freeBuilder =
        reinterpret_cast<decltype(&readcon::free_rkr_frame_builder)>(
            dlsym(handle, "free_rkr_frame_builder"));
    auto freeFrame = reinterpret_cast<decltype(&readcon::free_rkr_frame)>(
        dlsym(handle, "free_rkr_frame"));
    auto symbol = reinterpret_cast<decltype(&readcon::rkr_z_to_symbol)>(
        dlsym(handle, "rkr_z_to_symbol"));
    auto writer = reinterpret_cast<
        decltype(&readcon::create_writer_from_path_with_precision_c)>(
        dlsym(handle, "create_writer_from_path_with_precision_c"));
    auto extend = reinterpret_cast<decltype(&readcon::rkr_writer_extend)>(
        dlsym(handle, "rkr_writer_extend"));
    auto close = reinterpret_cast<decltype(&readcon::free_rkr_writer)>(
        dlsym(handle, "free_rkr_writer"));
    if (!make || !add || !metadata || !build || !freeBuilder || !freeFrame ||
        !symbol || !writer || !extend || !close)
        throw std::runtime_error("Incomplete readcon CON writing interface");
    std::array<double, 3> cell = molecule.cell, angles = molecule.angles;
    bool inferred = false;
    for (int axis = 0; axis < 3; ++axis)
        if (!(cell[axis] > 0) || !std::isfinite(cell[axis]) ||
            !(angles[axis] > 0 && angles[axis] < 180))
            inferred = true;
    for (int axis = 0; axis < 3; ++axis) {
        if (inferred) {
            double lo = molecule.positions[axis], hi = lo;
            for (std::size_t atom = 1; atom < molecule.numbers.size(); ++atom) {
                lo = std::min(lo, molecule.positions[3 * atom + axis]);
                hi = std::max(hi, molecule.positions[3 * atom + axis]);
            }
            cell[axis] = 2 * toAngstrom * (hi - lo) + 20.;
            angles[axis] = 90.;
        } else
            cell[axis] *= toAngstrom;
    }
    if (inferred && !std::filesystem::exists(path))
        std::cerr
            << "WARNING: no usable cell; inferred an orthorhombic CON "
               "transport box with vacuum padding for an isolated molecule.\n";
    auto* builder =
        make(cell.data(), angles.data(), "Native molecular geometry", nullptr,
             nullptr, nullptr);
    if (!builder)
        throw std::runtime_error("Cannot create native molecular CON frame");
    struct Builder {
        decltype(builder)& p;
        decltype(freeBuilder) free;
        ~Builder()
        {
            if (p) free(p);
        }
    } bg{builder, freeBuilder};
    if (metadata(builder,
                 "{\"con_spec_version\":3,\"boundary_condition\":\"isolated\","
                 "\"units\":{\"energy\":\"eV\",\"length\":\"angstrom\","
                 "\"mass\":\"amu\",\"time\":\"fs\"}}") !=
        readcon::RKR_STATUS_SUCCESS)
        throw std::runtime_error("Cannot declare molecular CON units");
    for (std::size_t atom = 0; atom < molecule.numbers.size(); ++atom) {
        const char* name = symbol(molecule.numbers[atom]);
        if (!name) throw std::runtime_error("Invalid molecular element");
        const auto id = molecule.ids.size() == molecule.numbers.size()
                            ? molecule.ids[atom]
                            : atom;
        if (add(builder, name, toAngstrom * molecule.positions[3 * atom],
                toAngstrom * molecule.positions[3 * atom + 1],
                toAngstrom * molecule.positions[3 * atom + 2], false, false,
                false, id, molecule.masses[3 * atom], nullptr,
                nullptr) != readcon::RKR_STATUS_SUCCESS)
            throw std::runtime_error("Cannot add native molecular CON atom");
    }
    auto* frame = build(builder);
    builder = nullptr;
    if (!frame)
        throw std::runtime_error("Cannot build native molecular CON frame");
    struct Frame {
        decltype(frame) p;
        decltype(freeFrame) free;
        ~Frame()
        {
            free(p);
        }
    } fg{frame, freeFrame};
    const auto temporary = path.string() + ".partial.con";
    if (std::filesystem::exists(temporary))
        throw std::runtime_error(
            "A partial molecular CON output requires inspection");
    auto* output = writer(temporary.c_str(), 17);
    if (!output)
        throw std::runtime_error("Cannot open native molecular CON writer");
    struct Writer {
        decltype(output)& p;
        decltype(close) free;
        ~Writer()
        {
            if (p) free(p);
        }
    } wg{output, close};
    const readcon::RKRConFrame* frames[] = {frame};
    if (extend(output, frames, 1) != readcon::RKR_STATUS_SUCCESS)
        throw std::runtime_error("Cannot write native molecular CON frame");
    close(output);
    output = nullptr;
    const auto restored =
        readMolecules(library, temporary.c_str(), 1 / toAngstrom);
    if (restored.size() != 1 || restored[0].numbers != molecule.numbers ||
        (restored[0].positions - molecule.positions).norm() > 1e-11 ||
        (restored[0].masses - molecule.masses).norm() > 1e-12)
        throw std::runtime_error(
            "Molecular CON identity or geometry changes during writing");
    std::filesystem::rename(temporary, path);
}
}  // namespace gpr::quantum::bench
