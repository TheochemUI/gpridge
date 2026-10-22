// SPDX-License-Identifier: MIT
#pragma once
#include <readcon-core.h>
#include <Eigen/Core>
#include <dlfcn.h>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>
namespace gpr::quantum::bench {
struct Molecule {
    Eigen::VectorXd positions, masses;
    std::vector<int> numbers;
};
// readcon owns file-format parsing and atomic identity. The caller supplies
// the explicit coordinate conversion because XYZ comments have varied units.
inline std::vector<Molecule> readMolecules(const char* library, const char* path,
                                         double coordinateScale) {
#if defined(__GLIBC__)
    void* handle = dlmopen(LM_ID_NEWLM, library, RTLD_NOW | RTLD_LOCAL);
#else
    void* handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
#endif
    if (!handle) throw std::runtime_error("Cannot load readcon geometry reader");
    struct Library {void* p; ~Library(){dlclose(p);}} guard{handle};
    auto read = reinterpret_cast<decltype(&readcon::rkr_read_all_frames_n_threads)>(dlsym(handle,"rkr_read_all_frames_n_threads"));
    auto readOther = reinterpret_cast<decltype(&readcon::rkr_read_chemfiles)>(dlsym(handle,"rkr_read_chemfiles"));
    auto hasOther = reinterpret_cast<decltype(&readcon::rkr_has_chemfiles_support)>(dlsym(handle,"rkr_has_chemfiles_support"));
    auto release = reinterpret_cast<decltype(&readcon::free_rkr_frame_array)>(dlsym(handle,"free_rkr_frame_array"));
    auto view = reinterpret_cast<decltype(&readcon::rkr_frame_to_c_frame)>(dlsym(handle,"rkr_frame_to_c_frame"));
    auto freeView = reinterpret_cast<decltype(&readcon::free_c_frame)>(dlsym(handle,"free_c_frame"));
    if(!read||!release||!view||!freeView)throw std::runtime_error("Incomplete readcon geometry interface");
    const bool con=std::filesystem::path(path).extension()==".con";
    if(!con&&(!readOther||!hasOther||!hasOther()))throw std::runtime_error("readcon requires native chemfiles support for this geometry format");
    std::uintptr_t count=0;auto frames=con?read(path,&count,1):readOther(path,&count);
    if(!frames||count==0)throw std::runtime_error("Cannot read molecular geometry");
    struct Frames {decltype(frames) p;std::uintptr_t n;decltype(release) free;~Frames(){free(p,n);}} owner{frames,count,release};
    std::vector<Molecule> result;
    for(std::uintptr_t j=0;j<count;++j){
        auto* frame=view(frames[j]);if(!frame)throw std::runtime_error("Cannot export molecular geometry");
        struct View {decltype(frame) p;decltype(freeView) free;~View(){free(p);}} copy{frame,freeView};
        Molecule molecule;molecule.positions.resize(3*frame->num_atoms);molecule.masses.resize(3*frame->num_atoms);
        molecule.numbers.resize(frame->num_atoms);
        std::vector<bool> assigned(frame->num_atoms,false);
        for(std::size_t atom=0;atom<frame->num_atoms;++atom){
            const auto& a=frame->atoms[atom];
            // Chemfiles import groups CON species while retaining each
            // trajectory index in atom_id. Restore that original ordering.
            const std::size_t index=con?atom:a.atom_id;
            if(index>=frame->num_atoms||assigned[index])
                throw std::runtime_error("Invalid molecular trajectory atom identity");
            assigned[index]=true;molecule.numbers[index]=a.atomic_number;
            molecule.positions.segment<3>(3*index)=coordinateScale*Eigen::Vector3d(a.x,a.y,a.z);
            molecule.masses.segment<3>(3*index).setConstant(a.mass);
        }
        if(!molecule.positions.allFinite()||!molecule.masses.allFinite()||
           !(molecule.masses.array()>0).all())throw std::runtime_error("Invalid molecular coordinates or masses");
        result.push_back(std::move(molecule));
    }
    return result;
}
}
