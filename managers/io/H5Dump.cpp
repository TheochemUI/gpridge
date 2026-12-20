// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifdef WITH_HDF5

#include "H5Dump.h"

#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace gpr {
namespace io {

namespace {

// Split "/a/b/c" into {"a", "b", "c"}; the trailing component is the
// dataset name, everything before is group path. Leading slash optional.
std::vector<std::string> split_path(const std::string& path)
{
    std::vector<std::string> out;
    std::string cur;
    for (char c: path) {
        if (c == '/') {
            if (!cur.empty()) {
                out.push_back(std::move(cur));
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
}

// Open group at `relative_path` under parent, creating intermediate
// groups on the way if they do not exist. Returns a new handle that the
// caller must H5Gclose. Empty path returns parent itself (open new handle).
hid_t open_or_create_groups(hid_t parent,
                            const std::vector<std::string>& groups)
{
    hid_t cur = parent;
    bool owned = false;
    for (const auto& g: groups) {
        hid_t next;
        if (H5Lexists(cur, g.c_str(), H5P_DEFAULT) > 0) {
            next = H5Gopen2(cur, g.c_str(), H5P_DEFAULT);
        } else {
            next = H5Gcreate2(cur, g.c_str(), H5P_DEFAULT, H5P_DEFAULT,
                              H5P_DEFAULT);
        }
        if (next < 0) {
            if (owned) H5Gclose(cur);
            throw std::runtime_error("H5Dump: failed to open/create group '" +
                                     g + "'");
        }
        if (owned) H5Gclose(cur);
        cur = next;
        owned = true;
    }
    return cur;  // caller owns if groups was non-empty, else parent (not owned)
}

}  // namespace

H5Dumper::H5Dumper(const std::string& path, Mode mode) : file_(-1)
{
    std::error_code link_ec;
    const auto link_status = std::filesystem::symlink_status(path, link_ec);
    if (!link_ec && std::filesystem::is_symlink(link_status)) {
        throw std::runtime_error("H5Dump: refusing to follow symlink '" + path +
                                 "'");
    }
    if (mode == Mode::Overwrite) {
        file_ =
            H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    } else {
        // OpenOrCreate: open an accessible file, otherwise create a fresh
        // trace.
        if (H5Fis_accessible(path.c_str(), H5P_DEFAULT) > 0) {
            file_ = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
        } else {
            file_ = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT,
                              H5P_DEFAULT);
        }
    }
    if (file_ < 0) {
        throw std::runtime_error("H5Dump: failed to open/create file '" + path +
                                 "'");
    }
}

H5Dumper::~H5Dumper()
{
    if (file_ >= 0) H5Fclose(file_);
}

void H5Dumper::dump(const std::string& dataset_path, const double* data,
                    std::size_t n)
{
    const hsize_t dims[1] = {static_cast<hsize_t>(n)};
    write(dataset_path, H5T_NATIVE_DOUBLE, 1, dims, data);
}

void H5Dumper::dump2d(const std::string& dataset_path, const double* data,
                      std::size_t rows, std::size_t cols)
{
    const hsize_t dims[2] = {static_cast<hsize_t>(rows),
                             static_cast<hsize_t>(cols)};
    write(dataset_path, H5T_NATIVE_DOUBLE, 2, dims, data);
}

void H5Dumper::dumpInt32(const std::string& dataset_path,
                         const std::int32_t* data, std::size_t n)
{
    const hsize_t dims[1] = {static_cast<hsize_t>(n)};
    write(dataset_path, H5T_NATIVE_INT32, 1, dims, data);
}

void H5Dumper::rootAttribute(const std::string& name, const std::string& value)
{
    if (H5Aexists(file_, name.c_str()) > 0) H5Adelete(file_, name.c_str());
    const hid_t type = H5Tcopy(H5T_C_S1);
    H5Tset_size(type, H5T_VARIABLE);
    H5Tset_cset(type, H5T_CSET_UTF8);
    const hid_t space = H5Screate(H5S_SCALAR);
    const hid_t attr =
        H5Acreate2(file_, name.c_str(), type, space, H5P_DEFAULT, H5P_DEFAULT);
    herr_t status = -1;
    if (attr >= 0) {
        const char* text = value.c_str();
        status = H5Awrite(attr, type, &text);
        H5Aclose(attr);
    }
    H5Sclose(space);
    H5Tclose(type);
    if (status < 0) {
        throw std::runtime_error("H5Dump: failed to write attribute '" + name +
                                 "'");
    }
}

void H5Dumper::write(const std::string& dataset_path, hid_t type, int rank,
                     const hsize_t* dims, const void* data)
{
    auto parts = split_path(dataset_path);
    if (parts.empty()) {
        throw std::runtime_error("H5Dump: empty dataset path");
    }
    std::string dset_name = parts.back();
    parts.pop_back();

    hid_t parent = open_or_create_groups(file_, parts);
    bool parent_owned = !parts.empty();

    // Delete existing dataset of same name (emulates H5Easy::dump overwrite).
    if (H5Lexists(parent, dset_name.c_str(), H5P_DEFAULT) > 0) {
        H5Ldelete(parent, dset_name.c_str(), H5P_DEFAULT);
    }

    hid_t space = H5Screate_simple(rank, dims, nullptr);
    hid_t dset = H5Dcreate2(parent, dset_name.c_str(), type, space, H5P_DEFAULT,
                            H5P_DEFAULT, H5P_DEFAULT);
    if (dset < 0) {
        H5Sclose(space);
        if (parent_owned) H5Gclose(parent);
        throw std::runtime_error("H5Dump: H5Dcreate2 failed for '" +
                                 dataset_path + "'");
    }

    herr_t status = H5Dwrite(dset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
    H5Dclose(dset);
    H5Sclose(space);
    if (parent_owned) H5Gclose(parent);

    if (status < 0) {
        throw std::runtime_error("H5Dump: H5Dwrite failed for '" +
                                 dataset_path + "'");
    }
}

}  // namespace io
}  // namespace gpr

#endif  // WITH_HDF5
