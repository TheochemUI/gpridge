// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifdef WITH_HDF5

#include "H5Dump.h"

#include <stdexcept>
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
    if (mode == Mode::Overwrite) {
        file_ =
            H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    } else {
        // OpenOrCreate: open an accessible file, otherwise create a fresh
        // trace. H5Fis_accessible arrived in HDF5 1.12; 1.10 reports the
        // same fact by whether a read-only open succeeds.
#if defined(H5_VERSION_GE) && H5_VERSION_GE(1, 12, 0)
        if (H5Fis_accessible(path.c_str(), H5P_DEFAULT) > 0) {
#else
        const hid_t probe =
            H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (probe >= 0) {
            H5Fclose(probe);
#endif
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

    hsize_t dims[1] = {static_cast<hsize_t>(n)};
    hid_t space = H5Screate_simple(1, dims, nullptr);
    hid_t dset = H5Dcreate2(parent, dset_name.c_str(), H5T_NATIVE_DOUBLE, space,
                            H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (dset < 0) {
        H5Sclose(space);
        if (parent_owned) H5Gclose(parent);
        throw std::runtime_error("H5Dump: H5Dcreate2 failed for '" +
                                 dataset_path + "'");
    }

    herr_t status =
        H5Dwrite(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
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
