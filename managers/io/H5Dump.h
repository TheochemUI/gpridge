// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef MANAGERS_IO_H5DUMP_H_
#define MANAGERS_IO_H5DUMP_H_

#ifdef WITH_HDF5

#include <hdf5.h>

#include <cstddef>
#include <string>

namespace gpr {
namespace io {

// Minimal direct-HDF5 replacement for the narrow HighFive::H5Easy surface
// that gpr_optim actually uses (1D double dumps into nested groups, two
// file-open modes). Keeps the dependency chain at raw libhdf5, so the
// EESSI HDF5 module is usable without the conda-forge HighFive SONAME
// pin dragging conda HDF5 along at link time.
class H5Dumper
{
public:
    enum class Mode { OpenOrCreate, Overwrite };

    H5Dumper(const std::string& path, Mode mode);
    ~H5Dumper();

    H5Dumper(const H5Dumper&) = delete;
    H5Dumper& operator=(const H5Dumper&) = delete;

    // Creates any missing parent groups in `dataset_path` (HDF5-style
    // absolute "/a/b/c" path), then writes `data[0..n)` as a 1D double
    // dataset. Overwrites the dataset if it already exists.
    void dump(const std::string& dataset_path, const double* data,
              std::size_t n);

private:
    hid_t file_;
};

}  // namespace io
}  // namespace gpr

#endif  // WITH_HDF5
#endif  // MANAGERS_IO_H5DUMP_H_
