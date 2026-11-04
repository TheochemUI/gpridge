// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Round trip of the HDF5 band and trace files: what H5Dumper writes reads
// back bit for bit through the HDF5 C API at the same nested path, a
// rewrite replaces a dataset, reopening keeps the others, and a failure is
// an exception rather than an HDF5 abort.

#include <gtest/gtest.h>
#include <hdf5.h>
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "managers/io/H5Dump.h"

namespace {

std::string temporaryPath()
{
    char name[] = "/tmp/gpr_h5dump_test_XXXXXX";
    const int fd = mkstemp(name);
    EXPECT_GE(fd, 0);
    close(fd);
    return name;
}

std::vector<double> readDataset(const std::string& path,
                                const std::string& dataset)
{
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    EXPECT_GE(file, 0);
    const hid_t set = H5Dopen2(file, dataset.c_str(), H5P_DEFAULT);
    EXPECT_GE(set, 0);
    const hid_t space = H5Dget_space(set);
    hsize_t n = 0;
    EXPECT_EQ(H5Sget_simple_extent_ndims(space), 1);
    H5Sget_simple_extent_dims(space, &n, nullptr);
    std::vector<double> out(n);
    EXPECT_GE(H5Dread(set, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                      out.data()),
              0);
    H5Sclose(space);
    H5Dclose(set);
    H5Fclose(file);
    return out;
}

bool sameBits(const std::vector<double>& a, const std::vector<double>& b)
{
    return a.size() == b.size() &&
           (a.empty() ||
            std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

TEST(H5Dump, NestedDatasetsReadBackBitForBit)
{
    const auto path = temporaryPath();
    const std::vector<double> positions = {
        0.1,  -2.5e-17, 1.0 / 3.0, std::numeric_limits<double>::denorm_min(),
        -0.0, 7.25e300};
    const std::vector<double> energy = {-146.69951720995329};
    {
        gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::Overwrite);
        dump.dump("/path/0/positions", positions.data(), positions.size());
        dump.dump("/path/0/energy", energy.data(), energy.size());
    }
    EXPECT_TRUE(sameBits(readDataset(path, "/path/0/positions"), positions));
    EXPECT_TRUE(sameBits(readDataset(path, "/path/0/energy"), energy));
    std::remove(path.c_str());
}

TEST(H5Dump, RewriteReplacesAndReopenKeepsOtherDatasets)
{
    const auto path = temporaryPath();
    const std::vector<double> first = {1.0, 2.0, 3.0};
    const std::vector<double> second = {4.0};
    const std::vector<double> other = {9.0, 8.0};
    {
        gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::Overwrite);
        dump.dump("/a/b", first.data(), first.size());
        dump.dump("/a/c", other.data(), other.size());
        dump.dump("/a/b", second.data(), second.size());
    }
    EXPECT_TRUE(sameBits(readDataset(path, "/a/b"), second));
    {
        gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::OpenOrCreate);
        dump.dump("/a/d", first.data(), first.size());
    }
    EXPECT_TRUE(sameBits(readDataset(path, "/a/c"), other));
    EXPECT_TRUE(sameBits(readDataset(path, "/a/d"), first));
    {
        gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::Overwrite);
        dump.dump("/fresh", second.data(), second.size());
    }
    const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    ASSERT_GE(file, 0);
    EXPECT_EQ(H5Lexists(file, "a", H5P_DEFAULT), 0);
    H5Fclose(file);
    std::remove(path.c_str());
}

TEST(H5Dump, OpenOrCreateMakesAMissingFile)
{
    const auto path = temporaryPath();
    ASSERT_EQ(std::remove(path.c_str()), 0);
    const std::vector<double> values = {1.5, -2.5};
    {
        gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::OpenOrCreate);
        dump.dump("/trace/0", values.data(), values.size());
    }
    EXPECT_TRUE(sameBits(readDataset(path, "/trace/0"), values));
    std::remove(path.c_str());
}

TEST(H5Dump, FailuresThrow)
{
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    EXPECT_THROW(gpr::io::H5Dumper("/nonexistent/dir/band.h5",
                                   gpr::io::H5Dumper::Mode::Overwrite),
                 std::runtime_error);
    const auto path = temporaryPath();
    gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::Overwrite);
    const double value = 1.0;
    EXPECT_THROW(dump.dump("/", &value, 1), std::runtime_error);
    std::remove(path.c_str());
}

}  // namespace
