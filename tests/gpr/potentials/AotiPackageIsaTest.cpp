// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// The host ISA check of AOTInductor model packages. The packages here are
// stored zip archives written by the test with the metadata entries a UMA
// export carries, so the check runs without torch or a model.

#include "../../../gpr/potentials/AotiPackageIsa.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void put(std::string& out, std::uint64_t value, int width)
{
    for (int b = 0; b < width; ++b)
        out.push_back(static_cast<char>((value >> (8 * b)) & 0xff));
}

/// A stored (uncompressed) zip archive of the given entries. CRCs are left
/// zero; the reader does not check them.
std::string storedZip(const std::vector<std::pair<std::string, std::string>>& files)
{
    std::string body, directory;
    for (const auto& [name, data]: files) {
        const std::uint64_t offset = body.size();
        put(body, 0x04034b50, 4);
        put(body, 20, 2);  // version needed
        put(body, 0, 2);   // flags
        put(body, 0, 2);   // stored
        put(body, 0, 4);   // time, date
        put(body, 0, 4);   // crc
        put(body, data.size(), 4);
        put(body, data.size(), 4);
        put(body, name.size(), 2);
        put(body, 0, 2);
        body += name;
        body += data;
        put(directory, 0x02014b50, 4);
        put(directory, 20, 2);
        put(directory, 20, 2);
        put(directory, 0, 2);
        put(directory, 0, 2);
        put(directory, 0, 4);
        put(directory, 0, 4);
        put(directory, data.size(), 4);
        put(directory, data.size(), 4);
        put(directory, name.size(), 2);
        put(directory, 0, 2);  // extra
        put(directory, 0, 2);  // comment
        put(directory, 0, 2);  // disk
        put(directory, 0, 2);  // internal attributes
        put(directory, 0, 4);  // external attributes
        put(directory, offset, 4);
        directory += name;
    }
    std::string archive = body + directory;
    put(archive, 0x06054b50, 4);
    put(archive, 0, 4);
    put(archive, files.size(), 2);
    put(archive, files.size(), 2);
    put(archive, directory.size(), 4);
    put(archive, body.size(), 4);
    put(archive, 0, 2);
    return archive;
}

std::string metadata(const std::string& device, const std::string& isa)
{
    return "{\"cutoff\": \"16.0\", \"task_name\": \"omol\", "
           "\"AOTI_DEVICE_KEY\": \"" +
           device + "\", \"AOTI_PLATFORM\": \"linux\", \"AOTI_CPU_ISA\": \"" +
           isa + "\", \"AOTI_COMPUTE_CAPABILITY\": \"\"}";
}

class AotiPackageIsaTest : public ::testing::Test {
protected:
    std::filesystem::path directory_;

    void SetUp() override
    {
        directory_ = std::filesystem::temp_directory_path() /
                     ("aoti-isa-" + std::to_string(::getpid()) + "-" +
                      ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::create_directories(directory_);
    }
    void TearDown() override
    {
        std::error_code ignored;
        std::filesystem::remove_all(directory_, ignored);
    }
    std::string write(const std::string& name, const std::string& bytes)
    {
        const std::filesystem::path path = directory_ / name;
        std::ofstream(path, std::ios::binary) << bytes;
        return path.string();
    }
    /// A package laid out as a UMA export: wrapper and kernel metadata, a
    /// stand-in for the compiled library.
    std::string package(const std::string& name, const std::string& device,
                        const std::string& isa)
    {
        const std::string model = name + "/data/aotinductor/model/";
        return write(name + ".pt2",
                     storedZip({{name + "/archive_format", "pt2"},
                                {model + "c1.wrapper.cpp", "// source"},
                                {model + "c1.wrapper_metadata.json",
                                 metadata(device, isa)},
                                {model + "c2.kernel_metadata.json",
                                 metadata(device, isa)},
                                {model + "c1.wrapper.so", std::string(4096, '\x90')}}));
    }
};

/// AMD EPYC 7713 / 7742: AVX2 and FMA, no AVX-512.
pot::HostIsa zen()
{
    pot::HostIsa host;
    host.avx2 = host.fma = true;
    return host;
}

/// Intel Xeon with AVX-512 and VNNI (Cascade Lake).
pot::HostIsa cascadeLake()
{
    pot::HostIsa host = zen();
    host.avx512f = host.avx512dq = host.avx512bw = host.avx512vl = true;
    host.avx512_vnni = true;
    return host;
}

TEST_F(AotiPackageIsaTest, ReadsTheTargetOfAUmaExport)
{
    const auto target =
        pot::readAotiPackageTarget(package("11_grignard", "cpu", "AVX512 AVX512_VNNI"));
    EXPECT_TRUE(target.metadata_found);
    EXPECT_EQ(target.device, "cpu");
    EXPECT_EQ(target.cpu_isa, (std::vector<std::string>{"AVX512", "AVX512_VNNI"}));
}

TEST_F(AotiPackageIsaTest, AvxFiveTwelvePackageIsRefusedOnZen)
{
    const std::string path = package("11_grignard", "cpu", "AVX512 AVX512_VNNI");
    EXPECT_EQ(pot::missingIsa(pot::readAotiPackageTarget(path), zen()),
              (std::vector<std::string>{"AVX512", "AVX512_VNNI"}));
    try {
        pot::requireAotiPackageRunsOn(path, zen());
        FAIL() << "an AVX-512 package must be refused on an AVX2 host";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find(path), std::string::npos) << message;
        EXPECT_NE(message.find("requires CPU extensions AVX512 AVX512_VNNI"),
                  std::string::npos)
            << message;
        EXPECT_NE(message.find("this host provides AVX2 and lacks AVX512 "
                               "AVX512_VNNI"),
                  std::string::npos)
            << message;
    }
    EXPECT_NO_THROW(pot::requireAotiPackageRunsOn(path, cascadeLake()));
}

TEST_F(AotiPackageIsaTest, AvxTwoPackageRunsOnBothFamilies)
{
    const std::string path = package("14_hydro", "cpu", "AVX2");
    EXPECT_NO_THROW(pot::requireAotiPackageRunsOn(path, zen()));
    EXPECT_NO_THROW(pot::requireAotiPackageRunsOn(path, cascadeLake()));
    EXPECT_THROW(pot::requireAotiPackageRunsOn(path, pot::HostIsa{}),
                 std::runtime_error);
}

TEST_F(AotiPackageIsaTest, UnknownTokensAndMissingMetadataPass)
{
    const std::string future = package("future", "cpu", "AVX10_2");
    EXPECT_EQ(pot::missingIsa(pot::readAotiPackageTarget(future), zen()),
              (std::vector<std::string>{"unknown:AVX10_2"}));
    EXPECT_NO_THROW(pot::requireAotiPackageRunsOn(future, zen()));
    const std::string bare = write("bare.pt2", storedZip({{"m/archive_format", "pt2"}}));
    EXPECT_FALSE(pot::readAotiPackageTarget(bare).metadata_found);
    EXPECT_NO_THROW(pot::requireAotiPackageRunsOn(bare, zen()));
    const std::string text = write("model.pt", "not a zip archive");
    EXPECT_FALSE(pot::readAotiPackageTarget(text).metadata_found);
    EXPECT_NO_THROW(pot::requireAotiPackageRunsOn(text, zen()));
    // The end record survives but the directory it points at does not.
    const std::string whole =
        storedZip({{"m/data/aotinductor/model/c.wrapper_metadata.json",
                    metadata("cpu", "AVX512")}});
    const std::string truncated =
        write("cut.pt2", whole.substr(0, 20) + whole.substr(whole.size() - 22));
    EXPECT_FALSE(pot::readAotiPackageTarget(truncated).metadata_found);
    EXPECT_NO_THROW(pot::requireAotiPackageRunsOn(truncated, zen()));
}

TEST_F(AotiPackageIsaTest, MissingFileThrows)
{
    const std::string absent = (directory_ / "absent.pt2").string();
    EXPECT_THROW(pot::readAotiPackageTarget(absent), std::runtime_error);
    // The host check leaves a missing model to the loader's own report.
    EXPECT_NO_THROW(pot::requireAotiPackageRunsOn(absent, zen()));
}

TEST_F(AotiPackageIsaTest, HostDetectionIsConsistent)
{
    const pot::HostIsa host = pot::HostIsa::detect();
    // AVX-512 subsets imply the foundation; VNNI implies AVX-512.
    if (host.avx512dq || host.avx512bw || host.avx512vl) EXPECT_TRUE(host.avx512f);
    if (host.avx512_vnni) EXPECT_TRUE(host.avx512f);
#if defined(__AVX2__)
    // This binary was compiled for AVX2 and runs, so the host has it.
    EXPECT_TRUE(host.avx2);
#endif
}

}  // namespace
