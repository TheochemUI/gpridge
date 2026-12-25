// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_TESTS_SUPPORT_TEMPORARY_DIRECTORY_H_
#define GPR_TESTS_SUPPORT_TEMPORARY_DIRECTORY_H_

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

namespace gpr_test {

/// @brief A directory of its own below the configured temporary directory,
/// removed with its contents at the end of the scope.
///
/// Fixed names under /tmp are shared by every test process and every user of
/// the machine.
class TemporaryDirectory {
public:
    /// @brief Creates the directory. Its name starts with @p prefix.
    explicit TemporaryDirectory(const std::string& prefix)
    {
        std::string name =
            (std::filesystem::temp_directory_path() / (prefix + "-XXXXXX"))
                .string();
        if (mkdtemp(name.data()) == nullptr)
            throw std::runtime_error("could not create a directory for " +
                                     prefix);
        path_ = name;
    }

    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

    ~TemporaryDirectory()
    {
        if (kept_) return;
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    const std::filesystem::path& path() const
    {
        return path_;
    }

    /// @brief Leaves the directory in place, as evidence of a failure.
    void keep()
    {
        kept_ = true;
    }

private:
    std::filesystem::path path_;
    bool kept_ = false;
};

}  // namespace gpr_test

#endif  // GPR_TESTS_SUPPORT_TEMPORARY_DIRECTORY_H_
