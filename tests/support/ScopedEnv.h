// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_TESTS_SUPPORT_SCOPED_ENV_H_
#define GPR_TESTS_SUPPORT_SCOPED_ENV_H_

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace gpr_test {

/// @brief Restore a test's process variable, including the unset state.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name)
    {
        if (const char* old = std::getenv(name)) {
            had_ = true;
            old_ = old;
        }
        if (::setenv(name, value, 1) != 0)
            throw std::runtime_error("cannot set " + name_);
    }
    ~ScopedEnv()
    {
        if (had_)
            ::setenv(name_.c_str(), old_.c_str(), 1);
        else
            ::unsetenv(name_.c_str());
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    std::string name_;
    std::string old_;
    bool had_ = false;
};

}  // namespace gpr_test

#endif  // GPR_TESTS_SUPPORT_SCOPED_ENV_H_
