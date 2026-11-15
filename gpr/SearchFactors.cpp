// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "SearchFactors.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace gpr {
namespace {

SearchFactors& mutableSearchFactors() noexcept
{
    static SearchFactors factors;
    return factors;
}

[[nodiscard]] double requirePositive(const std::string& key, double value)
{
    if (!(std::isfinite(value) && value > 0.0)) {
        throw std::runtime_error(key + " must be finite and positive");
    }
    return value;
}

}  // namespace

const SearchFactors& searchFactors() noexcept
{
    return mutableSearchFactors();
}

void loadSearchFactors(const std::string& path)
{
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot read search factors from " + path);
    }
    std::unordered_map<std::string, double> values;
    std::string line;
    while (std::getline(input, line)) {
        const auto mark = line.find_first_not_of(" \t\r");
        if (mark == std::string::npos || line[mark] == '#') continue;
        const auto split = line.find('=', mark);
        if (split == std::string::npos) {
            throw std::runtime_error("search factor line has no '=': " + line);
        }
        const std::string key = line.substr(mark, split - mark);
        const std::string text = line.substr(split + 1);
        std::istringstream reader(text);
        double value = 0.0;
        reader >> value;
        if (!reader || !(std::isfinite(value))) {
            throw std::runtime_error("search factor " + key +
                                     " is not a finite number");
        }
        if (!values.emplace(key, value).second) {
            throw std::runtime_error("duplicate search factor " + key);
        }
    }

    SearchFactors factors;
    const auto take = [&](const char* key, double& slot, bool positive) {
        const auto found = values.find(key);
        if (found == values.end()) return;
        slot = positive ? requirePositive(key, found->second) : found->second;
        values.erase(found);
    };
    take("resolution", factors.resolution, true);
    take("kernel_support", factors.kernel_support, true);
    take("refit_evidence_nats", factors.refit_evidence_nats, true);
    take("barrier_spread", factors.barrier_spread, true);
    take("rotation_resolution", factors.rotation_resolution, true);
    take("unc_convergence", factors.unc_convergence, true);
    if (!values.empty()) {
        throw std::runtime_error("unknown search factor " +
                                 values.begin()->first);
    }
    mutableSearchFactors() = factors;
}

}  // namespace gpr
