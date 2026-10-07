// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#ifndef GPR_PRIOR_POPULATION_PRIOR_H_
#define GPR_PRIOR_POPULATION_PRIOR_H_

#include <Eigen/Core>
#include <cmath>
#include <istream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../../structures/Structures.h"

namespace gpr {
namespace priors {

/// The second level of the length-scale hierarchy: what the campaign has
/// learned about an element pair across cells. Within a run a pair type's
/// log length scale is drawn from a Gaussian whose location and scale are
/// the population's (the median and the scaled median absolute deviation
/// of the cell medians of the final fits, per element pair); a pair type
/// whose element pair the campaign has not fitted keeps the run's own
/// motion scale. Fitted by scripts/population_prior_survey.py of the
/// reproduction repository from the archived final kernels, stored as a
/// text table, and read here. Empirical Bayes: the population is the
/// hyperprior, each run's fit is the level below it.
struct PopulationPairPrior {
    int element_a = 0;
    int element_b = 0;
    int cells = 0;
    double log_length_mu = 0.0;
    double log_length_sigma = 0.0;
};

class PopulationPrior {
public:
    [[nodiscard]] bool empty() const noexcept
    {
        return pairs_.empty();
    }
    [[nodiscard]] std::size_t size() const noexcept
    {
        return pairs_.size();
    }
    void clear()
    {
        pairs_.clear();
    }
    void add(PopulationPairPrior prior)
    {
        if (prior.element_a > prior.element_b)
            std::swap(prior.element_a, prior.element_b);
        for (auto& existing: pairs_) {
            if (existing.element_a == prior.element_a &&
                existing.element_b == prior.element_b) {
                existing = prior;
                return;
            }
        }
        pairs_.push_back(prior);
    }
    /// The entry of an element pair, in either order; null when unseen.
    [[nodiscard]] const PopulationPairPrior* find(int element_a,
                                                  int element_b) const noexcept
    {
        if (element_a > element_b) std::swap(element_a, element_b);
        for (const auto& prior: pairs_)
            if (prior.element_a == element_a && prior.element_b == element_b)
                return &prior;
        return nullptr;
    }
    /// Table rows "Za Zb cells log_length_mu log_length_sigma"; '#' starts
    /// a comment. False on a malformed row.
    bool read(std::istream& input)
    {
        std::string line;
        while (std::getline(input, line)) {
            const auto hash = line.find('#');
            if (hash != std::string::npos) line.erase(hash);
            std::istringstream row(line);
            PopulationPairPrior prior;
            if (!(row >> prior.element_a)) continue;
            if (!(row >> prior.element_b >> prior.cells >>
                  prior.log_length_mu >> prior.log_length_sigma) ||
                !std::isfinite(prior.log_length_mu) ||
                !std::isfinite(prior.log_length_sigma) ||
                prior.log_length_sigma < 0.0)
                return false;
            add(prior);
        }
        return true;
    }
    /// The entry of each active pair type of a configuration (null for a
    /// pair type whose element pair the population has not seen), by the
    /// same walk of the type table the covalent prior uses.
    [[nodiscard]] std::vector<const PopulationPairPrior*> perPairtype(
        const AtomsConfiguration& conf) const
    {
        std::vector<const PopulationPairPrior*> entries(
            static_cast<std::size_t>(conf.n_pt), nullptr);
        if (pairs_.empty() || conf.n_pt <= 0) return entries;
        const Eigen::Index n_types = conf.pairtype.rows();
        std::vector<int> type_to_Z(static_cast<std::size_t>(n_types), -1);
        const auto& types = conf.type.size() == conf.atomicNrs.size()
                                ? conf.type
                                : conf.atoms_mov.type;
        const Eigen::Index count =
            std::min(types.size(), conf.atomicNrs.size());
        for (Eigen::Index atom = 0; atom < count; ++atom) {
            const auto type = static_cast<Eigen::Index>(types.data()[atom]);
            if (type < 0 || type >= n_types) continue;
            if (type_to_Z[static_cast<std::size_t>(type)] == -1)
                type_to_Z[static_cast<std::size_t>(type)] =
                    conf.atomicNrs.data()[atom];
        }
        for (Eigen::Index ti = 0; ti < n_types; ++ti) {
            for (Eigen::Index tj = ti; tj < n_types; ++tj) {
                if (ti >= conf.pairtype.rows() || tj >= conf.pairtype.cols())
                    continue;
                const auto k = static_cast<Eigen::Index>(conf.pairtype(ti, tj));
                if (k < 0 || k >= conf.n_pt) continue;
                const int za = type_to_Z[static_cast<std::size_t>(ti)];
                const int zb = type_to_Z[static_cast<std::size_t>(tj)];
                if (za < 0 || zb < 0) continue;
                if (entries[static_cast<std::size_t>(k)] == nullptr)
                    entries[static_cast<std::size_t>(k)] = find(za, zb);
            }
        }
        return entries;
    }

private:
    std::vector<PopulationPairPrior> pairs_;
};

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_POPULATION_PRIOR_H_
