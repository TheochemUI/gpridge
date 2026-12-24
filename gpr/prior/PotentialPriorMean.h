// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Prior mean given by any compiled rgpot potential. The process learns the
// residual of that potential, the delta-learning baseline of Ramakrishnan,
// Rupp, Dral and von Lilienfeld, DOI 10.1021/acs.jctc.5b00099. Away from
// the data the surrogate returns to this mean, which is the role of the
// prior mean in Denzel and Kaestner, DOI 10.1063/1.5017103.

#ifndef GPR_PRIOR_POTENTIAL_PRIOR_MEAN_H_
#define GPR_PRIOR_POTENTIAL_PRIOR_MEAN_H_

#include <Eigen/Core>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../structures/Structures.h"
#include "PriorMeanHessian.h"

namespace pot {
class PotentialWrapper;
}

namespace gpr {
namespace priors {

struct PotentialPriorMeanEvaluation {
    double energy = 0.0;
    Eigen::RowVectorXd gradient;
};

/// @brief Residual prior mean evaluated by one rgpot potential.
///
/// The spec is `NAME` or `NAME:key=value,key=value`. Energy and the
/// Cartesian gradient come from that potential at every call. The gradient
/// is the derivative of the energy, the negation of the forces the
/// potential returns. A query whose length is not the moving coordinates
/// leaves the targets untouched.
class PotentialPriorMean {
public:
    using Evaluation = PotentialPriorMeanEvaluation;
    using HessianPair = PriorHessianPair;

    explicit PotentialPriorMean(const AtomsConfiguration& config,
                                const std::string& spec);
    ~PotentialPriorMean();
    PotentialPriorMean(PotentialPriorMean&&) noexcept;
    PotentialPriorMean& operator=(PotentialPriorMean&&) noexcept;
    PotentialPriorMean(const PotentialPriorMean&) = delete;
    PotentialPriorMean& operator=(const PotentialPriorMean&) = delete;

    /// @brief True when the configuration has moving coordinates.
    [[nodiscard]] bool active() const noexcept;

    /// @brief Spec as supplied, after surrounding whitespace is removed.
    [[nodiscard]] const std::string& spec() const noexcept;

    /// @brief Canonical rgpot name of the spec.
    [[nodiscard]] const std::string& canonicalName() const noexcept;

    /// @brief Parameters after the colon. Empty when the spec is a bare name.
    [[nodiscard]] const std::map<std::string, std::string>& parameters()
        const noexcept;

    /// @brief Potential evaluations performed by this mean.
    [[nodiscard]] std::uint64_t evaluations() const noexcept;

    /// @brief Seconds spent inside those evaluations.
    [[nodiscard]] double seconds() const noexcept;

    template <typename Derived>
    [[nodiscard]] double energy(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        return evaluate(positions).energy;
    }

    template <typename Derived>
    [[nodiscard]] Evaluation evaluate(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        return evaluateLinear(linearize(positions));
    }

    /// @brief Cartesian blocks of a central-difference Hessian.
    ///
    /// Each block is stored with `cartesian` set, so it is added at
    /// (first, second) and is not the relative pair form of the analytic
    /// pair means.
    template <typename Derived>
    [[nodiscard]] std::vector<HessianPair> hessianPairs(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        return hessianLinear(linearize(positions));
    }

    template <typename Derived>
    [[nodiscard]] static Eigen::MatrixXd applyHessianPairs(
        const std::vector<HessianPair>& pairs,
        const Eigen::MatrixBase<Derived>& directions)
    {
        return applyPriorHessianPairs(pairs, directions);
    }

    void subtractFromTargets(const Coord& positions, Eigen::Index energy_count,
                             Eigen::VectorXd& targets) const;
    void addToObservation(Observation& observation) const;

    /// @brief True when energy and forces match the oracle on this geometry.
    ///
    /// The comparison is exact. A match means the residual carries no
    /// information on that geometry. The oracle argument is mutable because
    /// force() records an evaluation; the caller suppresses that count.
    [[nodiscard]] bool matchesOracle(pot::PotentialWrapper& oracle,
                                     const Eigen::VectorXd& geometry) const;

private:
    struct Impl;

    template <typename Derived>
    static Eigen::VectorXd linearize(
        const Eigen::MatrixBase<Derived>& positions)
    {
        Eigen::VectorXd linear(positions.size());
        for (Eigen::Index i = 0; i < positions.size(); ++i)
            linear(i) = positions(i);
        return linear;
    }

    [[nodiscard]] Evaluation evaluateLinear(
        const Eigen::VectorXd& positions) const;
    [[nodiscard]] std::vector<HessianPair> hessianLinear(
        const Eigen::VectorXd& positions) const;

    std::unique_ptr<Impl> impl_;
};

/// @brief True when the spec names the oracle and agrees with it exactly.
///
/// The geometry is the configuration's moving coordinates. A true result
/// means the residual carries no information on that geometry.
[[nodiscard]] bool priorMeanRepeatsOracle(const AtomsConfiguration& config,
                                          const std::string& spec,
                                          const std::string& oracle_potential,
                                          pot::PotentialWrapper& oracle);

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_POTENTIAL_PRIOR_MEAN_H_
