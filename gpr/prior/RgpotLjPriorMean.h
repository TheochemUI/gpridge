// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Lennard-Jones prior mean evaluated by rgpot's public pair kernel
// (rgpot_lj_pair). The GP trains on y - ρ m(x) and adds ρ m(x*) back,
// the scalar autoregressive form of Kennedy and O'Hagan (Biometrika 87,
// 1, 2000) with an analytic low fidelity: a second GP on m would see no
// noise. ρ is the least-squares scale of the centered training energies
// onto m, refit whenever the residual is formed. A scale that is not
// finite, or a prior that does not move across the training set, stays
// disengaged so a caller can keep another prior.
//
// σ_i = 2 R_i / 2^(1/6) with R_i the Cordero covalent radius, so the
// pair minimum sits at R_i + R_j. ε = 1 eV is absorbed into ρ.
// Minimum-image pair vectors come from PriorPairFrame; the kernel does
// not. EMT is not used: its parameter set is a metal, and these searches
// are molecules.

#ifndef GPR_PRIOR_RGPOT_LJ_PRIOR_MEAN_H_
#define GPR_PRIOR_RGPOT_LJ_PRIOR_MEAN_H_

#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <vector>

#include "rgpot/ReducedPair/ReducedPair.hpp"

#include "../../structures/Structures.h"
#include "CovalentBondPrior.h"
#include "PriorMeanHessian.h"
#include "PriorPairFrame.h"

namespace gpr {
namespace priors {

struct RgpotLjPriorMeanEvaluation {
    double energy = 0.0;
    Eigen::RowVectorXd gradient;
};

class RgpotLjPriorMean {
public:
    using HessianPair = PriorHessianPair;

    explicit RgpotLjPriorMean(const AtomsConfiguration& atoms_config)
        : frame_(atoms_config)
    {
        active_ = false;
        const auto usable = [](int Z) {
            return cordero_radius_angstrom(Z) > 0.0;
        };
        for (int Z: frame_.moving_numbers)
            if (usable(Z)) active_ = true;
        if (!active_) {
            for (int Z: frame_.fixed_numbers)
                if (usable(Z)) active_ = true;
        }
    }

    [[nodiscard]] bool active() const noexcept
    {
        return active_;
    }

    /// True once a training set has produced a finite nonzero scale.
    [[nodiscard]] bool engaged() const noexcept
    {
        return active_ && std::isfinite(scale_) && scale_ != 0.0;
    }

    [[nodiscard]] double scale() const noexcept
    {
        return engaged() ? scale_ : 0.0;
    }

    /// Least-squares ρ of the centered energies onto the unscaled
    /// Lennard-Jones energies. Fewer than two rows, or a prior that is
    /// flat on the set, leaves the mean disengaged.
    void fitScale(const Coord& positions, Eigen::Index energy_count,
                  const Eigen::VectorXd& energies) const
    {
        scale_ = 0.0;
        if (!active_ || positions.rows() != energy_count || energy_count < 2 ||
            energies.size() < energy_count ||
            !dimensionMatches(positions.cols()))
            return;
        double sum_e = 0.0;
        double sum_m = 0.0;
        std::vector<double> raw(static_cast<std::size_t>(energy_count));
        for (Eigen::Index row = 0; row < energy_count; ++row) {
            if (!std::isfinite(energies(row))) return;
            raw[static_cast<std::size_t>(row)] =
                unscaledEnergy(positions.row(row));
            if (!std::isfinite(raw[static_cast<std::size_t>(row)])) return;
            sum_e += energies(row);
            sum_m += raw[static_cast<std::size_t>(row)];
        }
        const double n = static_cast<double>(energy_count);
        const double mean_e = sum_e / n;
        const double mean_m = sum_m / n;
        double cov = 0.0;
        double var = 0.0;
        for (Eigen::Index row = 0; row < energy_count; ++row) {
            const double dm = raw[static_cast<std::size_t>(row)] - mean_m;
            cov += (energies(row) - mean_e) * dm;
            var += dm * dm;
        }
        if (!(var > 1.0e-12)) return;
        const double fitted = cov / var;
        if (!std::isfinite(fitted)) return;
        scale_ = fitted;
    }

    template <typename Derived>
    [[nodiscard]] double energy(const Eigen::MatrixBase<Derived>& positions) const
    {
        if (!engaged() || !dimensionMatches(positions.size())) return 0.0;
        return scale_ * unscaledEnergy(positions);
    }

    template <typename Derived>
    [[nodiscard]] RgpotLjPriorMeanEvaluation evaluate(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        RgpotLjPriorMeanEvaluation out;
        out.gradient = Eigen::RowVectorXd::Zero(positions.size());
        if (!engaged() || !dimensionMatches(positions.size())) return out;
        double raw = 0.0;
        accumulate(positions, scale_, raw, &out.gradient, nullptr);
        out.energy = raw;
        return out;
    }

    template <typename Derived>
    [[nodiscard]] std::vector<HessianPair> hessianPairs(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        std::vector<HessianPair> pairs;
        if (!engaged() || !dimensionMatches(positions.size())) return pairs;
        double raw = 0.0;
        accumulate(positions, scale_, raw, nullptr, &pairs);
        return pairs;
    }

    [[nodiscard]] static Eigen::MatrixXd applyHessianPairs(
        const std::vector<HessianPair>& pairs,
        const Eigen::MatrixBase<Eigen::MatrixXd>& directions)
    {
        return applyPriorHessianPairs(pairs, directions);
    }

    template <typename Derived>
    [[nodiscard]] static Eigen::MatrixXd applyHessianPairs(
        const std::vector<HessianPair>& pairs,
        const Eigen::MatrixBase<Derived>& directions)
    {
        return applyPriorHessianPairs(pairs, directions);
    }

    void subtractFromTargets(const Coord& positions, Eigen::Index energy_count,
                             Eigen::VectorXd& targets) const
    {
        if (!engaged() || positions.rows() != energy_count ||
            !dimensionMatches(positions.cols()))
            return;
        const Eigen::Index required =
            energy_count + positions.rows() * positions.cols();
        if (targets.size() < required) return;
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            double raw = 0.0;
            Eigen::RowVectorXd gradient =
                Eigen::RowVectorXd::Zero(positions.cols());
            accumulate(positions.row(row), scale_, raw, &gradient, nullptr);
            targets(row) -= raw;
            for (Eigen::Index component = 0; component < positions.cols();
                 ++component) {
                const Eigen::Index target_index =
                    energy_count + row + component * positions.rows();
                targets(target_index) -= gradient(component);
            }
        }
    }

    void addToObservation(Observation& observation) const
    {
        if (!engaged() || observation.E.rows() != observation.R.rows() ||
            observation.G.rows() != observation.R.rows() ||
            observation.G.cols() != observation.R.cols() ||
            observation.E.cols() < 1 || !dimensionMatches(observation.R.cols()))
            return;
        for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
            double raw = 0.0;
            Eigen::RowVectorXd gradient =
                Eigen::RowVectorXd::Zero(observation.R.cols());
            accumulate(observation.R.row(row), scale_, raw, &gradient, nullptr);
            observation.E(row, 0) += raw;
            observation.G.row(row) += gradient;
        }
    }

    /// Lennard-Jones σ of one atom, Angstrom. Zero when Z has no radius.
    [[nodiscard]] static double atomSigma(int Z) noexcept
    {
        const double radius = cordero_radius_angstrom(Z);
        if (!(radius > 0.0)) return 0.0;
        return 2.0 * radius / std::pow(2.0, 1.0 / 6.0);
    }

private:
    [[nodiscard]] bool dimensionMatches(Eigen::Index size) const noexcept
    {
        return active_ && size == frame_.coordinates();
    }

    template <typename Derived>
    [[nodiscard]] double unscaledEnergy(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        double raw = 0.0;
        Eigen::RowVectorXd unused;
        accumulate(positions, 1.0, raw, nullptr, nullptr);
        return raw;
    }

    template <typename Derived>
    void accumulate(const Eigen::MatrixBase<Derived>& positions, double scale,
                    double& energy, Eigen::RowVectorXd* gradient,
                    std::vector<HessianPair>* pairs) const
    {
        frame_.forEachPair(
            positions, [&](Eigen::Index ix, Eigen::Index jx, int Zi, int Zj,
                           const Eigen::Vector3d& delta) {
                const double sigma_i = atomSigma(Zi);
                const double sigma_j = atomSigma(Zj);
                const double sigma = 0.5 * (sigma_i + sigma_j);
                const double r2 = delta.squaredNorm();
                if (!(sigma > 0.0) || !(r2 > 0.0)) return;
                double pair_energy = 0.0;
                double coef = 0.0;
                double curvature = 0.0;
                if (rgpot_lj_pair(1.0, sigma, r2, &pair_energy, &coef,
                                  &curvature) != 0 ||
                    !std::isfinite(pair_energy) || !std::isfinite(coef) ||
                    !std::isfinite(curvature))
                    return;
                energy += scale * pair_energy;
                if (gradient != nullptr) {
                    const Eigen::RowVector3d force =
                        (scale * coef * delta).transpose();
                    gradient->segment(ix, 3) += force;
                    if (jx >= 0) gradient->segment(jx, 3) -= force;
                }
                if (pairs != nullptr) {
                    const double r = std::sqrt(r2);
                    const Eigen::Vector3d direction = delta / r;
                    const Eigen::Matrix3d block =
                        (scale * coef) * Eigen::Matrix3d::Identity() +
                        (scale * (curvature - coef)) * direction *
                            direction.transpose();
                    pairs->push_back({ix, jx, block});
                }
            });
    }

    PriorPairFrame frame_;
    bool active_ = false;
    mutable double scale_ = 0.0;
};

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_RGPOT_LJ_PRIOR_MEAN_H_
