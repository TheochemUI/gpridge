// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// ZBL screened-Coulomb prior mean for residual Gaussian-process targets.
// The constants are the standard universal screening coefficients used by
// Ziegler, Biersack and Littmark. For a recent comparison of repulsive
// interatomic potentials, see Nordlund, Lehtola and Hobler,
// DOI 10.1103/physreva.111.032818. The residual-learning pattern follows
// delta-ML, DOI 10.1021/acs.jctc.5b00099, and physically inspired GP priors,
// DOI 10.1021/acs.jctc.2c00546.
//
// The pair term is multiplied by a C^2 quintic switch that is exactly zero
// for r >= 0.75 * (R_i + R_j) (Cordero single-bond covalent radii) and one
// for r <= 0.55 * (R_i + R_j). Bare ZBL carries eV-scale energy at bonded
// distances (2.9 eV for H-C at 1.1 A, 3.4 eV for C-C at 1.5 A), which
// roughens the residual targets across the whole bonding manifold and
// biases saddles at extrapolation; triple bonds sit near 0.78 of the
// single-bond covalent sum, so the 0.75 cutoff keeps the mean inert on all
// real bonding and active only in the Pauli-wall compression region. The
// switched-baseline construction matches common ML-potential ZBL envelopes.

#ifndef GPR_PRIOR_ZBL_PRIOR_MEAN_H_
#define GPR_PRIOR_ZBL_PRIOR_MEAN_H_

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

#include "../../structures/Structures.h"
#include "PriorMeanHessian.h"

namespace gpr {
namespace priors {

struct ZBLPriorMeanEvaluation {
    double energy = 0.0;
    Eigen::RowVectorXd gradient;
};

class ZBLPriorMean {
public:
    using HessianPair = PriorHessianPair;

    explicit ZBLPriorMean(const AtomsConfiguration& atoms_config)
    {
        atomic_numbers_.reserve(static_cast<std::size_t>(
            std::max<Eigen::Index>(0, atoms_config.atomicNrs.size())));
        for (Eigen::Index i = 0; i < atoms_config.atomicNrs.size(); ++i)
            atomic_numbers_.push_back(
                static_cast<int>(atoms_config.atomicNrs(i)));
        active_ = hasActivePair();
    }

    [[nodiscard]] bool active() const noexcept
    {
        return active_;
    }

    /// Cordero single-bond covalent radius (Angstrom) of atomic number Z.
    [[nodiscard]] static double covalentRadius(int Z) noexcept
    {
        return (Z > 0 && Z < static_cast<int>(kCovalentRadius.size()))
                   ? kCovalentRadius[static_cast<std::size_t>(Z)]
                   : kDefaultCovalentRadius;
    }

    /// Pair distance below which the switched repulsion is nonzero: the
    /// outer edge of the quintic switch, 0.75 of the covalent-radii sum.
    /// Above it the prior mean is exactly inert, so the residual process
    /// carries the whole surface; below it the delta-learning premise ends
    /// and every measured row becomes a Pauli-wall target. The band and the
    /// dimer use it as the per-element-pair contact floor of their domain.
    [[nodiscard]] static double repulsionOnsetRadius(int Zi, int Zj) noexcept
    {
        if (Zi <= 0 || Zj <= 0) return 0.0;
        return kSwitchOffFactor * (covalentRadius(Zi) + covalentRadius(Zj));
    }

    template <typename Derived>
    [[nodiscard]] double energy(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        if (!dimensionMatches(positions.size())) return 0.0;
        double out = 0.0;
        visitPairs(
            positions, [&](double pair_energy) { out += pair_energy; },
            [](Eigen::Index, double) { });
        return out;
    }

    template <typename Derived>
    [[nodiscard]] ZBLPriorMeanEvaluation evaluate(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        ZBLPriorMeanEvaluation out;
        out.gradient = Eigen::RowVectorXd::Zero(positions.size());
        if (!dimensionMatches(positions.size())) return out;
        visitPairs(
            positions, [&](double pair_energy) { out.energy += pair_energy; },
            [&](Eigen::Index component, double value) {
                out.gradient(component) += value;
            });
        return out;
    }

    /// Cartesian pair blocks retain only interactions inside the cutoff.
    template <typename Derived>
    [[nodiscard]] std::vector<HessianPair> hessianPairs(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        std::vector<HessianPair> pairs;
        if (!dimensionMatches(positions.size())) return pairs;
        visitPairs(
            positions, [](double) { }, [](Eigen::Index, double) { },
            [&](Eigen::Index first, Eigen::Index second,
                const Eigen::Matrix3d& block) {
                pairs.push_back({first, second, block});
            });
        return pairs;
    }

    /// Apply physical prior curvature without forming a dense Hessian.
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
        if (!active_ || positions.rows() != energy_count ||
            !dimensionMatches(positions.cols())) {
            return;
        }
        const Eigen::Index required =
            energy_count + positions.rows() * positions.cols();
        if (targets.size() < required) return;

        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            visitPairs(
                positions.row(row),
                [&](double pair_energy) { targets(row) -= pair_energy; },
                [&](Eigen::Index component, double value) {
                    const Eigen::Index target_index =
                        energy_count + row + component * positions.rows();
                    targets(target_index) -= value;
                });
        }
    }

    void addToObservation(Observation& observation) const
    {
        if (!active_ || observation.E.rows() != observation.R.rows() ||
            observation.G.rows() != observation.R.rows() ||
            observation.G.cols() != observation.R.cols() ||
            observation.E.cols() < 1 ||
            !dimensionMatches(observation.R.cols())) {
            return;
        }

        for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
            visitPairs(
                observation.R.row(row),
                [&](double pair_energy) {
                    observation.E(row, 0) += pair_energy;
                },
                [&](Eigen::Index component, double value) {
                    observation.G(row, component) += value;
                });
        }
    }

private:
    static constexpr double kCoulombEvAngstrom = 14.3996454784255;
    static constexpr double kBohrAngstrom = 0.529177210903;
    static constexpr double kScreeningLengthPrefactor = 0.88534;
    static constexpr double kZExponent = 0.23;
    static constexpr std::array<double, 4> kScreeningWeights = {
        0.1818, 0.5099, 0.2802, 0.02817};
    static constexpr std::array<double, 4> kScreeningExponents = {
        3.2, 0.9423, 0.4029, 0.2016};
    // Quintic switch bounds as fractions of the pair covalent-radii sum.
    static constexpr double kSwitchOnFactor = 0.55;
    static constexpr double kSwitchOffFactor = 0.75;
    // Cordero et al. 2008 single-bond covalent radii (Angstrom), Z = 1..36;
    // heavier elements fall back to kDefaultCovalentRadius.
    static constexpr std::array<double, 37> kCovalentRadius = {
        0.0,  0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57,
        0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03,
        1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32,
        1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16};
    static constexpr double kDefaultCovalentRadius = 1.50;

    [[nodiscard]] bool hasActivePair() const noexcept
    {
        for (std::size_t i = 0; i < atomic_numbers_.size(); ++i) {
            if (atomic_numbers_[i] <= 0) continue;
            for (std::size_t j = i + 1; j < atomic_numbers_.size(); ++j) {
                if (atomic_numbers_[j] > 0) return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool dimensionMatches(Eigen::Index size) const noexcept
    {
        return active_ &&
               size == 3 * static_cast<Eigen::Index>(atomic_numbers_.size());
    }

    [[nodiscard]] static double screeningLength(int Zi, int Zj) noexcept
    {
        return kScreeningLengthPrefactor * kBohrAngstrom /
               (std::pow(static_cast<double>(Zi), kZExponent) +
                std::pow(static_cast<double>(Zj), kZExponent));
    }

    template <typename Positions, typename EnergyConsumer,
              typename GradientConsumer,
              typename HessianConsumer = std::nullptr_t>
    void visitPairs(const Positions& positions,
                    EnergyConsumer&& energy_consumer,
                    GradientConsumer&& gradient_consumer,
                    HessianConsumer&& hessian_consumer = nullptr) const
    {
        constexpr bool need_hessian =
            !std::is_same_v<std::decay_t<HessianConsumer>, std::nullptr_t>;
        const std::size_t n_atoms = atomic_numbers_.size();
        for (std::size_t i = 0; i < n_atoms; ++i) {
            const int Zi = atomic_numbers_[i];
            if (Zi <= 0) continue;
            for (std::size_t j = i + 1; j < n_atoms; ++j) {
                const int Zj = atomic_numbers_[j];
                if (Zj <= 0) continue;

                const Eigen::Index ix = static_cast<Eigen::Index>(3 * i);
                const Eigen::Index jx = static_cast<Eigen::Index>(3 * j);
                const double dx = positions(ix) - positions(jx);
                const double dy = positions(ix + 1) - positions(jx + 1);
                const double dz = positions(ix + 2) - positions(jx + 2);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (!(r2 > 0.0)) {
                    energy_consumer(std::numeric_limits<double>::infinity());
                    if constexpr (need_hessian)
                        hessian_consumer(
                            ix, jx,
                            Eigen::Matrix3d::Constant(
                                std::numeric_limits<double>::quiet_NaN()));
                    continue;
                }
                const double r = std::sqrt(r2);
                const double r_cov = covalentRadius(Zi) + covalentRadius(Zj);
                const double r_off = kSwitchOffFactor * r_cov;
                if (r >= r_off) continue;
                const double r_on = kSwitchOnFactor * r_cov;
                double sw = 1.0;
                double dsw_dr = 0.0;
                double d2sw_dr2 = 0.0;
                if (r > r_on) {
                    const double t = (r - r_on) / (r_off - r_on);
                    const double u = 1.0 - t;
                    sw = u * u * u * (1.0 + 3.0 * t + 6.0 * t * t);
                    dsw_dr = -30.0 * t * t * u * u / (r_off - r_on);
                    if constexpr (need_hessian)
                        d2sw_dr2 = -60.0 * t * u * (1.0 - 2.0 * t) /
                                   ((r_off - r_on) * (r_off - r_on));
                }
                const double a = screeningLength(Zi, Zj);
                const double x = r / a;
                double phi = 0.0;
                double dphi_dx = 0.0;
                double d2phi_dx2 = 0.0;
                for (std::size_t k = 0; k < kScreeningWeights.size(); ++k) {
                    const double term = kScreeningWeights[k] *
                                        std::exp(-kScreeningExponents[k] * x);
                    phi += term;
                    dphi_dx -= kScreeningExponents[k] * term;
                    if constexpr (need_hessian)
                        d2phi_dx2 += kScreeningExponents[k] *
                                     kScreeningExponents[k] * term;
                }
                const double prefactor = kCoulombEvAngstrom *
                                         static_cast<double>(Zi) *
                                         static_cast<double>(Zj);
                const double pair_energy = prefactor * phi / r;
                energy_consumer(sw * pair_energy);

                const double dV_dr =
                    prefactor * (dphi_dx / (a * r) - phi / (r * r));
                const double scale = (sw * dV_dr + dsw_dr * pair_energy) / r;
                const double gx = scale * dx;
                const double gy = scale * dy;
                const double gz = scale * dz;
                gradient_consumer(ix, gx);
                gradient_consumer(ix + 1, gy);
                gradient_consumer(ix + 2, gz);
                gradient_consumer(jx, -gx);
                gradient_consumer(jx + 1, -gy);
                gradient_consumer(jx + 2, -gz);
                if constexpr (need_hessian) {
                    const double d2V_dr2 =
                        prefactor *
                        (d2phi_dx2 / (a * a * r) - 2.0 * dphi_dx / (a * r2) +
                         2.0 * phi / (r2 * r));
                    const double radial_curvature = sw * d2V_dr2 +
                                                    2.0 * dsw_dr * dV_dr +
                                                    d2sw_dr2 * pair_energy;
                    const Eigen::Vector3d direction(dx / r, dy / r, dz / r);
                    const Eigen::Matrix3d block =
                        scale * Eigen::Matrix3d::Identity() +
                        (radial_curvature - scale) * direction *
                            direction.transpose();
                    hessian_consumer(ix, jx, block);
                }
            }
        }
    }

    std::vector<int> atomic_numbers_;
    bool active_ = false;
};

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_ZBL_PRIOR_MEAN_H_
