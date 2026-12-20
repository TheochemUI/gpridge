// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Morse pair prior mean: Teng/Bao first-level force-field prior
// (JCTC 2022 DOI 10.1021/acs.jctc.2c00546; CI-NEB JCTC 2024
// DOI 10.1021/acs.jctc.4c00291). The GP trains on y - m(X) and adds
// m(x*) back at prediction, same residual hook as ZBLPriorMean.
//
// Pair term: V(r) = D_e (1 - exp(-a (r - r_e)))^2, zero at r_e.
// r_e is the Cordero 2008 single-bond radius sum (Dalton Trans. 2832,
// DOI 10.1039/b801115j), the same table CovalentBondPrior already
// ships. D_e = 4 eV and a = 2 /A are a frozen chemical-scale well,
// not a fitted production force field: typical single-bond well and
// Morse range, constructor-overridable, default off.
//
// A C^2 quintic switch kills the pair for r >= 1.5 r_e so non-bonded
// contacts are inert (an all-pairs Morse would pull every contact to
// r_e and collapse the molecule). Compression r < r_e stays on the
// Morse wall at eV scale. The single-bond radius model is experimental;
// multiple-bond environments require a calibrated equilibrium distance.

#ifndef GPR_PRIOR_MORSE_PRIOR_MEAN_H_
#define GPR_PRIOR_MORSE_PRIOR_MEAN_H_

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

#include "../../structures/Structures.h"
#include "CovalentBondPrior.h"
#include "PriorMeanHessian.h"
#include "PriorPairFrame.h"

namespace gpr {
namespace priors {

struct MorsePriorMeanEvaluation {
    double energy = 0.0;
    Eigen::RowVectorXd gradient;
};

class MorsePriorMean {
public:
    using HessianPair = PriorHessianPair;

    static constexpr double kDefaultWellDepthEv = 4.0;
    static constexpr double kDefaultRangePerAngstrom = 2.0;
    static constexpr double kSwitchOnFactor = 1.20;
    static constexpr double kSwitchOffFactor = 1.50;

    explicit MorsePriorMean(
        const AtomsConfiguration& atoms_config,
        double well_depth_ev = kDefaultWellDepthEv,
        double range_per_angstrom = kDefaultRangePerAngstrom)
        : frame_(atoms_config),
          well_depth_ev_(well_depth_ev),
          range_per_angstrom_(range_per_angstrom)
    {
        active_ = well_depth_ev_ > 0.0 && range_per_angstrom_ > 0.0 &&
                  hasActivePair();
    }

    [[nodiscard]] bool active() const noexcept
    {
        return active_;
    }

    template <typename Derived>
    [[nodiscard]] double energy(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        if (!dimensionMatches(positions.size())) return 0.0;
        double out = 0.0;
        visitPairs(
            positions, [&](double pair_energy) { out += pair_energy; },
            [](Eigen::Index, double) {});
        return out;
    }

    template <typename Derived>
    [[nodiscard]] MorsePriorMeanEvaluation evaluate(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        MorsePriorMeanEvaluation out;
        out.gradient = Eigen::RowVectorXd::Zero(positions.size());
        if (!dimensionMatches(positions.size())) return out;
        visitPairs(
            positions, [&](double pair_energy) { out.energy += pair_energy; },
            [&](Eigen::Index component, double value) {
                out.gradient(component) += value;
            });
        return out;
    }

    template <typename Derived>
    [[nodiscard]] std::vector<HessianPair> hessianPairs(
        const Eigen::MatrixBase<Derived>& positions) const
    {
        std::vector<HessianPair> pairs;
        if (!dimensionMatches(positions.size())) return pairs;
        visitPairs(
            positions, [](double) {}, [](Eigen::Index, double) {},
            [&](Eigen::Index first, Eigen::Index second,
                const Eigen::Matrix3d& block) {
                pairs.push_back({first, second, block});
            });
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
        if (!active_ || !dimensionMatches(observation.R.cols())) return;
        // Training rows store one energy per row. calculatePotential stores
        // the energy of every geometry in one row, and a single geometry is
        // both shapes at once.
        const bool energy_column =
            observation.E.rows() == observation.R.rows() &&
            observation.E.cols() >= 1;
        const bool energy_row = observation.E.rows() == 1 &&
                                observation.E.cols() == observation.R.rows();
        const bool gradient = observation.G.rows() == observation.R.rows() &&
                              observation.G.cols() == observation.R.cols();
        if (!gradient || (!energy_column && !energy_row)) return;

        for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
            visitPairs(
                observation.R.row(row),
                [&](double pair_energy) {
                    if (energy_column)
                        observation.E(row, 0) += pair_energy;
                    else
                        observation.E(0, row) += pair_energy;
                },
                [&](Eigen::Index component, double value) {
                    observation.G(row, component) += value;
                });
        }
    }

    [[nodiscard]] static double equilibriumBondLength(int Zi, int Zj) noexcept
    {
        return bond_length_angstrom(Zi, Zj, 1.0);
    }

private:
    [[nodiscard]] bool hasActivePair() const noexcept
    {
        const auto& moving = frame_.moving_numbers;
        const auto bonded = [](int Zi, int Zj) {
            return Zi > 0 && Zj > 0 && equilibriumBondLength(Zi, Zj) > 0.0;
        };
        for (std::size_t i = 0; i < moving.size(); ++i) {
            for (std::size_t j = i + 1; j < moving.size(); ++j)
                if (bonded(moving[i], moving[j])) return true;
            for (int Zk: frame_.fixed_numbers)
                if (bonded(moving[i], Zk)) return true;
        }
        return false;
    }

    [[nodiscard]] bool dimensionMatches(Eigen::Index size) const noexcept
    {
        return active_ && size == frame_.coordinates();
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
        // jx < 0 is a fixed partner: the pair moves atom ix alone.
        frame_.forEachPair(positions, [&](Eigen::Index ix, Eigen::Index jx,
                                          int Zi, int Zj,
                                          const Eigen::Vector3d& delta) {
            const double r_e = equilibriumBondLength(Zi, Zj);
            if (!(r_e > 0.0)) return;

            const double dx = delta.x();
            const double dy = delta.y();
            const double dz = delta.z();
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!(r2 > 0.0) || !std::isfinite(r2)) {
                // Coincident and non-finite pairs are outside the Morse
                // support. Callers detect that as a non-finite energy.
                energy_consumer(std::numeric_limits<double>::infinity());
                const double undefined =
                    std::numeric_limits<double>::quiet_NaN();
                gradient_consumer(ix, undefined);
                gradient_consumer(ix + 1, undefined);
                gradient_consumer(ix + 2, undefined);
                if (jx >= 0) {
                    gradient_consumer(jx, undefined);
                    gradient_consumer(jx + 1, undefined);
                    gradient_consumer(jx + 2, undefined);
                }
                if constexpr (need_hessian)
                    hessian_consumer(ix, jx,
                                     Eigen::Matrix3d::Constant(undefined));
                return;
            }
            const double r = std::sqrt(r2);
            const double r_off = kSwitchOffFactor * r_e;
            if (r >= r_off) return;
            const double r_on = kSwitchOnFactor * r_e;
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
            const double exponent = -range_per_angstrom_ * (r - r_e);
            const double log_well = std::log(well_depth_ev_);
            double pair_energy;
            double dV_dr;
            double d2V_dr2 = 0.0;
            if (exponent <= 0.0 || log_well + 2.0 * exponent < 700.0) {
                const double expo = std::exp(exponent);
                const double d = 1.0 - expo;
                pair_energy = well_depth_ev_ * d * d;
                // dV/dr = 2 De a d (1 - d); V = De d^2, d = 1 - exp(-a(r-re)).
                dV_dr = 2.0 * well_depth_ev_ * range_per_angstrom_ * d * expo;
                // d2V/dr2 = 2 De a^2 expo (2 expo - 1).
                d2V_dr2 = 2.0 * well_depth_ev_ * range_per_angstrom_ *
                          range_per_angstrom_ * expo * (2.0 * expo - 1.0);
            } else {
                const double log_v = log_well + 2.0 * exponent;
                if (!(log_v < 709.0)) {
                    pair_energy = std::numeric_limits<double>::infinity();
                    dV_dr = -std::numeric_limits<double>::infinity();
                    d2V_dr2 = std::numeric_limits<double>::infinity();
                } else {
                    pair_energy = std::exp(log_v);
                    dV_dr = -2.0 * range_per_angstrom_ * pair_energy;
                    d2V_dr2 = 4.0 * range_per_angstrom_ * range_per_angstrom_ *
                              pair_energy;
                }
            }
            energy_consumer(sw * pair_energy);
            const double scale = (sw * dV_dr + dsw_dr * pair_energy) / r;
            const double gx = scale * dx;
            const double gy = scale * dy;
            const double gz = scale * dz;
            gradient_consumer(ix, gx);
            gradient_consumer(ix + 1, gy);
            gradient_consumer(ix + 2, gz);
            if (jx >= 0) {
                gradient_consumer(jx, -gx);
                gradient_consumer(jx + 1, -gy);
                gradient_consumer(jx + 2, -gz);
            }
            if constexpr (need_hessian) {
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
        });
    }

    PriorPairFrame frame_;
    double well_depth_ev_ = kDefaultWellDepthEv;
    double range_per_angstrom_ = kDefaultRangePerAngstrom;
    bool active_ = false;
};

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_MORSE_PRIOR_MEAN_H_
