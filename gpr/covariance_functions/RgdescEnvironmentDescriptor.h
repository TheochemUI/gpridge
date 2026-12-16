// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_RGDESCENVIRONMENTDESCRIPTOR_H_
#define GPR_RGDESCENVIRONMENTDESCRIPTOR_H_

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <rgdesc.hpp>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../structures/Structures.h"
#include "../auxiliary/MinImage.h"
#include "SpeciesEnvironmentKernel.h"

namespace gpr {

/// Normalized, species-resolved SOAP environments and exact analytic Cartesian
/// position derivatives backed by pure-Rust `rgdesc` (zero featomic/CMake/
/// metatensor overhead).
///
/// The element vocabulary is fixed for the lifetime of the descriptor, so
/// crossing a neighbor cutoff cannot change the covariance feature layout.
class RgdescEnvironmentDescriptor {
public:
    RgdescEnvironmentDescriptor(
        std::vector<int> atomic_numbers, double cutoff = 4.0,
        const Eigen::Matrix3d& cell = Eigen::Matrix3d::Zero(),
        std::array<bool, 3> periodic = {false, false, false},
        std::uint32_t max_radial = 5, std::uint32_t max_angular = 4,
        double gaussian_width = 0.3)
        : atomic_numbers_(std::move(atomic_numbers)),
          cell_(cell),
          periodic_(periodic)
    {
        if (atomic_numbers_.empty())
            throw std::invalid_argument(
                "rgdesc SOAP requires at least one atom");
        if (!(cutoff > 0.0) || !std::isfinite(cutoff))
            throw std::invalid_argument(
                "rgdesc SOAP cutoff must be finite and positive");
        if (!cell_.allFinite())
            throw std::invalid_argument("rgdesc SOAP cell must be finite");
        std::set<std::uint32_t> species;
        atomic_numbers_u32_.reserve(atomic_numbers_.size());
        for (const int z: atomic_numbers_) {
            if (z <= 0 || z > 118)
                throw std::invalid_argument(
                    "rgdesc SOAP requires valid element identities");
            const auto zu = static_cast<std::uint32_t>(z);
            atomic_numbers_u32_.push_back(zu);
            species.insert(zu);
        }
        species_vocab_.assign(species.begin(), species.end());

        rgdesc_soap_config_t cfg = rgdesc_soap_config_default();
        cfg.cutoff = cutoff;
        cfg.smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE;
        cfg.smoothing_width = std::min(0.5, cutoff);
        cfg.radial_basis = RGDESC_RADIAL_GTO;
        cfg.gaussian_width = gaussian_width;
        cfg.max_radial = max_radial;
        cfg.max_angular = max_angular;
        cfg.include_l0 = 1u;
        cfg.off_diagonal_sqrt2 = 1u;
        cfg.center_atom_weight = 1.0;
        cfg.aggregation = RGDESC_AGG_PER_ATOM;
        cfg.normalization = RGDESC_NORM_L2_UNIT;
        cfg.species_vocab = species_vocab_.data();
        cfg.n_species = species_vocab_.size();
        plan_ = rgdesc::Plan::soap(cfg);

        any_periodic_ = periodic_[0] || periodic_[1] || periodic_[2];
        if (any_periodic_) {
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    cell_row_major_[static_cast<std::size_t>(3 * row + col)] =
                        cell_(row, col);
        }
    }

    /// Keep frozen environments in the energy sum while differentiating only
    /// the moving Cartesian coordinates supplied by the GP. With gradients
    /// disabled, values and species retain their layout and jacobians is empty.
    static SpeciesEnvironmentKernel::Descriptor forConfiguration(
        const AtomsConfiguration& configuration, double cutoff = 4.0,
        bool gradients = true)
    {
        auto supported =
            forConfigurationSupported(configuration, cutoff, gradients);
        return [supported =
                    std::move(supported)](const Eigen::VectorXd& positions) {
            return denseEnvironments(supported(positions));
        };
    }

    /// Cartesian derivatives retain their original moving-coordinate indices
    /// without allocating absent rows for each atomic environment.
    static SpeciesEnvironmentKernel::SupportedDescriptor
    forConfigurationSupported(const AtomsConfiguration& configuration,
                              double cutoff = 4.0, bool gradients = true)
    {
        const Eigen::Index atoms = configuration.atomicNrs.size();
        const bool all_moving = configuration.atoms_mov.type.size() == atoms &&
                                configuration.is_frozen.size() == 0;
        if (atoms == 0 ||
            (!all_moving && (configuration.positions.size() != 3 * atoms ||
                             configuration.is_frozen.size() != atoms)))
            throw std::invalid_argument(
                "SOAP requires atomic numbers and frozen-atom flags");
        std::vector<int> numbers(static_cast<std::size_t>(atoms));
        std::vector<Eigen::Index> moving;
        for (Eigen::Index atom = 0; atom < atoms; ++atom) {
            numbers[static_cast<std::size_t>(atom)] =
                configuration.atomicNrs.data()[atom];
            if (all_moving ||
                configuration.is_frozen.data()[atom] == MOVING_ATOM)
                moving.push_back(atom);
        }
        if (moving.empty() ||
            moving.size() !=
                static_cast<std::size_t>(configuration.atoms_mov.type.size()))
            throw std::invalid_argument(
                "SOAP moving-atom order does not match the GP");
        Eigen::Matrix3d cell = Eigen::Matrix3d::Zero();
        std::array<bool, 3> periodic{false, false, false};
        if (geometry::cellIsMicLattice(configuration.cell)) {
            for (int axis = 0; axis < 3; ++axis) {
                for (int other = 0; other < 3; ++other)
                    cell(axis, other) = configuration.cell[3 * axis + other];
                periodic[static_cast<std::size_t>(axis)] =
                    cell.row(axis).squaredNorm() > 0.0;
            }
        }
        auto descriptor = std::make_shared<RgdescEnvironmentDescriptor>(
            std::move(numbers), cutoff, cell, periodic);
        Eigen::VectorXd fixed = Eigen::VectorXd::Zero(3 * atoms);
        if (configuration.positions.size() == 3 * atoms)
            fixed = Eigen::Map<const Eigen::VectorXd>(
                configuration.positions.data(), configuration.positions.size());
        return [descriptor, moving = std::move(moving), fixed,
                gradients](const Eigen::VectorXd& positions) {
            if (positions.size() !=
                3 * static_cast<Eigen::Index>(moving.size()))
                throw std::invalid_argument(
                    "SOAP query has incompatible Cartesian dimensions");
            Eigen::VectorXd all = fixed;
            for (std::size_t atom = 0; atom < moving.size(); ++atom)
                all.segment<3>(3 * moving[atom]) =
                    positions.segment<3>(3 * static_cast<Eigen::Index>(atom));
            return descriptor->evaluate(all, moving, gradients);
        };
    }

    [[nodiscard]] AtomicEnvironments operator()(
        const Eigen::VectorXd& positions, bool gradients = true) const
    {
        return denseEnvironments(supported(positions, gradients));
    }

    [[nodiscard]] SupportedAtomicEnvironments supported(
        const Eigen::VectorXd& positions, bool gradients = true) const
    {
        std::vector<Eigen::Index> atoms;
        if (gradients) {
            atoms.resize(atomic_numbers_.size());
            std::iota(atoms.begin(), atoms.end(), Eigen::Index{0});
        }
        return evaluate(positions, atoms, gradients);
    }

private:
    [[nodiscard]] SupportedAtomicEnvironments evaluate(
        const Eigen::VectorXd& positions,
        const std::vector<Eigen::Index>& derivative_atoms, bool gradients) const
    {
        const auto n_atoms = static_cast<Eigen::Index>(atomic_numbers_.size());
        if (positions.size() != 3 * n_atoms || !positions.allFinite())
            throw std::invalid_argument(
                "SOAP positions must match the element list");

        std::vector<std::uint8_t> moving_mask;
        if (gradients) {
            moving_mask.assign(static_cast<std::size_t>(n_atoms), 0u);
            for (const Eigen::Index atom: derivative_atoms) {
                if (atom < 0 || atom >= n_atoms)
                    throw std::invalid_argument(
                        "SOAP derivative atom index out of range");
                moving_mask[static_cast<std::size_t>(atom)] = 1u;
            }
        }

        const std::span<const double> pos_span(
            positions.data(), static_cast<std::size_t>(positions.size()));
        const std::span<const std::uint32_t> z_span(
            atomic_numbers_u32_.data(), atomic_numbers_u32_.size());
        const std::span<const std::uint8_t> mask_span =
            gradients ? std::span<const std::uint8_t>(moving_mask.data(),
                                                      moving_mask.size())
                      : std::span<const std::uint8_t>{};

        const rgdesc::SystemView sys =
            any_periodic_
                ? rgdesc::SystemView::triclinic(pos_span, cell_row_major_,
                                                periodic_, z_span, mask_span)
                : rgdesc::SystemView::free(pos_span, z_span, mask_span);

        SupportedAtomicEnvironments result;
        result.atomic_numbers = atomic_numbers_;

        if (!gradients) {
            const std::vector<double> vals = plan_.eval(sys);
            if (vals.empty() ||
                vals.size() % static_cast<std::size_t>(n_atoms) != 0u)
                throw std::runtime_error(
                    "rgdesc SOAP output dimension does not divide n_atoms");
            const auto n_features = static_cast<Eigen::Index>(
                vals.size() / static_cast<std::size_t>(n_atoms));
            result.values.resize(n_atoms, n_features);
            for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
                for (Eigen::Index f = 0; f < n_features; ++f) {
                    result.values(atom, f) = vals[static_cast<std::size_t>(
                        atom * n_features + f)];
                }
            }
            return result;
        }

        const rgdesc::EvalResult eval_res = plan_.eval_with_jacobian(sys);
        if (eval_res.dim == 0u ||
            eval_res.dim % static_cast<std::size_t>(n_atoms) != 0u)
            throw std::runtime_error(
                "rgdesc SOAP output dimension does not divide n_atoms");
        const auto n_features = static_cast<Eigen::Index>(
            eval_res.dim / static_cast<std::size_t>(n_atoms));
        const auto n_dof = static_cast<Eigen::Index>(eval_res.n_dof);
        if (n_dof != 3 * static_cast<Eigen::Index>(derivative_atoms.size()))
            throw std::runtime_error(
                "rgdesc SOAP Jacobian DOF mismatch with moving atoms");

        result.values.resize(n_atoms, n_features);
        result.dimensions = n_dof;
        result.support.resize(static_cast<std::size_t>(n_atoms));
        result.jacobians.reserve(static_cast<std::size_t>(n_atoms));

        // Build exact mapping from rgdesc's ascending moving-atom order back
        // to the caller's derivative_atoms index order.
        std::vector<Eigen::Index> asc_to_caller;
        asc_to_caller.reserve(derivative_atoms.size());
        std::vector<Eigen::Index> atom_to_caller(
            static_cast<std::size_t>(n_atoms), -1);
        for (std::size_t idx = 0; idx < derivative_atoms.size(); ++idx) {
            atom_to_caller[static_cast<std::size_t>(derivative_atoms[idx])] =
                static_cast<Eigen::Index>(idx);
        }
        for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
            if (moving_mask[static_cast<std::size_t>(atom)] != 0u) {
                asc_to_caller.push_back(
                    atom_to_caller[static_cast<std::size_t>(atom)]);
            }
        }

        const Eigen::Index n_mov =
            static_cast<Eigen::Index>(derivative_atoms.size());
        for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
            const std::size_t base =
                static_cast<std::size_t>(atom * n_features);
            for (Eigen::Index f = 0; f < n_features; ++f) {
                result.values(atom, f) =
                    eval_res.values[base + static_cast<std::size_t>(f)];
            }
            const double norm = result.values.row(atom).norm();
            if (!(norm > 0.0) || !std::isfinite(norm))
                throw std::runtime_error(
                    "SOAP environment must have finite nonzero norm");

            // Identify active moving-atom support rows (nonzero Jacobian rows)
            // so SupportedAtomicEnvironments stays sparse without copying
            // identically-zero rows for out-of-cutoff atoms.
            std::vector<std::pair<Eigen::Index, Eigen::Index>> active_cols;
            active_cols.reserve(static_cast<std::size_t>(n_mov));
            for (Eigen::Index m = 0; m < n_mov; ++m) {
                bool nonzero = false;
                for (Eigen::Index f = 0; f < n_features && !nonzero; ++f) {
                    const std::size_t row = base + static_cast<std::size_t>(f);
                    for (Eigen::Index xyz = 0; xyz < 3; ++xyz) {
                        if (eval_res.jac(
                                row, static_cast<std::size_t>(3 * m + xyz)) !=
                            0.0) {
                            nonzero = true;
                            break;
                        }
                    }
                }
                if (nonzero) {
                    active_cols.emplace_back(
                        asc_to_caller[static_cast<std::size_t>(m)], m);
                }
            }
            std::sort(active_cols.begin(), active_cols.end(),
                      [](const auto& a, const auto& b) {
                          return a.first < b.first;
                      });

            auto& sup = result.support[static_cast<std::size_t>(atom)];
            sup.reserve(3 * active_cols.size());
            Eigen::MatrixXd jac(3 * static_cast<Eigen::Index>(active_cols.size()),
                                n_features);
            for (std::size_t s = 0; s < active_cols.size(); ++s) {
                const Eigen::Index caller_m = active_cols[s].first;
                const Eigen::Index rgdesc_m = active_cols[s].second;
                for (Eigen::Index xyz = 0; xyz < 3; ++xyz) {
                    sup.push_back(3 * caller_m + xyz);
                    const Eigen::Index out_row =
                        3 * static_cast<Eigen::Index>(s) + xyz;
                    const std::size_t col =
                        static_cast<std::size_t>(3 * rgdesc_m + xyz);
                    for (Eigen::Index f = 0; f < n_features; ++f) {
                        jac(out_row, f) = eval_res.jac(
                            base + static_cast<std::size_t>(f), col);
                    }
                }
            }
            result.jacobians.push_back(std::move(jac));
        }
        return result;
    }

    static AtomicEnvironments denseEnvironments(
        SupportedAtomicEnvironments rows)
    {
        AtomicEnvironments result;
        result.atomic_numbers = std::move(rows.atomic_numbers);
        result.values = std::move(rows.values);
        result.jacobians.reserve(rows.jacobians.size());
        for (std::size_t atom = 0; atom < rows.jacobians.size(); ++atom) {
            Eigen::MatrixXd dense =
                Eigen::MatrixXd::Zero(rows.dimensions, result.values.cols());
            for (std::size_t row = 0; row < rows.support[atom].size(); ++row)
                dense.row(rows.support[atom][row]) =
                    rows.jacobians[atom].row(static_cast<Eigen::Index>(row));
            result.jacobians.push_back(std::move(dense));
        }
        return result;
    }

    std::vector<int> atomic_numbers_;
    std::vector<std::uint32_t> atomic_numbers_u32_;
    std::vector<std::uint32_t> species_vocab_;
    Eigen::Matrix3d cell_;
    std::array<bool, 3> periodic_;
    bool any_periodic_ = false;
    std::array<double, 9> cell_row_major_{};
    rgdesc::Plan plan_;
};

}  // namespace gpr

#endif  // GPR_RGDESCENVIRONMENTDESCRIPTOR_H_
