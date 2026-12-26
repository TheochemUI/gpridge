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
#include <functional>
#include <memory>
#include <rgdesc.hpp>
#include <set>
#include <span>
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

    /// @brief Keep every center and differentiate the moving coordinates.
    static SpeciesEnvironmentKernel::Descriptor forConfiguration(
        const AtomsConfiguration& configuration, double cutoff = 4.0,
        bool gradients = true)
    {
        return configured<AtomicEnvironments>(configuration, cutoff, gradients);
    }

    /// @brief Keep derivative rows indexed by moving Cartesian coordinate.
    static SpeciesEnvironmentKernel::SupportedDescriptor
    forConfigurationSupported(const AtomsConfiguration& configuration,
                              double cutoff = 4.0, bool gradients = true)
    {
        return configured<SupportedAtomicEnvironments>(configuration, cutoff,
                                                       gradients);
    }

    [[nodiscard]] AtomicEnvironments operator()(
        const Eigen::VectorXd& positions, bool gradients = true) const
    {
        return evaluate<AtomicEnvironments>(positions, {}, gradients);
    }

    [[nodiscard]] SupportedAtomicEnvironments supported(
        const Eigen::VectorXd& positions, bool gradients = true) const
    {
        return evaluate<SupportedAtomicEnvironments>(positions, {}, gradients);
    }

private:
    template <class Result>
    static std::function<Result(const Eigen::VectorXd&)> configured(
        const AtomsConfiguration& configuration, double cutoff, bool gradients)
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
        // rgdesc numbers moving atoms in input order. Construct both the
        // mask and the gather list once, in that order, for all GP queries.
        if (moving.size() == static_cast<std::size_t>(atoms))
            return [descriptor, gradients](const Eigen::VectorXd& positions) {
                return descriptor->evaluate<Result>(positions, {}, gradients);
            };

        std::vector<std::uint8_t> mask(static_cast<std::size_t>(atoms), 0u);
        for (const auto atom: moving) mask[static_cast<std::size_t>(atom)] = 1u;
        Eigen::VectorXd fixed = Eigen::Map<const Eigen::VectorXd>(
            configuration.positions.data(), configuration.positions.size());
        return [descriptor, moving = std::move(moving), fixed = std::move(fixed),
                mask = std::move(mask),
                gradients](const Eigen::VectorXd& positions) {
            if (positions.size() !=
                3 * static_cast<Eigen::Index>(moving.size()))
                throw std::invalid_argument(
                    "SOAP query has incompatible Cartesian dimensions");
            Eigen::VectorXd all = fixed;
            for (std::size_t atom = 0; atom < moving.size(); ++atom)
                all.segment<3>(3 * moving[atom]) =
                    positions.segment<3>(3 * static_cast<Eigen::Index>(atom));
            return descriptor->evaluate<Result>(all, mask, gradients);
        };
    }

    static void copyFeatures(Eigen::MatrixXd& values, Eigen::Index center,
                             std::span<const double> features)
    {
        // rgdesc normalizes the power spectrum. Reject missing or invalid
        // features without reducing a second norm over every center.
        const Eigen::Map<const Eigen::RowVectorXd> row(
            features.data(), static_cast<Eigen::Index>(features.size()));
        if (!row.allFinite() || (row.array() == 0.0).all())
            throw std::runtime_error(
                "SOAP environment must have finite nonzero norm");
        values.row(center) = row;
    }

    template <class Result>
    [[nodiscard]] Result evaluate(const Eigen::VectorXd& positions,
                                  std::span<const std::uint8_t> mask,
                                  bool gradients) const
    {
        const auto atoms = atomic_numbers_.size();
        if (positions.size() != 3 * static_cast<Eigen::Index>(atoms) ||
            !positions.allFinite())
            throw std::invalid_argument(
                "SOAP positions must match the element list");

        const std::span<const double> pos(
            positions.data(), static_cast<std::size_t>(positions.size()));
        const auto sys = any_periodic_
                             ? rgdesc::SystemView::triclinic(
                                   pos, cell_row_major_, periodic_,
                                   atomic_numbers_u32_, mask)
                             : rgdesc::SystemView::free(pos, atomic_numbers_u32_,
                                                        mask);
        Result result;
        result.atomic_numbers = atomic_numbers_;
        if (gradients)
            derivatives(sys, result);
        else
            copyValues(result.values, plan_.eval(sys));
        return result;
    }

    void copyValues(Eigen::MatrixXd& values,
                    std::span<const double> flat) const
    {
        const auto atoms = atomic_numbers_.size();
        if (flat.empty() || flat.size() % atoms != 0)
            throw std::runtime_error("invalid rgdesc SOAP feature shape");
        const auto width = flat.size() / atoms;
        values.resize(atoms, width);
        for (std::size_t c = 0; c < atoms; ++c)
            copyFeatures(values, c, flat.subspan(c * width, width));
    }

    void derivatives(const rgdesc::SystemView& sys,
                     AtomicEnvironments& result) const
    {
        const auto env = plan_.eval_with_jacobian(sys);
        copyValues(result.values, env.values);
        if (env.n_dof != 3 * sys.n_moving() ||
            env.jacobian.size() != env.n_dof * env.values.size())
            throw std::runtime_error("invalid rgdesc SOAP Jacobian shape");

        // The row-major feature-by-DOF buffer already has the layout of
        // the column-major DOF-by-feature matrix for each center.
        static_assert(!Eigen::MatrixXd::IsRowMajor);
        const auto width = result.values.cols();
        result.jacobians.reserve(atomic_numbers_.size());
        for (std::size_t c = 0; c < atomic_numbers_.size(); ++c)
            result.jacobians.emplace_back(Eigen::Map<const Eigen::MatrixXd>(
                env.jacobian.data() + c * env.n_dof * width, env.n_dof,
                width));
    }

    void derivatives(const rgdesc::SystemView& sys,
                     SupportedAtomicEnvironments& result) const
    {
        static_assert(gpr::Coord::IsRowMajor);
        const auto atoms = atomic_numbers_.size();
        const auto env = plan_.eval_sparse(sys);
        if (env.n_centers() != atoms || env.d_atom() == 0)
            throw std::runtime_error("invalid rgdesc SOAP feature shape");
        const auto moving = sys.n_moving();
        const auto width = static_cast<Eigen::Index>(env.d_atom());
        result.values.resize(atoms, width);
        result.jacobians.resize(atoms);
        result.dimensions = static_cast<Eigen::Index>(3 * moving);
        result.support.resize(atoms);
        for (std::size_t c = 0; c < atoms; ++c) {
            if (env.center_index(c) != c ||
                env.center_species(c) != atomic_numbers_u32_[c])
                throw std::runtime_error("inconsistent rgdesc SOAP center");
            copyFeatures(result.values, c, env.features(c));
            const auto support = env.support(c);
            auto& jac = result.jacobians[c];
            auto& indices = result.support[c];
            jac.resize(3 * support.size(), width);
            indices.reserve(3 * support.size());

            // rgdesc packs one contiguous [x,y,z] by feature block per
            // neighbor. Isolated moving centers can have a zero self block.
            Eigen::Index rows = 0;
            for (std::size_t k = 0; k < support.size(); ++k) {
                if (support[k] >= moving)
                    throw std::runtime_error("invalid rgdesc SOAP support");
                const auto start = static_cast<Eigen::Index>(3 * support[k]);
                const Eigen::Map<const gpr::Coord> block(
                    env.derivative(c, k, 0).data(), 3, width);
                if (block.isZero(0.0)) continue;
                indices.insert(indices.end(), {start, start + 1, start + 2});
                jac.middleRows<3>(rows) = block;
                rows += 3;
            }
            if (rows != jac.rows()) jac.conservativeResize(rows, width);
        }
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
