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
#include <string>
#include <utility>
#include <vector>

#include "../../structures/Structures.h"
#include "../auxiliary/MinImage.h"
#include "SpeciesEnvironmentKernel.h"

namespace gpr {

/// @brief Normalized, species-resolved SOAP or ACE (nu=3) per-atom
/// environments and exact analytic Cartesian position derivatives backed by
/// pure-Rust `rgdesc`.
///
/// The element vocabulary is fixed for the lifetime of the descriptor, so
/// crossing a neighbor cutoff cannot change the covariance feature layout.
class RgdescEnvironmentDescriptor {
public:
    /// @brief Atomic descriptor expansion evaluated per center.
    enum class Kind { Soap, Ace };

    /// @brief Construct a per-atom L2-normalized SOAP or ACE descriptor plan.
    RgdescEnvironmentDescriptor(
        std::vector<int> atomic_numbers, double cutoff = 4.0,
        const Eigen::Matrix3d& cell = Eigen::Matrix3d::Zero(),
        std::array<bool, 3> periodic = {false, false, false},
        std::uint32_t max_radial = 5, std::uint32_t max_angular = 4,
        double gaussian_width = 0.3, Kind kind = Kind::Soap)
        : kind_(kind),
          atomic_numbers_(std::move(atomic_numbers)),
          cell_(cell),
          periodic_(periodic)
    {
        const char* tag = (kind_ == Kind::Ace) ? "rgdesc ACE" : "rgdesc SOAP";
        if (atomic_numbers_.empty())
            throw std::invalid_argument(std::string(tag) +
                                        " requires at least one atom");
        if (!(cutoff > 0.0) || !std::isfinite(cutoff))
            throw std::invalid_argument(std::string(tag) +
                                        " cutoff must be finite and positive");
        if (!cell_.allFinite())
            throw std::invalid_argument(std::string(tag) +
                                        " cell must be finite");
        std::set<std::uint32_t> species;
        atomic_numbers_u32_.reserve(atomic_numbers_.size());
        for (const int z: atomic_numbers_) {
            if (z <= 0 || z > 118)
                throw std::invalid_argument(
                    std::string(tag) + " requires valid element identities");
            const auto zu = static_cast<std::uint32_t>(z);
            atomic_numbers_u32_.push_back(zu);
            species.insert(zu);
        }
        species_vocab_.assign(species.begin(), species.end());

        if (kind_ == Kind::Ace) {
            rgdesc_ace_config_t cfg = rgdesc_ace_config_default();
            cfg.cutoff = cutoff;
            cfg.smoothing_kind = RGDESC_SMOOTHING_SHIFTED_COSINE;
            cfg.smoothing_width = std::min(0.5, cutoff);
            cfg.radial_basis = RGDESC_RADIAL_GTO;
            cfg.gaussian_width = gaussian_width;
            cfg.max_radial = max_radial;
            cfg.max_angular = max_angular;
            cfg.aggregation = RGDESC_AGG_PER_ATOM;
            cfg.normalization = RGDESC_NORM_L2_UNIT;
            cfg.species_vocab = species_vocab_.data();
            cfg.n_species = species_vocab_.size();
            plan_ = rgdesc::Plan::ace(cfg);
        } else {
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
        }

        any_periodic_ = periodic_[0] || periodic_[1] || periodic_[2];
        if (any_periodic_) {
            for (int row = 0; row < 3; ++row)
                for (int col = 0; col < 3; ++col)
                    cell_row_major_[static_cast<std::size_t>(3 * row + col)] =
                        cell_(row, col);
        }
    }

    /// @brief Descriptor kind held by this evaluator.
    [[nodiscard]] Kind kind() const noexcept
    {
        return kind_;
    }

    /// @brief Keep every center and differentiate the moving coordinates.
    static SpeciesEnvironmentKernel::Descriptor forConfiguration(
        const AtomsConfiguration& configuration, double cutoff = 4.0,
        bool gradients = true, Kind kind = Kind::Soap)
    {
        return configured<AtomicEnvironments>(configuration, cutoff, gradients,
                                              kind);
    }

    /// @brief Keep derivative rows indexed by moving Cartesian coordinate.
    static SpeciesEnvironmentKernel::SupportedDescriptor
    forConfigurationSupported(const AtomsConfiguration& configuration,
                              double cutoff = 4.0, bool gradients = true,
                              Kind kind = Kind::Soap)
    {
        return configured<SupportedAtomicEnvironments>(configuration, cutoff,
                                                       gradients, kind);
    }

    /// @brief Evaluate per-atom environments and optional dense Jacobians.
    [[nodiscard]] AtomicEnvironments operator()(
        const Eigen::VectorXd& positions, bool gradients = true) const
    {
        return evaluate<AtomicEnvironments>(positions, {}, gradients);
    }

    /// @brief Evaluate per-atom environments and optional sparse-support
    /// Jacobians.
    [[nodiscard]] SupportedAtomicEnvironments supported(
        const Eigen::VectorXd& positions, bool gradients = true) const
    {
        return evaluate<SupportedAtomicEnvironments>(positions, {}, gradients);
    }

private:
    template <class Result>
    static std::function<Result(const Eigen::VectorXd&)> configured(
        const AtomsConfiguration& configuration, double cutoff, bool gradients,
        Kind kind)
    {
        const Eigen::Index atoms = configuration.atomicNrs.size();
        const bool all_moving = configuration.atoms_mov.type.size() == atoms &&
                                configuration.is_frozen.size() == 0;
        if (atoms == 0 ||
            (!all_moving && (configuration.positions.size() != 3 * atoms ||
                             configuration.is_frozen.size() != atoms)))
            throw std::invalid_argument(
                "environment descriptor requires atomic numbers and "
                "frozen-atom flags");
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
                "environment descriptor moving-atom order does not match the "
                "GP");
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
        const std::uint32_t max_radial = (kind == Kind::Ace) ? 4u : 5u;
        const std::uint32_t max_angular = 4u;
        const double gaussian_width = (kind == Kind::Ace) ? 0.35 : 0.3;
        auto descriptor = std::make_shared<RgdescEnvironmentDescriptor>(
            std::move(numbers), cutoff, cell, periodic, max_radial, max_angular,
            gaussian_width, kind);
        // rgdesc numbers moving atoms in input order. Construct both the
        // mask and the gather list once, in that order, for all GP queries.
        if (moving.size() == static_cast<std::size_t>(atoms))
            return [descriptor, gradients](const Eigen::VectorXd& positions) {
                return descriptor->evaluate<Result>(positions, {}, gradients);
            };

        std::vector<std::uint8_t> mask(static_cast<std::size_t>(atoms), 0u);
        for (const auto atom: moving)
            mask[static_cast<std::size_t>(atom)] = 1u;
        Eigen::VectorXd fixed = Eigen::Map<const Eigen::VectorXd>(
            configuration.positions.data(), configuration.positions.size());
        return [descriptor, moving = std::move(moving),
                fixed = std::move(fixed), mask = std::move(mask),
                gradients](const Eigen::VectorXd& positions) {
            if (positions.size() !=
                3 * static_cast<Eigen::Index>(moving.size()))
                throw std::invalid_argument(
                    "environment descriptor query has incompatible Cartesian "
                    "dimensions");
            Eigen::VectorXd all = fixed;
            for (std::size_t atom = 0; atom < moving.size(); ++atom)
                all.segment<3>(3 * moving[atom]) =
                    positions.segment<3>(3 * static_cast<Eigen::Index>(atom));
            return descriptor->evaluate<Result>(all, mask, gradients);
        };
    }

    void copyFeatures(Eigen::MatrixXd& values, Eigen::Index center,
                      std::span<const double> features) const
    {
        // rgdesc normalizes the power spectrum or bispectrum. SOAP includes
        // center_atom_weight = 1 so every center has nonzero norm; an isolated
        // ACE center with no neighbors within the cutoff legitimately yields a
        // finite zero bispectrum row.
        const Eigen::Map<const Eigen::RowVectorXd> row(
            features.data(), static_cast<Eigen::Index>(features.size()));
        if (!row.allFinite() ||
            (kind_ == Kind::Soap && (row.array() == 0.0).all()))
            throw std::runtime_error(
                "environment descriptor must have finite nonzero norm");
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
                "environment descriptor positions must match the element list");

        const std::span<const double> pos(
            positions.data(), static_cast<std::size_t>(positions.size()));
        const auto sys =
            any_periodic_
                ? rgdesc::SystemView::triclinic(pos, cell_row_major_, periodic_,
                                                atomic_numbers_u32_, mask)
                : rgdesc::SystemView::free(pos, atomic_numbers_u32_, mask);
        Result result;
        result.atomic_numbers = atomic_numbers_;
        if (gradients)
            derivatives(sys, result);
        else
            copyValues(result.values, plan_.eval(sys));
        return result;
    }

    void copyValues(Eigen::MatrixXd& values, std::span<const double> flat) const
    {
        const auto atoms = atomic_numbers_.size();
        if (flat.empty() || flat.size() % atoms != 0)
            throw std::runtime_error("invalid rgdesc feature shape");
        const auto width = flat.size() / atoms;
        values.resize(static_cast<Eigen::Index>(atoms),
                      static_cast<Eigen::Index>(width));
        for (std::size_t c = 0; c < atoms; ++c)
            copyFeatures(values, static_cast<Eigen::Index>(c),
                         flat.subspan(c * width, width));
    }

    void derivatives(const rgdesc::SystemView& sys,
                     AtomicEnvironments& result) const
    {
        const auto env = plan_.eval_with_jacobian(sys);
        copyValues(result.values, env.values);
        if (env.n_dof != 3 * sys.n_moving() ||
            env.jacobian.size() != env.n_dof * env.values.size())
            throw std::runtime_error("invalid rgdesc Jacobian shape");

        // The row-major feature-by-DOF buffer already has the layout of
        // the column-major DOF-by-feature matrix for each center.
        static_assert(!Eigen::MatrixXd::IsRowMajor);
        const auto width = result.values.cols();
        result.jacobians.reserve(atomic_numbers_.size());
        for (std::size_t c = 0; c < atomic_numbers_.size(); ++c)
            result.jacobians.emplace_back(Eigen::Map<const Eigen::MatrixXd>(
                env.jacobian.data() + c * env.n_dof * width,
                static_cast<Eigen::Index>(env.n_dof), width));
    }

    void derivativesSparseFromDense(const rgdesc::SystemView& sys,
                                    SupportedAtomicEnvironments& result) const
    {
        const auto atoms = atomic_numbers_.size();
        const auto env = plan_.eval_with_jacobian(sys);
        copyValues(result.values, env.values);
        const auto moving = sys.n_moving();
        if (env.n_dof != 3 * moving ||
            env.jacobian.size() != env.n_dof * env.values.size())
            throw std::runtime_error("invalid rgdesc Jacobian shape");

        static_assert(!Eigen::MatrixXd::IsRowMajor);
        const auto width = result.values.cols();
        result.jacobians.resize(atoms);
        result.support.resize(atoms);
        result.dimensions = static_cast<Eigen::Index>(env.n_dof);
        for (std::size_t c = 0; c < atoms; ++c) {
            const Eigen::Map<const Eigen::MatrixXd> full_jac(
                env.jacobian.data() + c * env.n_dof * width,
                static_cast<Eigen::Index>(env.n_dof), width);
            std::vector<Eigen::Index> active_moving;
            active_moving.reserve(moving);
            for (std::size_t m = 0; m < moving; ++m) {
                if (!full_jac
                         .middleRows<3>(static_cast<Eigen::Index>(3 * m))
                         .isZero(0.0))
                    active_moving.push_back(static_cast<Eigen::Index>(m));
            }
            auto& jac = result.jacobians[c];
            auto& indices = result.support[c];
            jac.resize(
                static_cast<Eigen::Index>(3 * active_moving.size()), width);
            indices.reserve(3 * active_moving.size());
            Eigen::Index row = 0;
            for (const Eigen::Index m: active_moving) {
                const Eigen::Index start = 3 * m;
                indices.insert(indices.end(), {start, start + 1, start + 2});
                jac.middleRows<3>(row) = full_jac.middleRows<3>(start);
                row += 3;
            }
        }
    }

    void derivatives(const rgdesc::SystemView& sys,
                     SupportedAtomicEnvironments& result) const
    {
        if (kind_ == Kind::Ace) {
            derivativesSparseFromDense(sys, result);
            return;
        }
        static_assert(gpr::Coord::IsRowMajor);
        const auto atoms = atomic_numbers_.size();
        const auto env = plan_.eval_sparse(sys);
        if (env.n_centers() != atoms || env.d_atom() == 0)
            throw std::runtime_error("invalid rgdesc SOAP feature shape");
        const auto moving = sys.n_moving();
        const auto width = static_cast<Eigen::Index>(env.d_atom());
        result.values.resize(static_cast<Eigen::Index>(atoms), width);
        result.jacobians.resize(atoms);
        result.dimensions = static_cast<Eigen::Index>(3 * moving);
        result.support.resize(atoms);
        for (std::size_t c = 0; c < atoms; ++c) {
            if (env.center_index(c) != c ||
                env.center_species(c) != atomic_numbers_u32_[c])
                throw std::runtime_error("inconsistent rgdesc SOAP center");
            copyFeatures(result.values, static_cast<Eigen::Index>(c),
                         env.features(c));
            const auto support = env.support(c);
            auto& jac = result.jacobians[c];
            auto& indices = result.support[c];
            jac.resize(static_cast<Eigen::Index>(3 * support.size()), width);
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

    Kind kind_ = Kind::Soap;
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
