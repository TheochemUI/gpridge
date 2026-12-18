// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_RGDESCPULLBACKCHART_H_
#define GPR_RGDESCPULLBACKCHART_H_

#ifdef GPR_HAS_RGDESC

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <rgdesc.hpp>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../auxiliary/InternalCoordinates.h"

namespace gpr {

/// Header-only `geometry::CoordinateChart` adapter wrapping any differentiable
/// `rgdesc::Plan` (SOAP, ACE, Morse, InvDist, Steinhardt) for direct use with
/// `SpectralMaternPullbackKernel`.
///
/// Maps active (moving) Cartesian coordinates in R^{3 * n_moving} to the
/// fixed-dimension descriptor vector Phi(x) in R^M and its exact analytic
/// Cartesian Jacobian J(x) = D Phi(x) in R^{M x (3 * n_moving)}. Frozen atoms
/// remain fixed at their anchor coordinates while contributing to every moving
/// atom's neighborhood.
class RgdescPullbackChart final : public geometry::CoordinateChart {
public:
    struct SystemSpec {
        /// Full Cartesian anchor coordinates `[3 * n_atoms]` (flat xyzxyz).
        Eigen::VectorXd anchor_positions;
        /// Optional atomic numbers `[n_atoms]` (empty for species-agnostic
        /// descriptors; sorted unique species vocabulary is bound automatically
        /// for SOAP/ACE when provided).
        std::vector<int> atomic_numbers;
        /// Optional mobile-atom mask `[n_atoms]` (`0` = frozen, nonzero =
        /// moving; empty = all atoms moving).
        std::vector<std::uint8_t> moving_mask;
        /// Optional 3x3 row-major simulation cell matrix (Angstrom).
        Eigen::Matrix3d cell = Eigen::Matrix3d::Zero();
        /// Per-axis periodicity flags.
        std::array<bool, 3> periodic = {false, false, false};
    };

    RgdescPullbackChart(rgdesc::Plan plan, SystemSpec spec)
        : plan_(std::move(plan)), periodic_(spec.periodic)
    {
        if (!plan_) {
            throw std::invalid_argument(
                "RgdescPullbackChart requires a valid rgdesc::Plan");
        }
        if (spec.anchor_positions.size() == 0 ||
            spec.anchor_positions.size() % 3 != 0 ||
            !spec.anchor_positions.allFinite()) {
            throw std::invalid_argument(
                "RgdescPullbackChart anchor_positions must be finite with "
                "length 3 * n_atoms");
        }
        const auto n_atoms =
            static_cast<std::size_t>(spec.anchor_positions.size() / 3);

        if (!spec.atomic_numbers.empty()) {
            if (spec.atomic_numbers.size() != n_atoms) {
                throw std::invalid_argument(
                    "RgdescPullbackChart atomic_numbers size does not match "
                    "n_atoms");
            }
            atomic_numbers_u32_.reserve(n_atoms);
            for (const int z: spec.atomic_numbers) {
                if (z <= 0 || z > 118) {
                    throw std::invalid_argument(
                        "RgdescPullbackChart atomic numbers must lie in "
                        "[1, 118]");
                }
                atomic_numbers_u32_.push_back(static_cast<std::uint32_t>(z));
            }
        }

        if (!spec.moving_mask.empty()) {
            if (spec.moving_mask.size() != n_atoms) {
                throw std::invalid_argument(
                    "RgdescPullbackChart moving_mask size does not match "
                    "n_atoms");
            }
            moving_mask_.reserve(n_atoms);
            for (std::size_t atom = 0; atom < n_atoms; ++atom) {
                const bool mov = (spec.moving_mask[atom] != 0u);
                moving_mask_.push_back(mov ? 1u : 0u);
                if (mov) {
                    moving_atoms_.push_back(static_cast<Eigen::Index>(atom));
                }
            }
            if (moving_atoms_.empty()) {
                throw std::invalid_argument(
                    "RgdescPullbackChart requires at least one moving atom");
            }
            all_moving_ = (moving_atoms_.size() == n_atoms);
            if (all_moving_) {
                moving_mask_.clear();
                moving_atoms_.clear();
            }
        } else {
            all_moving_ = true;
        }

        if (!spec.cell.allFinite()) {
            throw std::invalid_argument(
                "RgdescPullbackChart simulation cell must be finite");
        }
        any_periodic_ = periodic_[0] || periodic_[1] || periodic_[2];
        if (any_periodic_) {
            for (int row = 0; row < 3; ++row) {
                if (periodic_[static_cast<std::size_t>(row)] &&
                    !(spec.cell.row(row).squaredNorm() > 0.0)) {
                    throw std::invalid_argument(
                        "RgdescPullbackChart periodic axis requires a nonzero "
                        "lattice vector");
                }
                for (int col = 0; col < 3; ++col) {
                    cell_row_major_[static_cast<std::size_t>(3 * row + col)] =
                        spec.cell(row, col);
                }
            }
        }

        full_anchor_ = std::move(spec.anchor_positions);
        if (all_moving_) {
            active_anchor_ = full_anchor_;
        } else {
            active_anchor_.resize(
                3 * static_cast<Eigen::Index>(moving_atoms_.size()));
            for (std::size_t idx = 0; idx < moving_atoms_.size(); ++idx) {
                active_anchor_.segment<3>(3 * static_cast<Eigen::Index>(idx)) =
                    full_anchor_.segment<3>(3 * moving_atoms_[idx]);
            }
        }

        const rgdesc::SystemView anchor_sys = makeSystemView(full_anchor_);
        const rgdesc::EvalResult anchor_eval =
            plan_.eval_with_jacobian(anchor_sys);
        if (anchor_eval.dim == 0u) {
            throw std::runtime_error(
                "RgdescPullbackChart descriptor dimension must be positive");
        }
        if (anchor_eval.n_dof !=
            static_cast<std::size_t>(active_anchor_.size())) {
            throw std::runtime_error(
                "RgdescPullbackChart Jacobian DOF count does not match active "
                "Cartesian dimension");
        }
        descriptor_dim_ = static_cast<Eigen::Index>(anchor_eval.dim);

        const Eigen::MatrixXd j0 = mapRowMajorJacobian(anchor_eval);
        if (!j0.allFinite()) {
            throw std::runtime_error(
                "RgdescPullbackChart anchor Jacobian contains non-finite "
                "entries");
        }

        // Compute orthonormal anchor tangent basis V_r spanning row(J_0) using
        // the standard LAPACK numerical rank cutoff.
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(j0, Eigen::ComputeThinV);
        const Eigen::VectorXd& sv = svd.singularValues();
        const Eigen::Index max_dim = std::max(j0.rows(), j0.cols());
        const double rank_tol = (sv.size() > 0 ? sv(0) : 0.0) *
                                static_cast<double>(max_dim) *
                                std::numeric_limits<double>::epsilon();
        Eigen::Index eff_rank = 0;
        for (Eigen::Index k = 0; k < sv.size(); ++k) {
            if (sv(k) > rank_tol) {
                ++eff_rank;
            }
        }
        if (eff_rank > 0) {
            tangent_basis_ = svd.matrixV().leftCols(eff_rank);
            tangent_projector_.resize(active_anchor_.size(),
                                      active_anchor_.size());
            tangent_projector_.noalias() =
                tangent_basis_ * tangent_basis_.transpose();
        } else {
            tangent_basis_ = Eigen::MatrixXd::Identity(active_anchor_.size(),
                                                       active_anchor_.size());
            tangent_projector_ = tangent_basis_;
        }
    }

    RgdescPullbackChart(const RgdescPullbackChart&) = delete;
    RgdescPullbackChart& operator=(const RgdescPullbackChart&) = delete;
    RgdescPullbackChart(RgdescPullbackChart&&) = default;
    RgdescPullbackChart& operator=(RgdescPullbackChart&&) = default;

    /// Construct a chart from any pre-built `rgdesc::Plan`.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> fromPlan(
        rgdesc::Plan plan, SystemSpec spec)
    {
        return std::make_shared<RgdescPullbackChart>(std::move(plan),
                                                     std::move(spec));
    }

    /// Construct a SOAP pullback chart. When `cfg.species_vocab` is unset and
    /// `spec.atomic_numbers` is non-empty, binds the sorted unique element
    /// vocabulary so descriptor dimension is invariant across cutoff crossings.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> soap(
        SystemSpec spec, rgdesc_soap_config_t cfg = rgdesc_soap_config_default())
    {
        std::vector<std::uint32_t> vocab;
        if (cfg.species_vocab == nullptr && cfg.n_species == 0u &&
            !spec.atomic_numbers.empty()) {
            vocab = sortedUniqueSpecies(spec.atomic_numbers);
            cfg.species_vocab = vocab.data();
            cfg.n_species = vocab.size();
        }
        return std::make_shared<RgdescPullbackChart>(rgdesc::Plan::soap(cfg),
                                                     std::move(spec));
    }

    /// Construct an ACE (nu = 3) bispectrum pullback chart. Automatically binds
    /// the sorted unique species vocabulary when `cfg.species_vocab` is unset.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> ace(
        SystemSpec spec, rgdesc_ace_config_t cfg = rgdesc_ace_config_default())
    {
        std::vector<std::uint32_t> vocab;
        if (cfg.species_vocab == nullptr && cfg.n_species == 0u &&
            !spec.atomic_numbers.empty()) {
            vocab = sortedUniqueSpecies(spec.atomic_numbers);
            cfg.species_vocab = vocab.data();
            cfg.n_species = vocab.size();
        }
        return std::make_shared<RgdescPullbackChart>(rgdesc::Plan::ace(cfg),
                                                     std::move(spec));
    }

    /// Construct a Morse pairwise coordinate pullback chart.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> morse(
        SystemSpec spec,
        const rgdesc_pair_config_t& cfg = rgdesc_pair_config_default())
    {
        return std::make_shared<RgdescPullbackChart>(rgdesc::Plan::morse(cfg),
                                                     std::move(spec));
    }

    /// Construct an inverse interatomic distance pullback chart.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> invdist(
        SystemSpec spec,
        const rgdesc_pair_config_t& cfg = rgdesc_pair_config_default())
    {
        return std::make_shared<RgdescPullbackChart>(rgdesc::Plan::invdist(cfg),
                                                     std::move(spec));
    }

    /// Construct a smooth Steinhardt bond-orientational pullback chart.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> steinhardt(
        SystemSpec spec, const rgdesc_steinhardt_config_t& cfg)
    {
        return std::make_shared<RgdescPullbackChart>(
            rgdesc::Plan::steinhardt(cfg), std::move(spec));
    }

    /// Output descriptor vector dimension M = dim(Phi(x)).
    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return descriptor_dim_;
    }

    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return active_anchor_;
    }

    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept override
    {
        return tangent_basis_;
    }

    [[nodiscard]] const Eigen::MatrixXd& tangentProjector()
        const noexcept override
    {
        return tangent_projector_;
    }

    [[nodiscard]] Eigen::VectorXd coordinates(
        const Eigen::VectorXd& positions) const override
    {
        validatePositions(positions);
        if (all_moving_) {
            const std::vector<double> vals =
                plan_.eval(makeSystemView(positions));
            if (static_cast<Eigen::Index>(vals.size()) != descriptor_dim_) {
                throw std::runtime_error(
                    "RgdescPullbackChart descriptor dimension changed across "
                    "evaluation");
            }
            return Eigen::VectorXd(Eigen::Map<const Eigen::VectorXd>(
                vals.data(), descriptor_dim_));
        }
        const Eigen::VectorXd full = scatterFullPositions(positions);
        const std::vector<double> vals = plan_.eval(makeSystemView(full));
        if (static_cast<Eigen::Index>(vals.size()) != descriptor_dim_) {
            throw std::runtime_error(
                "RgdescPullbackChart descriptor dimension changed across "
                "evaluation");
        }
        return Eigen::VectorXd(
            Eigen::Map<const Eigen::VectorXd>(vals.data(), descriptor_dim_));
    }

    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& positions) const override
    {
        validatePositions(positions);
        if (all_moving_) {
            const rgdesc::EvalResult res =
                plan_.eval_with_jacobian(makeSystemView(positions));
            validateEvalResult(res);
            return mapRowMajorJacobian(res);
        }
        const Eigen::VectorXd full = scatterFullPositions(positions);
        const rgdesc::EvalResult res =
            plan_.eval_with_jacobian(makeSystemView(full));
        validateEvalResult(res);
        return mapRowMajorJacobian(res);
    }

    [[nodiscard]] bool providesDirectionalJacobian() const noexcept override
    {
        return planSupportsSecondOrder(plan_);
    }

    [[nodiscard]] Eigen::MatrixXd directionalJacobian(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const override
    {
        return computeDirectionalJacobian(plan_, positions, direction);
    }

    [[nodiscard]] const rgdesc::Plan& plan() const noexcept
    {
        return plan_;
    }

    [[nodiscard]] std::string digestHex() const
    {
        return plan_.digest_hex();
    }

    [[nodiscard]] Eigen::Index effectiveAnchorRank() const noexcept
    {
        return tangent_basis_.cols();
    }

private:
    using RowMajorMatrixXd =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    [[nodiscard]] static std::vector<std::uint32_t> sortedUniqueSpecies(
        const std::vector<int>& atomic_numbers)
    {
        std::set<std::uint32_t> species;
        for (const int z: atomic_numbers) {
            if (z <= 0 || z > 118) {
                throw std::invalid_argument(
                    "RgdescPullbackChart atomic numbers must lie in [1, 118]");
            }
            species.insert(static_cast<std::uint32_t>(z));
        }
        return std::vector<std::uint32_t>(species.begin(), species.end());
    }

    void validatePositions(const Eigen::VectorXd& positions) const
    {
        if (positions.size() != active_anchor_.size() ||
            !positions.allFinite()) {
            throw std::invalid_argument(
                "RgdescPullbackChart positions have incompatible dimension or "
                "non-finite entries");
        }
    }

    void validateEvalResult(const rgdesc::EvalResult& res) const
    {
        if (static_cast<Eigen::Index>(res.dim) != descriptor_dim_ ||
            static_cast<Eigen::Index>(res.n_dof) != active_anchor_.size()) {
            throw std::runtime_error(
                "RgdescPullbackChart Jacobian dimensions do not match chart "
                "layout");
        }
    }

    [[nodiscard]] Eigen::MatrixXd mapRowMajorJacobian(
        const rgdesc::EvalResult& res) const
    {
        return Eigen::MatrixXd(Eigen::Map<const RowMajorMatrixXd>(
            res.jacobian.data(), descriptor_dim_, active_anchor_.size()));
    }

    [[nodiscard]] Eigen::VectorXd scatterFullPositions(
        const Eigen::VectorXd& active_positions) const
    {
        Eigen::VectorXd full = full_anchor_;
        for (std::size_t idx = 0; idx < moving_atoms_.size(); ++idx) {
            full.segment<3>(3 * moving_atoms_[idx]) =
                active_positions.segment<3>(3 * static_cast<Eigen::Index>(idx));
        }
        return full;
    }

    [[nodiscard]] rgdesc::SystemView makeSystemView(
        const Eigen::VectorXd& full_positions) const noexcept
    {
        const std::span<const double> pos_span(
            full_positions.data(),
            static_cast<std::size_t>(full_positions.size()));
        const std::span<const std::uint32_t> z_span =
            atomic_numbers_u32_.empty()
                ? std::span<const std::uint32_t>{}
                : std::span<const std::uint32_t>(atomic_numbers_u32_.data(),
                                                 atomic_numbers_u32_.size());
        const std::span<const std::uint8_t> mask_span =
            moving_mask_.empty()
                ? std::span<const std::uint8_t>{}
                : std::span<const std::uint8_t>(moving_mask_.data(),
                                                moving_mask_.size());
        if (any_periodic_) {
            return rgdesc::SystemView::triclinic(
                pos_span, cell_row_major_, periodic_, z_span, mask_span);
        }
        return rgdesc::SystemView::free(pos_span, z_span, mask_span);
    }

    template <typename PlanT>
    static constexpr bool kPlanHasSecondOrder =
        requires(const PlanT& p, const rgdesc::SystemView& sys,
                 std::span<const double> u, std::span<const double> v) {
            { p.supports_second_order() } -> std::convertible_to<bool>;
            {
                p.directional_second_derivative(sys, u, v)
            } -> std::same_as<std::vector<double>>;
        };

    template <typename PlanT>
    [[nodiscard]] static bool planSupportsSecondOrder(
        const PlanT& plan) noexcept
    {
        if constexpr (kPlanHasSecondOrder<PlanT>) {
            return plan.supports_second_order();
        } else {
            (void)plan;
            return false;
        }
    }

    template <typename PlanT>
    [[nodiscard]] Eigen::MatrixXd computeDirectionalJacobian(
        const PlanT& plan, const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const
    {
        if constexpr (kPlanHasSecondOrder<PlanT>) {
            if (!plan.supports_second_order()) {
                return Eigen::MatrixXd{};
            }
            validatePositions(positions);
            const Eigen::Index n_dof = active_anchor_.size();
            if (direction.size() != n_dof || !direction.allFinite()) {
                throw std::invalid_argument(
                    "RgdescPullbackChart direction has incompatible dimension "
                    "or non-finite entries");
            }
            if (direction.isZero(0.0)) {
                return Eigen::MatrixXd::Zero(descriptor_dim_, n_dof);
            }
            const Eigen::VectorXd full =
                all_moving_ ? positions : scatterFullPositions(positions);
            const rgdesc::SystemView sys = makeSystemView(full);
            const std::span<const double> v_span(
                direction.data(), static_cast<std::size_t>(n_dof));
            Eigen::MatrixXd dj(descriptor_dim_, n_dof);
            std::vector<double> basis(static_cast<std::size_t>(n_dof), 0.0);
            for (Eigen::Index col = 0; col < n_dof; ++col) {
                basis[static_cast<std::size_t>(col)] = 1.0;
                const std::vector<double> d2 =
                    plan.directional_second_derivative(
                        sys, std::span<const double>(basis.data(), basis.size()),
                        v_span);
                if (static_cast<Eigen::Index>(d2.size()) != descriptor_dim_) {
                    throw std::runtime_error(
                        "RgdescPullbackChart directional Jacobian dimension "
                        "mismatch");
                }
                dj.col(col) = Eigen::Map<const Eigen::VectorXd>(
                    d2.data(), descriptor_dim_);
                basis[static_cast<std::size_t>(col)] = 0.0;
            }
            return dj;
        } else {
            (void)plan;
            (void)positions;
            (void)direction;
            return Eigen::MatrixXd{};
        }
    }

    rgdesc::Plan plan_;
    Eigen::VectorXd full_anchor_;
    Eigen::VectorXd active_anchor_;
    std::vector<std::uint32_t> atomic_numbers_u32_;
    std::vector<std::uint8_t> moving_mask_;
    std::vector<Eigen::Index> moving_atoms_;
    bool all_moving_ = true;
    std::array<bool, 3> periodic_{false, false, false};
    bool any_periodic_ = false;
    std::array<double, 9> cell_row_major_{};
    Eigen::Index descriptor_dim_ = 0;
    Eigen::MatrixXd tangent_basis_;
    Eigen::MatrixXd tangent_projector_;
};

}  // namespace gpr

#endif  // GPR_HAS_RGDESC

#endif  // GPR_RGDESCPULLBACKCHART_H_
