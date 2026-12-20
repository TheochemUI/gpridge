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

/// @brief Header-only `geometry::CoordinateChart` adapter wrapping any
/// differentiable `rgdesc::Plan` (SOAP, ACE, Morse, InvDist, Steinhardt) for
/// direct use with `SpectralMaternPullbackKernel`.
///
/// Maps active (moving) Cartesian coordinates in R^{3 * n_moving} to the
/// fixed-dimension descriptor vector Phi(x) in R^M and its exact analytic
/// Cartesian Jacobian J(x) = D Phi(x) in R^{M x (3 * n_moving)}. Frozen atoms
/// remain fixed at their anchor coordinates while contributing to every moving
/// atom's neighborhood.
class RgdescPullbackChart final : public geometry::CoordinateChart {
public:
    /// @brief Parameter-free directional normal curvature diagnostics.
    struct NormalCurvatureDiagnostics {
        double kappa_normal = 0.0;
        double curvature_radius = std::numeric_limits<double>::infinity();
        double acceleration_ratio = 0.0;
    };

#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
    static constexpr bool kHasSecondOrderApi = true;
#else
    static constexpr bool kHasSecondOrderApi = false;
#endif

    /// @brief System geometry, species, mobility mask, and periodic cell
    /// specification.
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
                moving_mask_.push_back(
                    static_cast<std::uint8_t>(mov ? 1u : 0u));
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
            // row(J_0) is {0}. Identity would mark every Cartesian
            // direction as tangent to a locally constant descriptor.
            tangent_basis_.resize(active_anchor_.size(), 0);
            tangent_projector_ = Eigen::MatrixXd::Zero(active_anchor_.size(),
                                                       active_anchor_.size());
        }
    }

    RgdescPullbackChart(const RgdescPullbackChart&) = delete;
    RgdescPullbackChart& operator=(const RgdescPullbackChart&) = delete;
    RgdescPullbackChart(RgdescPullbackChart&&) = default;
    RgdescPullbackChart& operator=(RgdescPullbackChart&&) = default;

    /// @brief Construct a chart from any pre-built `rgdesc::Plan`.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> fromPlan(
        rgdesc::Plan plan, SystemSpec spec)
    {
        return std::make_shared<RgdescPullbackChart>(std::move(plan),
                                                     std::move(spec));
    }

    /// @brief Construct a SOAP pullback chart. When `cfg.species_vocab` is
    /// unset and `spec.atomic_numbers` is non-empty, binds the sorted unique
    /// element vocabulary so descriptor dimension is invariant across cutoff
    /// crossings.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> soap(
        SystemSpec spec,
        rgdesc_soap_config_t cfg = rgdesc_soap_config_default())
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

    /// @brief Construct an ACE (nu = 3) bispectrum pullback chart.
    /// Automatically binds the sorted unique species vocabulary when
    /// `cfg.species_vocab` is unset.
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

    /// @brief Construct a Morse pairwise coordinate pullback chart.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> morse(
        SystemSpec spec,
        const rgdesc_pair_config_t& cfg = rgdesc_pair_config_default())
    {
        return std::make_shared<RgdescPullbackChart>(rgdesc::Plan::morse(cfg),
                                                     std::move(spec));
    }

    /// @brief Construct an inverse interatomic distance pullback chart.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> invdist(
        SystemSpec spec,
        const rgdesc_pair_config_t& cfg = rgdesc_pair_config_default())
    {
        return std::make_shared<RgdescPullbackChart>(rgdesc::Plan::invdist(cfg),
                                                     std::move(spec));
    }

    /// @brief Construct a smooth Steinhardt bond-orientational pullback chart.
    [[nodiscard]] static std::shared_ptr<RgdescPullbackChart> steinhardt(
        SystemSpec spec, const rgdesc_steinhardt_config_t& cfg)
    {
        return std::make_shared<RgdescPullbackChart>(
            rgdesc::Plan::steinhardt(cfg), std::move(spec));
    }

    /// @brief Output descriptor vector dimension M = dim(Phi(x)).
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
        return withSystemView(positions, [&](const rgdesc::SystemView& sys) {
            const rgdesc_system_t c_sys = sys.to_c();
            Eigen::VectorXd out(descriptor_dim_);
            checkStatus(rgdesc_eval(plan_.raw(), &c_sys, out.data(),
                                    static_cast<std::size_t>(descriptor_dim_)),
                        "rgdesc_eval");
            return out;
        });
    }

    /// @brief Evaluate descriptor vector and Cartesian Jacobian in a single
    /// zero-overhead `rgdesc_eval_jacobian` call (respects frozen atoms).
    void evaluateWithJacobian(const Eigen::VectorXd& positions,
                              Eigen::VectorXd& coords_out,
                              Eigen::MatrixXd& jac_out) const
    {
        withSystemView(positions, [&](const rgdesc::SystemView& sys) {
            const rgdesc_system_t c_sys = sys.to_c();
            const Eigen::Index n_dof = active_anchor_.size();
            coords_out.resize(descriptor_dim_);
            RowMajorMatrixXd row_jac(descriptor_dim_, n_dof);
            checkStatus(
                rgdesc_eval_jacobian(plan_.raw(), &c_sys, coords_out.data(),
                                     static_cast<std::size_t>(descriptor_dim_),
                                     row_jac.data(),
                                     static_cast<std::size_t>(row_jac.size())),
                "rgdesc_eval_jacobian");
            jac_out = row_jac;
        });
    }

    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& positions) const override
    {
        Eigen::VectorXd unused_coords;
        Eigen::MatrixXd jac;
        evaluateWithJacobian(positions, unused_coords, jac);
        return jac;
    }

    /// @brief Return true when the underlying `rgdesc::Plan` implements exact
    /// analytic second-order derivatives.
    [[nodiscard]] bool supportsSecondOrder() const noexcept
    {
#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
        return rgdesc_supports_second_order(plan_.raw()) != 0;
#else
        return planSupportsSecondOrder(plan_);
#endif
    }

    [[nodiscard]] bool providesDirectionalJacobian() const noexcept override
    {
        return supportsSecondOrder();
    }

    /// @brief Return true when at least one atom is frozen via `moving_mask`.
    [[nodiscard]] bool hasFrozenAtoms() const noexcept
    {
        return !all_moving_;
    }

    /// @brief Return true when at least one cell axis is periodic.
    [[nodiscard]] bool isPeriodic() const noexcept
    {
        return any_periodic_;
    }

    /// @brief Atom count of the chart, including frozen atoms.
    [[nodiscard]] Eigen::Index atomCount() const noexcept
    {
        return full_anchor_.size() / 3;
    }

    /// @brief Frozen atoms omitted from the moving Jacobian.
    [[nodiscard]] Eigen::Index frozenAtomCount() const noexcept
    {
        if (all_moving_) return 0;
        return atomCount() - static_cast<Eigen::Index>(moving_atoms_.size());
    }

    /// @brief Return true when global 3D rigid translation removal is
    /// physically valid on active DOFs (i.e. no frozen atoms anchor the
    /// Cartesian frame).
    [[nodiscard]] bool supportsTranslationRemoval() const noexcept
    {
        return all_moving_;
    }

    /// @brief Project a moving Cartesian DOF vector onto the pullback metric's
    /// horizontal subspace: identity when `remove_translation == false`, or
    /// exact zero-COM orthogonal projection when `remove_translation == true`
    /// (requires `!hasFrozenAtoms()`).
    [[nodiscard]] Eigen::VectorXd projectHorizontal(
        const Eigen::VectorXd& vec, bool remove_translation = true) const
    {
        validateDofVector(vec, "vec");
        validateRemoveTranslation(remove_translation);
        if (!remove_translation) {
            return vec;
        }
        const Eigen::Index n_atoms = vec.size() / 3;
        Eigen::Matrix<long double, 3, 1> mean =
            Eigen::Matrix<long double, 3, 1>::Zero();
        for (Eigen::Index a = 0; a < n_atoms; ++a) {
            mean += vec.segment<3>(3 * a).cast<long double>();
        }
        mean /= static_cast<long double>(n_atoms);
        Eigen::VectorXd out(vec.size());
        for (Eigen::Index a = 0; a < n_atoms; ++a) {
            out.segment<3>(3 * a) =
                (vec.segment<3>(3 * a).cast<long double>() - mean)
                    .cast<double>();
        }
        return out;
    }

    /// @brief Exact analytic second directional derivative
    /// `D^2 p(x)[u, v] in R^D` along active Cartesian tangents `u`, `v`.
    [[nodiscard]] Eigen::VectorXd directionalSecondDerivative(
        const Eigen::VectorXd& position, const Eigen::VectorXd& u,
        const Eigen::VectorXd& v) const
    {
        validatePositions(position);
        validateDofVector(u, "u");
        validateDofVector(v, "v");
        if (!supportsSecondOrder()) {
            throw std::runtime_error(
                "RgdescPullbackChart plan does not support second-order "
                "derivatives");
        }
        if (u.isZero(0.0) || v.isZero(0.0)) {
            return Eigen::VectorXd::Zero(descriptor_dim_);
        }
#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
        return withSystemView(position, [&](const rgdesc::SystemView& sys) {
            const rgdesc_system_t c_sys = sys.to_c();
            Eigen::VectorXd out(descriptor_dim_);
            checkStatus(
                rgdesc_directional_second_derivative(
                    plan_.raw(), &c_sys, u.data(), v.data(),
                    static_cast<std::size_t>(active_anchor_.size()), out.data(),
                    static_cast<std::size_t>(descriptor_dim_)),
                "rgdesc_directional_second_derivative");
            return out;
        });
#else
        return computeDirectionalSecondDerivativeLegacy(plan_, position, u, v);
#endif
    }

    /// @brief Exact O(1) matrix-free weighted Hessian-vector product (adjoint
    /// second derivative) `(D_v J_p(x))^T w = sum_mu w_mu (nabla^2 p_mu(x)) v
    /// in R^d`.
    [[nodiscard]] Eigen::VectorXd weightedHessianVector(
        const Eigen::VectorXd& position, const Eigen::VectorXd& v,
        const Eigen::VectorXd& w) const
    {
        validatePositions(position);
        validateDofVector(v, "v");
        validateDescriptorVector(w, "w");
        if (!supportsSecondOrder()) {
            throw std::runtime_error(
                "RgdescPullbackChart plan does not support second-order "
                "derivatives");
        }
        const Eigen::Index n_dof = active_anchor_.size();
        if (v.isZero(0.0) || w.isZero(0.0)) {
            return Eigen::VectorXd::Zero(n_dof);
        }
#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
        return withSystemView(position, [&](const rgdesc::SystemView& sys) {
            const rgdesc_system_t c_sys = sys.to_c();
            Eigen::VectorXd out(n_dof);
            checkStatus(rgdesc_weighted_hessian_vec(
                            plan_.raw(), &c_sys, w.data(),
                            static_cast<std::size_t>(descriptor_dim_), v.data(),
                            static_cast<std::size_t>(n_dof), out.data(),
                            static_cast<std::size_t>(n_dof)),
                        "rgdesc_weighted_hessian_vec");
            return out;
        });
#else
        return directionalJacobian(position, v).transpose() * w;
#endif
    }

    [[nodiscard]] Eigen::MatrixXd directionalJacobian(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const override
    {
        if (!supportsSecondOrder()) {
            return Eigen::MatrixXd{};
        }
        validatePositions(positions);
        validateDofVector(direction, "direction");
        const Eigen::Index n_dof = active_anchor_.size();
        if (direction.isZero(0.0)) {
            return Eigen::MatrixXd::Zero(descriptor_dim_, n_dof);
        }
#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
        return withSystemView(positions, [&](const rgdesc::SystemView& sys) {
            const rgdesc_system_t c_sys = sys.to_c();
            Eigen::MatrixXd dj(descriptor_dim_, n_dof);
            std::vector<double> basis(static_cast<std::size_t>(n_dof), 0.0);
            for (Eigen::Index col = 0; col < n_dof; ++col) {
                basis[static_cast<std::size_t>(col)] = 1.0;
                checkStatus(
                    rgdesc_directional_second_derivative(
                        plan_.raw(), &c_sys, basis.data(), direction.data(),
                        static_cast<std::size_t>(n_dof), dj.col(col).data(),
                        static_cast<std::size_t>(descriptor_dim_)),
                    "rgdesc_directional_second_derivative");
                basis[static_cast<std::size_t>(col)] = 0.0;
            }
            return dj;
        });
#else
        return computeDirectionalJacobianLegacy(plan_, positions, direction);
#endif
    }

    /// @brief Exact Riemannian gradient `g_R = Z G_lambda^{-1} Z^T euclid_grad`
    /// under the pullback metric `G_lambda(x) = J_Z(x)^T J_Z(x) + lambda I_k`
    /// (`damping == 0` selects parameter-free closed-form OAS damping).
    ///
    /// When `remove_translation == false` (default), `Z = I` retains all moving
    /// Cartesian DOFs and `lambda I` regularizes any translational nullspace of
    /// `J`, which is valid for free, periodic, and frozen-atom systems as well
    /// as non-translation-invariant potentials. When `remove_translation ==
    /// true` (requires `!hasFrozenAtoms()`), global 3D rigid translations are
    /// projected into the constraint nullspace so `Z` spans the zero-COM
    /// horizontal subspace matching `rgdesc::PullbackMetric`.
    [[nodiscard]] Eigen::VectorXd riemannianGradient(
        const Eigen::VectorXd& position, const Eigen::VectorXd& euclid_grad,
        double damping = 0.0, bool remove_translation = false) const
    {
        validatePositions(position);
        validateDofVector(euclid_grad, "euclid_grad");
        validateDamping(damping);
        validateRemoveTranslation(remove_translation);
#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
        const Eigen::Index n_dof = active_anchor_.size();
        if (euclid_grad.isZero(0.0)) {
            return Eigen::VectorXd::Zero(n_dof);
        }
        return withSystemView(position, [&](const rgdesc::SystemView& sys) {
            const rgdesc_system_t c_sys = sys.to_c();
            const PullbackMetricHandle metric =
                createPullbackMetric(c_sys, damping, remove_translation);
            Eigen::VectorXd out(n_dof);
            checkStatus(rgdesc_pullback_metric_riemannian_gradient(
                            metric.get(), euclid_grad.data(),
                            static_cast<std::size_t>(n_dof), out.data()),
                        "rgdesc_pullback_metric_riemannian_gradient");
            return out;
        });
#else
        throw std::runtime_error(
            "RgdescPullbackChart::riemannianGradient requires rgdesc >= 0.2.0");
#endif
    }

    /// @brief Exact matrix-free Levi-Civita Riemannian Hessian-vector product
    /// `Hess_{G_lambda} E(x)[v_H]` of the isometric graph immersion pullback
    /// metric `G_lambda(x) = J_Z(x)^T J_Z(x) + lambda I_k` (`damping == 0`
    /// selects parameter-free closed-form OAS damping).
    ///
    /// When `remove_translation == false` (default), `Z = I` and `v_H = v`.
    /// When `remove_translation == true` (requires `!hasFrozenAtoms()`), `Z`
    /// spans the zero-COM horizontal subspace and `euclid_hvp` must equal
    /// `(nabla^2 E(x)) v_H` evaluated along `v_H = projectHorizontal(v, true)`.
    [[nodiscard]] Eigen::VectorXd riemannianHessianVector(
        const Eigen::VectorXd& position, const Eigen::VectorXd& euclid_grad,
        const Eigen::VectorXd& euclid_hvp, const Eigen::VectorXd& v,
        double damping = 0.0, bool remove_translation = false) const
    {
        validatePositions(position);
        validateDofVector(euclid_grad, "euclid_grad");
        validateDofVector(euclid_hvp, "euclid_hvp");
        validateDofVector(v, "v");
        validateDamping(damping);
        validateRemoveTranslation(remove_translation);
        if (!supportsSecondOrder()) {
            throw std::runtime_error(
                "RgdescPullbackChart::riemannianHessianVector requires "
                "second-order support");
        }
#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
        const Eigen::Index n_dof = active_anchor_.size();
        if (v.isZero(0.0)) {
            return Eigen::VectorXd::Zero(n_dof);
        }
        return withSystemView(position, [&](const rgdesc::SystemView& sys) {
            const rgdesc_system_t c_sys = sys.to_c();
            const PullbackMetricHandle metric =
                createPullbackMetric(c_sys, damping, remove_translation);
            Eigen::VectorXd out(n_dof);
            checkStatus(rgdesc_pullback_metric_riemannian_hvp(
                            metric.get(), plan_.raw(), &c_sys,
                            euclid_grad.data(), euclid_hvp.data(), v.data(),
                            static_cast<std::size_t>(n_dof), out.data()),
                        "rgdesc_pullback_metric_riemannian_hvp");
            return out;
        });
#else
        throw std::runtime_error(
            "RgdescPullbackChart::riemannianHessianVector requires "
            "rgdesc >= 0.2.0");
#endif
    }

    /// @brief Exact pullback metric inner product `<u_H, v_H>_{G_lambda}`
    /// (`damping == 0` selects parameter-free closed-form OAS damping;
    /// `remove_translation == true` projects out global 3D translations when
    /// `!hasFrozenAtoms()`).
    [[nodiscard]] double metricInner(const Eigen::VectorXd& position,
                                     const Eigen::VectorXd& u,
                                     const Eigen::VectorXd& v,
                                     double damping = 0.0,
                                     bool remove_translation = false) const
    {
        validatePositions(position);
        validateDofVector(u, "u");
        validateDofVector(v, "v");
        validateDamping(damping);
        validateRemoveTranslation(remove_translation);
#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
        if (u.isZero(0.0) || v.isZero(0.0)) {
            return 0.0;
        }
        return withSystemView(position, [&](const rgdesc::SystemView& sys) {
            const rgdesc_system_t c_sys = sys.to_c();
            const PullbackMetricHandle metric =
                createPullbackMetric(c_sys, damping, remove_translation);
            double inner = 0.0;
            checkStatus(
                rgdesc_pullback_metric_inner(
                    metric.get(), u.data(), v.data(),
                    static_cast<std::size_t>(active_anchor_.size()), &inner),
                "rgdesc_pullback_metric_inner");
            return inner;
        });
#else
        throw std::runtime_error(
            "RgdescPullbackChart::metricInner requires rgdesc >= 0.2.0");
#endif
    }

    /// @brief Exact Levi-Civita Christoffel contraction `Gamma(x)[u_H, v_H]`
    /// under the pullback metric `G_lambda(x)` (`damping == 0` selects OAS
    /// damping; `remove_translation == true` projects out global 3D
    /// translations when `!hasFrozenAtoms()`).
    [[nodiscard]] Eigen::VectorXd christoffel(
        const Eigen::VectorXd& position, const Eigen::VectorXd& u,
        const Eigen::VectorXd& v, double damping = 0.0,
        bool remove_translation = false) const
    {
        validatePositions(position);
        validateDofVector(u, "u");
        validateDofVector(v, "v");
        validateDamping(damping);
        validateRemoveTranslation(remove_translation);
        if (!supportsSecondOrder()) {
            throw std::runtime_error(
                "RgdescPullbackChart::christoffel requires second-order "
                "support");
        }
#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
        const Eigen::Index n_dof = active_anchor_.size();
        if (u.isZero(0.0) || v.isZero(0.0)) {
            return Eigen::VectorXd::Zero(n_dof);
        }
        return withSystemView(position, [&](const rgdesc::SystemView& sys) {
            const rgdesc_system_t c_sys = sys.to_c();
            const PullbackMetricHandle metric =
                createPullbackMetric(c_sys, damping, remove_translation);
            Eigen::VectorXd out(n_dof);
            checkStatus(
                rgdesc_pullback_metric_christoffel(
                    metric.get(), plan_.raw(), &c_sys, u.data(), v.data(),
                    static_cast<std::size_t>(n_dof), out.data()),
                "rgdesc_pullback_metric_christoffel");
            return out;
        });
#else
        throw std::runtime_error(
            "RgdescPullbackChart::christoffel requires rgdesc >= 0.2.0");
#endif
    }

    /// @brief Parameter-free directional normal curvature diagnostics along
    /// `v_H` (`damping == 0` selects OAS damping; `remove_translation == true`
    /// projects out global 3D translations when `!hasFrozenAtoms()`).
    [[nodiscard]] NormalCurvatureDiagnostics normalCurvature(
        const Eigen::VectorXd& position, const Eigen::VectorXd& v,
        double damping = 0.0, bool remove_translation = false) const
    {
        validatePositions(position);
        validateDofVector(v, "v");
        validateDamping(damping);
        validateRemoveTranslation(remove_translation);
        if (!supportsSecondOrder()) {
            throw std::runtime_error(
                "RgdescPullbackChart::normalCurvature requires second-order "
                "support");
        }
#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
        return withSystemView(position, [&](const rgdesc::SystemView& sys) {
            const rgdesc_system_t c_sys = sys.to_c();
            const PullbackMetricHandle metric =
                createPullbackMetric(c_sys, damping, remove_translation);
            NormalCurvatureDiagnostics diag;
            checkStatus(rgdesc_pullback_metric_normal_curvature(
                            metric.get(), plan_.raw(), &c_sys, v.data(),
                            static_cast<std::size_t>(active_anchor_.size()),
                            &diag.kappa_normal, &diag.curvature_radius,
                            &diag.acceleration_ratio),
                        "rgdesc_pullback_metric_normal_curvature");
            return diag;
        });
#else
        throw std::runtime_error(
            "RgdescPullbackChart::normalCurvature requires rgdesc >= 0.2.0");
#endif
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

    static void checkStatus(rgdesc_status_t st, const char* context)
    {
        if (st == RGDESC_OK) {
            return;
        }
        const char* msg = rgdesc_last_error();
        std::string text;
        if (context != nullptr) {
            text.append(context);
            text.append(": ");
        }
        if (msg != nullptr && msg[0] != '\0') {
            text.append(msg);
        } else {
            text.append("rgdesc error code ");
            text.append(std::to_string(static_cast<int>(st)));
        }
        throw rgdesc::Error(st, text);
    }

#if defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
    (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2)
    struct PullbackMetricDeleter {
        void operator()(rgdesc_pullback_metric_t* metric) const noexcept
        {
            rgdesc_pullback_metric_free(metric);
        }
    };

    using PullbackMetricHandle =
        std::unique_ptr<rgdesc_pullback_metric_t, PullbackMetricDeleter>;

    [[nodiscard]] PullbackMetricHandle createPullbackMetric(
        const rgdesc_system_t& c_sys, double damping,
        bool remove_translation) const
    {
        rgdesc_status_t status = RGDESC_OK;
        rgdesc_pullback_metric_t* raw = rgdesc_pullback_metric_create(
            plan_.raw(), &c_sys, nullptr, 0u, nullptr, 0u,
            static_cast<std::uint8_t>(remove_translation ? 1u : 0u), damping,
            &status);
        checkStatus(status, "rgdesc_pullback_metric_create");
        if (raw == nullptr) {
            throw std::runtime_error(
                "rgdesc_pullback_metric_create returned null handle");
        }
        return PullbackMetricHandle(raw);
    }
#endif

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

    void validateDofVector(const Eigen::VectorXd& vec, const char* name) const
    {
        if (vec.size() != active_anchor_.size() || !vec.allFinite()) {
            throw std::invalid_argument(
                std::string("RgdescPullbackChart ") + name +
                " has incompatible dimension or non-finite entries");
        }
    }

    void validateDescriptorVector(const Eigen::VectorXd& vec,
                                  const char* name) const
    {
        if (vec.size() != descriptor_dim_ || !vec.allFinite()) {
            throw std::invalid_argument(
                std::string("RgdescPullbackChart ") + name +
                " has incompatible descriptor dimension or non-finite entries");
        }
    }

    static void validateDamping(double damping)
    {
        if (!(damping >= 0.0) || !std::isfinite(damping)) {
            throw std::invalid_argument(
                "RgdescPullbackChart damping must be non-negative and finite");
        }
    }

    void validateRemoveTranslation(bool remove_translation) const
    {
        if (remove_translation && !all_moving_) {
            throw std::invalid_argument(
                "RgdescPullbackChart remove_translation cannot be enabled "
                "when frozen atoms are present");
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
            return rgdesc::SystemView::triclinic(pos_span, cell_row_major_,
                                                 periodic_, z_span, mask_span);
        }
        return rgdesc::SystemView::free(pos_span, z_span, mask_span);
    }

    template <typename Fn>
    auto withSystemView(const Eigen::VectorXd& positions, Fn&& fn) const
        -> decltype(std::forward<Fn>(fn)(
            std::declval<const rgdesc::SystemView&>()))
    {
        validatePositions(positions);
        if (all_moving_) {
            return std::forward<Fn>(fn)(makeSystemView(positions));
        }
        const Eigen::VectorXd full = scatterFullPositions(positions);
        return std::forward<Fn>(fn)(makeSystemView(full));
    }

#if !(defined(RGDESC_VERSION_MAJOR) && defined(RGDESC_VERSION_MINOR) && \
      (RGDESC_VERSION_MAJOR > 0 || RGDESC_VERSION_MINOR >= 2))
    template <typename PlanT>
    static constexpr bool kPlanHasSecondOrder =
        requires(const PlanT& p, const rgdesc::SystemView& sys,
                 std::span<const double> u, std::span<const double> v) {
            {
                p.supports_second_order()
            } -> std::convertible_to<bool>;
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
    [[nodiscard]] Eigen::VectorXd computeDirectionalSecondDerivativeLegacy(
        const PlanT& plan, const Eigen::VectorXd& position,
        const Eigen::VectorXd& u, const Eigen::VectorXd& v) const
    {
        if constexpr (kPlanHasSecondOrder<PlanT>) {
            return withSystemView(position, [&](const rgdesc::SystemView& sys) {
                const std::vector<double> d2 =
                    plan.directional_second_derivative(
                        sys,
                        std::span<const double>(
                            u.data(), static_cast<std::size_t>(u.size())),
                        std::span<const double>(
                            v.data(), static_cast<std::size_t>(v.size())));
                if (static_cast<Eigen::Index>(d2.size()) != descriptor_dim_) {
                    throw std::runtime_error(
                        "RgdescPullbackChart directional second derivative "
                        "dimension mismatch");
                }
                return Eigen::VectorXd(Eigen::Map<const Eigen::VectorXd>(
                    d2.data(), descriptor_dim_));
            });
        } else {
            (void)plan;
            (void)position;
            (void)u;
            (void)v;
            throw std::runtime_error(
                "RgdescPullbackChart requires rgdesc >= 0.2.0 for "
                "second-order derivatives");
        }
    }

    template <typename PlanT>
    [[nodiscard]] Eigen::MatrixXd computeDirectionalJacobianLegacy(
        const PlanT& plan, const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const
    {
        if constexpr (kPlanHasSecondOrder<PlanT>) {
            const Eigen::Index n_dof = active_anchor_.size();
            return withSystemView(
                positions, [&](const rgdesc::SystemView& sys) {
                    const std::span<const double> v_span(
                        direction.data(), static_cast<std::size_t>(n_dof));
                    Eigen::MatrixXd dj(descriptor_dim_, n_dof);
                    std::vector<double> basis(static_cast<std::size_t>(n_dof),
                                              0.0);
                    for (Eigen::Index col = 0; col < n_dof; ++col) {
                        basis[static_cast<std::size_t>(col)] = 1.0;
                        const std::vector<double> d2 =
                            plan.directional_second_derivative(
                                sys,
                                std::span<const double>(basis.data(),
                                                        basis.size()),
                                v_span);
                        if (static_cast<Eigen::Index>(d2.size()) !=
                            descriptor_dim_) {
                            throw std::runtime_error(
                                "RgdescPullbackChart directional Jacobian "
                                "dimension mismatch");
                        }
                        dj.col(col) = Eigen::Map<const Eigen::VectorXd>(
                            d2.data(), descriptor_dim_);
                        basis[static_cast<std::size_t>(col)] = 0.0;
                    }
                    return dj;
                });
        } else {
            (void)plan;
            (void)positions;
            (void)direction;
            return Eigen::MatrixXd{};
        }
    }
#endif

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
