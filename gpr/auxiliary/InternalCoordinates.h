// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_AUXILIARY_INTERNALCOORDINATES_H_
#define GPR_AUXILIARY_INTERNALCOORDINATES_H_

#include <Eigen/Dense>
#include <Eigen/SparseQR>
#include <array>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gpr {
namespace geometry {

/// A primitive with no value at the geometry it is evaluated at: a bond of
/// zero length, an angle with a zero-length or collinear leg, a dihedral
/// whose plane is undefined. The arguments are well formed; the chart does
/// not cover that geometry.
class UndefinedInternalCoordinate : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

/// The internal-coordinate retraction could not be formed or solved.
/// Callers must not substitute the Cartesian trial: the failure is the
/// result.
class InternalCoordinateRetractionFailed : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class RetractionStatus {
    /// An accepted Gauss-Newton step whose residual improved, a constraint
    /// residual already within tolerance, or least-squares stationarity of
    /// a usable Jacobian. A step that is only below coordinate roundoff is
    /// not a retraction.
    Retracted,
    /// A valence-angle target lies outside [0, pi]. The Cartesian trial is
    /// retained and the residual is infinite: the target has no inverse.
    AngleDomain,
    /// No internal-coordinate step was produced. An undefined primitive
    /// gradient, including a valence angle on its collinear cone, is a
    /// failure rather than a retracted geometry.
    Failed,
};

enum class PrimitiveKind {
    Bond,
    Angle,
    Dihedral,
    /// Linear bend n . (u_hat + v_hat) for a collinear triple a-b-c with
    /// u = a - b, v = c - b and a fixed unit reference n orthogonal to the
    /// axis. The valence angle has a cone singularity at collinearity;
    /// the two linear bends with orthogonal
    /// references are the smooth chart of the same bending manifold.
    LinearBend,
};

struct PrimitiveInternal {
    PrimitiveKind kind = PrimitiveKind::Bond;
    std::array<int, 4> atoms = {-1, -1, -1, -1};
    /// Reference direction of a LinearBend; unused by the other kinds.
    Eigen::Vector3d reference = Eigen::Vector3d::Zero();

    [[nodiscard]] static PrimitiveInternal bond(int a, int b);
    [[nodiscard]] static PrimitiveInternal angle(int a, int b, int c);
    [[nodiscard]] static PrimitiveInternal dihedral(int a, int b, int c, int d);
    [[nodiscard]] static PrimitiveInternal linearBend(
        int a, int b, int c, const Eigen::Vector3d& reference);
    [[nodiscard]] int arity() const;
};

/// Treat a bending plane as unresolved when sin^2(theta) <= machine epsilon,
/// consistent with the 1/sqrt(epsilon) conditioning limit for chart inverses.
[[nodiscard]] bool angleIsCollinear(double sin2);

/// Replace every valence angle that is collinear at ~positions~ by the pair
/// of linear bends with orthogonal references, and drop every dihedral whose
/// inner triple is collinear (its plane is undefined). Angles that are not
/// collinear are returned unchanged.
[[nodiscard]] std::vector<PrimitiveInternal> resolveCollinearAngles(
    const std::vector<PrimitiveInternal>& primitives,
    const Eigen::VectorXd& positions, const std::array<double, 9>& cell = {});
/// Same over several geometries (a path): an angle collinear at ANY of them
/// becomes the bend pair (references from the first geometry where it is
/// collinear), a dihedral with an inner triple collinear at any is dropped.
/// A chart built from a path topology is evaluated at every geometry of the
/// path, so collinearity anywhere on it breaks the valence angle there.
[[nodiscard]] std::vector<PrimitiveInternal> resolveCollinearAngles(
    const std::vector<PrimitiveInternal>& primitives,
    const std::vector<Eigen::VectorXd>& geometries,
    const std::array<double, 9>& cell = {});

enum class BondGraphKind {
    Gabriel,
    RelativeNeighborhood,
};

[[nodiscard]] std::vector<PrimitiveInternal> primitiveTopologyFromBondGraph(
    int n_atoms, const std::vector<std::pair<int, int>>& bonds);
/// Open diametric-ball graph (Gabriel and Sokal 1969). Scale-free: no
/// radial cutoff. Frozen-frozen pairs are omitted when a moving-atom
/// mask is supplied.
[[nodiscard]] std::vector<std::pair<int, int>> gabrielBondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms = {},
    const std::array<double, 9>& cell = {});
/// Relative neighborhood graph (Toussaint 1980). Strict Gabriel
/// subgraph: edge (a,b) exists iff no k has both distances to a and b
/// smaller than the distance between a and b. Same moving-atom rule, no cutoff.
[[nodiscard]] std::vector<std::pair<int, int>> relativeNeighborhoodBondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms = {},
    const std::array<double, 9>& cell = {});
/// All distances, the Gabriel diametric ball and the lune test use the
/// minimum-image convention of ~cell~ (minimage); an all-zero cell is vacuum.
[[nodiscard]] std::vector<std::pair<int, int>> bondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms = {},
    BondGraphKind kind = BondGraphKind::Gabriel,
    const std::array<double, 9>& cell = {});
/// Union of per-geometry bond graphs. A forming or breaking pair that
/// is an edge at any listed geometry stays in the set.
[[nodiscard]] std::vector<std::pair<int, int>> unionBondGraph(
    int n_atoms, const std::vector<Eigen::VectorXd>& geometries,
    const std::vector<char>& moving_atoms = {},
    BondGraphKind kind = BondGraphKind::Gabriel,
    const std::array<double, 9>& cell = {});
[[nodiscard]] std::vector<PrimitiveInternal> primitiveTopologyFromGeometry(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms = {},
    BondGraphKind kind = BondGraphKind::Gabriel,
    const std::array<double, 9>& cell = {});

[[nodiscard]] int countBonds(const std::vector<PrimitiveInternal>& primitives);
[[nodiscard]] int countAngles(const std::vector<PrimitiveInternal>& primitives);
[[nodiscard]] int countDihedrals(
    const std::vector<PrimitiveInternal>& primitives);

class InternalCoordinateSet {
public:
    InternalCoordinateSet(int n_atoms, std::vector<char> moving_atoms,
                          std::vector<PrimitiveInternal> primitives,
                          std::array<double, 9> cell = {});

    /// Exact coordinate definition, including primitive order and bend axes.
    /// Equal definitions share a chart at the same Cartesian anchor.
    [[nodiscard]] bool hasSameDefinition(
        const InternalCoordinateSet& other) const noexcept;

    [[nodiscard]] int numAtoms() const noexcept
    {
        return n_atoms_;
    }
    [[nodiscard]] const std::vector<char>& movingAtoms() const noexcept
    {
        return moving_atoms_;
    }
    [[nodiscard]] const std::vector<PrimitiveInternal>& primitives() const
    {
        return primitives_;
    }
    [[nodiscard]] const std::vector<Eigen::Index>& activeColumns() const
    {
        return active_columns_;
    }
    [[nodiscard]] const std::array<double, 9>& cell() const noexcept
    {
        return cell_;
    }

    [[nodiscard]] Eigen::VectorXd values(
        const Eigen::VectorXd& positions) const;
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& positions) const;
    /// Derivative of jacobian(positions) along a Cartesian direction, exact
    /// by forward-over-forward AutoDiff of each primitive. Throws
    /// UndefinedInternalCoordinate where a primitive has no curvature,
    /// including a valence angle at collinearity.
    [[nodiscard]] Eigen::MatrixXd directionalJacobian(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const;
    /// Cartesian Hessian of the weighted sum of the primitives,
    /// sum_i weights_i d^2 q_i / dx dx, exact by the same AutoDiff as
    /// directionalJacobian and with its refusals. With the energy gradient
    /// in the primitives as weights it is the part of a Cartesian Hessian
    /// that the curvature of the coordinates makes.
    [[nodiscard]] Eigen::MatrixXd weightedHessian(
        const Eigen::VectorXd& positions, const Eigen::VectorXd& weights) const;
    [[nodiscard]] Eigen::MatrixXd activeJacobian(
        const Eigen::VectorXd& positions) const;
    [[nodiscard]] Eigen::VectorXd activeStep(
        const Eigen::VectorXd& full_step) const;
    /// Primitive changes B * direction without forming the dense Wilson
    /// matrix. Rows are the primitive order of this set.
    [[nodiscard]] Eigen::VectorXd linearizedChange(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const;
    /// Outcome of a linearized retraction. ~Failed~ leaves ~positions~
    /// empty: that is not a Cartesian substitute for the retraction.
    /// ~AngleDomain~ retains the Cartesian trial and sets ~residual~ to
    /// infinity because a valence target outside [0, pi] has no inverse.
    struct RetractionReport {
        Eigen::VectorXd positions;
        /// Gauss-Newton iterations; in a wide system the geometries tried.
        int iterations = 0;
        /// Sparse Wilson rows harvested: the anchor pass, each iteration,
        /// and the gradient recheck of an accepted geometry or, in a wide
        /// system, the Cartesian trial.
        std::size_t wilson_rows_evaluated = 0;
        double residual = 0.0;
        /// Rank of the anchor Wilson row space at the chart's singular-value
        /// cutoff. Zero when that factorisation was not formed. Corrections
        /// are drawn from the rows of this space that the retraction can
        /// resolve.
        Eigen::Index anchor_rank = 0;
        RetractionStatus status = RetractionStatus::Failed;
    };
    /// Gauss-Newton retraction onto the linearized internal-coordinate
    /// target. Retracted requires an accepted step whose residual improved,
    /// a constraint residual within tolerance, or least-squares stationarity
    /// of a usable Jacobian. A correction below the coordinate resolution
    /// does not succeed on its own. That resolution is the spread of the
    /// involved atoms about their centroid, so a translation of the molecule
    /// does not change it. An undefined primitive gradient fails the
    /// retraction. Redundant primitives make the linearized target
    /// inconsistent, so the residual floor is generally far above epsilon
    /// and stationarity of a usable Jacobian ends the iteration. The anchor
    /// row space comes from the chart's sparse QR and compact-R SVD, and
    /// each step from the same factorisations at the current geometry. Rows
    /// below the dense retraction's relative cutoff stay in the reported
    /// rank and are not inverted.
    ///
    /// A left-looking QR of the Gabriel complex does not fit the retraction
    /// budget of a wide system, one with more than 160 active coordinates.
    /// rgmin's trust-region Newton-CG driver solves its normal equations in
    /// the same row space, the complement of the rigid motions that the
    /// primitives leave unresolved. It refuses a geometry with an undefined
    /// primitive gradient; only the Cartesian trial must not have one.
    [[nodiscard]] RetractionReport retractLinearizedReport(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& cartesian_step) const;
    [[nodiscard]] Eigen::VectorXd retractLinearized(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& cartesian_step) const
    {
        const RetractionReport report =
            retractLinearizedReport(positions, cartesian_step);
        if (report.status == RetractionStatus::Failed) {
            throw InternalCoordinateRetractionFailed(
                "internal coordinate retraction failed");
        }
        return report.positions;
    }

private:
    int n_atoms_ = 0;
    std::vector<char> moving_atoms_;
    std::vector<PrimitiveInternal> primitives_;
    std::vector<Eigen::Index> active_columns_;
    std::array<double, 9> cell_{};

    [[nodiscard]] Eigen::VectorXd residualToTarget(
        const Eigen::VectorXd& target, const Eigen::VectorXd& current) const;
    void validatePositions(const Eigen::VectorXd& positions) const;
};

/// Sella restricted_step.MaxInternalStep radii: 0.2 Å for bonds and
/// linear bends, 0.2 rad for valence angles, 0.3 rad for dihedrals.
[[nodiscard]] Eigen::VectorXd sellaInternalTrust(
    const InternalCoordinateSet& coordinates);

/// Scale a Cartesian step so no linearized primitive change exceeds its
/// trust radius (Sella MaxInternalStep). An empty trust vector uses
/// ~sellaInternalTrust~.
[[nodiscard]] Eigen::VectorXd scaleCartesianStepToInternalTrust(
    const InternalCoordinateSet& coordinates, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& cartesian_step,
    const Eigen::VectorXd& internal_trust_per_primitive = {});

/// MaxInternalStep, then Gauss-Newton retraction onto the linearized
/// internal-coordinate target. A valence target outside the angle chart
/// returns the scaled Cartesian trial. Any other failure throws
/// ~InternalCoordinateRetractionFailed~.
[[nodiscard]] Eigen::VectorXd retractRestrictedStep(
    const InternalCoordinateSet& coordinates, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& cartesian_step,
    const Eigen::VectorXd& internal_trust_per_primitive = {});

/// A differentiable scalar-coordinate map on Cartesian positions.
/// The anchor basis describes local directions; it does not impose constraints
/// on atomic motion unless those constraints define the chart explicitly.
class CoordinateChart {
public:
    virtual ~CoordinateChart() = default;
    [[nodiscard]] bool valid() const noexcept
    {
        return rank() > 0;
    }
    [[nodiscard]] virtual Eigen::Index rank() const noexcept = 0;
    [[nodiscard]] virtual const Eigen::VectorXd& anchor() const noexcept = 0;
    [[nodiscard]] virtual const Eigen::MatrixXd& tangentBasis()
        const noexcept = 0;
    [[nodiscard]] virtual const Eigen::MatrixXd& tangentProjector()
        const noexcept = 0;
    [[nodiscard]] virtual Eigen::VectorXd coordinates(
        const Eigen::VectorXd& positions) const = 0;
    [[nodiscard]] virtual Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& positions) const = 0;
    /// False when directionalJacobian is the empty default. A Hessian that
    /// needs this derivative refuses; it does not difference the Jacobian.
    [[nodiscard]] virtual bool providesDirectionalJacobian() const noexcept
    {
        return false;
    }
    /// Exact derivative of jacobian(positions) along direction. A chart
    /// without second derivatives returns an empty matrix, and consumers
    /// that need its curvature refuse rather than difference the Jacobian.
    [[nodiscard]] virtual Eigen::MatrixXd directionalJacobian(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const
    {
        (void)positions;
        (void)direction;
        return Eigen::MatrixXd{};
    }
};

/// Affine coordinates z = N^T (x - anchor), with orthonormal N spanning ker A.
/// A contains explicit linear constraints. An empty A retains every Cartesian
/// direction, including normal motion at planar and linear geometries.
class AffineCoordinateChart final : public CoordinateChart {
public:
    AffineCoordinateChart(Eigen::VectorXd anchor,
                          const Eigen::MatrixXd& constraint_jacobian);
    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return tangent_basis_.cols();
    }
    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return anchor_;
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
        const Eigen::VectorXd& positions) const override;
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& positions) const override;
    [[nodiscard]] bool providesDirectionalJacobian() const noexcept override
    {
        return true;
    }
    [[nodiscard]] Eigen::MatrixXd directionalJacobian(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const override;

private:
    void validatePositions(const Eigen::VectorXd& positions) const;
    Eigen::VectorXd anchor_;
    Eigen::MatrixXd tangent_basis_;
    Eigen::MatrixXd tangent_projector_;
};

/// Fixed nonredundant tangent chart for one molecular-geometry neighbourhood.
///
/// At the anchor x0, the thin SVD of the Wilson matrix is B0 = U S V^T. The
/// chart maps redundant primitive-coordinate changes into orthonormal local
/// coordinates
///
///     z(x) = S^-1 U^T wrap(q(x) - q(x0)).
///
/// Its anchor Jacobian is V^T and its Cartesian pullback metric is the
/// projector V V^T. Symmetry generators of the coordinate map lie in its
/// null space. Isolated pair distances have translation and rotation
/// symmetry; a fixed periodic cell or frozen atoms can restrict that symmetry.
class InternalCoordinateChart : public CoordinateChart {
public:
    InternalCoordinateChart(
        std::shared_ptr<const InternalCoordinateSet> internal_coordinates,
        Eigen::VectorXd anchor_positions);

    [[nodiscard]] bool valid() const noexcept
    {
        return rank() > 0;
    }
    [[nodiscard]] Eigen::Index rank() const noexcept override
    {
        return tangent_basis_.cols();
    }
    [[nodiscard]] const Eigen::VectorXd& anchor() const noexcept override
    {
        return anchor_positions_;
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
    [[nodiscard]] const InternalCoordinateSet& internalCoordinates() const
    {
        return *internal_coordinates_;
    }

    [[nodiscard]] Eigen::VectorXd coordinates(
        const Eigen::VectorXd& positions) const override;
    [[nodiscard]] Eigen::MatrixXd jacobian(
        const Eigen::VectorXd& positions) const override;
    [[nodiscard]] bool providesDirectionalJacobian() const noexcept override
    {
        return true;
    }
    /// Applies the anchor's compact QR coordinate map to
    /// D_direction B(positions); throws UndefinedInternalCoordinate where a
    /// primitive has no curvature.
    [[nodiscard]] Eigen::MatrixXd directionalJacobian(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const override;
    /// Cartesian Hessian of the weighted sum of the chart coordinates,
    /// sum_a weights_a d^2 z_a / dx dx, at positions; one weight per
    /// coordinate. Throws UndefinedInternalCoordinate where a primitive has
    /// no curvature.
    [[nodiscard]] Eigen::MatrixXd weightedHessian(
        const Eigen::VectorXd& positions, const Eigen::VectorXd& weights) const;

private:
    using SparseWilsonMatrix = Eigen::SparseMatrix<double>;
    using SparseWilsonQr =
        Eigen::SparseQR<SparseWilsonMatrix, Eigen::COLAMDOrdering<int>>;

    std::shared_ptr<const InternalCoordinateSet> internal_coordinates_;
    Eigen::VectorXd anchor_positions_;
    Eigen::VectorXd anchor_internal_values_;
    SparseWilsonQr anchor_qr_;
    Eigen::Index compact_qr_rows_ = 0;
    /// S^-1 U_R^T from the compact R factor's SVD. Applying the sparse QR
    /// factor's Q^T first gives S^-1 U^T without forming B^T or a Gram matrix.
    Eigen::MatrixXd inverse_r_left_;
    Eigen::MatrixXd tangent_basis_;
    Eigen::MatrixXd tangent_projector_;
};

[[nodiscard]] Eigen::MatrixXd constraintFreeBasis(
    const Eigen::MatrixXd& constraint_jacobian);

}  // namespace geometry
}  // namespace gpr

#endif  // GPR_AUXILIARY_INTERNALCOORDINATES_H_
