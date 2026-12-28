// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file NEBPath.h
 * @brief NEB path management: image chain, spring forces, climbing image.
 *
 * Manages a chain of atomic images between initial and final states.
 * Implements the nudged elastic band method with optional climbing image.
 *
 * From ChemGP neb.rs, neb_path.rs.
 *
 * @see GaussianProcessRegression, AtomicDimer
 */

#ifndef GPR_NEB_NEBPATH_H_
#define GPR_NEB_NEBPATH_H_

#include <Eigen/Dense>
#include <array>
#include <limits>
#include <vector>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"
#include "../auxiliary/ForceNorm.h"
#include "../auxiliary/MinImage.h"

namespace gpr {
namespace neb {

struct PathSeed;

/** Maximum atomic force for Cartesian systems, Euclidean norm for toy PESs. */
double saddleForceMagnitude(const Eigen::VectorXd& gradient);

/**
 * @brief A single image on the NEB path.
 */
struct Image {
    Eigen::VectorXd positions;  // flat [x1,y1,z1,...], 3*N_atoms
    double energy = 0.0;
    Eigen::VectorXd gradient;  // dE/dR, same size as positions
    bool is_endpoint = false;  // true for initial/final (fixed)
    bool is_climbing = false;  // true for climbing image
    bool evaluated = false;    // true if energy/gradient computed
    // GP posterior-mean energy variance at this image's current geometry,
    // refreshed by the GP-OIE outer loop. Compared against
    // NEBPath::posteriorVarianceThreshold() to decide when the GP is
    // confident enough about an image (e.g. the climbing image) for the
    // dimer handover, replacing iteration-count heuristics.
    double posterior_variance = std::numeric_limits<double>::infinity();
};

/**
 * @brief NEB path: chain of images between two endpoints.
 */
class NEBPath {
public:
    /**
     * @brief Initialize path with linear interpolation between endpoints.
     *
     * @param initial Initial state positions (flat)
     * @param final_state Final state positions (flat)
     * @param n_images Number of intermediate images (excluding endpoints)
     * @param spring_constant NEB spring constant k
     */
    NEBPath(const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
            int n_images, double spring_constant = 0.1);

    /**
     * @brief Initialize path from explicit image positions.
     *
     * @param image_positions Matrix with one image per row, endpoints included.
     * @param spring_constant NEB spring constant k
     */
    NEBPath(const EigenMatrix& image_positions, double spring_constant = 0.1);

    /**
     * @brief Initialize from IDPP (image dependent pair potential)
     * interpolation.
     *
     * Better initial path than linear interpolation for molecular systems.
     * The per-image seed is rgsaddle_idpp_fixed_path. collective is the
     * alternating S-IDPP seed with the insertion stage skipped; rgsaddle
     * has no collective entry of its own.
     *
     * @param n_atoms Number of atoms (positions.size() / 3)
     * @param collective If true, relax the whole chain together.
     */
    void initializeIDPP(int n_atoms, bool collective = false);
    void initializeIDPP(int n_atoms, const std::vector<char>& moving_atoms,
                        bool collective = false);

    /**
     * @brief Initialize via Sequential IDPP (SIDPP).
     * rgsaddle_sidpp_alternating_path. The spring on that call is the
     * unit IDPP spring, not the physical NEB spring.
     */
    void initializeSIDPP(int n_atoms, double alpha = 0.33);
    void initializeSIDPP(int n_atoms, const std::vector<char>& moving_atoms,
                         double alpha = 0.33);

    /**
     * @brief Initialize via inverse-distance S-IDPP.
     * rgsaddle_sidpp_alternating_inverse_distance_path. This is the
     * --sidpp-geodesic blend (close pairs stay close longer). It is not
     * rgsaddle_geodesic_path, which minimises a redundant-coordinate
     * length and needs a chart.
     */
    void initializeSIDPPGeodesic(int n_atoms, double alpha = 0.33);
    void initializeSIDPPGeodesic(int n_atoms,
                                 const std::vector<char>& moving_atoms,
                                 double alpha = 0.33);

    /**
     * @brief Compute NEB forces for all intermediate images.
     *
     * For each image i (not endpoint):
     *   F_NEB = F_perp + F_spring_parallel
     *
     * Where:
     *   F_perp = F - (F . tau) * tau   (perpendicular to path)
     *   F_spring = k times [length(r_{i+1} - r_i) -
     *                       length(r_i - r_{i-1})] times tau
     *   tau = normalized tangent along path
     *
     * For climbing image:
     *   F_CI = F - 2*(F . tau)*tau   (inverted parallel component)
     */
    void computeNEBForces();

    /**
     * @brief Enable climbing image on the highest-energy intermediate image.
     *
     * The image climbs only when it lies above both endpoints by more than
     * rounding. Otherwise no image climbs, and every interior image keeps
     * its spring.
     */
    void enableClimbingImage();

    /**
     * @brief Highest finite interior energy, or -1 when none exists.
     *
     * A non-finite energy is not a candidate. A strict interior local
     * maximum wins a tie at that energy over a non-strict shoulder, and
     * loses to any strictly higher interior energy. The lowest index
     * breaks remaining ties.
     */
    int highestEnergyImageIndex() const;
    /// Like highestEnergyImageIndex, but if ~preferred~ is still a strict
    /// interior local maximum, keep it (CI continuity on multi-saddle bands).
    int highestEnergyImageIndexPreferring(int preferred) const;

    /**
     * @brief Strict interior local maximum, else the highest finite energy.
     *
     * A higher shoulder that is not itself strict does not replace a
     * lower strict maximum. Non-finite energies are not candidates.
     * The GP-OIE candidate uses this so the seeded reaction coordinate
     * keeps the climb. highestEnergyImageIndex remains the global maximum.
     */
    int highestLocalMaximumImageIndex() const;
    int highestLocalMaximumImageIndexPreferring(int preferred) const;

    /// Per-degree-of-freedom force variance for image i, from the surrogate.
    /// When set, computeNEBForces removes the tangent component in the
    /// Sigma^{-1} metric instead of the Euclidean one (UA-NEB, Yu and Wang,
    /// DOI 10.48550/arxiv.2605.24401), so a direction the model has not
    /// resolved does not steer the band as strongly as one it has. Passing an
    /// empty vector, or never calling this, keeps the classical projection.
    void setForceVariance(int i, const Eigen::VectorXd& variance);
    void clearForceVariance();
    [[nodiscard]] bool hasForceVariance(int i) const;

    /// ASE row-major cell. A lattice other than the 25 A vacuum box makes
    /// inter-image chords, tangents, springs and arc-length resampling use
    /// the minimum-image segment displacement on the periodic axes. On that
    /// lattice, reparametrizeByMetricArcLength multiplies its factor by
    /// that displacement, geodesic q_ab at each stored image uses
    /// pairVector (PairBox::displacement from Ra to Rb), the Newton start
    /// is orig[k] + alpha * segmentDisplacement with alpha the q-arc
    /// fraction, and the inverse-distance segment metric uses that same
    /// pairVector displacement. An open axis stays unwrapped. A zero cell
    /// keeps the Cartesian difference.
    void setPeriodicCell(const std::array<double, 9>& cell);

    /// Rebuild interior images on the chord between the current endpoints.
    void interpolateFromEndpoints();

    /// Zero entries stay at the reactant coordinate and carry no NEB force.
    /// Empty means every atom moves.
    void setMovingAtoms(std::vector<char> moving_atoms);

    /// Fixed atoms that pin the frame but are not part of the band
    /// coordinates (the band carries only the moving atoms). A periodic band
    /// then keeps its net translation: it is a real displacement against
    /// the fixed atoms, not a free slide of the crystal.
    void setExternalFixedAtoms(bool present);

    /**
     * @brief Band coordinates that carry the springs; empty means all.
     *
     * With a non-empty set the spring of a segment measures the
     * displacement of these coordinates alone and acts along the tangent
     * restricted to them. The perpendicular projection keeps the full
     * tangent. The restricted direction has a positive projection on the
     * tangent, so a stationary band still has zero perpendicular force and
     * balanced springs on every image: the path is the same nudged elastic
     * band, with its images spaced by the motion of these coordinates.
     *
     * A spring acts along the tangent, where the true force is projected
     * out. A spectator mode softer than the spring constant (the free
     * layers of a slab sliding rigidly over its fixed layers) that enters
     * the tangent is then held by nothing but the spring, which drives it.
     * Restricting the springs to the coordinates the reaction moves leaves
     * such modes to the true force alone.
     *
     * Spring rest lengths, when set, are lengths in the same measure.
     */
    /// `weights` parallels `coordinates`. A weight is the share of the
    /// configured spring that coordinate carries: 1 is the full spring,
    /// 0 leaves the coordinate out of the length and the force. Empty
    /// weights are 1 on every listed coordinate.
    void setSpringCoordinates(std::vector<Eigen::Index> coordinates,
                              std::vector<double> weights = {});
    const std::vector<Eigen::Index>& springCoordinates() const
    {
        return spring_coordinates_;
    }
    const std::vector<double>& springWeights() const
    {
        return spring_weights_;
    }

    /// Remove whole-molecule rigid motion from an isolated, unfrozen path.
    /// Generic coordinate paths retain their Cartesian geometry by default.
    void setMolecularRigidMotion(bool enabled);
    [[nodiscard]] bool molecularRigidMotion() const;

    /// Project a force or step onto the molecular internal-motion space.
    /// Linear molecules retain both bending directions.
    void projectPhysicalVector(const Eigen::VectorXd& reference,
                               Eigen::Ref<Eigen::VectorXd> vector) const;

    /// Proper rigid alignment with fixed atom correspondence; no reassignment.
    [[nodiscard]] Eigen::VectorXd alignMolecularGeometry(
        const Eigen::VectorXd& reference,
        const Eigen::VectorXd& geometry) const;

    /// Normalize seed frames before evaluation, invalidating changed images.
    void alignMolecularFrames();

    /// Copy reactant coordinates onto fixed atoms.
    void pinFixedAtoms(Eigen::Ref<Eigen::VectorXd> positions) const;

    /// Zero a force on fixed atoms.
    void maskFixedForce(Eigen::Ref<Eigen::VectorXd> force) const;

    [[nodiscard]] bool usesPeriodicCell() const noexcept
    {
        return periodic_;
    }

    /// Minimum-image box of a periodic cell, or null when the path is open.
    [[nodiscard]] const gpr::geometry::PairBox* minimumImageBox() const noexcept
    {
        return periodic_ ? &periodic_box_ : nullptr;
    }

    /**
     * @brief Get the NEB force for image i.
     */
    const Eigen::VectorXd& nebForce(int i) const
    {
        return neb_forces_[i];
    }

    /** Physical force magnitude without the climbing-image reflection. */
    double saddleForce(int i) const
    {
        return forceMagnitude(images_[i].gradient);
    }

    void setConvergenceForceNorm(std::optional<ConvergenceNormType> norm)
    {
        convergence_force_norm_ = norm;
    }

    /** Force tolerance of the search, in the stopping norm. */
    void setConvergenceForceTolerance(double tolerance)
    {
        convergence_force_tolerance_ = tolerance;
    }

    [[nodiscard]] double convergenceForceTolerance() const
    {
        return convergence_force_tolerance_;
    }

    ConvergenceNormType convergenceForceNorm(Eigen::Index dof) const
    {
        return convergence_force_norm_.value_or(gpr::defaultForceNorm(dof));
    }

    /** Physical and prediction-error forces use the same stopping norm. */
    double forceMagnitude(const Eigen::VectorXd& force) const
    {
        return gpr::forceNorm(force, convergenceForceNorm(force.size()));
    }

    /** The automatic whole-band measure is the Euclidean image norm. */
    double nebForceMagnitude(int i) const
    {
        return gpr::forceNorm(
            neb_forces_[i],
            convergence_force_norm_.value_or(ConvergenceNormType::L2_NORM));
    }

    /**
     * @brief Stiffness the tangent adds to image i across the path.
     *
     * The band force of an image, -g + (g . tau) tau, depends on the
     * image's own position through its tangent as well as through the
     * gradient. With the unnormalised tangent t = a tau_plus + b tau_minus
     * the derivative of the force with respect to that position is
     * -(H + s (I - tau tau^T)) up to terms that vanish with the
     * perpendicular force, where s = -(g . tau) (b - a) / abs(t). On a rising
     * profile the tangent is the forward chord (a = 1, b = 0) and on a
     * falling one the backward chord (a = 0, b = 1), so
     * s = abs(g . tau) / abs(t): the image is held across the path by the
     * parallel gradient over the chord length in addition to the curvature
     * of the surface. A climbing image carries the term twice. The value
     * is negative where the gradient opposes the energy ordering, and zero
     * for endpoints, non-finite energies and a vanishing tangent.
     *
     * A relaxation that preconditions with the Hessian alone overshoots
     * every mode softer than this stiffness.
     */
    [[nodiscard]] double tangentStiffness(int i) const;

    /**
     * @brief Improved (energy-weighted) tangent at image i,
     *        normalised. Used by the OCINEB controller to seed
     *        the dimer's initial mode at the CI image when no
     *        cached eigenvector is available.
     */
    Eigen::VectorXd tangentAt(int i) const
    {
        return tangent(i);
    }

    /** Displacement from one point to another in the frame of the first, by
     *  the minimum image or after the rigid alignment that the band uses. */
    [[nodiscard]] Eigen::VectorXd segmentDisplacement(
        const Eigen::VectorXd& from, const Eigen::VectorXd& to) const;

    /** The same from one image to another. */
    [[nodiscard]] Eigen::VectorXd imageDisplacement(int from, int to) const
    {
        return segmentDisplacement(images_[from].positions,
                                   images_[to].positions);
    }

    /** Record that measurements found no barrier between an endpoint and the
     *  image next to it. Endpoints do not move, so one search asks once. */
    void ruleOutBarrierBeside(int end)
    {
        barrier_ruled_out_[end == 0 ? 0 : 1] = true;
    }

    [[nodiscard]] bool barrierRuledOutBeside(int end) const
    {
        return barrier_ruled_out_[end == 0 ? 0 : 1];
    }

    /**
     * @brief Access image i.
     */
    Image& image(int i)
    {
        return images_[i];
    }
    const Image& image(int i) const
    {
        return images_[i];
    }

    int numImages() const
    {
        return static_cast<int>(images_.size());
    }
    int numIntermediate() const
    {
        return numImages() - 2;
    }

    /**
     * @brief Get all intermediate image positions as a matrix.
     *
     * @return Matrix of shape (n_intermediate, n_coords)
     */
    EigenMatrix intermediatePositions() const;

    /// @brief All image positions in path order, including both endpoints.
    EigenMatrix positionsMatrix() const;

    /// @brief Pack the complete band in row-major order for GP kernels.
    Coord coordinates() const;

    /// @brief Copy consecutive images into a preallocated matrix or map.
    /// A mismatched range or width leaves the destination untouched.
    template <typename Derived>
    [[nodiscard]] bool copyPositions(Eigen::MatrixBase<Derived>& out,
                                     int first = 0) const
    {
        if (first < 0 || first > numImages() ||
            out.rows() > numImages() - first)
            return false;
        for (Eigen::Index i = 0; i < out.rows(); ++i)
            if (images_[first + i].positions.size() != out.cols()) return false;
        for (Eigen::Index i = 0; i < out.rows(); ++i)
            out.row(i) = images_[first + i].positions.transpose();
        return true;
    }

    /**
     * @brief Set energies and gradients for images from an Observation.
     *
     * Accepts scalar energies stored as one row or one column. Checks the
     * entire batch before updating any images.
     */
    void setFromObservation(const Observation& obs, int start_image = 1);

    /**
     * @brief Set the spring constant bounds for the energy-weighted
     * variable-spring force computation.
     *
     * Mirrors the eOn ~WeightedSpring~ parameters
     * (~neb_options.spring.weighting.k_min~ and ~.k_max~). Springs in
     * the saddle region (E_pair near E_max) approach ~k_max~; springs
     * in the basins (E_pair near or below E_ref) drop to ~k_min~. The
     * rgsaddle taper measures from the lower endpoint to the highest
     * image, including the endpoints.
     *
     * Default ~k_min~ derived from the constructor's spring_constant
     * as ~0.1 * spring_constant~ for backwards compatibility; the
     * spring_constant ctor parameter is the k_max value.
     */
    void setSpringBounds(double k_max, double k_min)
    {
        spring_constant_ = k_max;
        spring_constant_min_ = k_min;
    }

    /**
     * @brief Toggle the geometric (cubic-potential) spring on the
     * intermediate-image NEB force. With geometric=true the parallel
     * spring force becomes ~F_par = k * (d_n^2 - d_p^2) * tau~
     * (derived from U = (k/3) sum ||R_{i+1}-R_i||^3); the
     * perpendicular component cancels exactly under right-triangle
     * perturbations of dense meshes and ~K_eff = 4 k s~ scales
     * linearly in spacing. The energy-weighted ~spring_constant_min_~
     * tapering is ignored when geometric mode is on -- the cubic
     * potential's natural softening replaces it.
     */
    void setGeometricSpring(bool on)
    {
        use_geometric_spring_ = on;
    }
    bool geometricSpring() const
    {
        return use_geometric_spring_;
    }

    /**
     * @brief Allow the energy-weighted spring taper.
     *
     * With the taper allowed (the default) the springs are weighted by
     * image energy whenever the whole profile is measured, or whenever
     * none of it is, and sit at ~k_max~ on a mixed profile. A band that
     * relaxes on a surrogate (measured endpoints, predicted interior)
     * and is certified on measured rows passes through both states at
     * the same geometry: the relaxation stops on uniform springs, the
     * full-band measurement then reads the weighted springs, and the
     * difference ~(k_+ - k_-) d~ on the basin-side images is reported as
     * a true NEB force that no surrogate step can remove. Such a band
     * turns the taper off so that every image carries the same spring
     * law whichever of its rows are measured.
     */
    void setEnergyWeightedSprings(bool on)
    {
        energy_weighted_springs_ = on;
    }
    bool energyWeightedSprings() const
    {
        return energy_weighted_springs_;
    }

    /**
     * @brief Per-segment spring rest lengths (numImages()-1 entries).
     *
     * When set, the intermediate-image spring force is
     * ~k_max ((d_plus - l_plus) - (d_minus - l_minus))~ with the uniform
     * ~k_max~, so the relaxed band reproduces the rest lengths up to a
     * common offset, and every arc-length reparametrization places the
     * images at the cumulative rest-length fractions instead of at equal
     * spacing. The inverse-distance geodesic reparameterizer applies the
     * same fractions along its q-space arc. An empty vector restores the
     * zero-rest-length energy-weighted spring and equal spacing. The rest
     * lengths are the equidistribution of the chord-tangent leak
     * (gpr::neb::detail::chordLeakSpringRestLengths).
     */
    void setSpringRestLengths(std::vector<double> rest_lengths);
    const std::vector<double>& springRestLengths() const
    {
        return spring_rest_lengths_;
    }

    /**
     * @brief Maximum relative deviation of image spacing from uniform.
     *
     * For a chain of total arc length L with N images, the uniform
     * segment length is h = L / (N-1). This returns max_i abs(s_i - h) / h
     * where s_i is the segment displacement norm (or the weighted spring
     * length after removing a free periodic crystal's net translation when
     * spring coordinates are set). Zero means uniformly spaced; a value >1
     * means at least one segment is more than 2x the mean. Callers gate
     * path reparametrization on this returning above a tolerance.
     */
    double maxSpacingDeviation() const;

    /**
     * @brief Maximum relative spacing deviation measured in a pullback metric.
     *
     * Uses the same segment metric factors consumed by
     * reparametrizeByMetricArcLength(). The deviation is local and
     * scale-free: max_i abs(ell_i - mean(ell)) / mean(ell), where ell_i is
     * the metric length of segment i.
     */
    double maxMetricSpacingDeviation(
        const std::vector<Eigen::MatrixXd>& segment_metric_factors) const;

    /**
     * @brief Redistribute interior images uniformly along arc length.
     *
     * Computes cumulative arc length along the current chain, then
     * resamples each interior image at uniform arc-length spacing via
     * piecewise-linear interpolation between the original positions.
     * Endpoints are unchanged. A resampled image drops its energy, gradient,
     * evaluated flag, posterior variance (back to +infinity), and force
     * variance, because that state does not describe the new positions.
     * Cached NEB forces on every intermediate image are zeroed. The caller
     * must refresh the surrogate predictions and call computeNEBForces()
     * before the next L-BFGS step.
     *
     * Returns the maxSpacingDeviation() measured BEFORE reparametrizing.
     *
     * Quasi-Newton state held by the band L-BFGS optimizer is invalidated
     * by this operation: every curvature pair (s_k, y_k) is indexed
     * against the pre-reparam parameterization, so the caller MUST reset
     * its optimizer's history after this call returns.
     */
    double reparametrizeByArcLength();

    /**
     * @brief Redistribute the two subchains while preserving one image.
     *
     * The preserved image is an exact observation anchor, such as a
     * dimer-refined saddle row. Images on each side are resampled uniformly
     * along their own arc-length interval; endpoints and the anchor retain
     * their coordinates and exact-data state. Non-anchor interiors are
     * invalidated like reparametrizeByArcLength().
     */
    double reparametrizeByArcLengthKeepingImage(int anchor_index);

    /**
     * @brief Redistribute interior images uniformly in a pullback metric.
     *
     * segment_metric_factors[i] maps segmentDisplacement(images[i].positions,
     * images[i + 1].positions) into the coordinate space used to measure
     * that segment. Once setPeriodicCell has installed a lattice, that
     * displacement is the minimum-image chord on the periodic axes. An
     * open axis stays unwrapped. With no lattice it is the Cartesian
     * difference, or the rigid chord when molecularRigidMotion() is set.
     * For internal-coordinate spacing the factor is an internal-coordinate
     * Jacobian supplied by the caller; for IRC mass weighting it is
     * diag(sqrt(m)).
     *
     * The segment length is ||B_i * segmentDisplacement||. An interior
     * image is the point at the target arc fraction along that
     * displacement, passed through alignMolecularGeometry, which returns
     * the point unchanged unless molecularRigidMotion() is set. Endpoints
     * are unchanged; interior energies, gradients, evaluated flags,
     * posterior variances, force variances, and cached NEB forces are
     * invalidated in the same way as reparametrizeByArcLength().
     */
    double reparametrizeByMetricArcLength(
        const std::vector<Eigen::MatrixXd>& segment_metric_factors);

    /**
     * @brief Metric pullback variant of reparametrizeByArcLengthKeepingImage().
     */
    double reparametrizeByMetricArcLengthKeepingImage(
        const std::vector<Eigen::MatrixXd>& segment_metric_factors,
        int anchor_index);

    /**
     * @brief Build segment metric factors for inverse-distance coordinates.
     *
     * For each segment, evaluates the Jacobian of q_ab = 1 / r_ab at
     * the segment midpoint for every atom pair a < b. When
     * setPeriodicCell has installed a lattice, the midpoint is
     * images_[seg].positions + 0.5 * segmentDisplacement, the middle of
     * the minimum-image chord, and the pair vector is
     * periodic_box_.displacement(Ra, Rb), which is what pairVector
     * returns. An open axis stays unwrapped. Vacuum and no-cell
     * behaviour is unchanged. Passing the returned factors into
     * reparametrizeByMetricArcLength() spaces the band uniformly in the
     * local inverse-distance coordinate metric used by geodesic IDPP.
     */
    std::vector<Eigen::MatrixXd> inverseDistanceSegmentMetricFactors(
        int n_atoms) const;

    /**
     * @brief Build inverse-distance segment factors over active atom pairs.
     *
     * moving_atoms[a] marks atoms whose coordinates may change along the band.
     * Pairs where both atoms are fixed are removed from the pullback metric,
     * while moving-moving and moving-fixed pairs remain. An empty mask keeps
     * every pair active.
     */
    std::vector<Eigen::MatrixXd> inverseDistanceSegmentMetricFactors(
        int n_atoms, const std::vector<char>& moving_atoms) const;

    /**
     * @brief Redistribute the band by solving inverse-distance targets.
     *
     * Builds q_ab(R) = 1 / ||R_a - R_b|| for every active atom pair and
     * spaces the chain along that q-space arc. q_ab is evaluated at each
     * stored image. Once setPeriodicCell has installed a lattice,
     * pairVector returns PairBox::displacement(Ra, Rb), so r_ab is that
     * minimum-image length. An open axis stays unwrapped. With no
     * lattice, pairVector keeps the Cartesian difference Rb - Ra. The
     * Newton solve starts at orig[k] +
     * alpha * segmentDisplacement. alpha is (s_target - s[k]) /
     * (s[k + 1] - s[k]) when that denominator is above
     * std::numeric_limits<double>::min(), and zero otherwise. It is the
     * q-arc fraction, not 1/2.
     * When a lattice is installed, segmentDisplacement is the
     * minimum-image segment displacement. Spring rest lengths, when set,
     * fix the cumulative fractions; otherwise the spacing is uniform.
     * Each target q is mapped back to Cartesian coordinates with an SVD
     * Gauss-Newton internal-coordinate step. Moved images are invalidated
     * like reparametrizeByArcLength(). This is the NEB reparameterization
     * analogue of the geodesic internal coordinate update in Hermes et al.
     * (doi:10.1063/5.0060146).
     */
    double reparametrizeByInverseDistanceGeodesicArcLength(int n_atoms);
    double reparametrizeByInverseDistanceGeodesicArcLength(
        int n_atoms, const std::vector<char>& moving_atoms);

    /**
     * @brief Anchor-preserving inverse-distance geodesic reparameterization.
     */
    double reparametrizeByInverseDistanceGeodesicArcLengthKeepingImage(
        int n_atoms, const std::vector<char>& moving_atoms, int anchor_index);

    /**
     * @brief Apply one inverse-distance internal-coordinate retraction.
     *
     * The Cartesian step defines a linearized internal-coordinate target
     * q(R) + J(R) dR for q_ab = 1 / ||R_a - R_b|| over active atom pairs.
     * When the cell is a lattice, R_a - R_b is the minimum-image
     * displacement (the one pairVector already uses). An open axis
     * stays unwrapped. With no cell the Cartesian difference is
     * unchanged. The target is mapped back to Cartesian coordinates
     * with the same SVD Gauss-Newton solve used by the band geodesic
     * reparameterizer.
     */
    [[nodiscard]] static Eigen::VectorXd inverseDistanceGeodesicStep(
        int n_atoms, const std::vector<char>& moving_atoms,
        const Eigen::VectorXd& positions, const Eigen::VectorXd& cartesian_step,
        const std::array<double, 9>* cell = nullptr);

    /**
     * @brief Interpolate between two geometries in inverse-distance space.
     *
     * Active atom-pair inverse distances follow
     * ~(1 - alpha) q(left) + alpha q(right)~. Inactive Cartesian columns are
     * held at the left geometry, so fixed-atom masks remain fixed during
     * trust bisection and line-search interpolation.
     */
    [[nodiscard]] static Eigen::VectorXd inverseDistanceGeodesicInterpolate(
        int n_atoms, const std::vector<char>& moving_atoms,
        const Eigen::VectorXd& left, const Eigen::VectorXd& right, double alpha,
        const std::array<double, 9>* cell = nullptr);

    /**
     * @brief Set the signal-scaled posterior-variance confidence threshold.
     *
     * The GP-OIE outer loop sets this each iteration to
     * unc_convergence times the physical signal variance
     * (output_scale^2 * magnSigma2). Image posterior variances below it
     * mark the GP as confident about that image's energy at its current
     * geometry. A unit output scale leaves the threshold at
     * unc_convergence * magnSigma2.
     */
    void setPosteriorVarianceThreshold(double threshold)
    {
        posterior_variance_threshold_ = threshold;
    }

    /// Unit climb direction from a true-force secant. Empty keeps the path
    /// tangent, which is the climb direction when the option is off.
    void setClimbingCurvatureDirection(Eigen::VectorXd direction)
    {
        climbing_curvature_direction_ = std::move(direction);
    }

    void clearClimbingCurvatureDirection()
    {
        climbing_curvature_direction_.resize(0);
    }

    [[nodiscard]] const Eigen::VectorXd& climbingCurvatureDirection() const
    {
        return climbing_curvature_direction_;
    }

    /// Current signal-scaled posterior-variance confidence threshold.
    [[nodiscard]] double posteriorVarianceThreshold() const
    {
        return posterior_variance_threshold_;
    }

private:
    std::optional<ConvergenceNormType> convergence_force_norm_;
    double convergence_force_tolerance_ = 0.05;  // GPNEBConfig::conv_tol
    std::array<bool, 2> barrier_ruled_out_{};    // beside each endpoint
    std::vector<Image> images_;
    std::vector<Eigen::VectorXd> neb_forces_;
    /// Empty entries mean "no surrogate variance here", which is the
    /// classical isotropic projection.
    std::vector<Eigen::VectorXd> force_variance_;
    double posterior_variance_threshold_ =
        std::numeric_limits<double>::infinity();
    double spring_constant_;  // k_max for the energy-weighted spring
    template <typename Matrix>
    Matrix imagePositions(int first, int count) const;
    void seedFromRuntime(int n_atoms, const std::vector<char>& moving_atoms,
                         const PathSeed& seed);
    std::vector<double> spring_rest_lengths_;  // per segment; empty = zero
    double spring_constant_min_ = -1.0;        // k_min; if < 0, falls back
                                               // to 0.1 * spring_constant_
    bool use_geometric_spring_ = false;
    bool energy_weighted_springs_ = true;
    std::array<double, 9> cell_{};
    bool periodic_ = false;
    bool molecular_rigid_motion_ = false;
    bool external_fixed_atoms_ = false;
    std::vector<Eigen::Index> spring_coordinates_;
    /// Empty means every spring coordinate carries weight 1.
    std::vector<double> spring_weights_;
    gpr::geometry::PairBox periodic_box_{};
    std::vector<char> moving_atoms_;
    Eigen::VectorXd climbing_curvature_direction_;

    void removeNetTranslation(Eigen::VectorXd& delta) const;
    [[nodiscard]] bool allAtomsFree() const;
    std::vector<double> segmentLengths(
        const std::vector<Eigen::MatrixXd>* metric) const;
    double redistribute(int anchor, const std::vector<Eigen::MatrixXd>* metric);
    void clearInteriorForces();
    // The resampled point is not the point the surrogate state describes.
    void invalidateResampledImage(int index);

    /**
     * @brief Compute normalized tangent at image i.
     */
    Eigen::VectorXd tangent(int i) const;
    /// Unnormalised improved tangent of interior image i, its forward
    /// chord, and the weight with which the image's own position enters
    /// the tangent. False when an energy is not finite.
    bool rawTangent(int i, Eigen::VectorXd& tau, Eigen::VectorXd& tau_plus,
                    double& own_weight) const;
};

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_NEBPATH_H_
