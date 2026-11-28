// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * GPCF.h
 *
 *  Created on: 8 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_SEXPAT_H_
#define GPR_SEXPAT_H_

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"
#include "../auxiliary/Distance.h"
#include "../prior/PriorBase.h"
#include "GeodesicHeatEnergyForceKernel.h"
#include "KernelOperator.h"
#include "ManifoldEnergyForceKernel.h"
#include "gpr/linalg/MpiContext.h"

namespace gpr {

/// Thread-local switch for the local-oracle gradient region: when true
/// the per-pair OpenMP pragma inside SexpatCF::calculateGradOfCov-
/// MatrixWithDerivatives* activates. Set to true ONLY inside the SVGD
/// per-particle oracle (which runs serial_per_rank=true with no
/// MPI/ScaLAPACK collectives); SCG/MAP/Laplace paths leave it false
/// so the distributed Cholesky doesn't get nested OMP teams that
/// would oversubscribe the host.
extern thread_local bool sexpat_local_oracle_active;

/// RAII guard: flips sexpat_local_oracle_active to true on
/// construction and restores the saved value on destruction.
/// Used by GaussianProcessRegression::fitSVGDFromScratch's grad_oracle
/// lambda so the per-particle gradient compute picks up the OpenMP
/// parallelism gated by use_openmp_local_oracle.
struct SexpatLocalOracleScope {
    bool prev_;
    SexpatLocalOracleScope() noexcept : prev_(sexpat_local_oracle_active)
    {
        sexpat_local_oracle_active = true;
    }
    ~SexpatLocalOracleScope() noexcept
    {
        sexpat_local_oracle_active = prev_;
    }
    SexpatLocalOracleScope(const SexpatLocalOracleScope&) = delete;
    SexpatLocalOracleScope& operator=(const SexpatLocalOracleScope&) = delete;
};

}  // namespace gpr

namespace gpr {

class KernelOperator;

/**
 * @brief Pair-type inverse-distance squared-exponential primitive.
 *
 * Geodesic add is assembled as Sum(Sexpat, GeodesicHeat). Manifold
 * dispatch is assembled as Pullback(SE, chart). A geodesic summand can
 * augment either base; chart and pair-metric length scales are independent.
 */
class SexpatCF {
    friend class Sexpat;

public:
    SexpatCF();
    virtual ~SexpatCF();

    using AlphaKPairInfo = Sexpat::AlphaKPairInfo;
    using PreparedAlphaK = Sexpat::PreparedAlphaK;
    using HessianPrecision = Sexpat::HessianPrecision;

    void setHessianPrecision(HessianPrecision precision) noexcept
    {
        hessian_precision_ = precision;
    }
    [[nodiscard]] HessianPrecision hessianPrecision() const noexcept
    {
        return hessian_precision_;
    }
    void setUseLongDoubleHessian(bool enabled) noexcept
    {
        hessian_precision_ =
            enabled ? HessianPrecision::LongDouble : HessianPrecision::Double;
    }
    [[nodiscard]] bool useLongDoubleHessian() const noexcept
    {
        return hessian_precision_ == HessianPrecision::LongDouble;
    }

    [[nodiscard]] bool meanHessianVector(const Coord& training,
                                         const Eigen::VectorXd& weights,
                                         const Eigen::VectorXd& position,
                                         const Eigen::VectorXd& direction,
                                         Eigen::VectorXd& action) const;

    /**
     * @brief Evaluate the log prior density of the parameters.
     *
     * This function takes a covariance function structure GPCF and returns
     * log(p(th)), where th collects the parameters. This is a mandatory
     * subfunction used for example in energy computations.
     *
     * Evaluate the prior contribution to the error. The parameters that are
     * sampled are transformed, e.g., W = log(w) where w is all the "real"
     * samples. On the other hand errors are evaluated in the W-space so we
     * need take into account also the Jacobian of transformation, e.g.,
     * W -> w = exp(W). See Gelman et al. (2013), Bayesian Data Analysis,
     * third edition, p. 21.
     */
    double calculateLogPrior();

    /**
     * @brief Evaluate the gradient of the log prior density of the parameters
     *        with respect to parameters.
     *
     * This function takes a covariance function structure GPCF and returns
     * LPG = d log (p(th))/dth, where th is the vector of parameters. This is a
     * mandatory subfunction used in gradient computations.
     *
     */
    FieldMatrixd calculateLogPriorGradient();

    /**
     * @brief Evaluate covariance matrix between two input vectors.
     *
     * The function takes in covariance function of a Gaussian process GP and
     * two matrixes TX and X that contain input vectors to GP. Returns
     * covariance matrix C. Every element ij of C contains covariance between
     * inputs i in TX and j in X. This is a mandatory subfunction used for
     * example in prediction and energy computations.
     * @param x1 Input configurations supplying the rows of the covariance.
     * @param x2 Input configurations supplying the columns of the covariance.
     * @param C Output covariance matrix between @p x1 and @p x2.
     */
    void calculateCovarianceMatrix(const Coord& x1, Coord& x2, FieldMatrixd& C);

    /// Dimensionless support scores from the selected prediction covariance.
    /// A score of one corresponds to normalized energy covariance exp(-1/2).
    /// Nonpositive composed covariance gives an infinite score.
    void correlationDistances(const Coord& left, const Coord& right,
                              const AtomsConfiguration& configuration,
                              FieldMatrixd& distances) const;

    /**
     * @brief Evaluate the prior variance for each training input.
     *
     * Function takes in covariance function of a Gaussian process GPCF and
     * matrix TX that contains training inputs. Returns variance vector C. Every
     * element i of C contains variance of input i in TX. This is a mandatory
     * subfunction used for example in prediction and energy computations.
     * @param x Input configurations whose prior variances are evaluated.
     * @param C Output column vector of prior variances, one per configuration.
     */
    void calculateTrainingCovarianceMatrix(const Coord& x, FieldMatrixd& C);

    /**
     * @brief Evaluate gradient of covariance function with respect to the
     *        parameters.
     *
     * The function takes a covariance function structure GPCF, a matrix X of
     * input vectors and returns DKff, the gradients of covariance matrix Kff =
     * k(X,X) with respect to th (cell array with matrix elements). This is a
     * mandatory subfunction used for example in gradient computations.
     *
     * @param x1 Input configurations for the first covariance argument.
     * @param x2 Input configurations for the second covariance argument.
     * @param DKff Output covariance-matrix gradients with respect to the
     *             covariance hyperparameters.
     */
    void calculateGradOfCovMatrix(const Coord& x1, Coord& x2,
                                  std::vector<FieldMatrixd>& DKff);

    /**
     * @brief Evaluate gradient of covariance function, of which has been taken
     *        partial derivative with respect to x1, with respect to parameters.
     *
     * The function takes a covariance function structure GPCF, a matrix X of
     * input vectors and returns DKff, the gradients of derivatived covariance
     * matrix dK(df,f)/dhyp = d(d k(X,X)/dx)/dhyp, with respect to the
     * parameters.
     *
     * Evaluate: DKff{1:m} = d Kff / d magnSigma2
     *           DKff{m+1:2m} = d Kff / d lengthScale_m
     * m is the dimension of inputs. If ARD is used, then multiple
     * lengthScales. This subfunction is needed when using derivative
     * observations.
     *
     *      dims - is a vector of input dimensions with respect to which the
     *             derivatives of the covariance function have been calculated
     *             [by default dims=1:size(x,2)]
     *
     * Note! When coding the derivatives of the covariance function, remember
     * to double check them. See gp_cov for lines of code to check the
     * matrices
     *
     * @param x1 Configurations supplying the first covariance argument.
     * @param x2 Configurations supplying the second covariance argument.
     * @param dims Coordinate-dimension indices of the derivative observations.
     * @param DKff Output covariance-derivative blocks for each hyperparameter.
     */
    void calculateGradOfCovMatrixWithDerivatives(
        const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
        std::vector<FieldMatrixd>& DKff);

    /**
     * @brief Evaluate gradient of covariance function, of which has been taken
     * partial derivatives with respect to both input variables x1 and x2 with
     * respect to parameters.
     *
     * The function takes a covariance function structure GPCF, a matrix X of
     * input vectors and returns DKff, the gradients of derivative covariance
     * matrix dK(df,df)/dhyp = d(d^2 k(X1,X2)/dX1dX2)/dhyp with respect to the
     * parameters.
     *
     * Evaluate: DKff{1-m} = d Kff / d magnSigma2
     *           DKff{m+1-2m} = d Kff / d lengthScale_m
     * m is the dimension of inputs. If ARD is used, then multiple
     * lengthScales. This subfunction is needed when using derivative
     * observations.
     *
     * @param x1 Configurations supplying the first covariance argument.
     * @param x2 Configurations supplying the second covariance argument.
     * @param dims1 Coordinate-dimension indices differentiated in @p x1.
     * @param dims2 Coordinate-dimension indices differentiated in @p x2.
     * @param DKff Output second-derivative covariance blocks for each
     *             hyperparameter.
     */
    void calculateGradOfCovMatrixWithDerivatives2(
        const Coord& x1, Coord& x2, FieldMatrixIdx& dims1,
        FieldMatrixIdx& dims2, std::vector<FieldMatrixd>& DKff);

    /**
     * @brief Evaluate the directional first and second derivatives of the
     *        covariance matrix along a parameter-space direction.
     *
     * The direction is expressed in the packed log-parameter coordinates
     * returned by combineParameters().
     */
    void calculateDirectionalCovarianceMatrix(const Coord& x1, Coord& x2,
                                              const Eigen::VectorXd& direction,
                                              FieldMatrixd& first,
                                              FieldMatrixd& second);

    /**
     * @brief Evaluate directional first and second derivatives of the
     *        derivative-vs-value covariance block.
     */
    void calculateDirectionalCovarianceMatrixWithDerivatives(
        const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
        const Eigen::VectorXd& direction, FieldMatrixd& first,
        FieldMatrixd& second);

    /**
     * @brief Evaluate directional first and second derivatives of the
     *        derivative-vs-derivative covariance block.
     */
    void calculateDirectionalCovarianceMatrixWithDerivatives2(
        const Coord& x1, Coord& x2, FieldMatrixIdx& dims1,
        FieldMatrixIdx& dims2, const Eigen::VectorXd& direction,
        FieldMatrixd& first, FieldMatrixd& second);

    // NOTE: ginput2/3/4 share logic; merging tracked as future cleanup
    struct CrossBlockGeometry {
        uint8_t derivative_options = 0;
        std::vector<FieldMatrixd> distance;
        std::vector<FieldMatrixd> d1;
        std::vector<FieldMatrixd> d2;
        std::vector<FieldMatrixd> d12;
        bool valid = false;
    };

    /**
     * @brief Build theta-independent pairtype geometry for a covariance block.
     *
     * The stored fields are raw pairtype contributions. They can be evaluated
     * at any packed Sexpat log-parameter vector without re-walking atomic
     * coordinates.
     */
    [[nodiscard]] bool buildCrossBlockGeometry(
        const Coord& x1, const Coord& x2, uint8_t derivative_options,
        const FieldMatrixIdx& dims1, const FieldMatrixIdx& dims2,
        CrossBlockGeometry& geometry) const;

    /**
     * @brief Populate only the derivative fields (d1, d2, d12) of a
     * CrossBlockGeometry, skipping the per-pairtype distance computation.
     *
     * Companion to buildCrossBlockGeometry for callers that already hold a
     * shared per-pairtype distance tensor across many blocks with identical
     * atom positions (e.g. the SCG training-cov assembly, where each
     * (block_n, block_m) (D+1)*N row slice contains the same coordinates
     * with different derivative-dim tags by construction of
     * assembleMatrixOfRepetitiveCoordinates). The shared distance must be
     * applied at evaluate time via evaluateCrossBlockGeometryShared.
     */
    [[nodiscard]] bool buildCrossBlockDerivativesOnly(
        const Coord& x1, const Coord& x2, uint8_t derivative_options,
        const FieldMatrixIdx& dims1, const FieldMatrixIdx& dims2,
        CrossBlockGeometry& geometry) const;

    /**
     * @brief Build the per-pairtype distance tensor at unit lengthscale for
     * a single coordinate slice (shared across all training-cov blocks).
     * The output convention matches CrossBlockGeometry.distance:
     * shared_distance_neg_per_pt[pt] = -dist_at_vec(x_loc, x_loc, unit)[pt].
     */
    [[nodiscard]] bool buildSharedDistanceForTrainingGeometry(
        const Coord& x_loc,
        std::vector<FieldMatrixd>& shared_distance_neg_per_pt) const;

    /**
     * @brief Evaluate a cross-block geometry at packed Sexpat log parameters.
     */
    [[nodiscard]] bool evaluateCrossBlockGeometry(
        const CrossBlockGeometry& geometry, const Eigen::VectorXd& theta,
        FieldMatrixd& out) const;

    /**
     * @brief Same as evaluateCrossBlockGeometry but reads the per-pairtype
     * distance from an externally-shared tensor (negated, matching the
     * sign convention of buildCrossBlockGeometry). The supplied geometry's
     * .distance field is ignored; .d1, .d2, .d12 are still consulted.
     *
     * Used together with buildCrossBlockDerivativesOnly to skip 946-fold
     * redundant dist_at_vec calls in the SCG training-cov assembly when
     * all (block_n, block_m) blocks share the same atom positions.
     */
    [[nodiscard]] bool evaluateCrossBlockGeometryShared(
        const CrossBlockGeometry& geometry,
        const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
        const Eigen::VectorXd& theta, FieldMatrixd& out) const;

    /**
     * @brief Apply theta to a shared distance to produce the kernel value
     * K(theta)[n, m] = exp(theta(0)) * exp(-0.5 * sum_pt exp(-2 theta(1+pt))
     *                                            * (-shared_distance_neg[pt][n,
     * m])). Pre-computed once per inner iter and reused by per-block apply.
     */
    [[nodiscard]] bool buildSharedKernel(
        const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
        const Eigen::VectorXd& theta, FieldMatrixd& kernel_out) const;

    /**
     * @brief Evaluate a derivative-only block against a pre-computed
     * shared kernel matrix (from buildSharedKernel). No exp() per call.
     */
    [[nodiscard]] bool evaluateCrossBlockGeometryWithSharedKernel(
        const CrossBlockGeometry& geometry, const FieldMatrixd& shared_kernel,
        const Eigen::VectorXd& theta, FieldMatrixd& out) const;

    /**
     * @brief Directional first and second derivatives for the Kff block from
     * shared training geometry.
     */
    [[nodiscard]] bool calculateDirectionalCovarianceMatrixFromGeometry(
        const FieldMatrixd& shared_kernel,
        const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
        const Eigen::VectorXd& theta, const Eigen::VectorXd& direction,
        FieldMatrixd& first, FieldMatrixd& second) const;

    /**
     * @brief Directional first and second derivatives for a Kdf block from
     * shared training geometry.
     */
    [[nodiscard]] bool
    calculateDirectionalCovarianceMatrixWithDerivativesFromGeometry(
        const CrossBlockGeometry& geometry, const FieldMatrixd& shared_kernel,
        const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
        const Eigen::VectorXd& theta, const Eigen::VectorXd& direction,
        FieldMatrixd& first, FieldMatrixd& second) const;

    /**
     * @brief Directional first and second derivatives for a D/Kdf2 block from
     * shared training geometry.
     */
    [[nodiscard]] bool
    calculateDirectionalCovarianceMatrixWithDerivatives2FromGeometry(
        const CrossBlockGeometry& geometry, const FieldMatrixd& shared_kernel,
        const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
        const Eigen::VectorXd& theta, const Eigen::VectorXd& direction,
        FieldMatrixd& first, FieldMatrixd& second) const;

    /**
     * @brief Geometry-path replacement for calculateGradOfCovMatrix.
     * Produces DKff[0] = K (untruncated kernel), DKff[1+pt] = K *
     * inv_l_pt^2 * shared_distance_neg[pt] (== -K * dist_pt_actual in the
     * legacy negated sign convention). Scalar-length case collapses to a
     * single DKff[1] entry that sums across pairtypes.
     * An optional nonempty parameter list selects output blocks in the given
     * order. All parameters still contribute to the kernel and its Cartesian
     * derivatives; only the requested hyperparameter derivatives are formed.
     */
    [[nodiscard]] bool calculateGradOfCovMatrixFromGeometry(
        const FieldMatrixd& shared_kernel,
        const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
        const Eigen::VectorXd& theta, std::vector<FieldMatrixd>& DKff,
        const std::vector<Eigen::Index>* parameter_indices = nullptr) const;

    /**
     * @brief Geometry-path replacement for
     * calculateGradOfCovMatrixWithDerivatives (Kdf block dK).
     *
     * The Kdf block geometry (built once at unit lengthscale and stored in
     * @p geometry with derivative_options=D1) gives the per-pairtype d1
     * fields. DKff[0] = Kdf(theta) (==
     * evaluateCrossBlockGeometryWithSharedKernel with options=D1). DKff[1+pt]
     * is dKdf/dloglength_pt; the algebra matches the live
     * calculateGradOfCovMatrixWithDerivatives (DK_pt[pt] = magnSigma2 * exp *
     * (-D1_pt[pt] + 0.5 * D1[n] * dist_pt[pt])) with D1_pt being the
     * per-pairtype gradient at unit lengthscale and D1 being the
     * lengthscale-weighted sum across pairtypes.
     */
    [[nodiscard]] bool calculateGradOfCovMatrixWithDerivativesFromGeometry(
        const CrossBlockGeometry& geometry, const FieldMatrixd& shared_kernel,
        const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
        const Eigen::VectorXd& theta, std::vector<FieldMatrixd>& DKff,
        const std::vector<Eigen::Index>* parameter_indices = nullptr) const;

    /**
     * @brief Geometry-path replacement for
     * calculateGradOfCovMatrixWithDerivatives2 (D and Kdf2 blocks).
     *
     * Same shape as the original: DKff[0] is the block value at theta
     * (== evaluateCrossBlockGeometryWithSharedKernel options=D1|D2|D12),
     * DKff[1+pt] is the derivative wrt loglength_pt.
     */
    [[nodiscard]] bool calculateGradOfCovMatrixWithDerivatives2FromGeometry(
        const CrossBlockGeometry& geometry, const FieldMatrixd& shared_kernel,
        const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
        const Eigen::VectorXd& theta, std::vector<FieldMatrixd>& DKff,
        const std::vector<Eigen::Index>* parameter_indices = nullptr) const;

    /**
     * @brief Apply a cross-block geometry directly to a vector.
     *
     * When @p transpose_field is false, computes
     * out = A(theta)^T * weights. When it is true, computes
     * out = A(theta) * weights.
     */
    [[nodiscard]] bool applyCrossBlockGeometryToVector(
        const CrossBlockGeometry& geometry, const Eigen::VectorXd& theta,
        const Eigen::VectorXd& weights, bool transpose_field,
        Eigen::VectorXd& out) const;

    /**
     * @brief Calculates covariances between the derivatives
     *
     * @param x1 Matrix of coordinates
     * @param x2 Matrix of coordinates
     * @param dims Coordinate-dimension indices for the derivative covariance.
     * @param DKff Output derivative-covariance blocks.
     * @param out_expdist Optional output array of the shared exponential
     *                    distance factors.
     */
    /// Row-major array of exp(-0.5 * d^2), the shared squared-exponential
    /// factor. ginput2 and ginput3 both build one; the out-parameter below
    /// hands it to a caller that would otherwise recompute the same
    /// transcendental over the same distances.
    using ExpDistArray =
        Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    void ginput2(const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
                 std::vector<FieldMatrixd>& DKff,
                 ExpDistArray* out_expdist = nullptr);

    /**
     * @brief Evaluate gradient of covariance function with respect to both
     * input variables x1 and x2 (in different dimensions).
     *
     * This function takes a covariance function structure GPCF, a matrix X of
     * input vectors and returns DKff, the gradients of twice derivatived
     * covariance matrix K(df,df) = dk(X1,X2)/dX1dX2 (cell array with matrix
     * elements). The derivative is calculated in multidimensional problem
     * between input's observation dimensions which are not same. This
     * subfunction is needed when using derivative observations.
     *
     * @param x1 Configurations supplying the first covariance argument.
     * @param x2 Configurations supplying the second covariance argument.
     * @param dims1 Coordinate-dimension indices differentiated in @p x1.
     * @param dims2 Coordinate-dimension indices differentiated in @p x2.
     * @param DKff Output second-derivative covariance blocks.
     */
    /// Optional precomputed D1/D2/D12 for ginput3. Its caller
    /// calculateGradOfCovMatrixWithDerivatives2 asks
    /// calculateDerivativesDiffDim for a superset of the same fields over the
    /// same inputs, and the direction argument that appears to distinguish the
    /// two calls is unread (Gradient.cpp), so the shared part is identical.
    /// Passing it in lets the pair be computed once.
    using SharedDerivatives = Derivatives<std::vector<FieldMatrixd>>;

    void ginput3(const Coord& x1, Coord& x2, FieldMatrixIdx& dims1,
                 FieldMatrixIdx& dims2, std::vector<FieldMatrixd>& DKff,
                 ExpDistArray* out_expdist = nullptr,
                 const SharedDerivatives* precomputed = nullptr);

    /**
     * @brief Evaluate gradient of covariance function with respect to x.
     *
     * Simplified and faster version of sexp_ginput, returns full matrices.
     *
     * Returns DKff, the gradients of covariance matrix Kff = k(X,X2) with
     * respect to dimensions DIMS of X.
     *
     * @param x1 Configurations supplying the first covariance argument.
     * @param x2 Configurations supplying the second covariance argument.
     * @param dims Coordinate-dimension indices differentiated in @p x1.
     * @param DKff Output covariance-derivative blocks.
     * @param out_expdist Optional output array of the shared exponential
     *                    distance factors.
     */
    // NOTE: x1==x2 for training covariance; x1!=x2 for cross-covariance
    void ginput4(const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
                 std::vector<FieldMatrixd>& DKff,
                 ExpDistArray* out_expdist = nullptr);

    /**
     * @brief Per-test-point predict mean (energy + gradient) via the
     *        Schmitz/Chmiela JPCL 2022 eq.6 alpha-K early contraction
     *        applied at the per-pair level.
     *
     * For each test point m, accumulates into mu_E_out[m] and
     * mu_G_out(m, beta) the SexpAt contribution to predict mean:
     *
     *   mu_E[m] += Sum_i alpha_E[i] * k(x_i, x_m)
     *            + Sum_i Sum_d alpha_G[i, d] * dk/dx_i^d
     *   mu_G[m, beta] += Sum_i alpha_E[i] * dk/dx_m^beta
     *                  + Sum_i Sum_d alpha_G[i, d] * d^2k/(dx_i^d dx_m^beta)
     *
     * Cost: O(num_train * n_pairs) per test point instead of the
     * O(num_train * num_test * D^2) of the legacy per-(d1, d2) loop.
     *
     * alpha_G_flat layout matches the existing accumulator's `weights`
     * vector: alpha_G_flat[d * num_train + i] is the gradient alpha
     * for training point i, atomic-coord dim d (1-based d, i.e.
     * uDdim[k] for k in 0..D-1; entries at d=0 are alpha_E and live
     * separately in alpha_E).
     *
     * Outputs are ACCUMULATED in place (callers zero them first).
     * RowMajor mu_G_out keeps the layout consistent with image1.G in
     * calculatePotential.
     *
     * Math notes:
     *   - Per pair p in a pairtype, the per-pair gradient
     *     du_p/dx_alpha is nonzero on only 6 atomic-coord slots
     *     (3 per atom in the pair; 3 for moving-frozen pairs).
     *   - The D12 fold collapses to a per-pair scalar
     *     c_i_p = Sum over 6 x-slots of alpha_G[i, d] * du_p/dx_i^d,
     *     verified rank-1 per pair by
     *     python/tests/test_sympy_alpha_k_d12.py.
     *   - Convention: dist returned by dist_at_cached_sq is
     *     2 * Sum_p (1/l_p^2) * (u_p_i - v_p_m)^2; k = magn *
     *     exp(-0.5 * dist).
     */
    void predictMeanAlphaK(
        const Coord& x_train, const Coord& x_test,
        const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
        const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
        Eigen::Ref<Eigen::VectorXd> mu_E_out,
        Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor>>
            mu_G_out);

    [[nodiscard]] bool prepareAlphaK(
        const Coord& x_train, const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
        const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
        PreparedAlphaK& prepared) const;

    void predictMeanAlphaKPrepared(
        const PreparedAlphaK& prepared, const Coord& x_test,
        Eigen::Ref<Eigen::VectorXd> mu_E_out,
        Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor>>
            mu_G_out) const;

    /// Accumulate joint energy/force quadratic derivatives. Distributed
    /// execution is collective; local calls do not enter MPI. The optional
    /// count reports the unique training pairs evaluated by this rank.
    void trainingGradientAlphaK(
        const Coord& x_train, const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
        const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
        Eigen::Ref<Eigen::VectorXd> quad_out, bool distributed = false,
        std::size_t* local_pair_count = nullptr,
        const linalg::MpiContext* process_group = nullptr);

    inline void setMagnSigma2(double value);

    inline void setLengthScale(double value);

    /// Frozen atoms at or beyond radius use the dipole tensor. Zero keeps
    /// the exact inverse-distance pairs.
    void setFarFieldRadius(double radius);
    [[nodiscard]] double farFieldRadius() const
    {
        return far_field_radius_;
    }

    /// Attach a chart so assembly can wrap this primitive as
    /// Pullback(SE, chart). Sexpat itself stays the inverse-distance kernel.
    void setManifoldChart(
        std::shared_ptr<const geometry::InternalCoordinateChart> chart,
        double length_scale);
    void clearManifoldChart();
    [[nodiscard]] bool usesManifoldChart() const noexcept
    {
        return static_cast<bool>(manifold_chart_);
    }
    [[nodiscard]] const std::shared_ptr<
        const geometry::InternalCoordinateChart>&
    manifoldChart() const noexcept
    {
        return manifold_chart_;
    }
    [[nodiscard]] Eigen::Index manifoldDimensions() const noexcept
    {
        return manifold_chart_ ? manifold_chart_->anchor().size() : 0;
    }
    [[nodiscard]] FieldMatrixd manifoldJointEnergyGradientCovariance(
        const Coord& positions) const;
    [[nodiscard]] FieldMatrixd manifoldJointEnergyGradientCrossCovariance(
        const Coord& left_positions, const Coord& right_positions) const;
    void resetManifoldGeometryRowsEvaluatedForTesting() const noexcept
    {
        manifold_geometry_rows_evaluated_for_testing_ = 0;
    }
    void addManifoldGeometryRowsEvaluatedForTesting(
        Eigen::Index left_rows, Eigen::Index right_rows) const noexcept
    {
        noteManifoldGeometryRows(left_rows, right_rows);
    }
    [[nodiscard]] std::size_t manifoldGeometryRowsEvaluatedForTesting()
        const noexcept
    {
        return manifold_geometry_rows_evaluated_for_testing_;
    }

    /// Attach a geodesic heat summand to the selected pair or chart base.
    /// A zero covariance weight disables it.
    void setGeodesicHeatReferencePath(const Coord& reference_path,
                                      double covariance_weight);
    /// Attach an immutable heat component with its own reference and metric.
    void setGeodesicHeatKernel(
        std::shared_ptr<const GeodesicHeatEnergyForceKernel> kernel);
    [[nodiscard]] const std::shared_ptr<const GeodesicHeatEnergyForceKernel>&
    geodesicHeatKernel() const noexcept
    {
        return geodesic_heat_kernel_;
    }
    /// Convert the additive component to a different output variance unit.
    void rescaleGeodesicHeatCovariance(double factor);
    void clearGeodesicHeatKernel() noexcept;
    [[nodiscard]] bool usesGeodesicHeatKernel() const noexcept
    {
        return static_cast<bool>(geodesic_heat_kernel_);
    }
    [[nodiscard]] Eigen::Index geodesicHeatDimensions() const noexcept
    {
        return geodesic_heat_kernel_ ? geodesic_heat_kernel_->dimensions() : 0;
    }
    [[nodiscard]] FieldMatrixd geodesicHeatJointEnergyGradientCovariance(
        const Coord& positions) const;
    [[nodiscard]] FieldMatrixd geodesicHeatJointEnergyGradientCrossCovariance(
        const Coord& left_positions, const Coord& right_positions) const;

    inline void setConfInfo(const AtomsConfiguration& value);
    [[nodiscard]] const AtomsConfiguration& getConfInfo() const noexcept
    {
        return conf_info;
    }

    /**
     * @brief Set  parameters of \e this covariance function  using the provided
     * vector.
     * @param w Vector of combined parameters from covariance functions and
     * likelyhood
     */
    inline void setParameters(const Eigen::VectorXd& w);

    inline double getMagnSigma2();
    inline double getMagnSigma2() const
    {
        return magnSigma2;
    }

    inline FieldMatrixd& getLengthScaleRef();
    inline const FieldMatrixd& getLengthScaleRef() const;
    /// Pair-type metric retained independently of the chart's fitted length.
    [[nodiscard]] FieldMatrixd& getAtomisticLengthScaleRef() noexcept
    {
        return lengthScale;
    }

    [[nodiscard]] const FieldMatrixd& getAtomisticLengthScaleRef()
        const noexcept
    {
        return lengthScale;
    }
    /// The configured base and optional additive heat component.
    [[nodiscard]] std::shared_ptr<const KernelOperator> assembledOperator()
        const;

    inline void clear();

    inline void setPriorParametersGaussian(const PriorBase& prior);

    inline void setPriorParametersSqrtt(const PriorBase& prior);

    /// Parameters of the optional log-normal prior on magnSigma2.
    /// Inactive until setUseLogNormalMagnPrior(true).
    inline void setPriorParametersLogNormal(const PriorBase& prior);

    inline PriorBase getPriorParametersGaussian();

    inline PriorBase getPriorParametersSqrtt();

    inline PriorBase getPriorParametersLogNormal();

    /// Opt-in log-normal prior on the positive signal variance
    /// magnSigma2. Off (the default) keeps the half-Student-t magnitude
    /// prior on classic profiles and the half-Cauchy magnitude prior in
    /// the MAP objective.
    inline void setUseLogNormalMagnPrior(bool enabled) noexcept;

    [[nodiscard]] inline bool useLogNormalMagnPrior() const noexcept;

    inline void setModelProfile(GPModelProfile profile);
    [[nodiscard]] inline GPModelProfile getModelProfile() const noexcept
    {
        return model_profile_;
    }

    /// Enable a hierarchical-Bayes Gaussian prior on the *log-space*
    /// kernel parameters: ~log(theta_i) ~ N(mu_log, s2_log * I)~ where
    /// ~mu_log~ is the packed log-parameter target (~[log(magnSigma2),
    /// log(lengthScale[0]), ..., log(lengthScale[K-1])]~, same layout
    /// as ~combineParameters()~) and ~s2_log~ is the shared variance.
    /// When enabled, ~calculateLogPrior~ /
    /// ~calculateLogPriorGradient~ use this hierarchical density instead of
    /// the global-GP zero-prior branch. The density operates in log-space
    /// directly, so no
    /// linear-to-log Jacobian terms are added (the SCG optimiser
    /// already runs on the packed log-parameters returned by
    /// ~combineParameters~).
    ///
    /// Per-image GP fits use ~mu_log = theta_global~ from the session GP's
    /// MAP and a shared ~s2_log = tau^2~ regulariser that pulls per-image
    /// ~theta_i~ back toward the global MAP when the per-image data set is
    /// small.
    /// Per-length-scale weights of the prior terms; empty restores one
    /// prior per length scale.
    void setLengthScalePriorWeights(const Eigen::VectorXd& weights)
    {
        length_prior_weight_ = weights;
    }
    [[nodiscard]] const Eigen::VectorXd& lengthScalePriorWeights()
        const noexcept
    {
        return length_prior_weight_;
    }
    /// A non-empty mu_log must have length 1 + the active length-scale
    /// count. Any other length throws std::invalid_argument and is not
    /// stored. A non-finite entry throws std::invalid_argument and is not
    /// stored. An empty vector leaves the prior disabled. If the active
    /// length-scale count later diverges, the value, gradient and
    /// curvature throw std::logic_error.
    inline void setHierarchicalPrior(const Eigen::VectorXd& mu_log,
                                     double s2_log);
    /// The same prior with a variance per packed parameter (the shared
    /// ~s2_log~ where an entry is not positive): the population prior of a
    /// pair type sets its own width.
    inline void setHierarchicalPrior(const Eigen::VectorXd& mu_log,
                                     double s2_log,
                                     const Eigen::VectorXd& s2_log_per);
    [[nodiscard]] const Eigen::VectorXd& hierarchicalPriorMu() const noexcept
    {
        return hierarchical_mu_log_;
    }
    /// Length scales (index into the length-scale block) the population
    /// prior anchors: under the classic joint energy/force prior of the
    /// gprd profiles these take the per-type log-Gaussian in place of the
    /// classic term; the others keep the classic term.
    void setHierarchicalAnchorMask(std::vector<char> mask)
    {
        hierarchical_anchor_ = std::move(mask);
    }
    [[nodiscard]] bool hierarchicalAnchored(Eigen::Index n) const noexcept
    {
        return n >= 0 &&
               n < static_cast<Eigen::Index>(hierarchical_anchor_.size()) &&
               hierarchical_anchor_[static_cast<std::size_t>(n)] != 0;
    }
    /// Variance of packed parameter ~n~ under the hierarchical prior.
    [[nodiscard]] double hierarchicalPriorVariance(
        Eigen::Index n) const noexcept
    {
        if (n >= 0 && n < hierarchical_s2_log_per_.size() &&
            hierarchical_s2_log_per_(n) > 0.0)
            return hierarchical_s2_log_per_(n);
        return hierarchical_s2_log_;
    }

    /// Disable the hierarchical prior set via ~setHierarchicalPrior~.
    /// Restores the global-GP zero-prior branch.
    inline void clearHierarchicalPrior();

    /// Penalized-Complexity length-scale prior. @p lambda is the per-pairtype
    /// PC rate (lambda_k = -rho0_k * ln(alpha)); element k applies to
    /// lengthScale[k]. The PC term composes additively with the profile's
    /// classic or hierarchical prior, while magnSigma2 remains unpenalised.
    /// A non-empty vector must match the active length-scale count, contain
    /// finite, strictly positive rates;
    /// invalid configurations throw std::invalid_argument instead of being
    /// silently ignored. An empty vector is equivalent to
    /// clearPcLengthScalePrior().
    inline void setPcLengthScalePrior(const Eigen::VectorXd& lambda);
    inline void clearPcLengthScalePrior();

    [[nodiscard]] bool hasHierarchicalPrior() const
    {
        return use_hierarchical_prior_;
    }
    [[nodiscard]] bool hasPcLengthScalePrior() const noexcept
    {
        return use_pc_lengthscale_prior_;
    }

    /// Every prior the kernel places on its magnitude and length scales.
    struct PriorState {
        PriorBase gaussian;
        PriorBase sqrtt;
        PriorBase lognormal;
        bool use_lognormal_magn = false;
        bool use_hierarchical = false;
        Eigen::VectorXd length_prior_weight;
        Eigen::VectorXd hierarchical_mu_log;
        double hierarchical_s2_log = 0.0;
        Eigen::VectorXd hierarchical_s2_log_per;
        std::vector<char> hierarchical_anchor;
        bool use_pc_lengthscale = false;
        Eigen::VectorXd pc_lambda;
    };
    [[nodiscard]] PriorState priorState() const
    {
        return {prior_parameters_gaussian,  prior_parameters_sqrtt,
                prior_parameters_lognormal, use_lognormal_magn_prior_,
                use_hierarchical_prior_,    length_prior_weight_,
                hierarchical_mu_log_,       hierarchical_s2_log_,
                hierarchical_s2_log_per_,   hierarchical_anchor_,
                use_pc_lengthscale_prior_,  pc_lambda_};
    }
    void restorePriorState(PriorState state)
    {
        // Same rejection as setHierarchicalPrior, before any member changes.
        if (state.hierarchical_mu_log.size() > 0 &&
            state.hierarchical_mu_log.size() != 1 + getLengthScaleRef().size())
            throw std::invalid_argument(
                "hierarchical prior mu length must be 1 + the active length "
                "scale count");
        for (Eigen::Index i = 0; i < state.hierarchical_mu_log.size(); ++i) {
            if (!std::isfinite(state.hierarchical_mu_log(i)))
                throw std::invalid_argument(
                    "hierarchical prior mu must be finite");
        }
        prior_parameters_gaussian.setParameters(state.gaussian);
        prior_parameters_sqrtt.setParameters(state.sqrtt);
        prior_parameters_lognormal.setParameters(state.lognormal);
        use_lognormal_magn_prior_ = state.use_lognormal_magn;
        use_hierarchical_prior_ = state.use_hierarchical;
        length_prior_weight_ = std::move(state.length_prior_weight);
        hierarchical_mu_log_ = std::move(state.hierarchical_mu_log);
        hierarchical_s2_log_ = state.hierarchical_s2_log;
        hierarchical_s2_log_per_ = std::move(state.hierarchical_s2_log_per);
        hierarchical_anchor_ = std::move(state.hierarchical_anchor);
        use_pc_lengthscale_prior_ = state.use_pc_lengthscale;
        pc_lambda_ = std::move(state.pc_lambda);
    }

    /**
     * @brief Combine parameters of the covariance function into one Eigen
     * vector.
     */
    inline Eigen::VectorXd combineParameters();

    /**
     * @brief Evaluate the second directional derivative of log p(theta)
     *        along the packed log-parameter direction.
     */
    double calculateDirectionalLogPriorCurvature(
        const Eigen::VectorXd& direction) const;

    /**
     * @brief Pre-compute and cache inverse distances for the given positions.
     *
     * Call once before an optimization loop.  Subsequent covariance matrix
     * evaluations will use the cached 1/r values, avoiding redundant
     * coordinate extractions and norm computations.
     */
    void cacheDistances(const Coord& x1, const Coord& x2);

    /**
     * @brief Invalidate the distance cache.
     *
     * Call when positions change (e.g. after optimization completes and
     * new observations are added).
     */
    void clearDistanceCache();

    bool hasDistanceCache() const
    {
        return dist_calculator_.hasCachedDistances();
    }

private:
    [[nodiscard]] FieldMatrixd chartParameterBlock(
        const Coord& left, const Coord& right, Eigen::Index left_channel,
        Eigen::Index right_channel,
        ManifoldEnergyForceKernel::Derivative derivative) const;
    void chartDirectionalBlocks(const Coord& left, const Coord& right,
                                Eigen::Index left_channel,
                                Eigen::Index right_channel,
                                const Eigen::VectorXd& direction,
                                FieldMatrixd& first,
                                FieldMatrixd& second) const;
    void noteManifoldGeometryRows(Eigen::Index left_rows,
                                  Eigen::Index right_rows) const noexcept;
    void rejectActivePriorDomains() const;
    [[nodiscard]] FieldMatrixd inverseDistanceCovarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const;

private:
    bool initialized;
    double magnSigma2;
    double far_field_radius_ = 0.0;
    FieldMatrixd lengthScale;
    FieldMatrixd chart_length_scale_;
    AtomsConfiguration conf_info;
    aux::Distance dist_calculator_;
    std::shared_ptr<const geometry::InternalCoordinateChart> manifold_chart_;
    std::shared_ptr<const GeodesicHeatEnergyForceKernel> geodesic_heat_kernel_;
    mutable std::size_t manifold_geometry_rows_evaluated_for_testing_ = 0;
    mutable bool compose_operators_ = true;
    HessianPrecision hessian_precision_ = HessianPrecision::Double;

    PriorBase prior_parameters_gaussian;
    PriorBase prior_parameters_sqrtt;
    PriorBase prior_parameters_lognormal;
    bool use_lognormal_magn_prior_ = false;
    GPModelProfile model_profile_ = GPModelProfile::EXTENDED;

    // Hierarchical-Bayes log-space Gaussian prior. Active only when
    // use_hierarchical_prior_ is true; otherwise the global-GP prior
    // contribution is zero.
    bool use_hierarchical_prior_ = false;
    /// Weight of each length scale's own prior term (empty: all one). A
    /// tie group of length scales carries its prior once, on its leader.
    Eigen::VectorXd length_prior_weight_;
    [[nodiscard]] double lengthPriorWeight(Eigen::Index n) const noexcept
    {
        return n >= 0 && n < length_prior_weight_.size()
                   ? length_prior_weight_(n)
                   : 1.0;
    }
    Eigen::VectorXd hierarchical_mu_log_;
    double hierarchical_s2_log_ = 0.0;
    Eigen::VectorXd hierarchical_s2_log_per_;
    std::vector<char> hierarchical_anchor_;

    // Penalized-Complexity (PC) prior on each per-pairtype length scale
    // (Simpson et al. 2017; Fuglstad et al. 2019, JASA). For the range rho:
    //   pi(rho) = lambda * rho^-2 * exp(-lambda/rho),
    //   P(rho<rho0)=exp(-lambda/rho0).
    // Base model rho->inf (smoothest GP), so mass is penalised AWAY from small
    // rho: conditions the MLL/MAP objective so the optimiser cannot collapse a
    // length scale into a near-singular kernel (the silylene force blow-up).
    // One rate per pairtype keyed to the per-case data scale; empty => off.
    bool use_pc_lengthscale_prior_ = false;
    Eigen::VectorXd pc_lambda_;  // per-pairtype PC-prior rate lambda_k
};

} /* namespace gpr */

#include "SexpatCF.inl"

#endif /* GPR_SEXPAT_H_ */
