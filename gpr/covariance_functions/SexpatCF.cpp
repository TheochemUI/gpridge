// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * SexpAt.cpp
 *
 *  Created on: 8 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "SexpatCF.h"

#include "../auxiliary/MinImage.h"
#include "KernelOperator.h"
#ifdef USE_HIGHWAY
#include "SexpatCFHwy.h"
#endif
#if defined(USE_OPENMP) || defined(GPR_OPENMP_LOCAL_ORACLE)
#include <omp.h>
#endif

namespace gpr {

// Thread-local switch indicating whether the current thread is inside
// the local-oracle (serial_per_rank=true) gradient region, e.g. the
// SVGD per-particle oracle. SCG / MAP path keeps this false; the SVGD
// oracle wraps the grad_oracle lambda in a RAII guard that flips it
// to true so the OpenMP pragmas inside SexpatCF::calculateGradOf-
// CovMatrixWithDerivatives* activate without contending with
// distributed Cholesky / pdtrsm in the SCG path.
//
// The SexpatCF gradient kernels dominate the local-oracle cost, so the
// carve-out is closest to the work it gates.
thread_local bool sexpat_local_oracle_active = false;

}  // namespace gpr

#include <cfloat>
#include <memory>
#include <stdexcept>
#include <utility>

#include "../../backend/Macros.h"
#include "../../managers/io/ErrorManager.h"
#include "../auxiliary/Gradient.h"
#include "../prior/PriorGaussian.h"
#include "../prior/PriorSqrtt.h"

namespace gpr {

namespace {

struct Dual2 {
    double value = 0.0;
    double first = 0.0;
    double second = 0.0;
};

inline Dual2 constant_dual(double value)
{
    return {value, 0.0, 0.0};
}

inline Dual2 direction_dual(double value, double direction)
{
    return {value, direction * value, direction * direction * value};
}

inline Dual2 operator+(const Dual2& a, const Dual2& b)
{
    return {a.value + b.value, a.first + b.first, a.second + b.second};
}

inline Dual2 operator-(const Dual2& a, const Dual2& b)
{
    return {a.value - b.value, a.first - b.first, a.second - b.second};
}

inline Dual2 operator*(const Dual2& a, const Dual2& b)
{
    return {a.value * b.value, a.first * b.value + a.value * b.first,
            a.second * b.value + 2.0 * a.first * b.first + a.value * b.second};
}

inline Dual2 operator*(double scalar, const Dual2& a)
{
    return {scalar * a.value, scalar * a.first, scalar * a.second};
}

inline Dual2 operator/(const Dual2& a, const Dual2& b)
{
    const double inv = 1.0 / b.value;
    const double inv2 = inv * inv;
    const double inv3 = inv2 * inv;
    const Dual2 inv_b{inv, -b.first * inv2,
                      2.0 * b.first * b.first * inv3 - b.second * inv2};
    return a * inv_b;
}

bool resize_geometry_gradient_blocks(std::vector<FieldMatrixd>& blocks,
                                     std::size_t n_blocks, Eigen::Index rows,
                                     Eigen::Index cols)
{
    if (n_blocks == 0 || rows <= 0 || cols <= 0) return false;
    blocks.resize(n_blocks);
    for (FieldMatrixd& block: blocks) {
        if (block.rows() != rows || block.cols() != cols) {
            block.resize(rows, cols);
        }
    }
    return true;
}

bool valid_gradient_parameter_selection(
    const std::vector<Eigen::Index>* indices, Eigen::Index parameter_count)
{
    if (indices == nullptr) return true;
    return !indices->empty() &&
           std::all_of(indices->begin(), indices->end(),
                        [parameter_count](Eigen::Index index) {
                            return index >= 0 && index < parameter_count;
                        });
}

inline Dual2 log_dual(const Dual2& a)
{
    const double inv = 1.0 / a.value;
    return {std::log(a.value), a.first * inv,
            a.second * inv - a.first * a.first * inv * inv};
}

inline Dual2 sqrt_dual(const Dual2& a)
{
    const double root = std::sqrt(a.value);
    const double inv2root = 0.5 / root;
    return {root, a.first * inv2root,
            a.second * inv2root - 0.25 * a.first * a.first / (a.value * root)};
}

struct DirectionalKernelScalars {
    double sigma_dir = 0.0;
    Eigen::VectorXd length_dir;
};

DirectionalKernelScalars unpack_direction(const SexpatCF& cov_func,
                                          const Eigen::VectorXd& direction)
{
    DirectionalKernelScalars unpacked;
    unpacked.sigma_dir = direction.size() > 0 ? direction(0) : 0.0;

    const Eigen::Index n_ls = cov_func.getLengthScaleRef().size();
    unpacked.length_dir.resize(n_ls);
    unpacked.length_dir.setZero();
    for (Eigen::Index i = 0; i < n_ls && i + 1 < direction.size(); ++i)
        unpacked.length_dir(i) = direction(i + 1);
    return unpacked;
}

inline double expanded_length_direction(const Eigen::VectorXd& direction,
                                        Eigen::Index idx)
{
    if (direction.size() == 0) return 0.0;
    return direction.size() == 1 ? direction(0) : direction(idx);
}

inline void accumulate_directional_pt_fields(
    const std::vector<FieldMatrixd>& pt_fields,
    const Eigen::VectorXd& direction, double linear_scale,
    double quadratic_scale, FieldMatrixd& first, FieldMatrixd& second)
{
    if (pt_fields.empty()) return;

    if (first.size() == 0) {
        first.resize(pt_fields[0].rows(), pt_fields[0].cols());
        first.setZero();
        second.resize(pt_fields[0].rows(), pt_fields[0].cols());
        second.setZero();
    }

    for (Eigen::Index pt = 0; pt < static_cast<Eigen::Index>(pt_fields.size());
         ++pt) {
        const double dir = expanded_length_direction(direction, pt);
        first.noalias() += linear_scale * dir * pt_fields[pt];
        second.noalias() += quadratic_scale * dir * dir * pt_fields[pt];
    }
}

inline void compute_kernel_prefactors(const FieldMatrixd& K,
                                      const std::vector<FieldMatrixd>& dist_pt,
                                      const Eigen::VectorXd& direction,
                                      double sigma_dir, FieldMatrixd& k1,
                                      FieldMatrixd& k2)
{
    k1.resize(K.rows(), K.cols());
    k1.setConstant(sigma_dir);
    FieldMatrixd s2_term = FieldMatrixd::Zero(K.rows(), K.cols());
    for (Eigen::Index pt = 0; pt < static_cast<Eigen::Index>(dist_pt.size());
         ++pt) {
        const double dir = expanded_length_direction(direction, pt);
        k1.array() -= dir * dist_pt[pt].array();
        s2_term.array() += dir * dir * dist_pt[pt].array();
    }

    k2 = (k1.array().square() + 2.0 * s2_term.array()).matrix();
}

inline FieldMatrixd evaluate_kernel_matrix(const SexpatCF& cov_func,
                                           const Coord& x1, Coord& x2)
{
    FieldMatrixd K;
    const_cast<SexpatCF&>(cov_func).calculateCovarianceMatrix(x1, x2, K);
    return K;
}

}  // namespace

SexpatCF::SexpatCF()
{
    clear();
}

SexpatCF::~SexpatCF()
{
    clear();
}

double SexpatCF::calculateLogPrior()
{
    // CHEMGP and GPRD_ZBL: original Sexpat prior density from the published
    // C++ dimer path (gprd_zbl subrepo SexpatCF.cpp).
    if (usesClassicJointEnergyForcePrior(model_profile_)) {
        PriorGaussian prior_gaussian;
        PriorSqrtt prior_sqrtt;
        FieldMatrixd magn_sigma2(1, 1);
        magn_sigma2(0, 0) = magnSigma2;
        prior_gaussian.setParameters(prior_parameters_gaussian);
        prior_sqrtt.setParameters(prior_parameters_sqrtt);

        double log_jacobian = std::log(magnSigma2);
        for (Eigen::Index n = 0; n < lengthScale.size(); ++n) {
            log_jacobian += std::log(*(lengthScale.data() + n));
        }
        return prior_sqrtt.calculateLogPrior(magn_sigma2) +
               prior_gaussian.calculateLogPrior(lengthScale) + log_jacobian;
    }

    // Non-hierarchical global GPs use the SCG objective priors as the
    // single regularisation source: half-Cauchy on sigma_m and
    // half-Student-t on each lengthscale, annealed by N_eff via
    // current_barrier_strength. The hierarchical branch is the per-image
    // GP path and uses this object's packed log-parameter Gaussian prior.
    if (use_hierarchical_prior_) {
        // Hierarchical-Bayes Gaussian on the packed *log-space*
        // parameters: ~theta_log = [log(magnSigma2),
        // log(lengthScale[0]), ..., log(lengthScale[K-1])] ~ N(mu_log,
        // s2_log * I)~. The density operates in log-space directly
        // (the SCG optimiser runs on these packed log-parameters), so
        // no linear-to-log Jacobian terms are added.
        const Eigen::Index expected = 1 + lengthScale.size();
        if (hierarchical_mu_log_.size() != expected ||
            hierarchical_s2_log_ <= 0.0) {
            return 0.0;  // shape mismatch: silently no-op the prior term
        }
        const double s2 = hierarchical_s2_log_;
        const double log_2_pi = std::log(2.0 * M_PI);
        double sq = 0.0;
        const double log_magnSigma2 = std::log(magnSigma2);
        const double dm = log_magnSigma2 - hierarchical_mu_log_(0);
        sq += dm * dm;
        for (Eigen::Index n = 0; n < lengthScale.size(); ++n) {
            const double log_ls = std::log(*(lengthScale.data() + n));
            const double dl = log_ls - hierarchical_mu_log_(n + 1);
            sq += dl * dl;
        }
        return -0.5 * static_cast<double>(expected) *
                   (log_2_pi + std::log(s2)) -
               0.5 * sq / s2;
    }

    // Global GP: Penalized-Complexity length-scale prior, if set. In the packed
    // log-space parameters (theta = log rho) the PC range prior transforms
    // (Jacobian drho/dtheta = rho) to
    //   log pi_theta = log(lambda) - log(rho) - lambda/rho.
    // As rho -> 0 the -lambda/rho term -> -inf, conditioning the optimiser
    // never to collapse a length scale into a near-singular kernel. magnSigma2
    // (index 0) is unpenalised.
    if (use_pc_lengthscale_prior_ && pc_lambda_.size() == lengthScale.size()) {
        double lp = 0.0;
        for (Eigen::Index n = 0; n < lengthScale.size(); ++n) {
            const double rho = *(lengthScale.data() + n);
            const double lam = pc_lambda_(n);
            if (lam > 0.0 && rho > 0.0)
                lp += std::log(lam) - std::log(rho) - lam / rho;
        }
        return lp;
    }
    // Otherwise flat; regularisation stays in the SCG barrier terms.
    return 0.0;
}

FieldMatrixd SexpatCF::calculateLogPriorGradient()
{
    FieldMatrixd lpg;
    Eigen::Index num_length_scales = lengthScale.size();

    if (usesClassicJointEnergyForcePrior(model_profile_)) {
        PriorGaussian prior_gaussian;
        PriorSqrtt prior_sqrtt;
        FieldMatrixd magn_sigma2(1, 1);
        magn_sigma2(0, 0) = magnSigma2;
        prior_gaussian.setParameters(prior_parameters_gaussian);
        prior_sqrtt.setParameters(prior_parameters_sqrtt);

        lpg.resize(1, 1 + num_length_scales);
        const FieldMatrixd magn_gradient =
            prior_sqrtt.calculateLogPriorGradient(magn_sigma2);
        lpg(0, 0) = magn_gradient(0, 0) * magnSigma2 + 1.0;
        const FieldMatrixd length_gradient =
            prior_gaussian.calculateLogPriorGradient(lengthScale);
        for (Eigen::Index n = 0; n < num_length_scales; ++n) {
            const double length = *(lengthScale.data() + n);
            lpg(0, 1 + n) = *(length_gradient.data() + n) * length + 1.0;
        }
        return lpg;
    }

    if (use_hierarchical_prior_) {
        // Gradient of the hierarchical Gaussian log-prior wrt the
        // packed log-parameters: ~d/d(log(theta_j)) [-0.5 (log(theta_j)
        // - mu_log_j)^2 / s2_log] = -(log(theta_j) - mu_log_j) /
        // s2_log~. No linear-to-log Jacobian terms because the prior
        // already lives in log-space; this is the direct gradient that
        // the SCG optimiser adds to the data NLML gradient.
        lpg.resize(1, 1 + num_length_scales);
        const Eigen::Index expected = 1 + num_length_scales;
        if (hierarchical_mu_log_.size() != expected ||
            hierarchical_s2_log_ <= 0.0) {
            lpg.setZero();
            return lpg;
        }
        const double inv_s2 = 1.0 / hierarchical_s2_log_;
        const double log_magnSigma2 = std::log(magnSigma2);
        lpg(0, 0) = -(log_magnSigma2 - hierarchical_mu_log_(0)) * inv_s2;
        for (Eigen::Index n = 0; n < num_length_scales; ++n) {
            const double log_ls = std::log(*(lengthScale.data() + n));
            lpg(0, 1 + n) = -(log_ls - hierarchical_mu_log_(n + 1)) * inv_s2;
        }
        return lpg;
    }

    // Global GP gradient mirror. Zero unless the PC length-scale prior is set:
    // d/dtheta log pi_theta = -1 + lambda/rho per length scale (magnSigma2,
    // index 0, unpenalised). As rho -> 0 this -> +inf, pushing the optimiser
    // away from collapse.
    lpg.resize(1, 1 + num_length_scales);
    lpg.setZero();
    if (use_pc_lengthscale_prior_ && pc_lambda_.size() == num_length_scales) {
        for (Eigen::Index n = 0; n < num_length_scales; ++n) {
            const double rho = *(lengthScale.data() + n);
            const double lam = pc_lambda_(n);
            if (lam > 0.0 && rho > 0.0) lpg(0, 1 + n) = -1.0 + lam / rho;
        }
    }
    return lpg;
}

void SexpatCF::calculateCovarianceMatrix(const Coord& x1, Coord& x2,
                                         FieldMatrixd& C)
{
    if (compose_operators_) {
        if (auto op = assembledOperator()) {
            if (x2.size() == 0) x2 = x1;
            if (usesManifoldChart()) {
                noteManifoldGeometryRows(x1.rows(), x2.rows());
            }
            C = op->covarianceBlock(x1, x2, -1, -1);
            return;
        }
    }
    // Based on equation (2.3)
    if (x2.size() == 0) x2 = x1;

    FieldMatrixd dist_field;

    // Fused path: get squared distances directly, skip sqrt + square roundtrip
    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale,
                                       dist_field);

    // dist_field contains squared distances; apply exp(-0.5 * d_sq)
    C.resize(dist_field.rows(), dist_field.cols());
#ifdef USE_HIGHWAY
    if (dist_field.size() >= 8) {
        // Highway se_kernel_exp_truncate_sq is called with threshold 0.0
        // (untruncated).
        gpr::hwy_kernels::se_kernel_exp_truncate_sq(
            dist_field.data(), C.data(), magnSigma2, 0.0, dist_field.size());
    } else {
#endif
        C = (magnSigma2 * (-0.5 * dist_field.array()).exp()).matrix();
#ifdef USE_HIGHWAY
    }
#endif
}

void SexpatCF::setManifoldChart(
    std::shared_ptr<const geometry::InternalCoordinateChart> chart,
    double length_scale)
{
    if (!chart || !chart->valid()) {
        throw std::invalid_argument(
            "Sexpat manifold dispatch requires a valid tangent chart");
    }
    if (!(length_scale > 0.0) || !std::isfinite(length_scale)) {
        throw std::invalid_argument(
            "Sexpat manifold length scale must be positive and finite");
    }
    manifold_chart_ = std::move(chart);
    lengthScale.resize(1, 1);
    lengthScale(0, 0) = length_scale;
    clearDistanceCache();
}

void SexpatCF::clearManifoldChart()
{
    manifold_chart_.reset();
    clearDistanceCache();
}

void SexpatCF::setGeodesicHeatReferencePath(const Coord& reference_path,
                                            double covariance_weight)
{
    if (covariance_weight == 0.0) {
        clearGeodesicHeatKernel();
        return;
    }
    geodesic_heat_kernel_ =
        std::make_shared<const GeodesicHeatEnergyForceKernel>(
            reference_path, conf_info, lengthScale, covariance_weight);
    clearDistanceCache();
}

void SexpatCF::requireExclusiveAssembly() const
{
    if (usesManifoldChart() && usesGeodesicHeatKernel()) {
        throw std::logic_error(
            "fixed manifold and soft geodesic kernels are an assembly error");
    }
}

void SexpatCF::noteManifoldGeometryRows(Eigen::Index left_rows,
                                        Eigen::Index right_rows) const noexcept
{
    manifold_geometry_rows_evaluated_for_testing_ +=
        static_cast<std::size_t>(left_rows + right_rows);
}

std::shared_ptr<const KernelOperator> SexpatCF::assembledOperator() const
{
    requireExclusiveAssembly();
    if (usesManifoldChart()) {
        if (!manifold_chart_ || lengthScale.size() != 1) {
            throw std::logic_error(
                "Sexpat manifold covariance is not configured");
        }
        return std::make_shared<Pullback>(
            std::make_shared<ManifoldEnergyForceKernel>(
                manifold_chart_, magnSigma2, lengthScale(0, 0)));
    }
    if (usesGeodesicHeatKernel()) {
        return std::make_shared<Sum>(
            std::vector<std::shared_ptr<const KernelOperator>>{
                std::make_shared<Sexpat>(*this),
                std::make_shared<GeodesicHeat>(geodesic_heat_kernel_),
            });
    }
    return nullptr;
}

FieldMatrixd SexpatCF::inverseDistanceCovarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const bool previous = compose_operators_;
    compose_operators_ = false;
    struct Restore {
        bool& flag;
        bool previous;
        ~Restore()
        {
            flag = previous;
        }
    } restore{compose_operators_, previous};

    Coord x1 = left_positions;
    Coord x2 = right_positions;
    if (x2.size() == 0) x2 = x1;
    SexpatCF& self = const_cast<SexpatCF&>(*this);
    if (left_channel < 0 && right_channel < 0) {
        FieldMatrixd block;
        self.calculateCovarianceMatrix(x1, x2, block);
        return block;
    }
    FieldMatrixIdx dims1(1, 1);
    FieldMatrixIdx dims2(1, 1);
    std::vector<FieldMatrixd> blocks;
    if (left_channel >= 0 && right_channel >= 0) {
        dims1(0, 0) = static_cast<Index_t>(left_channel + 1);
        dims2(0, 0) = static_cast<Index_t>(right_channel + 1);
        if (left_channel == right_channel) {
            self.ginput2(x1, x2, dims1, blocks);
        } else {
            self.ginput3(x1, x2, dims1, dims2, blocks);
        }
        return blocks.at(0);
    }
    if (left_channel >= 0) {
        dims1(0, 0) = static_cast<Index_t>(left_channel + 1);
        self.ginput4(x1, x2, dims1, blocks);
        return blocks.at(0);
    }
    dims1(0, 0) = static_cast<Index_t>(right_channel + 1);
    self.ginput4(x2, x1, dims1, blocks);
    return blocks.at(0).transpose();
}

Sexpat::Sexpat(const SexpatCF& primitive) : primitive_(&primitive) { }

Eigen::MatrixXd Sexpat::covarianceBlock(const Eigen::MatrixXd& left_positions,
                                        const Eigen::MatrixXd& right_positions,
                                        Eigen::Index left_channel,
                                        Eigen::Index right_channel) const
{
    return primitive_->inverseDistanceCovarianceBlock(
        left_positions, right_positions, left_channel, right_channel);
}

void SexpatCF::clearGeodesicHeatKernel() noexcept
{
    geodesic_heat_kernel_.reset();
    clearDistanceCache();
}

FieldMatrixd SexpatCF::geodesicHeatJointEnergyGradientCovariance(
    const Coord& positions) const
{
    if (!geodesic_heat_kernel_) {
        throw std::logic_error(
            "Sexpat geodesic heat covariance is not configured");
    }
    requireExclusiveAssembly();
    return GeodesicHeat(geodesic_heat_kernel_)
        .jointEnergyGradientCovariance(positions);
}

FieldMatrixd SexpatCF::geodesicHeatJointEnergyGradientCrossCovariance(
    const Coord& left_positions, const Coord& right_positions) const
{
    if (!geodesic_heat_kernel_) {
        throw std::logic_error(
            "Sexpat geodesic heat covariance is not configured");
    }
    requireExclusiveAssembly();
    return GeodesicHeat(geodesic_heat_kernel_)
        .jointEnergyGradientCrossCovariance(left_positions, right_positions);
}

FieldMatrixd SexpatCF::manifoldJointEnergyGradientCovariance(
    const Coord& positions) const
{
    if (!manifold_chart_ || lengthScale.size() != 1) {
        throw std::logic_error("Sexpat manifold covariance is not configured");
    }
    requireExclusiveAssembly();
    const Eigen::Index dimensions = manifold_chart_->anchor().size();
    if (positions.cols() != dimensions) {
        throw std::invalid_argument(
            "Sexpat manifold covariance geometry dimension mismatch");
    }
    noteManifoldGeometryRows(positions.rows(), 0);
    return Pullback(std::make_shared<ManifoldEnergyForceKernel>(
                        manifold_chart_, magnSigma2, lengthScale(0, 0)))
        .jointEnergyGradientCovariance(positions);
}

FieldMatrixd SexpatCF::manifoldJointEnergyGradientCrossCovariance(
    const Coord& left_positions, const Coord& right_positions) const
{
    if (!manifold_chart_ || lengthScale.size() != 1) {
        throw std::logic_error("Sexpat manifold covariance is not configured");
    }
    requireExclusiveAssembly();
    const Eigen::Index dimensions = manifold_chart_->anchor().size();
    if (left_positions.cols() != dimensions ||
        right_positions.cols() != dimensions) {
        throw std::invalid_argument(
            "Sexpat manifold covariance geometry dimension mismatch");
    }
    noteManifoldGeometryRows(left_positions.rows(), right_positions.rows());
    return Pullback(std::make_shared<ManifoldEnergyForceKernel>(
                        manifold_chart_, magnSigma2, lengthScale(0, 0)))
        .jointEnergyGradientCrossCovariance(left_positions, right_positions);
}

void SexpatCF::calculateTrainingCovarianceMatrix(const Coord& x,
                                                 FieldMatrixd& C)
{
    if (compose_operators_) {
        if (auto op = assembledOperator()) {
            C.resize(x.rows(), 1);
            C.col(0) = op->covarianceBlock(x, x, -1, -1).diagonal();
            if (usesManifoldChart()) {
                noteManifoldGeometryRows(x.rows(), x.rows());
            }
            return;
        }
    }
    C.resize(x.rows(), 1);
    if (fabs(magnSigma2) <= DBL_EPSILON)
        C.setZero();
    else
        C.setConstant(magnSigma2);
}

bool SexpatCF::buildCrossBlockGeometry(const Coord& x1, const Coord& x2,
                                       uint8_t derivative_options,
                                       const FieldMatrixIdx& dims1,
                                       const FieldMatrixIdx& dims2,
                                       CrossBlockGeometry& geometry) const
{
    if (usesManifoldChart() || usesGeodesicHeatKernel()) return false;
    geometry = CrossBlockGeometry{};
    geometry.derivative_options = derivative_options;

    if (conf_info.n_pt <= 0 || x1.rows() <= 0 || x2.rows() <= 0) {
        return false;
    }
    const uint8_t supported_options = OptionsForGradCalculation::D1 |
                                      OptionsForGradCalculation::D2 |
                                      OptionsForGradCalculation::D12;
    if ((derivative_options & ~supported_options) != 0) return false;
    if (derivative_options != 0 &&
        derivative_options != OptionsForGradCalculation::D1 &&
        derivative_options != supported_options) {
        return false;
    }

    FieldMatrixd unit_length_scale(1, conf_info.n_pt);
    unit_length_scale.setOnes();

    aux::Distance distance;
    std::vector<FieldMatrixd> distance_pt;
    distance.dist_at_vec(x1, x2, conf_info, unit_length_scale, distance_pt);
    if (distance_pt.size() != static_cast<std::size_t>(conf_info.n_pt)) {
        return false;
    }

    geometry.distance.resize(distance_pt.size());
    for (std::size_t pt = 0; pt < distance_pt.size(); ++pt) {
        geometry.distance[pt] = -distance_pt[pt];
    }

    auto copy_pairtype_fields = [&](const std::vector<FieldMatrixd>& source,
                                    std::vector<FieldMatrixd>& target) -> bool {
        if (source.size() != static_cast<std::size_t>(conf_info.n_pt)) {
            return false;
        }
        target.resize(source.size());
        for (std::size_t pt = 0; pt < source.size(); ++pt) {
            target[pt] = -source[pt];
        }
        return true;
    };

    if (derivative_options == 0) {
        geometry.valid = true;
        return true;
    }

    aux::Gradient grad_calculator;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;

    if (derivative_options == OptionsForGradCalculation::D1) {
        const uint8_t calc_options =
            OptionsForGradCalculation::D1 | OptionsForGradCalculation::D1_pt;
        grad_calculator.calculateDerivativesSameDim(
            x1, x2, conf_info, unit_length_scale, dims1, calc_options,
            derivatives, derivatives_pt);
        if (!copy_pairtype_fields(derivatives_pt.D1, geometry.d1)) {
            return false;
        }
        geometry.valid = true;
        return true;
    }

    const uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D1_pt |
        OptionsForGradCalculation::D2_pt | OptionsForGradCalculation::D12_pt;

    const bool same_dimension =
        dims1.size() == dims2.size() && (dims1.array() == dims2.array()).all();
    if (same_dimension) {
        grad_calculator.calculateDerivativesSameDim(
            x1, x2, conf_info, unit_length_scale, dims1, calc_options,
            derivatives, derivatives_pt);
    } else {
        grad_calculator.calculateDerivativesDiffDim(
            x1, x2, conf_info, unit_length_scale, dims1, dims2, calc_options,
            Directions::y, derivatives, derivatives_pt);
    }

    if (!copy_pairtype_fields(derivatives_pt.D1, geometry.d1) ||
        !copy_pairtype_fields(derivatives_pt.D2, geometry.d2) ||
        !copy_pairtype_fields(derivatives_pt.D12, geometry.d12)) {
        return false;
    }

    geometry.valid = true;
    return true;
}

bool SexpatCF::buildSharedDistanceForTrainingGeometry(
    const Coord& x_loc,
    std::vector<FieldMatrixd>& shared_distance_neg_per_pt) const
{
    if (usesManifoldChart() || usesGeodesicHeatKernel()) return false;
    shared_distance_neg_per_pt.clear();
    if (conf_info.n_pt <= 0 || x_loc.rows() <= 0) return false;
    FieldMatrixd unit_length_scale(1, conf_info.n_pt);
    unit_length_scale.setOnes();
    aux::Distance distance;
    std::vector<FieldMatrixd> distance_pt;
    distance.dist_at_vec(x_loc, x_loc, conf_info, unit_length_scale,
                         distance_pt);
    if (distance_pt.size() != static_cast<std::size_t>(conf_info.n_pt)) {
        return false;
    }
    shared_distance_neg_per_pt.resize(distance_pt.size());
    for (std::size_t pt = 0; pt < distance_pt.size(); ++pt) {
        shared_distance_neg_per_pt[pt] = -distance_pt[pt];
    }
    return true;
}

bool SexpatCF::buildCrossBlockDerivativesOnly(
    const Coord& x1, const Coord& x2, uint8_t derivative_options,
    const FieldMatrixIdx& dims1, const FieldMatrixIdx& dims2,
    CrossBlockGeometry& geometry) const
{
    if (usesManifoldChart() || usesGeodesicHeatKernel()) return false;
    geometry = CrossBlockGeometry{};
    geometry.derivative_options = derivative_options;

    if (conf_info.n_pt <= 0 || x1.rows() <= 0 || x2.rows() <= 0) {
        return false;
    }
    const uint8_t supported_options = OptionsForGradCalculation::D1 |
                                      OptionsForGradCalculation::D2 |
                                      OptionsForGradCalculation::D12;
    if ((derivative_options & ~supported_options) != 0) return false;
    if (derivative_options != 0 &&
        derivative_options != OptionsForGradCalculation::D1 &&
        derivative_options != supported_options) {
        return false;
    }

    // .distance field intentionally left empty -- caller provides it via
    // evaluateCrossBlockGeometryShared / WithSharedKernel.
    if (derivative_options == 0) {
        geometry.valid = true;
        return true;
    }

    FieldMatrixd unit_length_scale(1, conf_info.n_pt);
    unit_length_scale.setOnes();

    auto copy_pairtype_fields = [&](const std::vector<FieldMatrixd>& source,
                                    std::vector<FieldMatrixd>& target) -> bool {
        if (source.size() != static_cast<std::size_t>(conf_info.n_pt)) {
            return false;
        }
        target.resize(source.size());
        for (std::size_t pt = 0; pt < source.size(); ++pt) {
            target[pt] = -source[pt];
        }
        return true;
    };

    aux::Gradient grad_calculator;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;

    if (derivative_options == OptionsForGradCalculation::D1) {
        const uint8_t calc_options =
            OptionsForGradCalculation::D1 | OptionsForGradCalculation::D1_pt;
        grad_calculator.calculateDerivativesSameDim(
            x1, x2, conf_info, unit_length_scale, dims1, calc_options,
            derivatives, derivatives_pt);
        if (!copy_pairtype_fields(derivatives_pt.D1, geometry.d1)) {
            return false;
        }
        geometry.valid = true;
        return true;
    }

    const uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D1_pt |
        OptionsForGradCalculation::D2_pt | OptionsForGradCalculation::D12_pt;
    const bool same_dimension =
        dims1.size() == dims2.size() && (dims1.array() == dims2.array()).all();
    if (same_dimension) {
        grad_calculator.calculateDerivativesSameDim(
            x1, x2, conf_info, unit_length_scale, dims1, calc_options,
            derivatives, derivatives_pt);
    } else {
        grad_calculator.calculateDerivativesDiffDim(
            x1, x2, conf_info, unit_length_scale, dims1, dims2, calc_options,
            Directions::y, derivatives, derivatives_pt);
    }

    if (!copy_pairtype_fields(derivatives_pt.D1, geometry.d1) ||
        !copy_pairtype_fields(derivatives_pt.D2, geometry.d2) ||
        !copy_pairtype_fields(derivatives_pt.D12, geometry.d12)) {
        return false;
    }
    geometry.valid = true;
    return true;
}

bool SexpatCF::evaluateCrossBlockGeometry(const CrossBlockGeometry& geometry,
                                          const Eigen::VectorXd& theta,
                                          FieldMatrixd& out) const
{
    auto fail = [&out]() {
        out.resize(0, 0);
        return false;
    };
    if (!geometry.valid || geometry.distance.empty() || theta.size() < 2) {
        return fail();
    }

    const auto n_pairtypes =
        static_cast<Eigen::Index>(geometry.distance.size());
    const auto n_length_scales = lengthScale.size();
    if (n_length_scales <= 0 || theta.size() < 1 + n_length_scales) {
        return fail();
    }
    const bool scalar_length = n_length_scales == 1;
    if (!scalar_length && n_length_scales != n_pairtypes) {
        return fail();
    }

    const Eigen::Index rows = geometry.distance[0].rows();
    const Eigen::Index cols = geometry.distance[0].cols();
    if (scalar_length && n_pairtypes == 1) {
        const auto& q = geometry.distance[0];
        if (q.rows() != rows || q.cols() != cols) return false;
        const double inv_length_sq = std::exp(-2.0 * theta(1));
        out = (std::exp(theta(0)) * (-0.5 * inv_length_sq * q.array()).exp())
                  .matrix();
        switch (geometry.derivative_options) {
            case 0:
                return true;
            case OptionsForGradCalculation::D1:
                if (geometry.d1.size() != 1 || geometry.d1[0].rows() != rows ||
                    geometry.d1[0].cols() != cols) {
                    return false;
                }
                out.array() *= -0.5 * inv_length_sq * geometry.d1[0].array();
                return true;
            case OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
                OptionsForGradCalculation::D12:
                if (geometry.d1.size() != 1 || geometry.d2.size() != 1 ||
                    geometry.d12.size() != 1 || geometry.d1[0].rows() != rows ||
                    geometry.d1[0].cols() != cols ||
                    geometry.d2[0].rows() != rows ||
                    geometry.d2[0].cols() != cols ||
                    geometry.d12[0].rows() != rows ||
                    geometry.d12[0].cols() != cols) {
                    return false;
                }
                out.array() *=
                    (-0.5 * inv_length_sq * geometry.d12[0].array() +
                     0.25 * inv_length_sq * inv_length_sq *
                         geometry.d1[0].array() * geometry.d2[0].array());
                return true;
        }
        return false;
    }

    FieldMatrixd q = FieldMatrixd::Zero(rows, cols);
    FieldMatrixd d1;
    FieldMatrixd d2;
    FieldMatrixd d12;
    const bool need_d1 = geometry.derivative_options != 0;
    const bool need_d2d12 =
        geometry.derivative_options ==
        (OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
         OptionsForGradCalculation::D12);
    if (need_d1) d1 = FieldMatrixd::Zero(rows, cols);
    if (need_d2d12) {
        d2 = FieldMatrixd::Zero(rows, cols);
        d12 = FieldMatrixd::Zero(rows, cols);
    }

    auto add_scaled_fields = [&](const std::vector<FieldMatrixd>& fields,
                                 FieldMatrixd& target, Eigen::Index pt,
                                 double scale) -> bool {
        if (fields.empty()) return true;
        if (pt >= static_cast<Eigen::Index>(fields.size())) return false;
        if (fields[static_cast<std::size_t>(pt)].rows() != rows ||
            fields[static_cast<std::size_t>(pt)].cols() != cols) {
            return false;
        }
        target.noalias() += scale * fields[static_cast<std::size_t>(pt)];
        return true;
    };

    for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
        if (geometry.distance[static_cast<std::size_t>(pt)].rows() != rows ||
            geometry.distance[static_cast<std::size_t>(pt)].cols() != cols) {
            return false;
        }
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        const double inv_length_sq = std::exp(-2.0 * log_length);
        q.noalias() +=
            inv_length_sq * geometry.distance[static_cast<std::size_t>(pt)];
        if (need_d1 && !add_scaled_fields(geometry.d1, d1, pt, inv_length_sq)) {
            return false;
        }
        if (need_d2d12 &&
            (!add_scaled_fields(geometry.d2, d2, pt, inv_length_sq) ||
             !add_scaled_fields(geometry.d12, d12, pt, inv_length_sq))) {
            return false;
        }
    }

    out = (std::exp(theta(0)) * (-0.5 * q.array()).exp()).matrix();
    switch (geometry.derivative_options) {
        case 0:
            return true;
        case OptionsForGradCalculation::D1:
            if (geometry.d1.empty()) return false;
            out.array() *= -0.5 * d1.array();
            return true;
        case OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
            OptionsForGradCalculation::D12:
            if (geometry.d1.empty() || geometry.d2.empty() ||
                geometry.d12.empty()) {
                return false;
            }
            out.array() *=
                (-0.5 * d12.array() + 0.25 * d1.array() * d2.array());
            return true;
    }
    return false;
}

bool SexpatCF::evaluateCrossBlockGeometryShared(
    const CrossBlockGeometry& geometry,
    const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
    const Eigen::VectorXd& theta, FieldMatrixd& out) const
{
    auto fail = [&out]() {
        out.resize(0, 0);
        return false;
    };
    if (!geometry.valid || theta.size() < 2) return fail();
    const auto n_pairtypes =
        static_cast<Eigen::Index>(shared_distance_neg_per_pt.size());
    const auto n_length_scales = lengthScale.size();
    if (n_pairtypes <= 0 || n_length_scales <= 0 ||
        theta.size() < 1 + n_length_scales) {
        return fail();
    }
    const bool scalar_length = n_length_scales == 1;
    if (!scalar_length && n_length_scales != n_pairtypes) return fail();

    const Eigen::Index rows = shared_distance_neg_per_pt[0].rows();
    const Eigen::Index cols = shared_distance_neg_per_pt[0].cols();

    if (scalar_length && n_pairtypes == 1) {
        const auto& q = shared_distance_neg_per_pt[0];
        if (q.rows() != rows || q.cols() != cols) return false;
        const double inv_length_sq = std::exp(-2.0 * theta(1));
        out = (std::exp(theta(0)) * (-0.5 * inv_length_sq * q.array()).exp())
                  .matrix();
        switch (geometry.derivative_options) {
            case 0:
                return true;
            case OptionsForGradCalculation::D1:
                if (geometry.d1.size() != 1 || geometry.d1[0].rows() != rows ||
                    geometry.d1[0].cols() != cols) {
                    return false;
                }
                out.array() *= -0.5 * inv_length_sq * geometry.d1[0].array();
                return true;
            case OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
                OptionsForGradCalculation::D12:
                if (geometry.d1.size() != 1 || geometry.d2.size() != 1 ||
                    geometry.d12.size() != 1 || geometry.d1[0].rows() != rows ||
                    geometry.d1[0].cols() != cols ||
                    geometry.d2[0].rows() != rows ||
                    geometry.d2[0].cols() != cols ||
                    geometry.d12[0].rows() != rows ||
                    geometry.d12[0].cols() != cols) {
                    return false;
                }
                out.array() *=
                    (-0.5 * inv_length_sq * geometry.d12[0].array() +
                     0.25 * inv_length_sq * inv_length_sq *
                         geometry.d1[0].array() * geometry.d2[0].array());
                return true;
        }
        return false;
    }

    FieldMatrixd q = FieldMatrixd::Zero(rows, cols);
    FieldMatrixd d1;
    FieldMatrixd d2;
    FieldMatrixd d12;
    const bool need_d1 = geometry.derivative_options != 0;
    const bool need_d2d12 =
        geometry.derivative_options ==
        (OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
         OptionsForGradCalculation::D12);
    if (need_d1) d1 = FieldMatrixd::Zero(rows, cols);
    if (need_d2d12) {
        d2 = FieldMatrixd::Zero(rows, cols);
        d12 = FieldMatrixd::Zero(rows, cols);
    }

    auto add_scaled_fields = [&](const std::vector<FieldMatrixd>& fields,
                                 FieldMatrixd& target, Eigen::Index pt,
                                 double scale) -> bool {
        if (fields.empty()) return true;
        if (pt >= static_cast<Eigen::Index>(fields.size())) return false;
        if (fields[static_cast<std::size_t>(pt)].rows() != rows ||
            fields[static_cast<std::size_t>(pt)].cols() != cols) {
            return false;
        }
        target.noalias() += scale * fields[static_cast<std::size_t>(pt)];
        return true;
    };

    for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
        if (shared_distance_neg_per_pt[static_cast<std::size_t>(pt)].rows() !=
                rows ||
            shared_distance_neg_per_pt[static_cast<std::size_t>(pt)].cols() !=
                cols) {
            return false;
        }
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        const double inv_length_sq = std::exp(-2.0 * log_length);
        q.noalias() += inv_length_sq *
                       shared_distance_neg_per_pt[static_cast<std::size_t>(pt)];
        if (need_d1 && !add_scaled_fields(geometry.d1, d1, pt, inv_length_sq)) {
            return false;
        }
        if (need_d2d12 &&
            (!add_scaled_fields(geometry.d2, d2, pt, inv_length_sq) ||
             !add_scaled_fields(geometry.d12, d12, pt, inv_length_sq))) {
            return false;
        }
    }

    out = (std::exp(theta(0)) * (-0.5 * q.array()).exp()).matrix();
    switch (geometry.derivative_options) {
        case 0:
            return true;
        case OptionsForGradCalculation::D1:
            if (geometry.d1.empty()) return false;
            out.array() *= -0.5 * d1.array();
            return true;
        case OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
            OptionsForGradCalculation::D12:
            if (geometry.d1.empty() || geometry.d2.empty() ||
                geometry.d12.empty()) {
                return false;
            }
            out.array() *=
                (-0.5 * d12.array() + 0.25 * d1.array() * d2.array());
            return true;
    }
    return false;
}

bool SexpatCF::buildSharedKernel(
    const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
    const Eigen::VectorXd& theta, FieldMatrixd& kernel_out) const
{
    auto fail = [&kernel_out]() {
        kernel_out.resize(0, 0);
        return false;
    };
    if (theta.size() < 2 || shared_distance_neg_per_pt.empty()) return fail();
    const auto n_pairtypes =
        static_cast<Eigen::Index>(shared_distance_neg_per_pt.size());
    const auto n_length_scales = lengthScale.size();
    if (n_length_scales <= 0 || theta.size() < 1 + n_length_scales)
        return fail();
    const bool scalar_length = n_length_scales == 1;
    if (!scalar_length && n_length_scales != n_pairtypes) return fail();

    const Eigen::Index rows = shared_distance_neg_per_pt[0].rows();
    const Eigen::Index cols = shared_distance_neg_per_pt[0].cols();
    if (kernel_out.rows() != rows || kernel_out.cols() != cols) {
        kernel_out.resize(rows, cols);
    }
    kernel_out.setZero();
    for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
        const auto& q_pt =
            shared_distance_neg_per_pt[static_cast<std::size_t>(pt)];
        if (q_pt.rows() != rows || q_pt.cols() != cols) return fail();
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        const double inv_length_sq = std::exp(-2.0 * log_length);
        kernel_out.noalias() += inv_length_sq * q_pt;
    }
    kernel_out.array() = std::exp(theta(0)) * (-0.5 * kernel_out.array()).exp();
    return true;
}

bool SexpatCF::evaluateCrossBlockGeometryWithSharedKernel(
    const CrossBlockGeometry& geometry, const FieldMatrixd& shared_kernel,
    const Eigen::VectorXd& theta, FieldMatrixd& out) const
{
    auto fail = [&out]() {
        out.resize(0, 0);
        return false;
    };
    if (!geometry.valid || theta.size() < 2) return fail();
    const auto n_length_scales = lengthScale.size();
    if (n_length_scales <= 0 || theta.size() < 1 + n_length_scales)
        return fail();
    const bool scalar_length = n_length_scales == 1;

    if (geometry.derivative_options == 0) {
        // Kff is the shared kernel. Force blocks use the same untruncated
        // k so cov(E, dE) stays d/dx' k (Rasmussen-Williams 9.4).
        if (out.rows() != shared_kernel.rows() ||
            out.cols() != shared_kernel.cols()) {
            out.resize(shared_kernel.rows(), shared_kernel.cols());
        }
        out.noalias() = shared_kernel;
        return true;
    }

    const Eigen::Index rows = shared_kernel.rows();
    const Eigen::Index cols = shared_kernel.cols();

    // The derivative blocks need per-pairtype inv_length_sq weighting on the
    // d1/d2/d12 fields. Accumulate then apply against the shared kernel.
    FieldMatrixd d1;
    FieldMatrixd d2;
    FieldMatrixd d12;
    const bool need_d1 = geometry.derivative_options != 0;
    const bool need_d2d12 =
        geometry.derivative_options ==
        (OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
         OptionsForGradCalculation::D12);
    if (need_d1) d1 = FieldMatrixd::Zero(rows, cols);
    if (need_d2d12) {
        d2 = FieldMatrixd::Zero(rows, cols);
        d12 = FieldMatrixd::Zero(rows, cols);
    }
    const auto n_pairtypes_d1 = static_cast<Eigen::Index>(geometry.d1.size());
    const auto n_pairtypes_d12 = static_cast<Eigen::Index>(geometry.d12.size());
    const auto n_pairtypes =
        std::max<Eigen::Index>(n_pairtypes_d1, n_pairtypes_d12);
    auto add = [&](const std::vector<FieldMatrixd>& src, FieldMatrixd& dst,
                   Eigen::Index pt, double scale) -> bool {
        if (src.empty()) return true;
        if (pt >= static_cast<Eigen::Index>(src.size())) return false;
        if (src[static_cast<std::size_t>(pt)].rows() != rows ||
            src[static_cast<std::size_t>(pt)].cols() != cols) {
            return false;
        }
        dst.noalias() += scale * src[static_cast<std::size_t>(pt)];
        return true;
    };
    for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        const double inv_length_sq = std::exp(-2.0 * log_length);
        if (need_d1 && !add(geometry.d1, d1, pt, inv_length_sq)) {
            return false;
        }
        if (need_d2d12 && (!add(geometry.d2, d2, pt, inv_length_sq) ||
                           !add(geometry.d12, d12, pt, inv_length_sq))) {
            return false;
        }
    }

    switch (geometry.derivative_options) {
        case OptionsForGradCalculation::D1:
            if (geometry.d1.empty()) return false;
            // Kdf: -0.5 * (sum_pt inv_l^2 * d1[pt]) * kernel  (the
            // -0.5*inv_l^2 factor is already inside d1 via the accumulate).
            out = shared_kernel;
            out.array() *= -0.5 * d1.array();
            return true;
        case OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
            OptionsForGradCalculation::D12:
            if (geometry.d1.empty() || geometry.d2.empty() ||
                geometry.d12.empty()) {
                return false;
            }
            out = shared_kernel;
            out.array() *=
                (-0.5 * d12.array() + 0.25 * d1.array() * d2.array());
            return true;
    }
    return false;
}

bool SexpatCF::calculateGradOfCovMatrixFromGeometry(
    const FieldMatrixd& shared_kernel,
    const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
    const Eigen::VectorXd& theta, std::vector<FieldMatrixd>& DKff,
    const std::vector<Eigen::Index>* parameter_indices) const
{
    const auto fail = [&DKff]() {
        DKff.clear();
        return false;
    };
    if (theta.size() < 2 || shared_distance_neg_per_pt.empty()) return fail();
    const auto n_pt =
        static_cast<Eigen::Index>(shared_distance_neg_per_pt.size());
    const auto n_length_scales = lengthScale.size();
    if (n_length_scales <= 0 || theta.size() < 1 + n_length_scales)
        return fail();
    const bool scalar_length = n_length_scales == 1;
    if (!scalar_length && n_length_scales != n_pt) return fail();

    const Eigen::Index rows = shared_kernel.rows();
    const Eigen::Index cols = shared_kernel.cols();
    for (const auto& distance: shared_distance_neg_per_pt) {
        if (distance.rows() != rows || distance.cols() != cols) return fail();
    }

    const Eigen::Index parameter_count = scalar_length ? 2 : 1 + n_pt;
    if (!valid_gradient_parameter_selection(parameter_indices, parameter_count))
        return fail();
    const std::size_t n_blocks = parameter_indices != nullptr
                                     ? parameter_indices->size()
                                     : static_cast<std::size_t>(parameter_count);
    if (!resize_geometry_gradient_blocks(DKff, n_blocks, rows, cols)) {
        return fail();
    }

    const FieldMatrixd& K = shared_kernel;

    // dK/dlog(l) = +K * (r^2 / l^2). shared_distance_neg_per_pt stores
    // the NEGATION of dist_at_vec's output, and dist_at_vec itself
    // returns negated squared distances, so the stored field is the
    // POSITIVE squared distance: the scalar branch contracts it with a
    // positive sign (the live calculateGradOfCovMatrix isotropic branch
    // and the energy's Richardson finite difference pin this sign), and
    // the ARD branch keeps the positive product it already forms.
    for (std::size_t out = 0; out < n_blocks; ++out) {
        const Eigen::Index parameter = parameter_indices != nullptr
                                           ? (*parameter_indices)[out]
                                           : static_cast<Eigen::Index>(out);
        if (parameter == 0) {
            DKff[out] = K;
        } else if (scalar_length) {
            const double inv_length_sq = std::exp(-2.0 * theta(1));
            FieldMatrixd dist_sq = FieldMatrixd::Zero(rows, cols);
            for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
                dist_sq.noalias() +=
                    shared_distance_neg_per_pt[static_cast<std::size_t>(pt)];
            }
            DKff[out] = (K.array() * inv_length_sq * dist_sq.array()).matrix();
        } else {
            const Eigen::Index pt = parameter - 1;
            const double inv_length_sq = std::exp(-2.0 * theta(1 + pt));
            DKff[out] =
                (K.array() * inv_length_sq *
                 shared_distance_neg_per_pt[static_cast<std::size_t>(pt)]
                     .array())
                    .matrix();
        }
    }
    return true;
}

namespace {

// Accumulate per-pairtype geometry fields scaled by inv_l_pt^2.
template <typename Field>
bool accumulate_per_pt(const std::vector<Field>& src, Field& dst,
                       const Eigen::VectorXd& theta, bool scalar_length,
                       Eigen::Index n_pt)
{
    if (src.empty()) return true;
    if (static_cast<Eigen::Index>(src.size()) < n_pt) return false;
    for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        const double inv_length_sq = std::exp(-2.0 * log_length);
        dst.noalias() += inv_length_sq * src[static_cast<std::size_t>(pt)];
    }
    return true;
}

bool validate_shared_directional_geometry(
    const SexpatCF& cov_func, const FieldMatrixd& shared_kernel,
    const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
    const Eigen::VectorXd& theta, bool& scalar_length, Eigen::Index& n_pt)
{
    n_pt = static_cast<Eigen::Index>(shared_distance_neg_per_pt.size());
    if (theta.size() < 2 || n_pt <= 0 || shared_kernel.size() == 0)
        return false;
    const auto n_length_scales = cov_func.getLengthScaleRef().size();
    if (n_length_scales <= 0 || theta.size() < 1 + n_length_scales)
        return false;
    scalar_length = n_length_scales == 1;
    if (!scalar_length && n_length_scales != n_pt) return false;

    const Eigen::Index rows = shared_kernel.rows();
    const Eigen::Index cols = shared_kernel.cols();
    for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
        const auto& q =
            shared_distance_neg_per_pt[static_cast<std::size_t>(pt)];
        if (q.rows() != rows || q.cols() != cols) return false;
    }
    return true;
}

bool directional_kernel_prefactors(
    const SexpatCF& cov_func, const FieldMatrixd& shared_kernel,
    const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
    const Eigen::VectorXd& theta, const Eigen::VectorXd& direction,
    bool& scalar_length, Eigen::Index& n_pt, FieldMatrixd& k1, FieldMatrixd& k2)
{
    if (!validate_shared_directional_geometry(cov_func, shared_kernel,
                                              shared_distance_neg_per_pt, theta,
                                              scalar_length, n_pt)) {
        return false;
    }

    const auto dirs = unpack_direction(cov_func, direction);
    k1.resize(shared_kernel.rows(), shared_kernel.cols());
    k1.setConstant(dirs.sigma_dir);
    FieldMatrixd hessian_log_kernel =
        FieldMatrixd::Zero(shared_kernel.rows(), shared_kernel.cols());

    for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        const double inv_length_sq = std::exp(-2.0 * log_length);
        const double dir = expanded_length_direction(dirs.length_dir, pt);
        const auto& q =
            shared_distance_neg_per_pt[static_cast<std::size_t>(pt)];
        k1.array() += dir * inv_length_sq * q.array();
        hessian_log_kernel.array() -=
            2.0 * dir * dir * inv_length_sq * q.array();
    }

    k2 = (k1.array().square() + hessian_log_kernel.array()).matrix();
    return true;
}

bool accumulate_directional_geometry_field(
    const std::vector<FieldMatrixd>& src, const Eigen::VectorXd& theta,
    const Eigen::VectorXd& length_direction, bool scalar_length,
    Eigen::Index n_pt, Eigen::Index rows, Eigen::Index cols,
    FieldMatrixd& value, FieldMatrixd& first, FieldMatrixd& second)
{
    if (src.size() != static_cast<std::size_t>(n_pt)) return false;

    value = FieldMatrixd::Zero(rows, cols);
    first = FieldMatrixd::Zero(rows, cols);
    second = FieldMatrixd::Zero(rows, cols);

    for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
        const auto& field = src[static_cast<std::size_t>(pt)];
        if (field.rows() != rows || field.cols() != cols) return false;
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        const double inv_length_sq = std::exp(-2.0 * log_length);
        const double dir = expanded_length_direction(length_direction, pt);
        value.noalias() += inv_length_sq * field;
        first.noalias() += (-2.0 * dir * inv_length_sq) * field;
        second.noalias() += (4.0 * dir * dir * inv_length_sq) * field;
    }
    return true;
}

}  // namespace

bool SexpatCF::calculateDirectionalCovarianceMatrixFromGeometry(
    const FieldMatrixd& shared_kernel,
    const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
    const Eigen::VectorXd& theta, const Eigen::VectorXd& direction,
    FieldMatrixd& first, FieldMatrixd& second) const
{
    first.resize(0, 0);
    second.resize(0, 0);

    bool scalar_length = false;
    Eigen::Index n_pt = 0;
    FieldMatrixd k1, k2;
    if (!directional_kernel_prefactors(
            *this, shared_kernel, shared_distance_neg_per_pt, theta, direction,
            scalar_length, n_pt, k1, k2)) {
        return false;
    }
    (void)scalar_length;
    (void)n_pt;

    first = (shared_kernel.array() * k1.array()).matrix();
    second = (shared_kernel.array() * k2.array()).matrix();
    return true;
}

bool SexpatCF::calculateDirectionalCovarianceMatrixWithDerivativesFromGeometry(
    const CrossBlockGeometry& geometry, const FieldMatrixd& shared_kernel,
    const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
    const Eigen::VectorXd& theta, const Eigen::VectorXd& direction,
    FieldMatrixd& first, FieldMatrixd& second) const
{
    first.resize(0, 0);
    second.resize(0, 0);
    if (!geometry.valid ||
        geometry.derivative_options != OptionsForGradCalculation::D1) {
        return false;
    }

    bool scalar_length = false;
    Eigen::Index n_pt = 0;
    FieldMatrixd k1, k2;
    if (!directional_kernel_prefactors(
            *this, shared_kernel, shared_distance_neg_per_pt, theta, direction,
            scalar_length, n_pt, k1, k2)) {
        return false;
    }

    const auto dirs = unpack_direction(*this, direction);
    FieldMatrixd d1, d1_first, d1_second;
    if (!accumulate_directional_geometry_field(
            geometry.d1, theta, dirs.length_dir, scalar_length, n_pt,
            shared_kernel.rows(), shared_kernel.cols(), d1, d1_first,
            d1_second)) {
        return false;
    }

    const FieldMatrixd& active_kernel = shared_kernel;
    first = (-0.5 * active_kernel.array() *
             (k1.array() * d1.array() + d1_first.array()))
                .matrix();
    second = (-0.5 * active_kernel.array() *
              (k2.array() * d1.array() + 2.0 * k1.array() * d1_first.array() +
               d1_second.array()))
                 .matrix();
    return true;
}

bool SexpatCF::calculateDirectionalCovarianceMatrixWithDerivatives2FromGeometry(
    const CrossBlockGeometry& geometry, const FieldMatrixd& shared_kernel,
    const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
    const Eigen::VectorXd& theta, const Eigen::VectorXd& direction,
    FieldMatrixd& first, FieldMatrixd& second) const
{
    first.resize(0, 0);
    second.resize(0, 0);
    if (!geometry.valid ||
        geometry.derivative_options !=
            (OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
             OptionsForGradCalculation::D12)) {
        return false;
    }

    bool scalar_length = false;
    Eigen::Index n_pt = 0;
    FieldMatrixd k1, k2;
    if (!directional_kernel_prefactors(
            *this, shared_kernel, shared_distance_neg_per_pt, theta, direction,
            scalar_length, n_pt, k1, k2)) {
        return false;
    }

    const auto dirs = unpack_direction(*this, direction);
    FieldMatrixd d1, d1_first, d1_second;
    FieldMatrixd d2, d2_first, d2_second;
    FieldMatrixd d12, d12_first, d12_second;
    const Eigen::Index rows = shared_kernel.rows();
    const Eigen::Index cols = shared_kernel.cols();
    if (!accumulate_directional_geometry_field(
            geometry.d1, theta, dirs.length_dir, scalar_length, n_pt, rows,
            cols, d1, d1_first, d1_second) ||
        !accumulate_directional_geometry_field(
            geometry.d2, theta, dirs.length_dir, scalar_length, n_pt, rows,
            cols, d2, d2_first, d2_second) ||
        !accumulate_directional_geometry_field(
            geometry.d12, theta, dirs.length_dir, scalar_length, n_pt, rows,
            cols, d12, d12_first, d12_second)) {
        return false;
    }

    const FieldMatrixd base =
        (-0.5 * d12.array() + 0.25 * d1.array() * d2.array()).matrix();
    const FieldMatrixd base_first =
        (-0.5 * d12_first.array() +
         0.25 * (d1_first.array() * d2.array() + d1.array() * d2_first.array()))
            .matrix();
    const FieldMatrixd base_second =
        (-0.5 * d12_second.array() +
         0.25 * (d1_second.array() * d2.array() +
                 2.0 * d1_first.array() * d2_first.array() +
                 d1.array() * d2_second.array()))
            .matrix();

    const FieldMatrixd& active_kernel = shared_kernel;
    first = (active_kernel.array() *
             (k1.array() * base.array() + base_first.array()))
                .matrix();
    second = (active_kernel.array() *
              (k2.array() * base.array() +
               2.0 * k1.array() * base_first.array() + base_second.array()))
                 .matrix();
    return true;
}

bool SexpatCF::calculateGradOfCovMatrixWithDerivativesFromGeometry(
    const CrossBlockGeometry& geometry, const FieldMatrixd& shared_kernel,
    const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
    const Eigen::VectorXd& theta, std::vector<FieldMatrixd>& DKff,
    const std::vector<Eigen::Index>* parameter_indices) const
{
    const auto fail = [&DKff]() {
        DKff.clear();
        return false;
    };
    if (!geometry.valid || theta.size() < 2) return fail();
    const auto n_pt =
        static_cast<Eigen::Index>(shared_distance_neg_per_pt.size());
    const auto n_length_scales = lengthScale.size();
    if (n_length_scales <= 0 || theta.size() < 1 + n_length_scales)
        return fail();
    const bool scalar_length = n_length_scales == 1;
    if (!scalar_length && n_length_scales != n_pt) return fail();
    if (geometry.d1.size() != static_cast<std::size_t>(n_pt)) return fail();

    const Eigen::Index rows = shared_kernel.rows();
    const Eigen::Index cols = shared_kernel.cols();
    for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
        const auto idx = static_cast<std::size_t>(pt);
        if (shared_distance_neg_per_pt[idx].rows() != rows ||
            shared_distance_neg_per_pt[idx].cols() != cols ||
            geometry.d1[idx].rows() != rows ||
            geometry.d1[idx].cols() != cols) {
            return fail();
        }
    }
    if (!valid_gradient_parameter_selection(parameter_indices, 1 + n_pt))
        return fail();
    const std::size_t n_blocks = parameter_indices != nullptr
                                     ? parameter_indices->size()
                                     : static_cast<std::size_t>(1 + n_pt);
    if (!resize_geometry_gradient_blocks(DKff, n_blocks, rows, cols)) {
        return fail();
    }

    // Accumulate the per-pairtype per-dim gradient with inv_l_pt^2 weighting,
    // matching derivatives.D1[n=0]_actual from calculateDerivativesSameDim
    // at the live lengthscale. Note: geometry.d1[pt] = -derivatives_pt.D1[pt]
    // at unit lengthscale (negated by buildCrossBlockGeometry /
    // DerivativesOnly). So accumulating inv_l_pt^2 * geometry.d1[pt] gives
    // -derivatives.D1[0]_actual.
    FieldMatrixd d1_accum_neg = FieldMatrixd::Zero(rows, cols);
    if (!accumulate_per_pt(geometry.d1, d1_accum_neg, theta, scalar_length,
                           n_pt)) {
        return fail();
    }

    // DKff[0] = Kdf at theta = ginput4 output
    //         = -0.5 * K * derivatives.D1[0]_actual
    // With evaluateValueInDerivativeField's -= sign convention:
    //   derivatives_pt.D1[pt]_unit = -sum_{p of pt} deriv_ij_p_unit
    //   geometry.d1[pt] = -derivatives_pt.D1[pt]_unit = +sum_{p of pt}
    //   deriv_ij_p_unit derivatives.D1[0]_actual = sum_pt inv_l_pt^2 *
    //   geometry.d1[pt]
    //                            = d1_accum_neg  (positive sum despite name).

    // For each pairtype, dKdf/dlog(length_pt) follows the direct formula
    //   DK_pt = K * (-D1_pt_actual + 0.5 * D1[0]_actual * dist_pt_actual)
    // with:
    //   D1_pt_actual    = -inv_l_pt^2 * geometry.d1[pt]
    //   D1[0]_actual    = +d1_accum_neg
    //   dist_pt_actual  = -inv_l_pt^2 * shared_distance_neg_per_pt[pt]
    // => DK_pt = K * inv_l_pt^2 * (geometry.d1[pt]
    //                              - 0.5 * d1_accum_neg *
    //                              shared_distance_neg[pt])
    for (std::size_t out = 0; out < n_blocks; ++out) {
        const Eigen::Index parameter = parameter_indices != nullptr
                                           ? (*parameter_indices)[out]
                                           : static_cast<Eigen::Index>(out);
        if (parameter == 0) {
            DKff[out] =
                (-0.5 * shared_kernel.array() * d1_accum_neg.array()).matrix();
            continue;
        }
        const Eigen::Index pt = parameter - 1;
        const double inv_length_sq =
            std::exp(-2.0 * (scalar_length ? theta(1) : theta(1 + pt)));
        const auto& d1_pt = geometry.d1[static_cast<std::size_t>(pt)];
        const auto& dn_pt =
            shared_distance_neg_per_pt[static_cast<std::size_t>(pt)];
        DKff[out] =
            (shared_kernel.array() * inv_length_sq *
             (d1_pt.array() - 0.5 * d1_accum_neg.array() * dn_pt.array()))
                .matrix();
    }
    return true;
}

bool SexpatCF::calculateGradOfCovMatrixWithDerivatives2FromGeometry(
    const CrossBlockGeometry& geometry, const FieldMatrixd& shared_kernel,
    const std::vector<FieldMatrixd>& shared_distance_neg_per_pt,
    const Eigen::VectorXd& theta, std::vector<FieldMatrixd>& DKff,
    const std::vector<Eigen::Index>* parameter_indices) const
{
    const auto fail = [&DKff]() {
        DKff.clear();
        return false;
    };
    if (!geometry.valid || theta.size() < 2) return fail();
    const auto n_pt =
        static_cast<Eigen::Index>(shared_distance_neg_per_pt.size());
    const auto n_length_scales = lengthScale.size();
    if (n_length_scales <= 0 || theta.size() < 1 + n_length_scales)
        return fail();
    const bool scalar_length = n_length_scales == 1;
    if (!scalar_length && n_length_scales != n_pt) return fail();
    if (geometry.d1.size() != static_cast<std::size_t>(n_pt) ||
        geometry.d2.size() != static_cast<std::size_t>(n_pt) ||
        geometry.d12.size() != static_cast<std::size_t>(n_pt)) {
        return fail();
    }

    const Eigen::Index rows = shared_kernel.rows();
    const Eigen::Index cols = shared_kernel.cols();
    for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
        const auto idx = static_cast<std::size_t>(pt);
        if (shared_distance_neg_per_pt[idx].rows() != rows ||
            shared_distance_neg_per_pt[idx].cols() != cols ||
            geometry.d1[idx].rows() != rows ||
            geometry.d1[idx].cols() != cols ||
            geometry.d2[idx].rows() != rows ||
            geometry.d2[idx].cols() != cols ||
            geometry.d12[idx].rows() != rows ||
            geometry.d12[idx].cols() != cols) {
            return fail();
        }
    }
    if (!valid_gradient_parameter_selection(parameter_indices, 1 + n_pt))
        return fail();
    const std::size_t n_blocks = parameter_indices != nullptr
                                     ? parameter_indices->size()
                                     : static_cast<std::size_t>(1 + n_pt);
    if (!resize_geometry_gradient_blocks(DKff, n_blocks, rows, cols)) {
        return fail();
    }

    // Per-dim accumulates at actual lengthscale (negated, matching the
    // d1_accum_neg / d2_accum_neg / d12_accum_neg pattern).
    FieldMatrixd d1_neg = FieldMatrixd::Zero(rows, cols);
    FieldMatrixd d2_neg = FieldMatrixd::Zero(rows, cols);
    FieldMatrixd d12_neg = FieldMatrixd::Zero(rows, cols);
    if (!accumulate_per_pt(geometry.d1, d1_neg, theta, scalar_length, n_pt) ||
        !accumulate_per_pt(geometry.d2, d2_neg, theta, scalar_length, n_pt) ||
        !accumulate_per_pt(geometry.d12, d12_neg, theta, scalar_length, n_pt)) {
        return fail();
    }

    // DKff[0] = block value at theta (matches ginput2 / ginput3 output).
    //   ginput2/3: DK = magn * exp * (-0.5 * D12[n]_actual
    //                                  + 0.25 * D1[n]_actual * D2[n]_actual)
    // With evaluateValueInDerivativeField's += convention, per-dim
    // accumulators are POSITIVE: D[n]_actual = +d{1,2,12}_neg (the names
    // are historical, the values are positive sums).
    //   => DK[0] = K * (-0.5 * d12_neg + 0.25 * d1_neg * d2_neg)

    // For each pairtype, dK/dlog(length_pt). Following calculateGradOfCov-
    // MatrixWithDerivatives2: DK_pt = magn * exp * (-D12_pt_actual
    //                                                - 0.25 * D1[n]_actual *
    //                                                D2[n]_actual *
    //                                                dist_pt_actual
    //                                                + 0.5 * (D1[n]_actual *
    //                                                D2_pt_actual
    //                                                       + D2[n]_actual *
    //                                                       D1_pt_actual
    //                                                       + dist_pt_actual *
    //                                                       D12[n]_actual))
    for (std::size_t out = 0; out < n_blocks; ++out) {
        const Eigen::Index parameter = parameter_indices != nullptr
                                           ? (*parameter_indices)[out]
                                           : static_cast<Eigen::Index>(out);
        if (parameter == 0) {
            DKff[out] =
                (shared_kernel.array() *
                 (-0.5 * d12_neg.array() +
                  0.25 * d1_neg.array() * d2_neg.array()))
                    .matrix();
            continue;
        }
        const Eigen::Index pt = parameter - 1;
        const double inv_length_sq =
            std::exp(-2.0 * (scalar_length ? theta(1) : theta(1 + pt)));
        const auto& d1_pt = geometry.d1[static_cast<std::size_t>(pt)];
        const auto& d2_pt = geometry.d2[static_cast<std::size_t>(pt)];
        const auto& d12_pt = geometry.d12[static_cast<std::size_t>(pt)];
        const auto& dn_pt =
            shared_distance_neg_per_pt[static_cast<std::size_t>(pt)];
        // Substituting:
        //   D12_pt_actual  = -inv_l_pt^2 * geometry.d12[pt]
        //   D1[n]_actual   = -d1_neg
        //   D2[n]_actual   = -d2_neg
        //   D12[n]_actual  = -d12_neg
        //   D1_pt_actual   = -inv_l_pt^2 * geometry.d1[pt]
        //   D2_pt_actual   = -inv_l_pt^2 * geometry.d2[pt]
        //   dist_pt_actual = -inv_l_pt^2 * dn_pt
        //
        // DK_pt = K * (inv_l_pt^2 * d12_pt
        //              - 0.25 * (-d1_neg) * (-d2_neg) * (-inv_l_pt^2 * dn_pt)
        //              + 0.5 * ((-d1_neg) * (-inv_l_pt^2 * d2_pt)
        //                     + (-d2_neg) * (-inv_l_pt^2 * d1_pt)
        //                     + (-inv_l_pt^2 * dn_pt) * (-d12_neg)))
        //       = K * (inv_l_pt^2 * d12_pt
        //              + 0.25 * inv_l_pt^2 * d1_neg * d2_neg * dn_pt
        //              + 0.5 * inv_l_pt^2 * (d1_neg * d2_pt + d2_neg * d1_pt
        //                                    + dn_pt * d12_neg))
        //       = K * inv_l_pt^2 * (d12_pt
        //                            + 0.25 * d1_neg * d2_neg * dn_pt
        //                            - 0.5 * (d1_neg * d2_pt + d2_neg * d1_pt
        //                                     + dn_pt * d12_neg))
        DKff[out] =
            (shared_kernel.array() * inv_length_sq *
             (d12_pt.array() +
              0.25 * d1_neg.array() * d2_neg.array() * dn_pt.array() -
              0.5 * (d1_neg.array() * d2_pt.array() +
                     d2_neg.array() * d1_pt.array() +
                     dn_pt.array() * d12_neg.array())))
                .matrix();
    }
    return true;
}

bool SexpatCF::applyCrossBlockGeometryToVector(
    const CrossBlockGeometry& geometry, const Eigen::VectorXd& theta,
    const Eigen::VectorXd& weights, bool transpose_field,
    Eigen::VectorXd& out) const
{
    out.resize(0);
    if (!geometry.valid || geometry.distance.empty() || theta.size() < 2) {
        return false;
    }

    const auto n_pairtypes =
        static_cast<Eigen::Index>(geometry.distance.size());
    const auto n_length_scales = lengthScale.size();
    if (n_length_scales <= 0 || theta.size() < 1 + n_length_scales) {
        return false;
    }
    const bool scalar_length = n_length_scales == 1;
    if (!scalar_length && n_length_scales != n_pairtypes) {
        return false;
    }

    const Eigen::Index rows = geometry.distance[0].rows();
    const Eigen::Index cols = geometry.distance[0].cols();
    if (rows <= 0 || cols <= 0) return false;

    const Eigen::Index expected_weights = transpose_field ? cols : rows;
    const Eigen::Index expected_out = transpose_field ? rows : cols;
    if (weights.size() != expected_weights) return false;

    const bool need_d1 =
        geometry.derivative_options == OptionsForGradCalculation::D1 ||
        geometry.derivative_options ==
            (OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
             OptionsForGradCalculation::D12);
    const bool need_d2 =
        geometry.derivative_options ==
        (OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
         OptionsForGradCalculation::D12);
    if (!need_d1 && geometry.derivative_options != 0) return false;
    if (need_d1 && geometry.d1.empty()) return false;
    if (need_d2 && (geometry.d2.empty() || geometry.d12.empty())) return false;

    std::vector<double> inv_length_sq(static_cast<std::size_t>(n_pairtypes),
                                      0.0);
    for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        inv_length_sq[static_cast<std::size_t>(pt)] =
            std::exp(-2.0 * log_length);
    }

    out.resize(expected_out);
    out.setZero();
    const double magn_sigma = std::exp(theta(0));

    auto add_entry = [&](Eigen::Index row, Eigen::Index col, double value) {
        if (transpose_field) {
            out(row) += value * weights(col);
        } else {
            out(col) += value * weights(row);
        }
    };

    for (Eigen::Index row = 0; row < rows; ++row) {
        for (Eigen::Index col = 0; col < cols; ++col) {
            double q = 0.0;
            double d1 = 0.0;
            double d2 = 0.0;
            double d12 = 0.0;
            for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
                const double coeff =
                    inv_length_sq[static_cast<std::size_t>(pt)];
                const auto& dist =
                    geometry.distance[static_cast<std::size_t>(pt)];
                q += coeff * dist(row, col);
                if (need_d1) {
                    d1 += coeff *
                          geometry.d1[static_cast<std::size_t>(pt)](row, col);
                }
                if (need_d2) {
                    d2 += coeff *
                          geometry.d2[static_cast<std::size_t>(pt)](row, col);
                    d12 += coeff *
                           geometry.d12[static_cast<std::size_t>(pt)](row, col);
                }
            }

            double value = magn_sigma * std::exp(-0.5 * q);
            switch (geometry.derivative_options) {
                case 0:
                    break;
                case OptionsForGradCalculation::D1:
                    value *= -0.5 * d1;
                    break;
                case OptionsForGradCalculation::D1 |
                    OptionsForGradCalculation::D2 |
                    OptionsForGradCalculation::D12:
                    value *= (-0.5 * d12 + 0.25 * d1 * d2);
                    break;
                default:
                    return false;
            }
            add_entry(row, col, value);
        }
    }
    return true;
}

void SexpatCF::calculateGradOfCovMatrix(const Coord& x1, Coord& x2,
                                        std::vector<FieldMatrixd>& DKff)
{
    io::ErrorManager err;
    FieldMatrixd dist;
    std::vector<FieldMatrixd> dist_pt;
    FieldMatrixd K, DK_l;
    std::vector<Index_t> i1;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    // Evaluate: DKff{1} = d Kff / d magnSigma2
    //           DKff{2} = d Kff / d lengthScale
    // NOTE! Here we have already taken into account that the parameters
    // are transformed through log() and thus dK/dlog(p) = p * dK/dp
    // evaluate the gradient for training covariance
    if (x1.cols() != x2.cols()) {
        err << "gpcf_sexp -> _ghyper: The number of columns in x and x2 has to "
               "be the same.\n";
    }

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    // K = magnSigma2 * exp(-0.5 * dist²). Same untruncated k as ginput.
    K = (magnSigma2 * (-0.5 * dist.array()).exp()).matrix();
    DKff.push_back(K);

    if (lengthScale.size() == 1) {
        // Isotropic case. K = magnSigma2 * exp(-0.5 * r^2 / l^2) and the
        // packed parameter is log(l), so
        //   dK/dlog(l) = K * (r^2 / l^2) = +K .* dist2
        // (dist already stores the lengthscale-scaled squared distance).
        // A 60-digit evaluation of the marginal-likelihood gradient on
        // the petmad tile fixture pins the positive sign: the negated
        // block makes the reported gradient the exact negative of the
        // finite difference of the energy this class itself computes.
        DK_l = (K.array() * dist.array()).matrix();
        DKff.push_back(std::move(DK_l));
    } else {
        dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

        // Per-pairtype: dK/dlog(l_pt) = +K .* (r_pt^2 / l_pt^2). Unlike
        // dist_at_cached_sq above (positive squared distances),
        // dist_at_vec returns the NEGATED per-pairtype squared
        // distances, so the leading minus restores the positive
        // derivative (untruncated K, exp form); the MATLAB reference
        // values pin the positive sign.
        //
        // K already holds magnSigma2 * exp(-0.5 * dist^2). Reuse it rather
        // than writing the exp again: (-magnSigma2 * e) * d and (-(magnSigma2
        // * e)) * d are the same value under IEEE-754, since negation is
        // exact. The previous form bound the exp to `auto`, which keeps it an
        // unevaluated Eigen expression, so the transcendental was recomputed
        // over the whole matrix once per pairtype.
        for (Index_t m = 0; m < conf_info.n_pt; ++m) {
            DK_l = (-K.array() * dist_pt[m].array()).matrix();
            DKff.push_back(std::move(DK_l));
        }
    }
}

void SexpatCF::calculateGradOfCovMatrixWithDerivatives(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
    std::vector<FieldMatrixd>& DKff)
{
    // thread_local scratch, as in the two-dimension sibling above.
    thread_local std::vector<FieldMatrixd> Cdm;
    thread_local aux::Gradient grad_calculator;
    thread_local std::vector<FieldMatrixd> dist_pt;
    thread_local std::vector<FieldMatrixd> DK_pt;
    thread_local Derivatives<std::vector<FieldMatrixd>> derivatives;
    thread_local Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    thread_local FieldMatrixd DK;
    // derivatives.* are reserve+push_back'd per dimension, so they must start
    // empty. derivatives_pt.* are sized and zeroed in full by
    // resizeDerivativeFields, so clearing them here only throws away storage
    // that the next call reallocates.
    derivatives.D1.clear();
    derivatives.D2.clear();
    derivatives.D12.clear();
    uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D1_pt;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    // ginput4 evaluates exp(-0.5 * d^2) over exactly these distances; take
    // its factor rather than repeating the transcendental, which also makes
    // the dist_at_cached_sq that only fed it unnecessary here.
    ExpDistArray expdist;
    ginput4(x1, x2, dims, Cdm, &expdist);

    for (Index_t n = 0; n < Cdm.size(); ++n)
        DKff.push_back(std::move(Cdm[n]));

    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // Pre-allocate for thread-safe parallel access
    const auto n_dims = static_cast<Index_t>(dims.size());
    const auto n_pt = conf_info.n_pt;
    DK_pt.resize(n_dims * n_pt);

    // OpenMP carve-out for the local-oracle path. Activated only when
    // sexpat_local_oracle_active is true (set by the SVGD oracle's
    // RAII guard in fitSVGDFromScratch); the SCG / MAP distributed
    // path leaves the flag false and runs serially, so
    // ScaLAPACK threading cannot contend with this region. Project-
    // level use_openmp also activates the pragma for the eigen / stdpar
    // builds where MPI is not in play.
#if defined(USE_OPENMP) || defined(GPR_OPENMP_LOCAL_ORACLE)
#pragma omp parallel for collapse(2) \
    schedule(static) if (sexpat_local_oracle_active)
#endif
    for (Index_t n = 0; n < n_dims; ++n) {
        for (Index_t pt = 0; pt < n_pt; ++pt) {
            DK_pt[n * n_pt + pt] =
                (magnSigma2 * expdist *
                 (-derivatives_pt.D1[pt].array() +
                  0.5 * derivatives.D1[n].array() * dist_pt[pt].array()))
                    .matrix();
        }
    }

    for (Index_t pt = 0; pt < n_pt; ++pt) {
        DKff.push_back(DK_pt[pt]);
    }
}

void SexpatCF::calculateGradOfCovMatrixWithDerivatives2(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims1, FieldMatrixIdx& dims2,
    std::vector<FieldMatrixd>& DKff)
{
    // thread_local assembly scratch, the same treatment ginput2/3/4 already
    // give their temporaries. These are vectors of Eigen matrices rebuilt on
    // every call; as plain locals each call reallocated every block, which is
    // where perf attributes ~11% of this path to memmove and memset. Each is
    // cleared or fully overwritten below, so reuse is value-identical.
    thread_local std::vector<FieldMatrixd> Cdm;
    thread_local aux::Gradient grad_calculator;
    thread_local std::vector<FieldMatrixd> dist_pt;
    thread_local std::vector<FieldMatrixd> DK_pt;
    thread_local Derivatives<std::vector<FieldMatrixd>> derivatives;
    thread_local Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    thread_local std::vector<FieldMatrixd> DKdd;
    thread_local FieldMatrixd DK;
    // derivatives.* are reserve+push_back'd per dimension, so they must start
    // empty. derivatives_pt.* are sized and zeroed in full by
    // resizeDerivativeFields, so clearing them here only throws away storage
    // that the next call reallocates.
    derivatives.D1.clear();
    derivatives.D2.clear();
    derivatives.D12.clear();
    uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D1_pt |
        OptionsForGradCalculation::D2_pt | OptionsForGradCalculation::D12_pt;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    // The per-pairtype loop below assigns DK once per derivative dimension and
    // pushes a single block afterwards, so with more than one dimension every
    // block but the last is computed and dropped. Every call site passes a
    // 1x1 dims (GaussianProcessRegression.inl, StudentTProcessRegression.cpp),
    // which is the only shape the body is correct for. Refuse anything else
    // rather than return a silently truncated result.
    if (dims1.size() != 1 || dims2.size() != 1) {
        throw std::invalid_argument(
            "SexpatCF::calculateGradOfCovMatrixWithDerivatives2 handles one "
            "derivative dimension per side; dims1 and dims2 must be 1x1");
    }

    // Compute the derivative fields first. ginput3 needs D1/D2/D12 over these
    // same inputs and this call already asks for them plus the _pt fields, so
    // handing them over means the pair is built once instead of twice. The
    // direction argument that appears to distinguish the two requests is
    // never read (Gradient.cpp), so the shared fields are the same values.
    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    grad_calculator.calculateDerivativesDiffDim(
        x1, x2, conf_info, lengthScale, dims1, dims2, calc_options,
        Directions::x, derivatives, derivatives_pt);

    // ginput2/ginput3 already evaluate exp(-0.5 * d^2) over exactly these
    // distances; take theirs instead of recomputing the transcendental, which
    // also makes the dist_at_cached_sq that only fed it unnecessary here.
    ExpDistArray expdist;
    if (dims1(0, 0) == dims2(0, 0))
        ginput2(x1, x2, dims1, DKdd, &expdist);
    else
        ginput3(x1, x2, dims1, dims2, DKdd, &expdist, &derivatives);

    DKff.push_back(std::move(DKdd[0]));

    for (Index_t pt = 0; pt < conf_info.n_pt; ++pt) {
        for (Eigen::Index n = 0; n < dims1.size(); ++n) {
            DK = (magnSigma2 * expdist *
                  (-derivatives_pt.D12[pt].array() -
                   0.25 * derivatives.D1[n].array() *
                       derivatives.D2[n].array() * dist_pt[pt].array() +
                   0.5 * (derivatives.D1[n].array() *
                              derivatives_pt.D2[pt].array() +
                          derivatives.D2[n].array() *
                              derivatives_pt.D1[pt].array() +
                          dist_pt[pt].array() * derivatives.D12[n].array())))
                     .matrix();
        }
        DKff.push_back(std::move(DK));
    }
}

void SexpatCF::calculateDirectionalCovarianceMatrix(
    const Coord& x1, Coord& x2, const Eigen::VectorXd& direction,
    FieldMatrixd& first, FieldMatrixd& second)
{
    first.resize(0, 0);
    second.resize(0, 0);
    if (lengthScale.size() == 0) return;

    FieldMatrixd K = evaluate_kernel_matrix(*this, x1, x2);
    std::vector<FieldMatrixd> dist_pt;
    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    const auto dirs = unpack_direction(*this, direction);
    FieldMatrixd k1, k2;
    compute_kernel_prefactors(K, dist_pt, dirs.length_dir, dirs.sigma_dir, k1,
                              k2);

    first = (K.array() * k1.array()).matrix();
    second = (K.array() * k2.array()).matrix();
}

void SexpatCF::calculateDirectionalCovarianceMatrixWithDerivatives(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
    const Eigen::VectorXd& direction, FieldMatrixd& first, FieldMatrixd& second)
{
    first.resize(0, 0);
    second.resize(0, 0);
    if (lengthScale.size() == 0) return;

    if (x2.size() == 0) x2 = x1;

    aux::Gradient grad_calculator;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    const uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D1_pt;

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    std::vector<FieldMatrixd> dist_pt;
    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);
    FieldMatrixd K = evaluate_kernel_matrix(*this, x1, x2);

    const auto dirs = unpack_direction(*this, direction);
    FieldMatrixd k1, k2;
    compute_kernel_prefactors(K, dist_pt, dirs.length_dir, dirs.sigma_dir, k1,
                              k2);

    FieldMatrixd d1_first;
    FieldMatrixd d1_second;
    accumulate_directional_pt_fields(derivatives_pt.D1, dirs.length_dir, 2.0,
                                     -4.0, d1_first, d1_second);

    const auto& D1 = derivatives.D1[0];
    first = (-0.5 * K.array() * (k1.array() * D1.array() + d1_first.array()))
                .matrix();
    second = (-0.5 * K.array() *
              (k2.array() * D1.array() + 2.0 * k1.array() * d1_first.array() +
               d1_second.array()))
                 .matrix();
}

void SexpatCF::calculateDirectionalCovarianceMatrixWithDerivatives2(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims1, FieldMatrixIdx& dims2,
    const Eigen::VectorXd& direction, FieldMatrixd& first, FieldMatrixd& second)
{
    first.resize(0, 0);
    second.resize(0, 0);
    if (lengthScale.size() == 0) return;

    if (x2.size() == 0) x2 = x1;

    aux::Gradient grad_calculator;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    const uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D1_pt |
        OptionsForGradCalculation::D2_pt | OptionsForGradCalculation::D12_pt;

    if (dims1(0, 0) == dims2(0, 0)) {
        grad_calculator.calculateDerivativesSameDim(
            x1, x2, conf_info, lengthScale, dims1, calc_options, derivatives,
            derivatives_pt);
    } else {
        grad_calculator.calculateDerivativesDiffDim(
            x1, x2, conf_info, lengthScale, dims1, dims2, calc_options,
            Directions::x, derivatives, derivatives_pt);
    }

    std::vector<FieldMatrixd> dist_pt;
    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);
    FieldMatrixd K = evaluate_kernel_matrix(*this, x1, x2);

    const auto dirs = unpack_direction(*this, direction);
    FieldMatrixd k1, k2;
    compute_kernel_prefactors(K, dist_pt, dirs.length_dir, dirs.sigma_dir, k1,
                              k2);

    FieldMatrixd d1_first, d1_second, d2_first, d2_second, d12_first,
        d12_second;
    accumulate_directional_pt_fields(derivatives_pt.D1, dirs.length_dir, 2.0,
                                     -4.0, d1_first, d1_second);
    accumulate_directional_pt_fields(derivatives_pt.D2, dirs.length_dir, 2.0,
                                     -4.0, d2_first, d2_second);
    accumulate_directional_pt_fields(derivatives_pt.D12, dirs.length_dir, 2.0,
                                     -4.0, d12_first, d12_second);

    const auto& D1 = derivatives.D1[0];
    const auto& D2 = derivatives.D2[0];
    const auto& D12 = derivatives.D12[0];

    const FieldMatrixd base =
        (-0.5 * D12.array() + 0.25 * D1.array() * D2.array()).matrix();
    const FieldMatrixd base_first =
        (-0.5 * d12_first.array() +
         0.25 * (d1_first.array() * D2.array() + D1.array() * d2_first.array()))
            .matrix();
    const FieldMatrixd base_second =
        (-0.5 * d12_second.array() +
         0.25 * (d1_second.array() * D2.array() +
                 2.0 * d1_first.array() * d2_first.array() +
                 D1.array() * d2_second.array()))
            .matrix();

    first =
        (K.array() * (k1.array() * base.array() + base_first.array())).matrix();
    second = (K.array() *
              (k2.array() * base.array() +
               2.0 * k1.array() * base_first.array() + base_second.array()))
                 .matrix();
}

double SexpatCF::calculateDirectionalLogPriorCurvature(
    const Eigen::VectorXd& direction) const
{
    if (direction.size() == 0) return 0.0;

    const auto dirs = unpack_direction(*this, direction);

    if (!usesClassicJointEnergyForcePrior(model_profile_)) {
        if (use_hierarchical_prior_) {
            const Eigen::Index expected = 1 + lengthScale.size();
            if (hierarchical_mu_log_.size() != expected ||
                !(hierarchical_s2_log_ > 0.0)) {
                return 0.0;
            }
            double squared_direction = dirs.sigma_dir * dirs.sigma_dir;
            for (Eigen::Index i = 0; i < lengthScale.size(); ++i) {
                const double d = expanded_length_direction(dirs.length_dir, i);
                squared_direction += d * d;
            }
            return -squared_direction / hierarchical_s2_log_;
        }
        if (use_pc_lengthscale_prior_ &&
            pc_lambda_.size() == lengthScale.size()) {
            double curvature = 0.0;
            for (Eigen::Index i = 0; i < lengthScale.size(); ++i) {
                const double rho = *(lengthScale.data() + i);
                const double lambda = pc_lambda_(i);
                const double d = expanded_length_direction(dirs.length_dir, i);
                if (rho > 0.0 && lambda > 0.0) {
                    curvature -= lambda * d * d / rho;
                }
            }
            return curvature;
        }
        return 0.0;
    }

    double curvature = 0.0;

    PriorGaussian prior_gaussian;
    PriorSqrtt prior_sqrtt;
    prior_gaussian.setParameters(prior_parameters_gaussian);
    prior_sqrtt.setParameters(prior_parameters_sqrtt);

    if (magnSigma2 > 0.0 && prior_sqrtt.getNu() > 0.0 &&
        prior_sqrtt.getS2() > 0.0) {
        Dual2 sigma = direction_dual(magnSigma2, dirs.sigma_dir);
        Dual2 sqrt_sigma = sqrt_dual(sigma);
        const double nu = prior_sqrtt.getNu();
        const double mu = prior_sqrtt.getMu();
        const double s2 = prior_sqrtt.getS2();

        Dual2 centered = sqrt_sigma - constant_dual(mu);
        Dual2 log_prior =
            constant_dual(std::lgamma(0.5 * (nu + 1)) - std::lgamma(0.5 * nu) -
                          0.5 * std::log(nu * M_PI * s2)) -
            0.5 * (nu + 1) *
                log_dual(constant_dual(1.0) +
                         centered * centered / constant_dual(nu * s2)) -
            log_dual(2.0 * sqrt_sigma) + log_dual(sigma);
        curvature += log_prior.second;
    }

    const double gauss_s2 = prior_gaussian.getS2();
    const double gauss_mu = prior_gaussian.getMu();
    if (gauss_s2 > 0.0) {
        for (Eigen::Index i = 0; i < lengthScale.size(); ++i) {
            const double dir = expanded_length_direction(dirs.length_dir, i);
            const double value = *(lengthScale.data() + i);
            Dual2 ell = direction_dual(value, dir);
            Dual2 centered = ell - constant_dual(gauss_mu);
            Dual2 log_prior =
                constant_dual(-0.5 *
                              (std::log(2.0 * M_PI) + std::log(gauss_s2))) -
                0.5 * centered * centered / constant_dual(gauss_s2) +
                log_dual(ell);
            curvature += log_prior.second;
        }
    }

    return curvature;
}

void SexpatCF::ginput2(const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
                       std::vector<FieldMatrixd>& DKff,
                       ExpDistArray* out_expdist)
{
    if (compose_operators_ && usesManifoldChart()) {
        if (x2.size() == 0) x2 = x1;
        const auto op = assembledOperator();
        DKff.clear();
        DKff.reserve(static_cast<std::size_t>(dims.size()));
        for (Eigen::Index n = 0; n < dims.size(); ++n) {
            const Eigen::Index channel = dims(n) - 1;
            noteManifoldGeometryRows(x1.rows(), x2.rows());
            DKff.push_back(op->covarianceBlock(x1, x2, channel, channel));
        }
        return;
    }
    // thread_local assembly scratch: reuses the gradient-block temporaries
    // across the many ginput calls per outer (per SCG NLML eval and per
    // inner-loop predict). The Derivatives vectors are cleared at entry so
    // calculateDerivatives* push_backs reuse vector capacity; the
    // FieldMatrixd temporaries are fully overwritten before use. Value-
    // identical (pure allocation reuse). thread_local keeps scratch private
    // per thread under the OpenMP serial-oracle region.
    thread_local aux::Gradient grad_calculator;
    thread_local FieldMatrixd dist;
    thread_local Derivatives<std::vector<FieldMatrixd>> derivatives;
    thread_local Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    thread_local FieldMatrixd DK;
    // derivatives.* are reserve+push_back'd per dimension, so they must start
    // empty. derivatives_pt.* are sized and zeroed in full by
    // resizeDerivativeFields, so clearing them here only throws away storage
    // that the next call reallocates.
    derivatives.D1.clear();
    derivatives.D2.clear();
    derivatives.D12.clear();
    uint8_t calc_options = OptionsForGradCalculation::D1 |
                           OptionsForGradCalculation::D2 |
                           OptionsForGradCalculation::D12;

    DKff.clear();

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // dist already stores squared distances here. thread_local exp buffer
    // reused across calls (RowMajor matches dist's storage).
    thread_local Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic,
                              Eigen::RowMajor>
        expdist;
    expdist = (-0.5 * dist.array()).exp();
    // Hand the factor to a caller that needs the same exp over the same
    // distances, so it is evaluated once per call rather than twice.
    if (out_expdist != nullptr) *out_expdist = expdist;

    for (Eigen::Index n = 0; n < dims.size(); ++n) {
        DK = (magnSigma2 * expdist *
              (-0.5 * derivatives.D12[n].array() +
               0.25 * derivatives.D1[n].array() * derivatives.D2[n].array()))
                 .matrix();
        if (compose_operators_ && usesGeodesicHeatKernel()) {
            const Eigen::Index channel = dims(n) - 1;
            DK += GeodesicHeat(geodesic_heat_kernel_)
                      .covarianceBlock(x1, x2, channel, channel);
        }
        DKff.push_back(std::move(DK));
    }
}

void SexpatCF::ginput3(const Coord& x1, Coord& x2, FieldMatrixIdx& dims1,
                       FieldMatrixIdx& dims2, std::vector<FieldMatrixd>& DKff,
                       ExpDistArray* out_expdist,
                       const SharedDerivatives* precomputed)
{
    if (compose_operators_ && usesManifoldChart()) {
        if (x2.size() == 0) x2 = x1;
        const auto op = assembledOperator();
        DKff.clear();
        DKff.reserve(static_cast<std::size_t>(dims1.size() * dims2.size()));
        for (Eigen::Index i = 0; i < dims1.size(); ++i) {
            for (Eigen::Index j = 0; j < dims2.size(); ++j) {
                noteManifoldGeometryRows(x1.rows(), x2.rows());
                DKff.push_back(
                    op->covarianceBlock(x1, x2, dims1(i) - 1, dims2(j) - 1));
            }
        }
        return;
    }
    // thread_local assembly scratch: see ginput2 above for the value-
    // identity argument. Cleared at entry so vector capacity is reused.
    thread_local aux::Gradient grad_calculator;
    thread_local FieldMatrixd dist;
    thread_local Derivatives<std::vector<FieldMatrixd>> derivatives;
    thread_local Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    thread_local FieldMatrixd DK;
    // derivatives.* are reserve+push_back'd per dimension, so they must start
    // empty. derivatives_pt.* are sized and zeroed in full by
    // resizeDerivativeFields, so clearing them here only throws away storage
    // that the next call reallocates.
    derivatives.D1.clear();
    derivatives.D2.clear();
    derivatives.D12.clear();
    uint8_t calc_options = OptionsForGradCalculation::D1 |
                           OptionsForGradCalculation::D2 |
                           OptionsForGradCalculation::D12;

    DKff.clear();

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    // The caller may already hold these: it asks for D1|D2|D12 plus the _pt
    // fields over the same inputs, and Gradient.cpp never reads the direction
    // argument that appears to distinguish the two requests, so the D1/D2/D12
    // it gets back are the same values this call would produce.
    const SharedDerivatives* active = precomputed;
    if (active == nullptr) {
        grad_calculator.calculateDerivativesDiffDim(
            x1, x2, conf_info, lengthScale, dims1, dims2, calc_options,
            Directions::y, derivatives, derivatives_pt);
        active = &derivatives;
    }

    // dist already stores squared distances here. thread_local exp buffer
    // reused across calls instead of a fresh per-call eval() temporary;
    // RowMajor matches dist's storage so the assignment is a plain copy.
    thread_local Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic,
                              Eigen::RowMajor>
        expdist;
    expdist = (-0.5 * dist.array()).exp();
    // Hand the factor to a caller that needs the same exp over the same
    // distances, so it is evaluated once per call rather than twice.
    if (out_expdist != nullptr) *out_expdist = expdist;

    Index_t n = 0;
    for (Eigen::Index i = 0; i < dims1.size(); ++i) {
        for (Eigen::Index j = 0; j < dims2.size(); ++j) {
            DK = (magnSigma2 * expdist *
                  (-0.5 * active->D12[n].array() +
                   0.25 * active->D1[n].array() * active->D2[n].array()))
                     .matrix();
            if (compose_operators_ && usesGeodesicHeatKernel()) {
                DK += GeodesicHeat(geodesic_heat_kernel_)
                          .covarianceBlock(x1, x2, dims1(i) - 1, dims2(j) - 1);
            }
            DKff.push_back(std::move(DK));
            ++n;
        }
    }
}

void SexpatCF::ginput4(const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
                       std::vector<FieldMatrixd>& DKff,
                       ExpDistArray* out_expdist)
{
    if (compose_operators_ && usesManifoldChart()) {
        if (x2.size() == 0) x2 = x1;
        const auto op = assembledOperator();
        DKff.clear();
        DKff.reserve(static_cast<std::size_t>(dims.size()));
        for (Eigen::Index n = 0; n < dims.size(); ++n) {
            noteManifoldGeometryRows(x1.rows(), x2.rows());
            DKff.push_back(op->covarianceBlock(x1, x2, dims(n) - 1, -1));
        }
        return;
    }
    // thread_local assembly scratch: see ginput2 above for the value-
    // identity argument. Cleared at entry so vector capacity is reused.
    thread_local aux::Gradient grad_calculator;
    thread_local FieldMatrixd dist;
    thread_local Derivatives<std::vector<FieldMatrixd>> derivatives;
    thread_local Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    thread_local FieldMatrixd DK;
    // derivatives.* are reserve+push_back'd per dimension, so they must start
    // empty. derivatives_pt.* are sized and zeroed in full by
    // resizeDerivativeFields, so clearing them here only throws away storage
    // that the next call reallocates.
    derivatives.D1.clear();
    derivatives.D2.clear();
    derivatives.D12.clear();
    uint8_t calc_options = OptionsForGradCalculation::D1;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // Pre-compute the common exponential factor. thread_local buffer reused
    // across calls (RowMajor matches dist's storage).
    thread_local Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic,
                              Eigen::RowMajor>
        exp_factor;
    // Materialise the bare exp first so a caller can take it instead of
    // evaluating the same transcendental again. `-0.5 * magnSigma2` is a
    // scalar product folded before the elementwise multiply either way, so
    // scaling from the materialised factor gives the same values.
    thread_local Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic,
                              Eigen::RowMajor>
        expdist;
    expdist = (-0.5 * dist.array()).exp();
    if (out_expdist != nullptr) *out_expdist = expdist;
    exp_factor = -0.5 * magnSigma2 * expdist;

    for (Eigen::Index n = 0; n < dims.size(); ++n) {
        DK = (exp_factor * derivatives.D1[n].array()).matrix();
        if (compose_operators_ && usesGeodesicHeatKernel()) {
            DK += GeodesicHeat(geodesic_heat_kernel_)
                      .covarianceBlock(x1, x2, dims(n) - 1, -1);
        }
        DKff.push_back(std::move(DK));
    }
}

namespace {
// Neumaier (Kahan-Babuska) compensated summation: deterministic
// twice-working-precision accumulation in PURE double -- portable and
// reproducible, unlike x87 long double (80-bit only on x86, and prone to
// double-rounding, exactly the FP-nondeterminism class that bit the SIMD
// path). Carries a running correction so a catastrophically-cancelling sum
// (here mu = sum_i k_i*scalar_i with max|alpha|~1e5 cancelling to an O(1)
// result, ~6 digits) keeps the low-order bits a 1-ULP kernel perturbation
// would otherwise flip into a different NEB trajectory. Ref: Neumaier 1974;
// Ogita-Rump-Oishi 2005 (error-free transformations). See
// project_kernel_conditioning_diagnosis.
struct CompSum {
    double sum = 0.0;
    double corr = 0.0;
    inline void add(double x)
    {
#ifdef GPR_PLAIN_PREDICT_SUM
        // A/B: plain double accumulation. Viable once the bounded nugget keeps
        // max|alpha| ~1e4 (~4-digit cancellation, ~12 digits retained).
        sum += x;
#else
        const double t = sum + x;
        corr += (std::fabs(sum) >= std::fabs(x)) ? ((sum - t) + x)
                                                 : ((x - t) + sum);
        sum = t;
#endif
    }
    inline double value() const
    {
        return sum + corr;
    }
};
}  // namespace

void SexpatCF::predictMeanAlphaK(
    const Coord& x_train, const Coord& x_test,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
    Eigen::Ref<Eigen::VectorXd> mu_E_out,
    Eigen::Ref<
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        mu_G_out)
{
    PreparedAlphaK prepared;
    if (!prepareAlphaK(x_train, alpha_E, alpha_G_flat, prepared)) return;
    predictMeanAlphaKPrepared(prepared, x_test, mu_E_out, mu_G_out);
}

bool SexpatCF::prepareAlphaK(
    const Coord& x_train, const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
    PreparedAlphaK& prepared) const
{
    prepared = PreparedAlphaK{};
    const Eigen::Index num_train = x_train.rows();
    if (num_train == 0 || alpha_G_flat.size() % num_train != 0) return false;
    const Eigen::Index dof = alpha_G_flat.size() / num_train - 1;
    if (dof <= 0 || x_train.cols() < dof) return false;
    if (alpha_E.size() < num_train ||
        alpha_G_flat.size() < num_train * (dof + 1))
        return false;

    const Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.type.cols());
    const Eigen::Index N_fro =
        static_cast<Eigen::Index>(conf_info.atoms_froz_active.type.cols());

    // Enumerate pairs (moving-moving + moving-frozen) and their pairtype +
    // atomic indices. Layout matches Distance::cacheInverseDistances:
    // triangular j<i over moving-moving, then moving x frozen.
    std::vector<AlphaKPairInfo> pairs;
    pairs.reserve(
        static_cast<size_t>((N_mov * (N_mov - 1)) / 2 + N_mov * N_fro));

    const bool scalar_length = lengthScale.size() == 1;
    auto inv_l2_for_pairtype = [&](Index_t pt) {
        const double l =
            scalar_length ? lengthScale(0, 0) : *(lengthScale.data() + pt);
        return 1.0 / (l * l);
    };
    auto active_pairtype = [&](Index_t pt) {
        // Index_t is unsigned: `pt < 0` is dead and EMPTY (-1) arrives
        // as UINT32_MAX, which the equality catches.
        if (pt == static_cast<Index_t>(EMPTY)) return false;
        if (!scalar_length && pt >= lengthScale.size()) return false;
        if (conf_info.n_pt > 0 && pt >= conf_info.n_pt) return false;
        return true;
    };

    if (N_mov > 1) {
        for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
            for (Eigen::Index i = j + 1; i < N_mov; ++i) {
                const Index_t pt =
                    conf_info.pairtype(conf_info.atoms_mov.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!active_pairtype(pt)) continue;
                pairs.push_back(
                    AlphaKPairInfo{i, j, false, inv_l2_for_pairtype(pt)});
            }
        }
    }
    if (N_fro > 0) {
        for (Eigen::Index j = 0; j < N_mov; ++j) {
            for (Eigen::Index i = 0; i < N_fro; ++i) {
                const Index_t pt =
                    conf_info.pairtype(conf_info.atoms_froz_active.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!active_pairtype(pt)) continue;
                pairs.push_back(
                    AlphaKPairInfo{j, i, true, inv_l2_for_pairtype(pt)});
            }
        }
    }

    const Eigen::Index n_pairs = static_cast<Eigen::Index>(pairs.size());
    if (n_pairs == 0) return false;

    // Storage layout: row-major-of-packed-3D, mirrors aux::Distance.
    const double* const x_train_data = x_train.data();
    const Eigen::Index x_train_cols = x_train.cols();
    const double* const froz_data =
        conf_info.atoms_froz_active.positions.data();
    const geometry::PairBox box(conf_info.cell);

    // Per-test-point work. For each (m, i, p) we update:
    //   k_i_m, scalar_i_m, A_p[m]
    // then per d_test_atomic = (atom, xyz) we collect mu_G[m, d].
    //
    // alpha_G_flat layout: alpha_G_flat[d_global * num_train + i] where
    // d_global is the 1-based atomic-coord index per SexpAt convention:
    //   d_global = atom_a * 3 + xyz + 1  (atom_a in 0..N_mov-1; xyz in 0..2)
    // d_global == 0 is reserved for alpha_E (handled separately).
    auto alpha_G_at = [&](Eigen::Index atom_a, int xyz,
                          Eigen::Index i) -> double {
        const Eigen::Index d_global = atom_a * 3 + xyz + 1;
        const Eigen::Index idx = d_global * num_train + i;
        if (idx < 0 || idx >= alpha_G_flat.size()) return 0.0;
        return alpha_G_flat(idx);
    };

    // Per-pair x_train side scratch, stored train-point major:
    //   inv_r_train[i * n_pairs + p] = 1 / ||x_train[i, a] - x_train[i, b]
    //                                        (or frozen)||
    //   c_p_train[i * n_pairs + p] = Sum over 6 slots of alpha_G_at(...) * du
    //
    // The prediction hot loop walks p innermost for a fixed train point i, so
    // point-major keeps that walk contiguous. This fill is the transposed
    // access, run once per model refresh against once per predicted point.
    prepared.inv_r_train.assign(static_cast<size_t>(n_pairs * num_train), 0.0);
    prepared.c_p_train.assign(static_cast<size_t>(n_pairs * num_train), 0.0);
    double* const invr_base = prepared.inv_r_train.data();
    double* const cp_base = prepared.c_p_train.data();

    for (Eigen::Index p = 0; p < n_pairs; ++p) {
        const AlphaKPairInfo& pinfo = pairs[static_cast<size_t>(p)];
        const Eigen::Index off_a = 3 * pinfo.atom_a;
        const Eigen::Index off_b = 3 * pinfo.atom_b;

        for (Eigen::Index i = 0; i < num_train; ++i) {
            const size_t slot = static_cast<size_t>(i * n_pairs + p);
            const double* pa = x_train_data + i * x_train_cols + off_a;
            double bx, by, bz;
            if (pinfo.is_frozen) {
                const double* pf = froz_data + 3 * pinfo.atom_b;
                bx = pf[0];
                by = pf[1];
                bz = pf[2];
            } else {
                const double* pb = x_train_data + i * x_train_cols + off_b;
                bx = pb[0];
                by = pb[1];
                bz = pb[2];
            }
            const double bpos[3] = {bx, by, bz};
            double dr[3];
            box.displacement(bpos, pa, dr);
            const double dx = dr[0];
            const double dy = dr[1];
            const double dz = dr[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double r = std::sqrt(r2);
            const double inv_r = 1.0 / r;
            invr_base[slot] = inv_r;
            const double inv_r3 = inv_r * inv_r * inv_r;
            // du/dx_a = -(x_a - x_b) * inv_r3
            const double da[3] = {-dx * inv_r3, -dy * inv_r3, -dz * inv_r3};
            // c_p_train[p][i] = Sum_{slot in 0..5} alpha_G_at * du_train[i,
            // slot]
            double c = 0.0;
            c += alpha_G_at(pinfo.atom_a, 0, i) * da[0];
            c += alpha_G_at(pinfo.atom_a, 1, i) * da[1];
            c += alpha_G_at(pinfo.atom_a, 2, i) * da[2];
            if (!pinfo.is_frozen) {
                c -= alpha_G_at(pinfo.atom_b, 0, i) * da[0];
                c -= alpha_G_at(pinfo.atom_b, 1, i) * da[1];
                c -= alpha_G_at(pinfo.atom_b, 2, i) * da[2];
            }
            cp_base[slot] = c;
        }
    }

    prepared.num_train = num_train;
    prepared.dof = dof;
    prepared.pairs = std::move(pairs);
    prepared.alpha_E.assign(alpha_E.data(), alpha_E.data() + num_train);
    prepared.valid = true;
    return true;
}

void SexpatCF::predictMeanAlphaKPrepared(
    const PreparedAlphaK& prepared, const Coord& x_test,
    Eigen::Ref<Eigen::VectorXd> mu_E_out,
    Eigen::Ref<
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        mu_G_out) const
{
    // Per-pair alpha-K predict (Schmitz/Chmiela JPCL 2022 eq.6).
    // For each test point m, accumulate:
    //   mu_E[m]     += Sum_i k_i_m * scalar_i_m
    //   mu_G[m, b]  += 2 * Sum_p touching b of (1/l_p^2) *
    //                  (dv_p/dx_m^b) * A_p_m
    if (!prepared.valid || prepared.num_train <= 0 || prepared.dof <= 0 ||
        x_test.cols() != prepared.dof ||
        static_cast<Eigen::Index>(prepared.alpha_E.size()) < prepared.num_train)
        return;

    const Eigen::Index num_train = prepared.num_train;
    const Eigen::Index num_test = x_test.rows();
    const Eigen::Index n_pairs =
        static_cast<Eigen::Index>(prepared.pairs.size());
    if (num_test == 0 || n_pairs == 0 || mu_E_out.size() < num_test ||
        mu_G_out.rows() < num_test)
        return;

    const double* const x_test_data = x_test.data();
    const Eigen::Index x_test_cols = x_test.cols();
    const double* const froz_data =
        conf_info.atoms_froz_active.positions.data();
    const geometry::PairBox box(conf_info.cell);

    // Per-test-point loop.
    std::vector<double> inv_r_test(static_cast<size_t>(n_pairs));
    // Pair differences for one train point, shared by the two pair passes:
    // the second needs scalar_i, which only the first can finish.
    std::vector<double> uv_scratch(static_cast<size_t>(n_pairs));
    // Compensated accumulators (see CompSum above): A_p and mu_E sum
    // k_i*scalar_i terms whose scalar_i carry max|alpha|~1e5 and cancel to an
    // O(1) result (~6 digits). Pure-double Neumaier summation keeps the
    // cancelled low-order bits deterministically.
    std::vector<CompSum> A_p(static_cast<size_t>(n_pairs));
    std::vector<double> dv_test(static_cast<size_t>(n_pairs) * 6);

    for (Eigen::Index m = 0; m < num_test; ++m) {
        // Per-pair v_p_m and dv_p/dx_test_m.
        for (Eigen::Index p = 0; p < n_pairs; ++p) {
            const AlphaKPairInfo& pinfo =
                prepared.pairs[static_cast<size_t>(p)];
            const Eigen::Index off_a = 3 * pinfo.atom_a;
            const Eigen::Index off_b = 3 * pinfo.atom_b;
            const double* pa = x_test_data + m * x_test_cols + off_a;
            double bx, by, bz;
            if (pinfo.is_frozen) {
                const double* pf = froz_data + 3 * pinfo.atom_b;
                bx = pf[0];
                by = pf[1];
                bz = pf[2];
            } else {
                const double* pb = x_test_data + m * x_test_cols + off_b;
                bx = pb[0];
                by = pb[1];
                bz = pb[2];
            }
            const double bpos[3] = {bx, by, bz};
            double dr[3];
            box.displacement(bpos, pa, dr);
            const double dx = dr[0];
            const double dy = dr[1];
            const double dz = dr[2];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            const double inv_r = 1.0 / r;
            inv_r_test[static_cast<size_t>(p)] = inv_r;
            const double inv_r3 = inv_r * inv_r * inv_r;
            const Eigen::Index row6 = p * 6;
            dv_test[row6 + 0] = -dx * inv_r3;
            dv_test[row6 + 1] = -dy * inv_r3;
            dv_test[row6 + 2] = -dz * inv_r3;
            if (!pinfo.is_frozen) {
                dv_test[row6 + 3] = dx * inv_r3;
                dv_test[row6 + 4] = dy * inv_r3;
                dv_test[row6 + 5] = dz * inv_r3;
            }
        }

        // Reset A_p for this test point.
        std::fill(A_p.begin(), A_p.end(), CompSum{});

        CompSum mu_E_acc;
        // Sum over training points.
        for (Eigen::Index i = 0; i < num_train; ++i) {
            // Compute dist_sq_i_m = 2 * Sum_p inv_l2_p * (u_p_i - v_p_m)^2
            // (matches dist_at_cached_sq convention) and k_i_m.
            double dist_sq = 0.0;
            // scalar_i = alpha_E[i] - 2*Sum_p inv_l2*uv*c cancels the large
            // alpha against the kernel-weighted gradient term; accumulate with
            // compensation so the cancelled low-order bits survive.
            CompSum scalar_acc;
            scalar_acc.add(prepared.alpha_E[static_cast<size_t>(i)]);
            // Row base for this train point; p is contiguous from here.
            const double* const invr_row =
                prepared.inv_r_train.data() + static_cast<size_t>(i * n_pairs);
            const double* const cp_row =
                prepared.c_p_train.data() + static_cast<size_t>(i * n_pairs);
            for (Eigen::Index p = 0; p < n_pairs; ++p) {
                const AlphaKPairInfo& pinfo =
                    prepared.pairs[static_cast<size_t>(p)];
                const double uv = invr_row[static_cast<size_t>(p)] -
                                  inv_r_test[static_cast<size_t>(p)];
                // Held for the A_p pass below, which needs the same
                // difference once scalar_i is known.
                uv_scratch[static_cast<size_t>(p)] = uv;
                dist_sq += 2.0 * pinfo.inv_l2 * uv * uv;
                scalar_acc.add(-(2.0 * pinfo.inv_l2 * uv *
                                 cp_row[static_cast<size_t>(p)]));
            }
            const double scalar_i = scalar_acc.value();
            const double k_i_m = magnSigma2 * std::exp(-0.5 * dist_sq);
            mu_E_acc.add(k_i_m * scalar_i);

            // A_p[m] += k_i_m * [scalar_i * uv + c_p_train[i][p]]
            for (Eigen::Index p = 0; p < n_pairs; ++p) {
                A_p[static_cast<size_t>(p)].add(
                    k_i_m * (scalar_i * uv_scratch[static_cast<size_t>(p)] +
                             cp_row[static_cast<size_t>(p)]));
            }
        }
        mu_E_out(m) += mu_E_acc.value();

        // Reduce per pair into mu_G_out(m, d_global) for each of the 6
        // (or 3 for moving-frozen) atomic-coord slots.
        // Note: d_global here is the 1-based atomic coord index; matches
        // the existing accumulator's pred_block = uDdim2[j] (1..D).
        // mu_G_out is sized num_test x D_global (where D_global == 3 * N_mov,
        // the max coord index uDdim2 can hit, indexed 0..D-1 by atomic
        // coord 1..D shifted down). The caller is responsible for the
        // mapping.
        const Eigen::Index n_g_cols = mu_G_out.cols();
        for (Eigen::Index p = 0; p < n_pairs; ++p) {
            const AlphaKPairInfo& pinfo =
                prepared.pairs[static_cast<size_t>(p)];
            const Eigen::Index row6 = p * 6;
            const double prefac =
                2.0 * pinfo.inv_l2 * A_p[static_cast<size_t>(p)].value();
            // atom_a slots
            for (int xyz = 0; xyz < 3; ++xyz) {
                const Eigen::Index d_global =
                    pinfo.atom_a * 3 + xyz;  // 0-based for mu_G_out columns
                if (d_global < n_g_cols) {
                    mu_G_out(m, d_global) += prefac * dv_test[row6 + xyz];
                }
            }
            if (!pinfo.is_frozen) {
                for (int xyz = 0; xyz < 3; ++xyz) {
                    const Eigen::Index d_global = pinfo.atom_b * 3 + xyz;
                    if (d_global < n_g_cols) {
                        mu_G_out(m, d_global) +=
                            prefac * dv_test[row6 + 3 + xyz];
                    }
                }
            }
        }
    }
}

void SexpatCF::trainingGradientAlphaK(
    const Coord& x_train, const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
    Eigen::Ref<Eigen::VectorXd> quad_out)
{
    const Eigen::Index num_train = x_train.rows();
    if (num_train == 0) return;

    const Eigen::Index N_mov =
        static_cast<Eigen::Index>(conf_info.atoms_mov.type.cols());
    const Eigen::Index N_fro =
        static_cast<Eigen::Index>(conf_info.atoms_froz_active.type.cols());

    struct PairInfo {
        Eigen::Index atom_a;
        Eigen::Index atom_b;
        Index_t pairtype;
        bool is_frozen;
        double inv_l2;
        Eigen::Index length_index;
    };

    std::vector<PairInfo> pairs;
    pairs.reserve(
        static_cast<size_t>((N_mov * (N_mov - 1)) / 2 + N_mov * N_fro));

    const bool scalar_length = lengthScale.size() == 1;
    const Eigen::Index n_hp = 1 + lengthScale.size();
    if (quad_out.size() < n_hp) return;

    auto inv_l2_for_pairtype = [&](Index_t pt) {
        const double l =
            scalar_length ? lengthScale(0, 0) : *(lengthScale.data() + pt);
        return 1.0 / (l * l);
    };
    auto length_index_for_pairtype = [&](Index_t pt) -> Eigen::Index {
        return scalar_length ? 0 : static_cast<Eigen::Index>(pt);
    };
    auto active_pairtype = [&](Index_t pt) {
        // Index_t is unsigned: `pt < 0` is dead and EMPTY (-1) arrives
        // as UINT32_MAX, which the equality catches.
        if (pt == static_cast<Index_t>(EMPTY)) return false;
        if (!scalar_length && pt >= lengthScale.size()) return false;
        if (conf_info.n_pt > 0 && pt >= conf_info.n_pt) return false;
        return true;
    };

    if (N_mov > 1) {
        for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
            for (Eigen::Index i = j + 1; i < N_mov; ++i) {
                const Index_t pt =
                    conf_info.pairtype(conf_info.atoms_mov.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!active_pairtype(pt)) continue;
                pairs.push_back(PairInfo{i, j, pt, false,
                                         inv_l2_for_pairtype(pt),
                                         length_index_for_pairtype(pt)});
            }
        }
    }
    if (N_fro > 0) {
        for (Eigen::Index j = 0; j < N_mov; ++j) {
            for (Eigen::Index i = 0; i < N_fro; ++i) {
                const Index_t pt =
                    conf_info.pairtype(conf_info.atoms_froz_active.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!active_pairtype(pt)) continue;
                pairs.push_back(PairInfo{j, i, pt, true,
                                         inv_l2_for_pairtype(pt),
                                         length_index_for_pairtype(pt)});
            }
        }
    }

    const Eigen::Index n_pairs = static_cast<Eigen::Index>(pairs.size());
    if (n_pairs == 0) return;

    const double* const x_train_data = x_train.data();
    const Eigen::Index x_train_cols = x_train.cols();
    const double* const froz_data =
        conf_info.atoms_froz_active.positions.data();
    const geometry::PairBox box(conf_info.cell);

    auto alpha_G_at = [&](Eigen::Index atom_a, int xyz,
                          Eigen::Index i) -> double {
        const Eigen::Index d_global = atom_a * 3 + xyz + 1;
        const Eigen::Index idx = d_global * num_train + i;
        if (idx < 0 || idx >= alpha_G_flat.size()) return 0.0;
        return alpha_G_flat(idx);
    };

    std::vector<std::vector<double>> inv_r_train(n_pairs);
    std::vector<std::vector<double>> du_train(n_pairs);
    std::vector<std::vector<double>> c_p_train(n_pairs);

    for (Eigen::Index p = 0; p < n_pairs; ++p) {
        inv_r_train[static_cast<size_t>(p)].resize(num_train);
        du_train[static_cast<size_t>(p)].assign(num_train * 6, 0.0);
        c_p_train[static_cast<size_t>(p)].resize(num_train, 0.0);
    }

    for (Eigen::Index p = 0; p < n_pairs; ++p) {
        const PairInfo& pinfo = pairs[static_cast<size_t>(p)];
        const Eigen::Index off_a = 3 * pinfo.atom_a;
        const Eigen::Index off_b = 3 * pinfo.atom_b;
        double* dup = du_train[static_cast<size_t>(p)].data();
        double* invrp = inv_r_train[static_cast<size_t>(p)].data();
        double* cp = c_p_train[static_cast<size_t>(p)].data();

        for (Eigen::Index i = 0; i < num_train; ++i) {
            const double* pa = x_train_data + i * x_train_cols + off_a;
            double bx, by, bz;
            if (pinfo.is_frozen) {
                const double* pf = froz_data + 3 * pinfo.atom_b;
                bx = pf[0];
                by = pf[1];
                bz = pf[2];
            } else {
                const double* pb = x_train_data + i * x_train_cols + off_b;
                bx = pb[0];
                by = pb[1];
                bz = pb[2];
            }
            const double bpos[3] = {bx, by, bz};
            double dr[3];
            box.displacement(bpos, pa, dr);
            const double dx = dr[0];
            const double dy = dr[1];
            const double dz = dr[2];
            const double inv_r = 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
            invrp[i] = inv_r;
            const double inv_r3 = inv_r * inv_r * inv_r;
            const double da[3] = {-dx * inv_r3, -dy * inv_r3, -dz * inv_r3};
            const Eigen::Index row6 = i * 6;
            dup[row6 + 0] = da[0];
            dup[row6 + 1] = da[1];
            dup[row6 + 2] = da[2];
            if (!pinfo.is_frozen) {
                dup[row6 + 3] = -da[0];
                dup[row6 + 4] = -da[1];
                dup[row6 + 5] = -da[2];
            }

            double c = 0.0;
            c += alpha_G_at(pinfo.atom_a, 0, i) * dup[row6 + 0];
            c += alpha_G_at(pinfo.atom_a, 1, i) * dup[row6 + 1];
            c += alpha_G_at(pinfo.atom_a, 2, i) * dup[row6 + 2];
            if (!pinfo.is_frozen) {
                c += alpha_G_at(pinfo.atom_b, 0, i) * dup[row6 + 3];
                c += alpha_G_at(pinfo.atom_b, 1, i) * dup[row6 + 4];
                c += alpha_G_at(pinfo.atom_b, 2, i) * dup[row6 + 5];
            }
            cp[i] = c;
        }
    }

    std::vector<double> inv_r_test(static_cast<size_t>(n_pairs));
    std::vector<double> A_p(static_cast<size_t>(n_pairs));
    std::vector<double> dv_test(static_cast<size_t>(n_pairs) * 6);
    std::vector<double> dA_dp(
        static_cast<size_t>(n_pairs) * static_cast<size_t>(n_hp), 0.0);
    std::vector<double> dmu_E(static_cast<size_t>(n_hp), 0.0);
    std::vector<double> dk_factor(static_cast<size_t>(n_hp), 0.0);
    std::vector<double> dscalar(static_cast<size_t>(n_hp), 0.0);

    auto dA_at = [&](Eigen::Index p, Eigen::Index h) -> double& {
        return dA_dp[static_cast<size_t>(p) * static_cast<size_t>(n_hp) +
                     static_cast<size_t>(h)];
    };

    for (Eigen::Index m = 0; m < num_train; ++m) {
        for (Eigen::Index p = 0; p < n_pairs; ++p) {
            const PairInfo& pinfo = pairs[static_cast<size_t>(p)];
            const Eigen::Index off_a = 3 * pinfo.atom_a;
            const Eigen::Index off_b = 3 * pinfo.atom_b;
            const double* pa = x_train_data + m * x_train_cols + off_a;
            double bx, by, bz;
            if (pinfo.is_frozen) {
                const double* pf = froz_data + 3 * pinfo.atom_b;
                bx = pf[0];
                by = pf[1];
                bz = pf[2];
            } else {
                const double* pb = x_train_data + m * x_train_cols + off_b;
                bx = pb[0];
                by = pb[1];
                bz = pb[2];
            }
            const double bpos[3] = {bx, by, bz};
            double dr[3];
            box.displacement(bpos, pa, dr);
            const double dx = dr[0];
            const double dy = dr[1];
            const double dz = dr[2];
            const double inv_r = 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
            inv_r_test[static_cast<size_t>(p)] = inv_r;
            const double inv_r3 = inv_r * inv_r * inv_r;
            const Eigen::Index row6 = p * 6;
            dv_test[row6 + 0] = -dx * inv_r3;
            dv_test[row6 + 1] = -dy * inv_r3;
            dv_test[row6 + 2] = -dz * inv_r3;
            if (!pinfo.is_frozen) {
                dv_test[row6 + 3] = dx * inv_r3;
                dv_test[row6 + 4] = dy * inv_r3;
                dv_test[row6 + 5] = dz * inv_r3;
            }
        }

        std::fill(A_p.begin(), A_p.end(), 0.0);
        std::fill(dA_dp.begin(), dA_dp.end(), 0.0);
        std::fill(dmu_E.begin(), dmu_E.end(), 0.0);
        double mu_E = 0.0;

        for (Eigen::Index i = 0; i < num_train; ++i) {
            std::fill(dk_factor.begin(), dk_factor.end(), 0.0);
            std::fill(dscalar.begin(), dscalar.end(), 0.0);

            double dist_sq = 0.0;
            double scalar_i = alpha_E(i);
            for (Eigen::Index p = 0; p < n_pairs; ++p) {
                const PairInfo& pinfo = pairs[static_cast<size_t>(p)];
                const double uv = inv_r_train[static_cast<size_t>(p)][i] -
                                  inv_r_test[static_cast<size_t>(p)];
                const double s_uv = pinfo.inv_l2 * uv;
                dist_sq += 2.0 * s_uv * uv;
                scalar_i -= 2.0 * s_uv * c_p_train[static_cast<size_t>(p)][i];

                const Eigen::Index h = 1 + pinfo.length_index;
                dk_factor[static_cast<size_t>(h)] += 2.0 * s_uv * uv;
                dscalar[static_cast<size_t>(h)] +=
                    4.0 * s_uv * c_p_train[static_cast<size_t>(p)][i];
            }

            const double k_i_m = magnSigma2 * std::exp(-0.5 * dist_sq);
            mu_E += k_i_m * scalar_i;
            for (Eigen::Index h = 1; h < n_hp; ++h) {
                dmu_E[static_cast<size_t>(h)] +=
                    k_i_m * (dk_factor[static_cast<size_t>(h)] * scalar_i +
                             dscalar[static_cast<size_t>(h)]);
            }

            for (Eigen::Index p = 0; p < n_pairs; ++p) {
                const double uv = inv_r_train[static_cast<size_t>(p)][i] -
                                  inv_r_test[static_cast<size_t>(p)];
                const double c = c_p_train[static_cast<size_t>(p)][i];
                const double base = scalar_i * uv + c;
                A_p[static_cast<size_t>(p)] += k_i_m * base;
                for (Eigen::Index h = 1; h < n_hp; ++h) {
                    dA_at(p, h) +=
                        k_i_m * (dk_factor[static_cast<size_t>(h)] * base +
                                 dscalar[static_cast<size_t>(h)] * uv);
                }
            }
        }

        quad_out(0) += alpha_E(m) * mu_E;
        for (Eigen::Index h = 1; h < n_hp; ++h)
            quad_out(h) += alpha_E(m) * dmu_E[static_cast<size_t>(h)];

        for (Eigen::Index p = 0; p < n_pairs; ++p) {
            const PairInfo& pinfo = pairs[static_cast<size_t>(p)];
            const Eigen::Index row6 = p * 6;
            const double prefac =
                2.0 * pinfo.inv_l2 * A_p[static_cast<size_t>(p)];

            auto accumulate_slot = [&](Eigen::Index atom, int xyz,
                                       Eigen::Index slot) {
                const double alpha_slot = alpha_G_at(atom, xyz, m);
                if (alpha_slot == 0.0) return;
                const double dv = dv_test[static_cast<size_t>(row6 + slot)];
                quad_out(0) += alpha_slot * prefac * dv;
                for (Eigen::Index h = 1; h < n_hp; ++h) {
                    double dprefac = 2.0 * pinfo.inv_l2 * dA_at(p, h);
                    if (h == 1 + pinfo.length_index)
                        dprefac +=
                            -4.0 * pinfo.inv_l2 * A_p[static_cast<size_t>(p)];
                    quad_out(h) += alpha_slot * dprefac * dv;
                }
            };

            for (int xyz = 0; xyz < 3; ++xyz)
                accumulate_slot(pinfo.atom_a, xyz, xyz);
            if (!pinfo.is_frozen) {
                for (int xyz = 0; xyz < 3; ++xyz)
                    accumulate_slot(pinfo.atom_b, xyz, 3 + xyz);
            }
        }
    }
}

void SexpatCF::cacheDistances(const Coord& x1, const Coord& x2)
{
    dist_calculator_.cacheInverseDistances(x1, x2, conf_info);
}

void SexpatCF::correlationDistances(const Coord& left, const Coord& right,
                                    const AtomsConfiguration& configuration,
                                    FieldMatrixd& distances) const
{
    if (!usesManifoldChart()) {
        aux::Distance metric;
        metric.dist_at(left, right, configuration, lengthScale, distances);
        return;
    }

    distances.resize(left.rows(), right.rows());
    distances.setConstant(std::numeric_limits<double>::infinity());
    if (left.cols() != manifoldDimensions() ||
        right.cols() != manifoldDimensions() || !left.allFinite() ||
        !right.allFinite() || lengthScale.size() != 1) {
        return;
    }
    const double scale = lengthScale(0, 0);
    if (!(scale > 0.0) || !std::isfinite(scale)) return;

    Eigen::MatrixXd right_coordinates(right.rows(), manifold_chart_->rank());
    for (Eigen::Index j = 0; j < right.rows(); ++j) {
        right_coordinates.row(j) =
            manifold_chart_->coordinates(right.row(j).transpose()).transpose();
    }
    for (Eigen::Index i = 0; i < left.rows(); ++i) {
        const Eigen::VectorXd coordinate =
            manifold_chart_->coordinates(left.row(i).transpose());
        for (Eigen::Index j = 0; j < right.rows(); ++j) {
            distances(i, j) =
                (coordinate - right_coordinates.row(j).transpose()).norm() /
                scale;
        }
    }
}

void SexpatCF::clearDistanceCache()
{
    dist_calculator_.clearCache();
}

} /* namespace gpr */
