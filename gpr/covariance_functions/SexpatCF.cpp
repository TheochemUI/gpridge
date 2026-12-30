// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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
#include "../linalg/TileParallel.h"
#include "../numerics/PortableMath.h"
#include "../prior/PriorScale.h"
#include "KernelOperator.h"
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

#include <rgsafemath_exp.h>

#include <algorithm>
#include <cfloat>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "../../backend/Macros.h"
#include "../../managers/io/ErrorManager.h"
#include "../auxiliary/Gradient.h"
#include "../prior/PriorGaussian.h"
#include "../prior/PriorLogNormal.h"
#include "../prior/PriorSqrtt.h"

namespace gpr {

namespace {

// Defined below. Evaluates certified exponentials via
// rgsafemath_exp_array (4-wide AVX2+FMA even when Eigen vectorization is off),
// producing bit-identical results across platforms, alignments, and tails.
void scaledExpOfHalfNegative(double* data, Eigen::Index size, double magnitude);
void scaledExpOfNegHalf(const FieldMatrixd& quad, double factor,
                        double magnitude, FieldMatrixd& out);
void expOfHalfNegative(
    const FieldMatrixd& dist,
    Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& out);

// A parameter derivative belongs to its primitive, independently of the
// covariance weights carried by other summands.
class PrimitiveKernelScope {
public:
    explicit PrimitiveKernelScope(bool& composition)
        : composition_(composition),
          previous_(std::exchange(composition, false))
    {
    }
    ~PrimitiveKernelScope()
    {
        composition_ = previous_;
    }
    PrimitiveKernelScope(const PrimitiveKernelScope&) = delete;
    PrimitiveKernelScope& operator=(const PrimitiveKernelScope&) = delete;

private:
    bool& composition_;
    bool previous_;
};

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
    if (direction.size() == 1) return direction(0);
    if (idx < 0 || idx >= direction.size()) return 0.0;
    return direction(idx);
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
    if (x2.size() == 0) x2 = x1;
    return Sexpat(cov_func).covarianceBlock(x1, x2, -1, -1);
}

// 0*Inf and Inf*0 become 0. A non-NaN IEEE product is returned unchanged.
inline double product_annihilating_zero(double left, double right)
{
    const double product = left * right;
    if (product == product) return product;
    if (left == 0.0 && right == right) return 0.0;
    if (right == 0.0 && left == left) return 0.0;
    return product;
}

// target += field / l^2. Finite positive 1/l^2 keeps the fused multiply.
// A non-finite scale uses log(|field|) - 2 log(l) so a zero distance stays 0
// and a subnormal distance does not collapse to Inf.
inline void accumulate_inv_length(FieldMatrixd& target, double log_length,
                                  const FieldMatrixd& field)
{
    const double inv = numerics::exp(-2.0 * log_length);
    if (std::isfinite(inv) && inv != 0.0) {
        target.noalias() += inv * field;
        return;
    }
    if (target.size() != field.size() || !(log_length == log_length)) {
        target.setConstant(std::numeric_limits<double>::quiet_NaN());
        return;
    }
    const double log_max = std::log(std::numeric_limits<double>::max());
    const double* src = field.data();
    double* dst = target.data();
    for (Eigen::Index i = 0; i < target.size(); ++i) {
        const double value = src[i];
        if (value == 0.0) continue;
        if (!(value == value)) {
            dst[i] = value;
            continue;
        }
        const double mag = value < 0.0 ? -value : value;
        const double log_scaled = std::log(mag) - 2.0 * log_length;
        double scaled;
        if (!(log_scaled < log_max))
            scaled = std::numeric_limits<double>::infinity();
        else if (log_scaled < -745.0)
            scaled = 0.0;
        else
            scaled = std::exp(log_scaled);
        dst[i] += value < 0.0 ? -scaled : scaled;
    }
}

inline bool matrix_scale_stays_finite(double scale, const FieldMatrixd& field)
{
    if (!std::isfinite(scale)) return false;
    const double* src = field.data();
    for (Eigen::Index i = 0; i < field.size(); ++i) {
        if (!std::isfinite(src[i]) || !std::isfinite(scale * src[i]))
            return false;
    }
    return true;
}

inline bool matrix_product_stays_finite(const FieldMatrixd& left,
                                        const FieldMatrixd& right)
{
    if (left.size() != right.size()) return false;
    const double* a = left.data();
    const double* b = right.data();
    for (Eigen::Index i = 0; i < left.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
            !std::isfinite(a[i] * b[i]))
            return false;
    }
    return true;
}

inline void apply_acc_d1(FieldMatrixd& out, const FieldMatrixd& d1)
{
    if (out.allFinite() && matrix_scale_stays_finite(-0.5, d1)) {
        out.array() *= -0.5 * d1.array();
        return;
    }
    if (out.size() != d1.size()) {
        out.setConstant(std::numeric_limits<double>::quiet_NaN());
        return;
    }
    double* dst = out.data();
    const double* src = d1.data();
    for (Eigen::Index i = 0; i < out.size(); ++i)
        dst[i] = product_annihilating_zero(dst[i], -0.5 * src[i]);
}

inline void apply_acc_d12(FieldMatrixd& out, const FieldMatrixd& d12,
                          const FieldMatrixd& d1, const FieldMatrixd& d2)
{
    if (out.allFinite() && matrix_scale_stays_finite(-0.5, d12) &&
        matrix_product_stays_finite(d1, d2)) {
        out.array() *= (-0.5 * d12.array() + 0.25 * d1.array() * d2.array());
        return;
    }
    if (out.size() != d12.size() || out.size() != d1.size() ||
        out.size() != d2.size()) {
        out.setConstant(std::numeric_limits<double>::quiet_NaN());
        return;
    }
    double* dst = out.data();
    const double* s12 = d12.data();
    const double* s1 = d1.data();
    const double* s2 = d2.data();
    for (Eigen::Index i = 0; i < out.size(); ++i) {
        const double cross = product_annihilating_zero(s1[i], s2[i]);
        const double factor = -0.5 * s12[i] + 0.25 * cross;
        dst[i] = product_annihilating_zero(dst[i], factor);
    }
}

inline void apply_inv_d1(FieldMatrixd& out, double log_length,
                         const FieldMatrixd& d1)
{
    const double inv = numerics::exp(-2.0 * log_length);
    if (std::isfinite(inv) && out.allFinite() &&
        matrix_scale_stays_finite(inv, d1)) {
        out.array() *= -0.5 * inv * d1.array();
        return;
    }
    FieldMatrixd scaled = FieldMatrixd::Zero(d1.rows(), d1.cols());
    accumulate_inv_length(scaled, log_length, d1);
    apply_acc_d1(out, scaled);
}

inline void apply_inv_d12(FieldMatrixd& out, double log_length,
                          const FieldMatrixd& d12, const FieldMatrixd& d1,
                          const FieldMatrixd& d2)
{
    const double inv = numerics::exp(-2.0 * log_length);
    if (std::isfinite(inv) && std::isfinite(inv * inv) && out.allFinite() &&
        matrix_scale_stays_finite(inv, d12) &&
        matrix_scale_stays_finite(inv, d1) &&
        matrix_scale_stays_finite(inv, d2)) {
        out.array() *= (-0.5 * inv * d12.array() +
                        0.25 * inv * inv * d1.array() * d2.array());
        return;
    }
    FieldMatrixd s12 = FieldMatrixd::Zero(d12.rows(), d12.cols());
    FieldMatrixd s1 = FieldMatrixd::Zero(d1.rows(), d1.cols());
    FieldMatrixd s2 = FieldMatrixd::Zero(d2.rows(), d2.cols());
    accumulate_inv_length(s12, log_length, d12);
    accumulate_inv_length(s1, log_length, d1);
    accumulate_inv_length(s2, log_length, d2);
    apply_acc_d12(out, s12, s1, s2);
}

inline void assign_exp_kernel(FieldMatrixd& out, double magnitude,
                              const FieldMatrixd& quad)
{
    if (out.rows() != quad.rows() || out.cols() != quad.cols())
        out.resize(quad.rows(), quad.cols());
    const double* src = quad.data();
    double* dst = out.data();
    for (Eigen::Index i = 0; i < quad.size(); ++i) {
        const double q = src[i];
        if (!(magnitude == magnitude) || !(q == q)) {
            dst[i] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        if (!std::isfinite(q)) {
            dst[i] = q > 0.0 ? 0.0
                             : product_annihilating_zero(
                                   magnitude,
                                   std::numeric_limits<double>::infinity());
            continue;
        }
        dst[i] = product_annihilating_zero(magnitude, numerics::exp(-0.5 * q));
    }
}

inline void assign_length_gradient(FieldMatrixd& dest,
                                   const FieldMatrixd& kernel,
                                   double log_length,
                                   const FieldMatrixd& distance)
{
    const double inv = numerics::exp(-2.0 * log_length);
    if (std::isfinite(inv) && kernel.allFinite() &&
        matrix_scale_stays_finite(inv, distance)) {
        dest = (kernel.array() * inv * distance.array()).matrix();
        return;
    }
    FieldMatrixd scaled = FieldMatrixd::Zero(distance.rows(), distance.cols());
    accumulate_inv_length(scaled, log_length, distance);
    dest = kernel;
    if (dest.size() != scaled.size()) {
        dest.setConstant(std::numeric_limits<double>::quiet_NaN());
        return;
    }
    double* dst = dest.data();
    const double* src = scaled.data();
    for (Eigen::Index i = 0; i < dest.size(); ++i)
        dst[i] = product_annihilating_zero(dst[i], src[i]);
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
    const auto& active_lengths = getLengthScaleRef();
    // CHEMGP and GPRD_ZBL: original Sexpat prior density from the published
    // C++ dimer path (gprd_zbl subrepo SexpatCF.cpp).
    if (usesClassicJointEnergyForcePrior(model_profile_)) {
        PriorGaussian prior_gaussian;
        PriorSqrtt prior_sqrtt;
        FieldMatrixd magn_sigma2(1, 1);
        magn_sigma2(0, 0) = magnSigma2;
        prior_gaussian.setParameters(prior_parameters_gaussian);
        prior_sqrtt.setParameters(prior_parameters_sqrtt);

        double lp = 0.0;
        if (use_lognormal_magn_prior_ &&
            prior_parameters_lognormal.getS2() > 0.0) {
            // Log-normal support is the positive reals. A non-positive
            // amplitude is rejected; a huge finite one stays finite.
            if (!(magnSigma2 > 0.0) || !std::isfinite(magnSigma2))
                return -std::numeric_limits<double>::infinity();
            PriorLogNormal prior_lognormal;
            prior_lognormal.setParameters(prior_parameters_lognormal);
            lp = prior_lognormal.calculateLogPrior(magn_sigma2) +
                 numerics::log(magnSigma2);
        } else {
            // nu and s2 are illegal before the amplitude is scored. A stored
            // nu of 0 must throw here even when magnSigma2 is still 0.
            requirePositiveFinitePriorParameter("sqrt-t prior", "nu",
                                                prior_sqrtt.getNu());
            requirePositiveFinitePriorParameter("sqrt-t prior", "s2",
                                                prior_sqrtt.getS2());
            requireFinitePriorParameter("sqrt-t prior", "mu",
                                        prior_sqrtt.getMu());
            if (!(magnSigma2 > 0.0) || !std::isfinite(magnSigma2))
                return -std::numeric_limits<double>::infinity();
            lp = prior_sqrtt.calculateLogPrior(magn_sigma2) +
                 numerics::log(magnSigma2);
        }
        FieldMatrixd one(1, 1);
        const bool anchors_ready =
            use_hierarchical_prior_ &&
            hierarchical_mu_log_.size() == 1 + active_lengths.size();
        for (Eigen::Index n = 0; n < active_lengths.size(); ++n) {
            const double length = *(active_lengths.data() + n);
            if (!(length > 0.0) || !std::isfinite(length))
                return -std::numeric_limits<double>::infinity();
            const double s2 = hierarchicalPriorVariance(n + 1);
            if (anchors_ready && hierarchicalAnchored(n) && s2 > 0.0) {
                // The population's log-Gaussian on this pair type.
                const double d =
                    numerics::log(length) - hierarchical_mu_log_(n + 1);
                lp -= lengthPriorWeight(n) * 0.5 *
                      (numerics::log(2.0 * M_PI) + numerics::log(s2) +
                       d * d / s2);
                continue;
            }
            one(0, 0) = length;
            lp +=
                lengthPriorWeight(n) *
                (prior_gaussian.calculateLogPrior(one) + numerics::log(length));
        }
        return lp;
    }

    // Non-hierarchical global GPs use the SCG objective priors as the
    // single regularisation source: half-Cauchy on sigma_m and
    // half-Student-t on each lengthscale, annealed by N_eff via
    // current_barrier_strength. The hierarchical branch is the per-image
    // GP path and uses this object's packed log-parameter Gaussian prior.
    if (use_hierarchical_prior_) {
        // Hierarchical-Bayes Gaussian on the packed *log-space*
        // parameters: ~theta_log = [log(magnSigma2),
        // log(active_lengths[0]), ..., log(active_lengths[K-1])] ~ N(mu_log,
        // s2_log * I)~. The density operates in log-space directly
        // (the SCG optimiser runs on these packed log-parameters), so
        // no linear-to-log Jacobian terms are added.
        const Eigen::Index expected = 1 + active_lengths.size();
        if (hierarchical_mu_log_.size() != expected) {
            return 0.0;  // shape mismatch: silently no-op the prior term
        }
        // Each packed parameter has its own variance (the shared one
        // unless the population prior set a pair type's width); a
        // parameter without a positive width carries no term.
        const double log_2_pi = numerics::log(2.0 * M_PI);
        double lp = 0.0;
        const double s2_m = hierarchicalPriorVariance(0);
        if (s2_m > 0.0) {
            if (!(magnSigma2 > 0.0) || !std::isfinite(magnSigma2))
                return -std::numeric_limits<double>::infinity();
            const double dm =
                numerics::log(magnSigma2) - hierarchical_mu_log_(0);
            lp -= 0.5 * (log_2_pi + numerics::log(s2_m)) + 0.5 * dm * dm / s2_m;
        }
        for (Eigen::Index n = 0; n < active_lengths.size(); ++n) {
            const double s2 = hierarchicalPriorVariance(n + 1);
            if (!(s2 > 0.0)) continue;
            const double length = *(active_lengths.data() + n);
            if (!(length > 0.0) || !std::isfinite(length))
                return -std::numeric_limits<double>::infinity();
            const double log_ls = numerics::log(length);
            const double dl = log_ls - hierarchical_mu_log_(n + 1);
            const double weight = lengthPriorWeight(n);
            lp -= 0.5 * weight * (log_2_pi + numerics::log(s2) + dl * dl / s2);
        }
        return lp;
    }

    // Global GP: Penalized-Complexity length-scale prior, if set. In the packed
    // log-space parameters (theta = log rho) the PC range prior transforms
    // (Jacobian drho/dtheta = rho) to
    //   log pi_theta = log(lambda) - log(rho) - lambda/rho.
    // As rho -> 0 the -lambda/rho term -> -inf, conditioning the optimiser
    // never to collapse a length scale into a near-singular kernel. magnSigma2
    // (index 0) is unpenalised.
    if (use_pc_lengthscale_prior_ &&
        pc_lambda_.size() == active_lengths.size()) {
        double lp = 0.0;
        for (Eigen::Index n = 0; n < active_lengths.size(); ++n) {
            const double rho = *(active_lengths.data() + n);
            const double lam = pc_lambda_(n);
            if (lam > 0.0 && rho > 0.0)
                lp += lengthPriorWeight(n) *
                      (numerics::log(lam) - numerics::log(rho) - lam / rho);
        }
        return lp;
    }
    // Otherwise flat; regularisation stays in the SCG barrier terms.
    // The opt-in log-normal magnitude prior is applied by the MAP
    // objective on this path, so it is not added a second time here.
    return 0.0;
}

FieldMatrixd SexpatCF::calculateLogPriorGradient()
{
    const auto& active_lengths = getLengthScaleRef();
    FieldMatrixd lpg;
    Eigen::Index num_length_scales = active_lengths.size();

    if (usesClassicJointEnergyForcePrior(model_profile_)) {
        PriorGaussian prior_gaussian;
        PriorSqrtt prior_sqrtt;
        FieldMatrixd magn_sigma2(1, 1);
        magn_sigma2(0, 0) = magnSigma2;
        prior_gaussian.setParameters(prior_parameters_gaussian);
        prior_sqrtt.setParameters(prior_parameters_sqrtt);

        lpg.resize(1, 1 + num_length_scales);
        if (use_lognormal_magn_prior_ &&
            prior_parameters_lognormal.getS2() > 0.0) {
            if (!(magnSigma2 > 0.0) || !std::isfinite(magnSigma2)) {
                lpg(0, 0) = std::numeric_limits<double>::quiet_NaN();
            } else {
                const double log_m = numerics::log(magnSigma2);
                lpg(0, 0) = -(log_m - prior_parameters_lognormal.getMu()) /
                            prior_parameters_lognormal.getS2();
            }
        } else {
            // Natural-space d(log p)/dx divides by the amplitude. Form the
            // log-coordinate derivative directly so a subnormal amplitude,
            // which the log chart still accepts, does not overflow.
            lpg(0, 0) = prior_sqrtt.logCoordinateDerivative(magnSigma2);
        }
        const FieldMatrixd length_gradient =
            prior_gaussian.calculateLogPriorGradient(active_lengths);
        const bool anchors_ready =
            use_hierarchical_prior_ &&
            hierarchical_mu_log_.size() == 1 + num_length_scales;
        for (Eigen::Index n = 0; n < num_length_scales; ++n) {
            const double length = *(active_lengths.data() + n);
            if (!(length > 0.0) || !std::isfinite(length)) {
                lpg(0, 1 + n) = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            const double s2 = hierarchicalPriorVariance(n + 1);
            if (anchors_ready && hierarchicalAnchored(n) && s2 > 0.0) {
                lpg(0, 1 + n) =
                    -lengthPriorWeight(n) *
                    (numerics::log(length) - hierarchical_mu_log_(n + 1)) / s2;
                continue;
            }
            lpg(0, 1 + n) = lengthPriorWeight(n) *
                            (*(length_gradient.data() + n) * length + 1.0);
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
        lpg.setZero();
        if (hierarchical_mu_log_.size() != expected) return lpg;
        const double s2_m = hierarchicalPriorVariance(0);
        if (s2_m > 0.0) {
            if (!(magnSigma2 > 0.0) || !std::isfinite(magnSigma2))
                lpg(0, 0) = std::numeric_limits<double>::quiet_NaN();
            else
                lpg(0, 0) =
                    -(numerics::log(magnSigma2) - hierarchical_mu_log_(0)) /
                    s2_m;
        }
        for (Eigen::Index n = 0; n < num_length_scales; ++n) {
            const double s2 = hierarchicalPriorVariance(n + 1);
            if (!(s2 > 0.0)) continue;
            const double length = *(active_lengths.data() + n);
            if (!(length > 0.0) || !std::isfinite(length)) {
                lpg(0, 1 + n) = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            const double log_ls = numerics::log(length);
            lpg(0, 1 + n) = -lengthPriorWeight(n) *
                            (log_ls - hierarchical_mu_log_(n + 1)) / s2;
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
            const double rho = *(active_lengths.data() + n);
            const double lam = pc_lambda_(n);
            if (lam > 0.0 && rho > 0.0)
                lpg(0, 1 + n) = lengthPriorWeight(n) * (-1.0 + lam / rho);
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

    // dist_field contains squared distances. The padded packet exponential
    // below is the same one as the shared kernel: an entry does not depend
    // on where it sits or on the length modulo the packet. There is no
    // separate Highway hn::Exp tail on this path.
    C.resize(dist_field.rows(), dist_field.cols());
    if (C.size() > 0) {
        std::copy_n(dist_field.data(), static_cast<std::size_t>(C.size()),
                    C.data());
    }
    scaledExpOfHalfNegative(C.data(), C.size(), magnSigma2);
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
    chart_length_scale_.resize(1, 1);
    chart_length_scale_(0, 0) = length_scale;
    clearDistanceCache();
}

void SexpatCF::clearManifoldChart()
{
    manifold_chart_.reset();
    clearDistanceCache();
}

void SexpatCF::setGeodesicHeatKernel(
    std::shared_ptr<const GeodesicHeatEnergyForceKernel> kernel)
{
    if (kernel && kernel->dimensions() != 3 * conf_info.atoms_mov.type.size())
        throw std::invalid_argument(
            "geodesic heat component has incompatible Cartesian dimensions");
    if (kernel) {
        const double weight = kernel->covarianceWeight();
        if (!std::isfinite(weight) || weight < 0.0)
            throw std::invalid_argument(
                "geodesic covariance scale must be finite and positive");
        if (weight == 0.0) kernel.reset();
    }
    geodesic_heat_kernel_ = std::move(kernel);
    clearDistanceCache();
}

void SexpatCF::setGeodesicHeatReferencePath(const Coord& reference_path,
                                            double covariance_weight)
{
    if (covariance_weight == 0.0) {
        clearGeodesicHeatKernel();
        return;
    }
    if (!std::isfinite(covariance_weight) || !(covariance_weight > 0.0))
        throw std::invalid_argument(
            "geodesic covariance scale must be finite and positive");
    setGeodesicHeatKernel(std::make_shared<const GeodesicHeatEnergyForceKernel>(
        reference_path, conf_info, lengthScale, covariance_weight));
}

FieldMatrixd SexpatCF::chartParameterBlock(
    const Coord& left, const Coord& right, Eigen::Index left_channel,
    Eigen::Index right_channel,
    ManifoldEnergyForceKernel::Derivative derivative) const
{
    if (!manifold_chart_ || chart_length_scale_.size() != 1) {
        throw std::logic_error("Sexpat manifold covariance is not configured");
    }
    auto kernel = std::make_shared<ManifoldEnergyForceKernel>(
        manifold_chart_, magnSigma2, chart_length_scale_(0, 0));
    kernel->setDerivative(derivative);
    return Pullback(std::shared_ptr<const ManifoldEnergyForceKernel>(kernel))
        .covarianceBlock(left, right, left_channel, right_channel);
}

void SexpatCF::chartDirectionalBlocks(const Coord& left, const Coord& right,
                                      Eigen::Index left_channel,
                                      Eigen::Index right_channel,
                                      const Eigen::VectorXd& direction,
                                      FieldMatrixd& first,
                                      FieldMatrixd& second) const
{
    using Derivative = ManifoldEnergyForceKernel::Derivative;
    const double magnitude_direction =
        direction.size() > 0 ? direction(0) : 0.0;
    const double length_direction = direction.size() > 1 ? direction(1) : 0.0;
    const auto value = chartParameterBlock(left, right, left_channel,
                                           right_channel, Derivative::Value);
    const auto length = chartParameterBlock(
        left, right, left_channel, right_channel, Derivative::LogLengthScale);
    first = magnitude_direction * value + length_direction * length;
    second = magnitude_direction * magnitude_direction * value +
             2.0 * magnitude_direction * length_direction * length;
    if (length_direction != 0.0)
        second.noalias() +=
            length_direction * length_direction *
            chartParameterBlock(left, right, left_channel, right_channel,
                                Derivative::LogLengthScale2);
}

void SexpatCF::noteManifoldGeometryRows(Eigen::Index left_rows,
                                        Eigen::Index right_rows) const noexcept
{
    manifold_geometry_rows_evaluated_for_testing_ +=
        static_cast<std::size_t>(left_rows + right_rows);
}

std::shared_ptr<const KernelOperator> SexpatCF::assembledOperator() const
{
    if (!usesManifoldChart() && !usesGeodesicHeatKernel()) return nullptr;
    std::shared_ptr<const KernelOperator> base;
    if (usesManifoldChart()) {
        if (chart_length_scale_.size() != 1) {
            throw std::logic_error(
                "chart covariance requires one intrinsic length scale");
        }
        base = std::make_shared<Pullback>(manifold_chart_, magnSigma2,
                                          chart_length_scale_(0, 0));
    } else {
        auto primitive = std::make_shared<SexpatCF>(*this);
        primitive->clearDistanceCache();
        base = std::make_shared<Sexpat>(
            std::shared_ptr<const SexpatCF>(std::move(primitive)));
    }
    if (!usesGeodesicHeatKernel()) return base;
    return std::make_shared<Sum>(
        std::vector<std::shared_ptr<const KernelOperator>>{
            std::move(base),
            std::make_shared<GeodesicHeat>(geodesic_heat_kernel_)});
}

bool SexpatCF::meanHessianVector(const Coord& training,
                                 const Eigen::VectorXd& weights,
                                 const Eigen::VectorXd& position,
                                 const Eigen::VectorXd& direction,
                                 Eigen::VectorXd& action) const
{
    if (const auto kernel = assembledOperator())
        return kernel->meanHessianVector(training, weights, position, direction,
                                         action);
    return Sexpat(*this).meanHessianVector(training, weights, position,
                                           direction, action);
}

FieldMatrixd SexpatCF::inverseDistanceCovarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const PrimitiveKernelScope primitive(compose_operators_);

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

Sexpat::Sexpat(const SexpatCF& primitive)
    : Sexpat(primitive, primitive.hessianPrecision())
{
}

Sexpat::Sexpat(const SexpatCF& primitive, HessianPrecision precision)
    : primitive_(&primitive), hessian_precision_(precision)
{
}

Sexpat::Sexpat(std::shared_ptr<const SexpatCF> primitive)
    : owned_primitive_(std::move(primitive)),
      primitive_(owned_primitive_.get()),
      hessian_precision_(primitive_ ? primitive_->hessianPrecision()
                                    : HessianPrecision::Double)
{
    if (primitive_ == nullptr)
        throw std::invalid_argument("Sexpat requires a covariance primitive");
}

Sexpat::Sexpat(std::shared_ptr<const SexpatCF> primitive,
               HessianPrecision precision)
    : owned_primitive_(std::move(primitive)),
      primitive_(owned_primitive_.get()),
      hessian_precision_(precision)
{
    if (primitive_ == nullptr)
        throw std::invalid_argument("Sexpat requires a covariance primitive");
}

Eigen::VectorXd Sexpat::energyDiagonal(const Eigen::MatrixXd& positions) const
{
    if (positions.cols() <= 0 || !positions.allFinite())
        throw std::invalid_argument(
            "inverse-distance covariance positions have invalid shape or "
            "values");
    if (!std::isfinite(primitive_->getMagnSigma2()))
        throw std::invalid_argument(
            "inverse-distance covariance magnitude is not finite");
    return Eigen::VectorXd::Constant(positions.rows(),
                                     primitive_->getMagnSigma2());
}

Eigen::MatrixXd Sexpat::covarianceBlock(const Eigen::MatrixXd& left_positions,
                                        const Eigen::MatrixXd& right_positions,
                                        Eigen::Index left_channel,
                                        Eigen::Index right_channel) const
{
    return primitive_->inverseDistanceCovarianceBlock(
        left_positions, right_positions, left_channel, right_channel);
}

void SexpatCF::rescaleGeodesicHeatCovariance(double factor)
{
    if (!std::isfinite(factor) || !(factor > 0.0))
        throw std::invalid_argument(
            "geodesic covariance scale must be finite and positive");
    if (!geodesic_heat_kernel_ || factor == 1.0) return;
    geodesic_heat_kernel_ =
        std::make_shared<const GeodesicHeatEnergyForceKernel>(
            geodesic_heat_kernel_->withCovarianceWeight(
                factor * geodesic_heat_kernel_->covarianceWeight()));
    clearDistanceCache();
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
    return GeodesicHeat(geodesic_heat_kernel_)
        .jointEnergyGradientCrossCovariance(left_positions, right_positions);
}

FieldMatrixd SexpatCF::manifoldJointEnergyGradientCovariance(
    const Coord& positions) const
{
    if (!manifold_chart_ || chart_length_scale_.size() != 1) {
        throw std::logic_error("Sexpat manifold covariance is not configured");
    }
    const Eigen::Index dimensions = manifold_chart_->anchor().size();
    if (positions.cols() != dimensions) {
        throw std::invalid_argument(
            "Sexpat manifold covariance geometry dimension mismatch");
    }
    noteManifoldGeometryRows(positions.rows(), 0);
    return Pullback(std::make_shared<ManifoldEnergyForceKernel>(
                        manifold_chart_, magnSigma2, chart_length_scale_(0, 0)))
        .jointEnergyGradientCovariance(positions);
}

FieldMatrixd SexpatCF::manifoldJointEnergyGradientCrossCovariance(
    const Coord& left_positions, const Coord& right_positions) const
{
    if (!manifold_chart_ || chart_length_scale_.size() != 1) {
        throw std::logic_error("Sexpat manifold covariance is not configured");
    }
    const Eigen::Index dimensions = manifold_chart_->anchor().size();
    if (left_positions.cols() != dimensions ||
        right_positions.cols() != dimensions) {
        throw std::invalid_argument(
            "Sexpat manifold covariance geometry dimension mismatch");
    }
    noteManifoldGeometryRows(left_positions.rows(), right_positions.rows());
    return Pullback(std::make_shared<ManifoldEnergyForceKernel>(
                        manifold_chart_, magnSigma2, chart_length_scale_(0, 0)))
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
    distance.setFarFieldRadius(far_field_radius_);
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
    grad_calculator.setFarFieldRadius(far_field_radius_);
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

    const bool same_dimension = dims1.rows() == dims2.rows() &&
                                dims1.cols() == dims2.cols() &&
                                (dims1.array() == dims2.array()).all();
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
    distance.setFarFieldRadius(far_field_radius_);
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
    grad_calculator.setFarFieldRadius(far_field_radius_);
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
    const bool same_dimension = dims1.rows() == dims2.rows() &&
                                dims1.cols() == dims2.cols() &&
                                (dims1.array() == dims2.array()).all();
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
        if (q.rows() != rows || q.cols() != cols) return fail();
        const double inv_length_sq = numerics::exp(-2.0 * theta(1));
        const double magnitude = numerics::exp(theta(0));
        if (std::isfinite(inv_length_sq) && std::isfinite(magnitude)) {
            scaledExpOfNegHalf(q, inv_length_sq, magnitude, out);
        } else {
            FieldMatrixd quad = FieldMatrixd::Zero(q.rows(), q.cols());
            accumulate_inv_length(quad, theta(1), q);
            assign_exp_kernel(out, magnitude, quad);
        }
        switch (geometry.derivative_options) {
            case 0:
                return true;
            case OptionsForGradCalculation::D1:
                if (geometry.d1.size() != 1 || geometry.d1[0].rows() != rows ||
                    geometry.d1[0].cols() != cols) {
                    return fail();
                }
                apply_inv_d1(out, theta(1), geometry.d1[0]);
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
                    return fail();
                }
                apply_inv_d12(out, theta(1), geometry.d12[0], geometry.d1[0],
                              geometry.d2[0]);
                return true;
        }
        return fail();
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
                                 double log_length) -> bool {
        if (fields.empty()) return true;
        if (pt >= static_cast<Eigen::Index>(fields.size())) return false;
        if (fields[static_cast<std::size_t>(pt)].rows() != rows ||
            fields[static_cast<std::size_t>(pt)].cols() != cols) {
            return false;
        }
        accumulate_inv_length(target, log_length,
                              fields[static_cast<std::size_t>(pt)]);
        return true;
    };

    for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
        if (geometry.distance[static_cast<std::size_t>(pt)].rows() != rows ||
            geometry.distance[static_cast<std::size_t>(pt)].cols() != cols) {
            return fail();
        }
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        accumulate_inv_length(q, log_length,
                              geometry.distance[static_cast<std::size_t>(pt)]);
        if (need_d1 && !add_scaled_fields(geometry.d1, d1, pt, log_length)) {
            return fail();
        }
        if (need_d2d12 &&
            (!add_scaled_fields(geometry.d2, d2, pt, log_length) ||
             !add_scaled_fields(geometry.d12, d12, pt, log_length))) {
            return fail();
        }
    }

    const double magnitude = numerics::exp(theta(0));
    if (std::isfinite(magnitude))
        scaledExpOfNegHalf(q, 1.0, magnitude, out);
    else
        assign_exp_kernel(out, magnitude, q);
    switch (geometry.derivative_options) {
        case 0:
            return true;
        case OptionsForGradCalculation::D1:
            if (geometry.d1.empty()) return fail();
            apply_acc_d1(out, d1);
            return true;
        case OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
            OptionsForGradCalculation::D12:
            if (geometry.d1.empty() || geometry.d2.empty() ||
                geometry.d12.empty()) {
                return fail();
            }
            apply_acc_d12(out, d12, d1, d2);
            return true;
    }
    return fail();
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
        if (q.rows() != rows || q.cols() != cols) return fail();
        const double inv_length_sq = numerics::exp(-2.0 * theta(1));
        const double magnitude = numerics::exp(theta(0));
        if (std::isfinite(inv_length_sq) && std::isfinite(magnitude)) {
            scaledExpOfNegHalf(q, inv_length_sq, magnitude, out);
        } else {
            FieldMatrixd quad = FieldMatrixd::Zero(q.rows(), q.cols());
            accumulate_inv_length(quad, theta(1), q);
            assign_exp_kernel(out, magnitude, quad);
        }
        switch (geometry.derivative_options) {
            case 0:
                return true;
            case OptionsForGradCalculation::D1:
                if (geometry.d1.size() != 1 || geometry.d1[0].rows() != rows ||
                    geometry.d1[0].cols() != cols) {
                    return fail();
                }
                apply_inv_d1(out, theta(1), geometry.d1[0]);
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
                    return fail();
                }
                apply_inv_d12(out, theta(1), geometry.d12[0], geometry.d1[0],
                              geometry.d2[0]);
                return true;
        }
        return fail();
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
                                 double log_length) -> bool {
        if (fields.empty()) return true;
        if (pt >= static_cast<Eigen::Index>(fields.size())) return false;
        if (fields[static_cast<std::size_t>(pt)].rows() != rows ||
            fields[static_cast<std::size_t>(pt)].cols() != cols) {
            return false;
        }
        accumulate_inv_length(target, log_length,
                              fields[static_cast<std::size_t>(pt)]);
        return true;
    };

    for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
        if (shared_distance_neg_per_pt[static_cast<std::size_t>(pt)].rows() !=
                rows ||
            shared_distance_neg_per_pt[static_cast<std::size_t>(pt)].cols() !=
                cols) {
            return fail();
        }
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        accumulate_inv_length(
            q, log_length,
            shared_distance_neg_per_pt[static_cast<std::size_t>(pt)]);
        if (need_d1 && !add_scaled_fields(geometry.d1, d1, pt, log_length)) {
            return fail();
        }
        if (need_d2d12 &&
            (!add_scaled_fields(geometry.d2, d2, pt, log_length) ||
             !add_scaled_fields(geometry.d12, d12, pt, log_length))) {
            return fail();
        }
    }

    const double magnitude = numerics::exp(theta(0));
    if (std::isfinite(magnitude))
        scaledExpOfNegHalf(q, 1.0, magnitude, out);
    else
        assign_exp_kernel(out, magnitude, q);
    switch (geometry.derivative_options) {
        case 0:
            return true;
        case OptionsForGradCalculation::D1:
            if (geometry.d1.empty()) return fail();
            apply_acc_d1(out, d1);
            return true;
        case OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
            OptionsForGradCalculation::D12:
            if (geometry.d1.empty() || geometry.d2.empty() ||
                geometry.d12.empty()) {
                return fail();
            }
            apply_acc_d12(out, d12, d1, d2);
            return true;
    }
    return fail();
}

namespace {

// data[k] = magnitude * exp(-0.5 * data[k]) for every entry using
// rgsafemath_exp_array: 4-wide AVX2+FMA vectorized even when Eigen is built
// scalar (-Dscalar_eigen=true), matching rgsafemath_exp_certified and
// bit-identical across every CPU, OS, alignment, and tail length.
void scaledExpOfHalfNegative(double* data, Eigen::Index size, double magnitude)
{
    constexpr Eigen::Index kChunk = 2048;
    if (size <= 0) return;
    const Eigen::Index chunks = (size + kChunk - 1) / kChunk;
    linalg::parallelFor(chunks, [&](long c) {
        const Eigen::Index begin = c * kChunk;
        const Eigen::Index len = std::min(kChunk, size - begin);
        double* const chunk = data + begin;
        for (Eigen::Index k = 0; k < len; ++k)
            chunk[k] *= -0.5;
        rgsafemath_exp_array(chunk, chunk, static_cast<std::size_t>(len));
        for (Eigen::Index k = 0; k < len; ++k)
            chunk[k] = product_annihilating_zero(magnitude, chunk[k]);
    });
}

void scaledExpOfNegHalf(const FieldMatrixd& quad, double factor,
                        double magnitude, FieldMatrixd& out)
{
    out.resize(quad.rows(), quad.cols());
    const Eigen::Index size = quad.size();
    if (size <= 0) return;
    const double* const src = quad.data();
    double* const dst = out.data();
    const double scale = -0.5 * factor;
    for (Eigen::Index k = 0; k < size; ++k)
        dst[k] = scale * src[k];
    rgsafemath_exp_array(dst, dst, static_cast<std::size_t>(size));
    for (Eigen::Index k = 0; k < size; ++k)
        dst[k] *= magnitude;
}

void expOfHalfNegative(
    const FieldMatrixd& dist,
    Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& out)
{
    out.resize(dist.rows(), dist.cols());
    const Eigen::Index size = dist.size();
    if (size <= 0) return;
    const double* const src = dist.data();
    double* const dst = out.data();
    for (Eigen::Index k = 0; k < size; ++k)
        dst[k] = -0.5 * src[k];
    rgsafemath_exp_array(dst, dst, static_cast<std::size_t>(size));
}

}  // namespace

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
        accumulate_inv_length(kernel_out, log_length, q_pt);
    }
    scaledExpOfHalfNegative(kernel_out.data(), kernel_out.size(),
                            numerics::exp(theta(0)));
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
    Eigen::Index n_pairtypes = static_cast<Eigen::Index>(geometry.d1.size());
    if (need_d2d12) {
        n_pairtypes =
            std::max(n_pairtypes,
                     std::max(static_cast<Eigen::Index>(geometry.d2.size()),
                              static_cast<Eigen::Index>(geometry.d12.size())));
    }
    if (!scalar_length &&
        (n_length_scales != n_pairtypes || theta.size() < 1 + n_pairtypes))
        return fail();
    auto add = [&](const std::vector<FieldMatrixd>& src, FieldMatrixd& dst,
                   Eigen::Index pt, double log_length) -> bool {
        if (src.empty()) return true;
        if (pt >= static_cast<Eigen::Index>(src.size())) return false;
        if (src[static_cast<std::size_t>(pt)].rows() != rows ||
            src[static_cast<std::size_t>(pt)].cols() != cols) {
            return false;
        }
        accumulate_inv_length(dst, log_length,
                              src[static_cast<std::size_t>(pt)]);
        return true;
    };
    for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        if (need_d1 && !add(geometry.d1, d1, pt, log_length)) {
            return fail();
        }
        if (need_d2d12 && (!add(geometry.d2, d2, pt, log_length) ||
                           !add(geometry.d12, d12, pt, log_length))) {
            return fail();
        }
    }

    switch (geometry.derivative_options) {
        case OptionsForGradCalculation::D1:
            if (geometry.d1.empty()) return fail();
            // Kdf: -0.5 * (sum_pt inv_l^2 * d1[pt]) * kernel  (the
            // -0.5*inv_l^2 factor is already inside d1 via the accumulate).
            out = shared_kernel;
            apply_acc_d1(out, d1);
            return true;
        case OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
            OptionsForGradCalculation::D12:
            if (geometry.d1.empty() || geometry.d2.empty() ||
                geometry.d12.empty()) {
                return fail();
            }
            out = shared_kernel;
            apply_acc_d12(out, d12, d1, d2);
            return true;
    }
    return fail();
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
    const std::size_t n_blocks =
        parameter_indices != nullptr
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
            FieldMatrixd dist_sq = FieldMatrixd::Zero(rows, cols);
            for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
                dist_sq.noalias() +=
                    shared_distance_neg_per_pt[static_cast<std::size_t>(pt)];
            }
            assign_length_gradient(DKff[out], K, theta(1), dist_sq);
        } else {
            const Eigen::Index pt = parameter - 1;
            assign_length_gradient(
                DKff[out], K, theta(1 + pt),
                shared_distance_neg_per_pt[static_cast<std::size_t>(pt)]);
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
    if (n_pt > 0 &&
        (theta.size() < 2 || (!scalar_length && theta.size() < 1 + n_pt)))
        return false;
    for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        accumulate_inv_length(dst, log_length,
                              src[static_cast<std::size_t>(pt)]);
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
        const double inv_length_sq = numerics::exp(-2.0 * log_length);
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
        const double inv_length_sq = numerics::exp(-2.0 * log_length);
        const double dir = expanded_length_direction(length_direction, pt);
        value.noalias() += inv_length_sq * field;
        first.noalias() += (-2.0 * dir * inv_length_sq) * field;
        second.noalias() += (4.0 * dir * dir * inv_length_sq) * field;
    }
    return true;
}

bool pair_rows_cover_moving_atoms(const Coord& left, const Coord& right,
                                  const AtomsConfiguration& configuration)
{
    // A single moving atom has no moving-moving pair. Two-dimensional charts,
    // a subset of the moving atoms, and an uncoupled atom left out of the row
    // are valid: the distance loop reads only pairs that fit in the row.
    const auto covered = [](Eigen::Index cols, Eigen::Index n_mov) {
        if (n_mov <= 1) return true;
        if (cols >= 3 * n_mov) return true;
        return cols > 0 && cols % 3 == 0;
    };
    const Eigen::Index n_mov = configuration.atoms_mov.type.size();
    return covered(left.cols(), n_mov) && covered(right.cols(), n_mov);
}

Eigen::VectorXd length_direction_for_fields(const Eigen::VectorXd& direction,
                                            Eigen::Index n_fields)
{
    // A scalar direction is broadcast by expanded_length_direction. A shorter
    // ARD direction must not be indexed past its size: pair types without a
    // length parameter contribute nothing.
    if (direction.size() <= 1 || direction.size() >= n_fields) return direction;
    Eigen::VectorXd padded = direction;
    const Eigen::Index have = padded.size();
    padded.conservativeResize(n_fields);
    for (Eigen::Index i = have; i < padded.size(); ++i)
        padded(i) = 0.0;
    return padded;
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
    if (n_pt <= 0) return fail();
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
    const Eigen::Index parameter_count = scalar_length ? 2 : 1 + n_pt;
    if (!valid_gradient_parameter_selection(parameter_indices, parameter_count))
        return fail();
    const std::size_t n_blocks =
        parameter_indices != nullptr
            ? parameter_indices->size()
            : static_cast<std::size_t>(parameter_count);
    if (!resize_geometry_gradient_blocks(DKff, n_blocks, rows, cols)) {
        return fail();
    }

    // Accumulate the per-pairtype per-dim gradient with inv_l_pt^2 weighting,
    // matching derivatives.D1[n=0]_actual from calculateDerivativesSameDim
    // at the live lengthscale. Note: geometry.d1[pt] = -derivatives_pt.D1[pt]
    // at unit lengthscale (negated by buildCrossBlockGeometry /
    // DerivativesOnly). So accumulating inv_l_pt^2 * geometry.d1[pt] gives
    // -derivatives.D1[0]_actual.
    static thread_local FieldMatrixd d1_accum_neg;
    if (d1_accum_neg.rows() != rows || d1_accum_neg.cols() != cols)
        d1_accum_neg.resize(rows, cols);
    d1_accum_neg.setZero();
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
        if (scalar_length && n_pt > 1) {
            // One shared length varies every pairtype at once.
            FieldMatrixd distance = FieldMatrixd::Zero(rows, cols);
            for (const auto& part: shared_distance_neg_per_pt)
                distance += part;
            DKff[out] = (shared_kernel.array() * d1_accum_neg.array() *
                         (1.0 - 0.5 * numerics::exp(-2.0 * theta(1)) *
                                    distance.array()))
                            .matrix();
            continue;
        }
        const Eigen::Index pt = parameter - 1;
        const double inv_length_sq =
            numerics::exp(-2.0 * (scalar_length ? theta(1) : theta(1 + pt)));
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
    if (n_pt <= 0) return fail();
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
    const Eigen::Index parameter_count = scalar_length ? 2 : 1 + n_pt;
    if (!valid_gradient_parameter_selection(parameter_indices, parameter_count))
        return fail();
    const std::size_t n_blocks =
        parameter_indices != nullptr
            ? parameter_indices->size()
            : static_cast<std::size_t>(parameter_count);
    if (!resize_geometry_gradient_blocks(DKff, n_blocks, rows, cols)) {
        return fail();
    }

    // Per-dim accumulates at actual lengthscale (negated, matching the
    // d1_accum_neg / d2_accum_neg / d12_accum_neg pattern).
    // Scratch reused across the channel-block pairs of a gradient: the
    // routine runs once per pair, tens of thousands of times per gradient.
    static thread_local FieldMatrixd d1_neg, d2_neg, d12_neg;
    for (FieldMatrixd* scratch: {&d1_neg, &d2_neg, &d12_neg}) {
        if (scratch->rows() != rows || scratch->cols() != cols)
            scratch->resize(rows, cols);
        scratch->setZero();
    }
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
            DKff[out] = (shared_kernel.array() *
                         (-0.5 * d12_neg.array() +
                          0.25 * d1_neg.array() * d2_neg.array()))
                            .matrix();
            continue;
        }
        if (scalar_length && n_pt > 1) {
            // One shared length varies every pairtype at once.
            FieldMatrixd distance = FieldMatrixd::Zero(rows, cols);
            for (const auto& part: shared_distance_neg_per_pt)
                distance += part;
            const FieldMatrixd q = numerics::exp(-2.0 * theta(1)) * distance;
            DKff[out] = (shared_kernel.array() *
                         (d12_neg.array() - d1_neg.array() * d2_neg.array() +
                          q.array() * (-0.5 * d12_neg.array() +
                                       0.25 * d1_neg.array() * d2_neg.array())))
                            .matrix();
            continue;
        }
        const Eigen::Index pt = parameter - 1;
        const double inv_length_sq =
            numerics::exp(-2.0 * (scalar_length ? theta(1) : theta(1 + pt)));
        const auto& d1_pt = geometry.d1[static_cast<std::size_t>(pt)];
        const auto& d2_pt = geometry.d2[static_cast<std::size_t>(pt)];
        const auto& d12_pt = geometry.d12[static_cast<std::size_t>(pt)];
        const auto& dn_pt =
            shared_distance_neg_per_pt[static_cast<std::size_t>(pt)];
        // Substituting:
        //   D12_pt_actual  = -inv_l_pt^2 * geometry.d12[pt]
        //   D1[n]_actual   = +d1_neg
        //   D2[n]_actual   = +d2_neg
        //   D12[n]_actual  = +d12_neg
        //   D1_pt_actual   = -inv_l_pt^2 * geometry.d1[pt]
        //   D2_pt_actual   = -inv_l_pt^2 * geometry.d2[pt]
        //   dist_pt_actual = -inv_l_pt^2 * dn_pt
        //
        // DK_pt = K * (inv_l_pt^2 * d12_pt
        //              - 0.25 * d1_neg * d2_neg * (-inv_l_pt^2 * dn_pt)
        //              + 0.5 * (d1_neg * (-inv_l_pt^2 * d2_pt)
        //                     + d2_neg * (-inv_l_pt^2 * d1_pt)
        //                     + (-inv_l_pt^2 * dn_pt) * d12_neg))
        //       = K * (inv_l_pt^2 * d12_pt
        //              + 0.25 * inv_l_pt^2 * d1_neg * d2_neg * dn_pt
        //              - 0.5 * inv_l_pt^2 * (d1_neg * d2_pt + d2_neg * d1_pt
        //                                    + dn_pt * d12_neg))
        //       = K * inv_l_pt^2 * (d12_pt
        //                            + 0.25 * d1_neg * d2_neg * dn_pt
        //                            - 0.5 * (d1_neg * d2_pt + d2_neg * d1_pt
        //                                     + dn_pt * d12_neg))
        DKff[out] = (shared_kernel.array() * inv_length_sq *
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
    if (need_d1 && geometry.d1.size() < static_cast<std::size_t>(n_pairtypes))
        return false;
    if (need_d2 &&
        (geometry.d2.size() < static_cast<std::size_t>(n_pairtypes) ||
         geometry.d12.size() < static_cast<std::size_t>(n_pairtypes)))
        return false;
    for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
        const auto idx = static_cast<std::size_t>(pt);
        const auto& dist = geometry.distance[idx];
        if (dist.rows() != rows || dist.cols() != cols) return false;
        if (need_d1 && (geometry.d1[idx].rows() != rows ||
                        geometry.d1[idx].cols() != cols))
            return false;
        if (need_d2 && (geometry.d2[idx].rows() != rows ||
                        geometry.d2[idx].cols() != cols ||
                        geometry.d12[idx].rows() != rows ||
                        geometry.d12[idx].cols() != cols))
            return false;
    }

    std::vector<double> inv_length_sq(static_cast<std::size_t>(n_pairtypes),
                                      0.0);
    for (Eigen::Index pt = 0; pt < n_pairtypes; ++pt) {
        const double log_length = scalar_length ? theta(1) : theta(1 + pt);
        inv_length_sq[static_cast<std::size_t>(pt)] =
            numerics::exp(-2.0 * log_length);
    }

    out.resize(expected_out);
    out.setZero();
    const double magn_sigma = numerics::exp(theta(0));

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

            double value = magn_sigma * numerics::exp(-0.5 * q);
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
    if (usesManifoldChart()) {
        if (x2.size() == 0) x2 = x1;
        DKff = {
            chartParameterBlock(
                x1, x2, -1, -1,
                ManifoldEnergyForceKernel::Derivative::LogMagnitudeVariance),
            chartParameterBlock(
                x1, x2, -1, -1,
                ManifoldEnergyForceKernel::Derivative::LogLengthScale)};
        return;
    }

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
    if (x1.cols() != x2.cols() ||
        x1.cols() < 3 * conf_info.atoms_mov.type.size()) {
        err << "gpcf_sexp -> _ghyper: The number of columns in x and x2 has to "
               "be the same and cover every moving coordinate.\n";
        return;
    }

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    // K = magnSigma2 * exp(-0.5 * dist²). Same untruncated k as ginput.
    scaledExpOfNegHalf(dist, 1.0, magnSigma2, K);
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
        const Index_t n_dist = static_cast<Index_t>(dist_pt.size());
        const Index_t n_grad =
            n_dist < conf_info.n_pt ? n_dist : conf_info.n_pt;
        for (Index_t m = 0; m < n_grad; ++m) {
            DK_l = (-K.array() * dist_pt[m].array()).matrix();
            DKff.push_back(std::move(DK_l));
        }
    }
}

void SexpatCF::calculateGradOfCovMatrixWithDerivatives(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
    std::vector<FieldMatrixd>& DKff)
{
    if (usesManifoldChart()) {
        if (x2.size() == 0) x2 = x1;
        DKff.clear();
        for (const auto derivative:
             {ManifoldEnergyForceKernel::Derivative::LogMagnitudeVariance,
              ManifoldEnergyForceKernel::Derivative::LogLengthScale})
            for (Eigen::Index i = 0; i < dims.size(); ++i)
                DKff.push_back(
                    chartParameterBlock(x1, x2, dims(i) - 1, -1, derivative));
        return;
    }

    const PrimitiveKernelScope primitive(compose_operators_);

    // Scratch that the parallel loop only reads or writes must be shared.
    // thread_local would give each worker an empty copy of the master's
    // distances and derivatives. Cdm and the gradient calculator stay
    // thread_local: they are filled before the team starts.
    thread_local std::vector<FieldMatrixd> Cdm;
    thread_local aux::Gradient grad_calculator;
    grad_calculator.setFarFieldRadius(far_field_radius_);
    std::vector<FieldMatrixd> dist_pt;
    std::vector<FieldMatrixd> DK_pt;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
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

    for (Index_t n = 0; n < Cdm.size(); ++n) {
        DKff.push_back(std::move(Cdm[n]));
    }

    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    // Pair-type derivative fields sum every coordinate of one
    // calculateDerivativesSameDim call. Ask for one coordinate at a time
    // so each length-scale block is that coordinate alone. One coordinate
    // is the call the training gradient makes, and it runs the same
    // product as before.
    const auto n_dims = static_cast<Index_t>(dims.size());
    const auto n_pt_all = conf_info.n_pt;
    const auto n_pt_dist = static_cast<Index_t>(dist_pt.size());
    // dist_at_vec sizes ARD blocks by lengthScale, not by n_pt. Index only
    // the blocks that exist; a scalar length is expanded to n_pt.
    const auto n_pt = n_pt_dist < n_pt_all ? n_pt_dist : n_pt_all;
    DK_pt.resize(n_dims * n_pt);
    FieldMatrixIdx one_dim(1, 1);
    for (Index_t n = 0; n < n_dims; ++n) {
        one_dim(0, 0) = dims(n);
        derivatives.D1.clear();
        grad_calculator.calculateDerivativesSameDim(
            x1, x2, conf_info, lengthScale, one_dim, calc_options, derivatives,
            derivatives_pt);
        // The SCG assembly stays on the calling thread. A team around this
        // product made the one-thread train slower than the base process.
        // The local-oracle path still uses its own gate.
#if defined(USE_OPENMP) || defined(GPR_OPENMP_LOCAL_ORACLE)
#pragma omp parallel for schedule(static) if (sexpat_local_oracle_active)
#endif
        for (Index_t pt = 0; pt < n_pt; ++pt) {
            DK_pt[n * n_pt + pt] =
                (magnSigma2 * expdist *
                 (-derivatives_pt.D1[pt].array() +
                  0.5 * derivatives.D1[0].array() * dist_pt[pt].array()))
                    .matrix();
        }
    }

    if (lengthScale.size() == 1 && n_pt == 0) {
        // calculateGradOfCovMatrix still emits the scalar length block, which
        // is zero when there are no pairs. Dropping it makes Kdf[1] out of
        // range.
        if (n_dims > 0 && !DKff.empty()) {
            const Eigen::Index rows = DKff[0].rows();
            const Eigen::Index cols = DKff[0].cols();
            for (Index_t n = 0; n < n_dims; ++n)
                DKff.push_back(FieldMatrixd::Zero(rows, cols));
        }
    } else if (lengthScale.size() == 1 && n_pt > 1) {
        for (Index_t n = 0; n < n_dims; ++n) {
            FieldMatrixd total = DK_pt[n * n_pt];
            for (Index_t pt = 1; pt < n_pt; ++pt)
                total += DK_pt[n * n_pt + pt];
            DKff.push_back(std::move(total));
        }
    } else {
        for (Index_t n = 0; n < n_dims; ++n) {
            for (Index_t pt = 0; pt < n_pt; ++pt)
                DKff.push_back(DK_pt[n * n_pt + pt]);
        }
    }
}

void SexpatCF::calculateGradOfCovMatrixWithDerivatives2(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims1, FieldMatrixIdx& dims2,
    std::vector<FieldMatrixd>& DKff)
{
    if (usesManifoldChart()) {
        if (dims1.size() != 1 || dims2.size() != 1)
            throw std::invalid_argument(
                "chart derivative dimensions must be 1x1");
        if (x2.size() == 0) x2 = x1;
        DKff.clear();
        for (const auto derivative:
             {ManifoldEnergyForceKernel::Derivative::LogMagnitudeVariance,
              ManifoldEnergyForceKernel::Derivative::LogLengthScale})
            DKff.push_back(chartParameterBlock(x1, x2, dims1(0) - 1,
                                               dims2(0) - 1, derivative));
        return;
    }

    const PrimitiveKernelScope primitive(compose_operators_);

    // thread_local assembly scratch, the same treatment ginput2/3/4 already
    // give their temporaries. These are vectors of Eigen matrices rebuilt on
    // every call; as plain locals each call reallocated every block, which is
    // where perf attributes ~11% of this path to memmove and memset. Each is
    // cleared or fully overwritten below, so reuse is value-identical.
    thread_local std::vector<FieldMatrixd> Cdm;
    thread_local aux::Gradient grad_calculator;
    grad_calculator.setFarFieldRadius(far_field_radius_);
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
    if (!pair_rows_cover_moving_atoms(x1, x2, conf_info))
        throw std::invalid_argument(
            "SexpatCF pair rows do not contain every moving coordinate");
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

    const Index_t n_pt_all = conf_info.n_pt;
    const Index_t n_pt_dist = static_cast<Index_t>(dist_pt.size());
    const Index_t n_pt = n_pt_dist < n_pt_all ? n_pt_dist : n_pt_all;
    for (Index_t pt = 0; pt < n_pt; ++pt) {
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
    if (lengthScale.size() == 1 && n_pt > 1) {
        for (std::size_t pt = 2; pt < DKff.size(); ++pt)
            DKff[1] += DKff[pt];
        DKff.resize(2);
    } else if (lengthScale.size() == 1 && n_pt == 0 && !DKff.empty()) {
        // Same layout as the scalar calculateGradOfCovMatrix block: the
        // length derivative is zero, and the slot must still be present.
        DKff.push_back(FieldMatrixd::Zero(DKff[0].rows(), DKff[0].cols()));
    }
}

void SexpatCF::calculateDirectionalCovarianceMatrix(
    const Coord& x1, Coord& x2, const Eigen::VectorXd& direction,
    FieldMatrixd& first, FieldMatrixd& second)
{
    if (usesManifoldChart()) {
        if (x2.size() == 0) x2 = x1;
        chartDirectionalBlocks(x1, x2, -1, -1, direction, first, second);
        return;
    }

    first.resize(0, 0);
    second.resize(0, 0);
    if (lengthScale.size() == 0) return;

    if (x2.size() == 0) x2 = x1;
    if (!pair_rows_cover_moving_atoms(x1, x2, conf_info))
        throw std::invalid_argument(
            "SexpatCF pair rows do not contain every moving coordinate");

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
    if (dims.size() < 1) {
        first.resize(0, 0);
        second.resize(0, 0);
        throw std::invalid_argument(
            "SexpatCF directional derivative dimensions are empty");
    }
    if (usesManifoldChart()) {
        if (x2.size() == 0) x2 = x1;
        chartDirectionalBlocks(x1, x2, dims(0) - 1, -1, direction, first,
                               second);
        return;
    }

    first.resize(0, 0);
    second.resize(0, 0);
    if (lengthScale.size() == 0) return;

    if (x2.size() == 0) x2 = x1;

    aux::Gradient grad_calculator;
    grad_calculator.setFarFieldRadius(far_field_radius_);
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    const uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D1_pt;

    if (!pair_rows_cover_moving_atoms(x1, x2, conf_info))
        throw std::invalid_argument(
            "SexpatCF pair rows do not contain every moving coordinate");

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
    const Eigen::VectorXd length_dir = length_direction_for_fields(
        dirs.length_dir, static_cast<Eigen::Index>(derivatives_pt.D1.size()));
    accumulate_directional_pt_fields(derivatives_pt.D1, length_dir, 2.0, -4.0,
                                     d1_first, d1_second);

    if (derivatives.D1.empty())
        throw std::invalid_argument(
            "SexpatCF directional derivative field is empty");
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
    if (dims1.size() < 1 || dims2.size() < 1) {
        first.resize(0, 0);
        second.resize(0, 0);
        throw std::invalid_argument(
            "SexpatCF directional derivative dimensions are empty");
    }
    if (usesManifoldChart()) {
        if (x2.size() == 0) x2 = x1;
        chartDirectionalBlocks(x1, x2, dims1(0) - 1, dims2(0) - 1, direction,
                               first, second);
        return;
    }

    first.resize(0, 0);
    second.resize(0, 0);
    if (lengthScale.size() == 0) return;

    if (x2.size() == 0) x2 = x1;

    aux::Gradient grad_calculator;
    grad_calculator.setFarFieldRadius(far_field_radius_);
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    const uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D1_pt |
        OptionsForGradCalculation::D2_pt | OptionsForGradCalculation::D12_pt;

    if (!pair_rows_cover_moving_atoms(x1, x2, conf_info))
        throw std::invalid_argument(
            "SexpatCF pair rows do not contain every moving coordinate");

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
    Eigen::Index n_fields = static_cast<Eigen::Index>(derivatives_pt.D1.size());
    if (static_cast<Eigen::Index>(derivatives_pt.D2.size()) > n_fields)
        n_fields = static_cast<Eigen::Index>(derivatives_pt.D2.size());
    if (static_cast<Eigen::Index>(derivatives_pt.D12.size()) > n_fields)
        n_fields = static_cast<Eigen::Index>(derivatives_pt.D12.size());
    const Eigen::VectorXd length_dir =
        length_direction_for_fields(dirs.length_dir, n_fields);
    accumulate_directional_pt_fields(derivatives_pt.D1, length_dir, 2.0, -4.0,
                                     d1_first, d1_second);
    accumulate_directional_pt_fields(derivatives_pt.D2, length_dir, 2.0, -4.0,
                                     d2_first, d2_second);
    accumulate_directional_pt_fields(derivatives_pt.D12, length_dir, 2.0, -4.0,
                                     d12_first, d12_second);

    if (derivatives.D1.empty() || derivatives.D2.empty() ||
        derivatives.D12.empty())
        throw std::invalid_argument(
            "SexpatCF directional derivative field is empty");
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
    const auto& active_lengths = getLengthScaleRef();
    if (direction.size() == 0) return 0.0;

    const auto dirs = unpack_direction(*this, direction);

    if (!usesClassicJointEnergyForcePrior(model_profile_)) {
        if (use_hierarchical_prior_) {
            const Eigen::Index expected = 1 + active_lengths.size();
            if (hierarchical_mu_log_.size() != expected) return 0.0;
            double curvature = 0.0;
            const double s2_m = hierarchicalPriorVariance(0);
            if (s2_m > 0.0) curvature -= dirs.sigma_dir * dirs.sigma_dir / s2_m;
            for (Eigen::Index i = 0; i < active_lengths.size(); ++i) {
                const double s2 = hierarchicalPriorVariance(i + 1);
                if (!(s2 > 0.0)) continue;
                const double d = expanded_length_direction(dirs.length_dir, i);
                curvature -= lengthPriorWeight(i) * d * d / s2;
            }
            return curvature;
        }
        if (use_pc_lengthscale_prior_ &&
            pc_lambda_.size() == active_lengths.size()) {
            double curvature = 0.0;
            for (Eigen::Index i = 0; i < active_lengths.size(); ++i) {
                const double rho = *(active_lengths.data() + i);
                const double lambda = pc_lambda_(i);
                const double d = expanded_length_direction(dirs.length_dir, i);
                if (rho > 0.0 && lambda > 0.0) {
                    curvature -= lengthPriorWeight(i) * lambda * d * d / rho;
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

    if (use_lognormal_magn_prior_ && prior_parameters_lognormal.getS2() > 0.0 &&
        magnSigma2 > 0.0 && std::isfinite(magnSigma2)) {
        curvature -= dirs.sigma_dir * dirs.sigma_dir /
                     prior_parameters_lognormal.getS2();
    } else if (magnSigma2 > 0.0 && prior_sqrtt.getNu() > 0.0 &&
               prior_sqrtt.getS2() > 0.0) {
        // Same log-coordinate curvature as the MAP sqrt-t penalty, with the
        // opposite sign because this function differentiates log p rather
        // than -log p. The dual-number form divides by the amplitude.
        const double root = std::sqrt(magnSigma2);
        const double nu = prior_sqrtt.getNu();
        const double mu = prior_sqrtt.getMu();
        const double s2 = prior_sqrtt.getS2();
        const double scale = nu * s2;
        const double centered = root - mu;
        const double denominator = scale + centered * centered;
        const double penalty_curvature =
            0.25 * (nu + 1.0) * root *
            ((2.0 * root - mu) * scale - mu * centered * centered) /
            (denominator * denominator);
        curvature -= penalty_curvature * dirs.sigma_dir * dirs.sigma_dir;
    }

    const double gauss_s2 = prior_gaussian.getS2();
    const double gauss_mu = prior_gaussian.getMu();
    const bool anchors_ready =
        use_hierarchical_prior_ &&
        hierarchical_mu_log_.size() == 1 + active_lengths.size();
    if (gauss_s2 > 0.0 || anchors_ready) {
        for (Eigen::Index i = 0; i < active_lengths.size(); ++i) {
            const double dir = expanded_length_direction(dirs.length_dir, i);
            const double value = *(active_lengths.data() + i);
            const double s2_anchor = hierarchicalPriorVariance(i + 1);
            if (anchors_ready && hierarchicalAnchored(i) && s2_anchor > 0.0) {
                // Log-Gaussian in log space: the curvature along the
                // direction is -d^2 / s2.
                curvature -= lengthPriorWeight(i) * dir * dir / s2_anchor;
                continue;
            }
            if (!(gauss_s2 > 0.0)) continue;
            if (!(value > 0.0) || !std::isfinite(value)) {
                curvature = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            // d²/dw² of - (ell-mu)^2/(2 s2) + log(ell), ell = exp(w).
            // log(ell) as a dual number divides by ell and overflows when
            // the length is a tiny positive double.
            const double log_density_curvature =
                -value * (2.0 * value - gauss_mu) / gauss_s2;
            curvature +=
                lengthPriorWeight(i) * log_density_curvature * dir * dir;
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
    grad_calculator.setFarFieldRadius(far_field_radius_);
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

    if (x2.size() == 0) x2 = x1;
    if (!pair_rows_cover_moving_atoms(x1, x2, conf_info))
        throw std::invalid_argument(
            "SexpatCF pair rows do not contain every moving coordinate");

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // dist already stores squared distances here. thread_local exp buffer
    // reused across calls (RowMajor matches dist's storage).
    thread_local Eigen::Array<double, Eigen::Dynamic, Eigen::Dynamic,
                              Eigen::RowMajor>
        expdist;
    expOfHalfNegative(dist, expdist);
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
    grad_calculator.setFarFieldRadius(far_field_radius_);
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

    if (x2.size() == 0) x2 = x1;
    if (!pair_rows_cover_moving_atoms(x1, x2, conf_info))
        throw std::invalid_argument(
            "SexpatCF pair rows do not contain every moving coordinate");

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
    expOfHalfNegative(dist, expdist);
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
    grad_calculator.setFarFieldRadius(far_field_radius_);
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
    if (!pair_rows_cover_moving_atoms(x1, x2, conf_info))
        throw std::invalid_argument(
            "SexpatCF pair rows do not contain every moving coordinate");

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
    expOfHalfNegative(dist, expdist);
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

void SexpatCF::predictMeanAlphaK(
    const Coord& x_train, const Coord& x_test,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
    Eigen::Ref<Eigen::VectorXd> mu_E_out,
    Eigen::Ref<
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        mu_G_out)
{
    Sexpat(*this).predictMeanAlphaK(x_train, x_test, alpha_E, alpha_G_flat,
                                    mu_E_out, mu_G_out);
}

bool SexpatCF::prepareAlphaK(
    const Coord& x_train, const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
    PreparedAlphaK& prepared) const
{
    return Sexpat(*this).prepareAlphaK(x_train, alpha_E, alpha_G_flat,
                                       prepared);
}

void SexpatCF::predictMeanAlphaKPrepared(
    const PreparedAlphaK& prepared, const Coord& x_test,
    Eigen::Ref<Eigen::VectorXd> mu_E_out,
    Eigen::Ref<
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        mu_G_out) const
{
    Sexpat(*this).predictMeanAlphaKPrepared(prepared, x_test, mu_E_out,
                                            mu_G_out);
}

void SexpatCF::trainingGradientAlphaK(
    const Coord& x_train, const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
    Eigen::Ref<Eigen::VectorXd> quad_out, bool distributed,
    std::size_t* local_pair_count, const linalg::MpiContext* process_group)
{
    Sexpat(*this).trainingGradientAlphaK(x_train, alpha_E, alpha_G_flat,
                                         quad_out, distributed,
                                         local_pair_count, process_group);
}

void SexpatCF::cacheDistances(const Coord& x1, const Coord& x2)
{
    dist_calculator_.cacheInverseDistances(x1, x2, conf_info);
}

void SexpatCF::correlationDistances(const Coord& left, const Coord& right,
                                    const AtomsConfiguration& configuration,
                                    FieldMatrixd& distances) const
{
    if (usesGeodesicHeatKernel()) {
        distances =
            assembledOperator()->energyCorrelationDistances(left, right);
        return;
    }
    if (!usesManifoldChart()) {
        aux::Distance metric;
        metric.setFarFieldRadius(far_field_radius_);
        metric.dist_at(left, right, configuration, lengthScale, distances);
        return;
    }

    distances.resize(left.rows(), right.rows());
    distances.setConstant(std::numeric_limits<double>::infinity());
    if (left.cols() != manifoldDimensions() ||
        right.cols() != manifoldDimensions() || !left.allFinite() ||
        !right.allFinite() || chart_length_scale_.size() != 1) {
        return;
    }
    const double scale = chart_length_scale_(0, 0);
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
