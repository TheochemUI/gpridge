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
// Defined here as the SexpatCF gradient kernels are the dominant
// PETMAD per-call cost (vault: 0.2-1.2 s per gradient evaluation at
// n_obs ~ 430), so the carve-out's payoff lands here.
thread_local bool sexpat_local_oracle_active = false;

}  // namespace gpr

#include <cfloat>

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
    return {a.value * b.value,
            a.first * b.value + a.value * b.first,
            a.second * b.value + 2.0 * a.first * b.first +
                a.value * b.second};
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

    const Eigen::Index n_ls =
        cov_func.getLengthScaleRef().size();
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
    const std::vector<FieldMatrixd>& pt_fields, const Eigen::VectorXd& direction,
    double linear_scale, double quadratic_scale, FieldMatrixd& first,
    FieldMatrixd& second)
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

    k2 =
        (k1.array().square() + 2.0 * s2_term.array()).matrix();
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
    PriorGaussian prior_gaussian;
    PriorSqrtt prior_sqrtt;
    double sum_length_scale = 0.;
    FieldMatrixd magnSigma2_loc;
    double lp = 0.;

    prior_gaussian.setParameters(prior_parameters_gaussian);
    prior_sqrtt.setParameters(prior_parameters_sqrtt);

    // NOTE: magnSigma2 is scalar; wrapped in 1x1 Field for the prior API
    magnSigma2_loc.resize(1, 1);
    magnSigma2_loc(0, 0) = magnSigma2;

    for (Eigen::Index n = 0; n < lengthScale.size(); ++n) {
        sum_length_scale += log(*(lengthScale.data() + n));
    }

    lp += prior_sqrtt.calculateLogPrior(magnSigma2_loc) + log(magnSigma2);

    lp += prior_gaussian.calculateLogPrior(lengthScale) + sum_length_scale;

    return lp;
}

FieldMatrixd SexpatCF::calculateLogPriorGradient()
{
    FieldMatrixd lpg;
    PriorGaussian prior_gaussian;
    PriorSqrtt prior_sqrtt;
    FieldMatrixd lpgs;
    FieldMatrixd magnSigma2_loc;
    Eigen::Index num_length_scales = lengthScale.size();

    prior_gaussian.setParameters(prior_parameters_gaussian);
    prior_sqrtt.setParameters(prior_parameters_sqrtt);

    // NOTE: magnSigma2 is scalar; wrapped in 1x1 Field for the prior API
    lpg.resize(1, 1 + num_length_scales);
    magnSigma2_loc.resize(1, 1);
    magnSigma2_loc(0, 0) = magnSigma2;

    // NOTE: lpgs has exactly 1 element here because magnSigma2_loc is scalar.
    // PriorBase::calculateLogPriorGradient returns a matrix matching input
    // size.
    lpgs = prior_sqrtt.calculateLogPriorGradient(magnSigma2_loc);
    lpg(0, 0) = *(lpgs.data()) * magnSigma2 + 1.;

    // NOTE: lpgs has exactly num_length_scales elements here (one per
    // pairtype).
    lpgs = prior_gaussian.calculateLogPriorGradient(lengthScale);
    for (Eigen::Index n = 0; n < lengthScale.size(); ++n) {
        lpg(0, 1 + n) = *(lpgs.data() + n) * *(lengthScale.data() + n) + 1.;
        //    lpg(0, 2) = lpgs[num_length_scales+1];
    }

    return lpg;
}

void SexpatCF::calculateCovarianceMatrix(const Coord& x1, Coord& x2,
                                         FieldMatrixd& C)
{
    // Based on equation (2.3)
    if (x2.size() == 0) x2 = x1;

    FieldMatrixd dist_field;

    // Fused path: get squared distances directly, skip sqrt + square roundtrip
    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist_field);

    // dist_field contains squared distances; apply exp(-0.5 * d_sq)
    C.resize(dist_field.rows(), dist_field.cols());
#ifdef USE_HIGHWAY
    if (dist_field.size() >= 8) {
        gpr::hwy_kernels::se_kernel_exp_truncate_sq(
            dist_field.data(), C.data(), magnSigma2, DBL_EPSILON,
            dist_field.size());
    } else {
#endif
    C = (magnSigma2 * (-0.5 * dist_field.array()).exp()).matrix();
    C = (C.array().abs() > DBL_EPSILON).select(C, 0.0);
#ifdef USE_HIGHWAY
    }
#endif
}

void SexpatCF::calculateTrainingCovarianceMatrix(const Coord& x,
                                                 FieldMatrixd& C)
{
    C.resize(x.rows(), 1);
    if (fabs(magnSigma2) <= DBL_EPSILON)
        C.setZero();
    else
        C.setConstant(magnSigma2);
}

bool SexpatCF::buildCrossBlockGeometry(
    const Coord& x1, const Coord& x2, uint8_t derivative_options,
    const FieldMatrixIdx& dims1, const FieldMatrixIdx& dims2,
    CrossBlockGeometry& geometry) const
{
    geometry = CrossBlockGeometry{};
    geometry.derivative_options = derivative_options;

    if (conf_info.n_pt <= 0 || x1.rows() <= 0 || x2.rows() <= 0) {
        return false;
    }
    const uint8_t supported_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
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

    auto copy_pairtype_fields =
        [&](const std::vector<FieldMatrixd>& source,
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
        dims1.size() == dims2.size() &&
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

bool SexpatCF::evaluateCrossBlockGeometry(
    const CrossBlockGeometry& geometry, const Eigen::VectorXd& theta,
    FieldMatrixd& out) const
{
    out.resize(0, 0);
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
    if (scalar_length && n_pairtypes == 1) {
        const auto& q = geometry.distance[0];
        if (q.rows() != rows || q.cols() != cols) return false;
        const double inv_length_sq = std::exp(-2.0 * theta(1));
        const FieldMatrixd kernel =
            (std::exp(theta(0)) *
             (-0.5 * inv_length_sq * q.array()).exp())
                .matrix();
        switch (geometry.derivative_options) {
        case 0:
            out = (kernel.array().abs() > DBL_EPSILON).select(kernel, 0.0);
            return true;
        case OptionsForGradCalculation::D1:
            if (geometry.d1.size() != 1 || geometry.d1[0].rows() != rows ||
                geometry.d1[0].cols() != cols) {
                return false;
            }
            out = (-0.5 * inv_length_sq * kernel.array() *
                   geometry.d1[0].array())
                      .matrix();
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
            out =
                (kernel.array() *
                 (-0.5 * inv_length_sq * geometry.d12[0].array() +
                  0.25 * inv_length_sq * inv_length_sq *
                      geometry.d1[0].array() * geometry.d2[0].array()))
                    .matrix();
            return true;
        }
        return false;
    }

    FieldMatrixd q = FieldMatrixd::Zero(rows, cols);
    FieldMatrixd d1 = FieldMatrixd::Zero(rows, cols);
    FieldMatrixd d2 = FieldMatrixd::Zero(rows, cols);
    FieldMatrixd d12 = FieldMatrixd::Zero(rows, cols);

    auto add_scaled_fields =
        [&](const std::vector<FieldMatrixd>& fields, FieldMatrixd& target,
            Eigen::Index pt, double scale) -> bool {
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
        const double log_length =
            scalar_length ? theta(1) : theta(1 + pt);
        const double inv_length_sq = std::exp(-2.0 * log_length);
        q.noalias() +=
            inv_length_sq * geometry.distance[static_cast<std::size_t>(pt)];
        if (!add_scaled_fields(geometry.d1, d1, pt, inv_length_sq) ||
            !add_scaled_fields(geometry.d2, d2, pt, inv_length_sq) ||
            !add_scaled_fields(geometry.d12, d12, pt, inv_length_sq)) {
            return false;
        }
    }

    const FieldMatrixd kernel =
        (std::exp(theta(0)) * (-0.5 * q.array()).exp()).matrix();
    switch (geometry.derivative_options) {
    case 0:
        out = (kernel.array().abs() > DBL_EPSILON).select(kernel, 0.0);
        return true;
    case OptionsForGradCalculation::D1:
        if (geometry.d1.empty()) return false;
        out = (-0.5 * kernel.array() * d1.array()).matrix();
        return true;
    case OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12:
        if (geometry.d1.empty() || geometry.d2.empty() ||
            geometry.d12.empty()) {
            return false;
        }
        out = (kernel.array() *
               (-0.5 * d12.array() + 0.25 * d1.array() * d2.array()))
                  .matrix();
        return true;
    }
    return false;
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

    const Eigen::Index expected_weights =
        transpose_field ? cols : rows;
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
        const double log_length =
            scalar_length ? theta(1) : theta(1 + pt);
        inv_length_sq[static_cast<std::size_t>(pt)] = std::exp(-2.0 * log_length);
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
                    d1 += coeff * geometry.d1[static_cast<std::size_t>(pt)](
                                       row, col);
                }
                if (need_d2) {
                    d2 += coeff * geometry.d2[static_cast<std::size_t>(pt)](
                                       row, col);
                    d12 += coeff * geometry.d12[static_cast<std::size_t>(pt)](
                                        row, col);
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

void SexpatCF::truncateValue(double& value)
{
    if (fabs(value) <= DBL_EPSILON) value = 0.;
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

    // K = magnSigma2 * exp(-0.5 * dist²), truncated
    K = (magnSigma2 * (-0.5 * dist.array()).exp()).matrix();
    K = (K.array().abs() > DBL_EPSILON).select(K, 0.0);
    DKff.push_back(K);

    if (lengthScale.size() == 1) {
        // Isotropic case: DK_l = -K .* dist²
        DK_l = (-K.array() * dist.array()).matrix();
        DKff.push_back(std::move(DK_l));
    } else {
        dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

        // K already contains magnSigma2 * exp(-0.5 * dist²)
        // DK_l[m] = -magnSigma2 * exp(-0.5 * dist²) .* dist_pt[m]
        //         = -K .* dist_pt[m] (but K was truncated, use exp directly)
        auto exp_array = (-0.5 * dist.array()).exp();
        for (Index_t m = 0; m < conf_info.n_pt; ++m) {
            DK_l = (-magnSigma2 * exp_array * dist_pt[m].array()).matrix();
            DKff.push_back(std::move(DK_l));
        }
    }
}

void SexpatCF::calculateGradOfCovMatrixWithDerivatives(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
    std::vector<FieldMatrixd>& DKff)
{
    std::vector<FieldMatrixd> Cdm;
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    std::vector<FieldMatrixd> dist_pt;
    std::vector<FieldMatrixd> DK_pt;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    FieldMatrixd DK;
    uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D1_pt;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    ginput4(x1, x2, dims, Cdm);

    for (Index_t n = 0; n < Cdm.size(); ++n)
        DKff.push_back(std::move(Cdm[n]));

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);
    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // dist already stores squared distances here.
    auto expdist = (-0.5 * dist.array()).exp().eval();

    // Pre-allocate for thread-safe parallel access
    const auto n_dims = static_cast<Index_t>(dims.size());
    const auto n_pt = conf_info.n_pt;
    DK_pt.resize(n_dims * n_pt);

    // OpenMP carve-out for the local-oracle path. Activated only when
    // sexpat_local_oracle_active is true (set by the SVGD oracle's
    // RAII guard in fitSVGDFromScratch); the SCG / MAP distributed
    // path leaves the flag false and runs serially as before, so
    // ScaLAPACK threading cannot contend with this region. Project-
    // level use_openmp also activates the pragma for the eigen / stdpar
    // builds where MPI is not in play.
#if defined(USE_OPENMP) || defined(GPR_OPENMP_LOCAL_ORACLE)
#pragma omp parallel for collapse(2) schedule(static)              \
    if (sexpat_local_oracle_active)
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
    std::vector<FieldMatrixd> Cdm;
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    std::vector<FieldMatrixd> dist_pt;
    std::vector<FieldMatrixd> DK_pt;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    std::vector<FieldMatrixd> DKdd;
    FieldMatrixd DK;
    uint8_t calc_options =
        OptionsForGradCalculation::D1 | OptionsForGradCalculation::D2 |
        OptionsForGradCalculation::D12 | OptionsForGradCalculation::D1_pt |
        OptionsForGradCalculation::D2_pt | OptionsForGradCalculation::D12_pt;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    if (dims1(0, 0) == dims2(0, 0))
        ginput2(x1, x2, dims1, DKdd);
    else
        ginput3(x1, x2, dims1, dims2, DKdd);

    DKff.push_back(std::move(DKdd[0]));

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);
    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    grad_calculator.calculateDerivativesDiffDim(
        x1, x2, conf_info, lengthScale, dims1, dims2, calc_options,
        Directions::x, derivatives, derivatives_pt);

    // dist already stores squared distances here.
    auto expdist = (-0.5 * dist.array()).exp().eval();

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
    const Eigen::VectorXd& direction, FieldMatrixd& first,
    FieldMatrixd& second)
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

    FieldMatrixd K = evaluate_kernel_matrix(*this, x1, x2);
    std::vector<FieldMatrixd> dist_pt;
    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

    const auto dirs = unpack_direction(*this, direction);
    FieldMatrixd k1, k2;
    compute_kernel_prefactors(K, dist_pt, dirs.length_dir, dirs.sigma_dir, k1,
                              k2);

    FieldMatrixd d1_first;
    FieldMatrixd d1_second;
    accumulate_directional_pt_fields(derivatives_pt.D1, dirs.length_dir, 2.0,
                                     -4.0, d1_first, d1_second);

    const auto& D1 = derivatives.D1[0];
    first =
        (-0.5 * K.array() * (k1.array() * D1.array() + d1_first.array()))
            .matrix();
    second = (-0.5 * K.array() *
              (k2.array() * D1.array() + 2.0 * k1.array() * d1_first.array() +
               d1_second.array()))
                 .matrix();
}

void SexpatCF::calculateDirectionalCovarianceMatrixWithDerivatives2(
    const Coord& x1, Coord& x2, FieldMatrixIdx& dims1, FieldMatrixIdx& dims2,
    const Eigen::VectorXd& direction, FieldMatrixd& first,
    FieldMatrixd& second)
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

    FieldMatrixd K = evaluate_kernel_matrix(*this, x1, x2);
    std::vector<FieldMatrixd> dist_pt;
    dist_calculator_.dist_at_vec(x1, x2, conf_info, lengthScale, dist_pt);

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

    first = (K.array() *
             (k1.array() * base.array() + base_first.array()))
                .matrix();
    second =
        (K.array() * (k2.array() * base.array() +
                      2.0 * k1.array() * base_first.array() +
                      base_second.array()))
            .matrix();
}

double SexpatCF::calculateDirectionalLogPriorCurvature(
    const Eigen::VectorXd& direction) const
{
    if (direction.size() == 0) return 0.0;

    const auto dirs = unpack_direction(*this, direction);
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
            0.5 * (nu + 1) * log_dual(constant_dual(1.0) +
                                      centered * centered /
                                          constant_dual(nu * s2)) -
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
                constant_dual(-0.5 * (std::log(2.0 * M_PI) + std::log(gauss_s2))) -
                0.5 * centered * centered / constant_dual(gauss_s2) +
                log_dual(ell);
            curvature += log_prior.second;
        }
    }

    return curvature;
}

void SexpatCF::ginput2(const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
                       std::vector<FieldMatrixd>& DKff)
{
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    FieldMatrixd DK;
    uint8_t calc_options = OptionsForGradCalculation::D1 |
                           OptionsForGradCalculation::D2 |
                           OptionsForGradCalculation::D12;

    DKff.clear();

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // dist already stores squared distances here.
    auto expdist = (-0.5 * dist.array()).exp().eval();

    for (Eigen::Index n = 0; n < dims.size(); ++n) {
        DK = (magnSigma2 * expdist *
              (-0.5 * derivatives.D12[n].array() +
               0.25 * derivatives.D1[n].array() * derivatives.D2[n].array()))
                 .matrix();
        DKff.push_back(std::move(DK));
    }
}

void SexpatCF::ginput3(const Coord& x1, Coord& x2, FieldMatrixIdx& dims1,
                       FieldMatrixIdx& dims2, std::vector<FieldMatrixd>& DKff)
{
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;  // dummy object
    FieldMatrixd DK;
    uint8_t calc_options = OptionsForGradCalculation::D1 |
                           OptionsForGradCalculation::D2 |
                           OptionsForGradCalculation::D12;

    DKff.clear();

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesDiffDim(
        x1, x2, conf_info, lengthScale, dims1, dims2, calc_options,
        Directions::y, derivatives, derivatives_pt);

    // dist already stores squared distances here.
    auto expdist = (-0.5 * dist.array()).exp().eval();

    Index_t n = 0;
    for (Eigen::Index i = 0; i < dims1.size(); ++i) {
        for (Eigen::Index j = 0; j < dims2.size(); ++j) {
            DK =
                (magnSigma2 * expdist *
                 (-0.5 * derivatives.D12[n].array() +
                  0.25 * derivatives.D1[n].array() * derivatives.D2[n].array()))
                    .matrix();
            DKff.push_back(std::move(DK));
            ++n;
        }
    }
}

void SexpatCF::accumulateGGContractionMatVec(
    const Coord& x1, Coord& x2,
    FieldMatrixIdx& dims1, FieldMatrixIdx& dims2,
    const Eigen::Ref<const Eigen::VectorXd>& alpha_block,
    Eigen::Ref<Eigen::VectorXd> out,
    Eigen::Index n_train, Eigen::Index n_test)
{
    // Mirrors the kernel arithmetic in ginput2/ginput3 line 1019-1024 and
    // 1053-1061 (K_GG = magnSigma2 * expdist * (-0.5 * D12 + 0.25 * D1 * D2))
    // but does the alpha contraction directly on the kernel value,
    // skipping the per-(d1, d2) FieldMatrixd materialization that the
    // current accumulator pays D_train * D_test times.
    //
    // ONE batched calculateDerivativesDiffDim call over all (d1, d2) pairs
    // (instead of the D_train * D_test per-pair ginput2/ginput3 calls in
    // GaussianProcessRegression.inl:441-447) eliminates the D-fold redundant
    // D1/D2 recomputation. The 0.25 * D1 * D2 term folds across d1: psi[i, j]
    // = Sum_{d1} alpha[i + d1_idx * n_train] * D1[(d1, d2=0)][i, j] (D1 at
    // (d1, *) is the same for any *, so use the first d2 column from the
    // batched output). The -0.5 * D12 term still iterates (d1, d2) but the
    // per-(d1, d2) D12 matrix is consumed in place into out without an
    // explicit Eigen::MatrixXd allocation per pair.
    //
    // Math sanity for D12 rank structure: see
    // python/tests/test_sympy_alpha_k_d12.py. D12 per pairtype is rank
    // <= n_pairs, so a future refactor exposing per-pair gradients in
    // aux::Distance would let the D12 term go to O(n_pairs) per
    // (train, test); for now we still pay D_train ops per (test, d2).

    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    const uint8_t calc_options = OptionsForGradCalculation::D1 |
                                 OptionsForGradCalculation::D2 |
                                 OptionsForGradCalculation::D12;

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);
    grad_calculator.calculateDerivativesDiffDim(
        x1, x2, conf_info, lengthScale, dims1, dims2, calc_options,
        Directions::y, derivatives, derivatives_pt);

    // expdist (n_train x n_test) -- shared across all (d1, d2). Use
    // FieldMatrixd to match the kernel-internal RowMajor layout (see
    // backend/Macros.h:25); a ColMajor Eigen::MatrixXd would force a
    // copy on every multiplication with derivatives.D1[k].
    const Eigen::Index n_train_rows = dist.rows();
    const Eigen::Index n_test_cols = dist.cols();
    FieldMatrixd expdist =
        (-0.5 * dist.array()).exp().matrix();

    const Eigen::Index D_train = dims1.size();
    const Eigen::Index D_test = dims2.size();

    // For each train_dim d1_idx, D1[(d1, d2)] is the same matrix for any
    // d2 because the gradient calculator stores du/dx (function of d1
    // only) duplicated across d2. We index derivatives.D1 at
    // d1_idx * D_test + 0 to pick the d2 = first column.
    //
    // Likewise D2[(d1, d2)] at (0, d2) gives the d1 = first row gradient,
    // and is shared across d1.
    auto D1_for = [&](Eigen::Index d1_idx) -> const FieldMatrixd& {
        return derivatives.D1[static_cast<size_t>(d1_idx * D_test)];
    };
    auto D2_for = [&](Eigen::Index d2_idx) -> const FieldMatrixd& {
        return derivatives.D2[static_cast<size_t>(d2_idx)];
    };
    auto D12_for = [&](Eigen::Index d1_idx,
                       Eigen::Index d2_idx) -> const FieldMatrixd& {
        return derivatives.D12[static_cast<size_t>(d1_idx * D_test + d2_idx)];
    };

    // psi[i, j] = Sum_{d1} alpha[i + d1_idx * n_train] * D1[d1][i, j]
    FieldMatrixd psi = FieldMatrixd::Zero(n_train_rows, n_test_cols);
    for (Eigen::Index d1_idx = 0; d1_idx < D_train; ++d1_idx) {
        const Eigen::Map<const Eigen::VectorXd> alpha_d1(
            alpha_block.data() + d1_idx * n_train, n_train);
        // For each row i, contribute alpha_d1[i] * D1_for(d1_idx).row(i)
        // to psi.row(i). Vectorized:
        //   psi += diag(alpha_d1) * D1_for(d1_idx)
        psi.noalias() += alpha_d1.asDiagonal() * D1_for(d1_idx);
    }

    // For each test dim d2, accumulate into out[j + d2_idx * n_test]:
    //
    //   contribution[j] = Sum_i magnSigma2 * expdist[i, j] *
    //                     (-0.5 * Q[i, j] + 0.25 * D2_for(d2)[i, j] * psi[i, j])
    //   where Q[i, j] = Sum_{d1} alpha_d1[i] * D12_for(d1, d2)[i, j].
    FieldMatrixd Q(n_train_rows, n_test_cols);
    for (Eigen::Index d2_idx = 0; d2_idx < D_test; ++d2_idx) {
        Q.setZero();
        for (Eigen::Index d1_idx = 0; d1_idx < D_train; ++d1_idx) {
            const Eigen::Map<const Eigen::VectorXd> alpha_d1(
                alpha_block.data() + d1_idx * n_train, n_train);
            Q.noalias() += alpha_d1.asDiagonal() * D12_for(d1_idx, d2_idx);
        }

        const FieldMatrixd& D2_d2 = D2_for(d2_idx);
        // kernel_factor[i, j] = magnSigma2 * expdist[i, j] *
        //                       (-0.5 * Q[i, j] + 0.25 * D2_d2[i, j] * psi[i, j])
        FieldMatrixd kf =
            (magnSigma2 *
             expdist.array() *
             (-0.5 * Q.array() + 0.25 * D2_d2.array() * psi.array()))
                .matrix();
        // out[j + d2_idx * n_test] += Sum_i kf[i, j]
        Eigen::VectorXd col_sum = kf.colwise().sum().transpose();
        out.segment(d2_idx * n_test, n_test) += col_sum;
    }
}

void SexpatCF::ginput4(const Coord& x1, Coord& x2, FieldMatrixIdx& dims,
                       std::vector<FieldMatrixd>& DKff)
{
    aux::Gradient grad_calculator;
    FieldMatrixd dist;
    Derivatives<std::vector<FieldMatrixd>> derivatives;
    Derivatives<std::vector<FieldMatrixd>> derivatives_pt;
    FieldMatrixd DK;
    uint8_t calc_options = OptionsForGradCalculation::D1;

    DKff.clear();

    if (x2.size() == 0) x2 = x1;

    dist_calculator_.dist_at_cached_sq(x1, x2, conf_info, lengthScale, dist);

    grad_calculator.calculateDerivativesSameDim(x1, x2, conf_info, lengthScale,
                                                dims, calc_options, derivatives,
                                                derivatives_pt);

    // Pre-compute the common exponential factor
    auto exp_factor = (-0.5 * magnSigma2 * (-0.5 * dist.array()).exp()).eval();

    for (Eigen::Index n = 0; n < dims.size(); ++n) {
        DK = (exp_factor * derivatives.D1[n].array()).matrix();
        DKff.push_back(std::move(DK));
    }
}

void SexpatCF::cacheDistances(const Coord& x1, const Coord& x2)
{
    dist_calculator_.cacheInverseDistances(x1, x2, conf_info);
}

void SexpatCF::clearDistanceCache()
{
    dist_calculator_.clearCache();
}

} /* namespace gpr */
