// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * Gradient.cpp
 *
 *  Created on: 20 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Gradient.h"

#include "../../backend/Macros.h"

#ifdef USE_HIGHWAY
#include "GradientHwy.h"
#endif

namespace aux {

// calculateDerivative and evaluateValueInDerivativeField were moved to the
// header as static inline so the gradient hot path can elide cross-TU calls;
// see commit message and Gradient.h for details.

void Gradient::resizeDerivativeFields(const gpr::Coord& x1,
                                      const gpr::Coord& x2,
                                      const gpr::AtomsConfiguration& conf_info,
                                      const uint8_t calc_options,
                                      const uint8_t field_type,
                                      gpr::FieldMatrixd& D,
                                      std::vector<gpr::FieldMatrixd>& D_pt)
{
    D.resize(x1.rows(), x2.rows());
    D.setZero();
    if (calc_options & field_type) {
        // Size the per-pairtype fields in place. push_back(D) copied the whole
        // freshly-zeroed n1 x n2 aggregate once per pairtype -- a memcpy of
        // zeros where an allocate-and-zero does the same job -- and reallocated
        // on every growth step. resize + per-element resize reuses whatever
        // storage the vector already holds, so a repeat call with unchanged
        // dimensions does no allocation at all.
        D_pt.resize(static_cast<std::size_t>(conf_info.n_pt));
        for (auto& field: D_pt) {
            field.resize(x1.rows(), x2.rows());
            field.setZero();
        }
    } else {
        D_pt.clear();
    }
}

void Gradient::pushBackDerivativeField(const uint8_t calc_options,
                                       const uint8_t field_type,
                                       gpr::FieldMatrixd& D,
                                       std::vector<gpr::FieldMatrixd>& D_vec)
{
    if (calc_options & field_type) D_vec.push_back(D);
}

void Gradient::calculateGradientBetweenMovingAtoms(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& conf_info,
    const gpr::FieldMatrixd& lengthScale, const gpr::Index_t direction_x1,
    const gpr::Index_t direction_x2, const gpr::Indices2D& ind,
    uint8_t calc_options, gpr::Derivatives<gpr::FieldMatrixd*> derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives_pt,
    std::vector<double>& invr2, std::vector<double>& deriv2)
{
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();

    gpr::Index_t pt = conf_info.pairtype(conf_info.atoms_mov.type(0, ind.i),
                                         conf_info.atoms_mov.type(0, ind.j));
    // Index_t is unsigned, so a `pt < 0` test here is dead: EMPTY (-1)
    // arrives as UINT32_MAX and the equality catches it. The bound on the
    // next line is what keeps the lengthScale index in range.
    if (pt == static_cast<gpr::Index_t>(EMPTY)) return;
    if (lengthScale.size() != 1 && pt >= lengthScale.size()) return;

    const double length_scale = lengthScale.size() == 1
                                    ? lengthScale(0, 0)
                                    : *(lengthScale.data() + pt);
    double lengtScale2_rec = 1. / (length_scale * length_scale);

    // Direct pointer arithmetic instead of gpr::coord::at-returns-
    // Vector3d-by-value chains. gpr::coord storage is
    // row-major-of-packed-3D, so &mat.data()[row * mat.cols() + 3 * col]
    // points at the (x, y, z) triple for row=row, atom=col.
    const double* const x1_data = x1.data();
    const Eigen::Index x1_cols = x1.cols();
    const double* const x2_data = x2.data();
    const Eigen::Index x2_cols = x2.cols();
    const Eigen::Index x2_off_j = 3 * static_cast<Eigen::Index>(ind.j);
    const Eigen::Index x2_off_i = 3 * static_cast<Eigen::Index>(ind.i);
    const Eigen::Index x1_off_j = 3 * static_cast<Eigen::Index>(ind.j);
    const Eigen::Index x1_off_i = 3 * static_cast<Eigen::Index>(ind.i);
    const int dx2 = static_cast<int>(direction_x2);
    const int dx1 = static_cast<int>(direction_x1);

    // Pre-compute x2-dependent quantities outside the n-loop
    invr2.resize(n2);
    deriv2.resize(n2);
    // Scalar gather (strided coords): stage r^2 in invr2 and the deriv
    // numerator in deriv2, then transform in place with the vectorized
    // 1/sqrt + cube (the expensive transcendental, SIMD-wide). Bit-identical
    // to r=sqrt(r2); invr=1/r; deriv=num*invr^3.
    for (Eigen::Index m = 0; m < n2; ++m) {
        const double* p2j = x2_data + m * x2_cols + x2_off_j;
        const double* p2i = x2_data + m * x2_cols + x2_off_i;
        const double dx = p2j[0] - p2i[0];
        const double dy = p2j[1] - p2i[1];
        const double dz = p2j[2] - p2i[2];
        invr2[m] = dx * dx + dy * dy + dz * dz;  // r^2
        deriv2[m] = p2i[dx2] - p2j[dx2];         // numerator
    }
#ifdef USE_HIGHWAY
    gpr::hwy_kernels::recip_sqrt_cube(invr2.data(), deriv2.data(), invr2.data(),
                                      deriv2.data(), static_cast<int64_t>(n2));
#else
    for (Eigen::Index m = 0; m < n2; ++m) {
        const double invr = 1.0 / std::sqrt(invr2[m]);
        invr2[m] = invr;
        deriv2[m] = deriv2[m] * invr * invr * invr;
    }
#endif

    // SIMD fast path for aggregate derivative fields. Pairtype-active calls
    // keep scalar x1 inverse-distance arithmetic and vectorize the inner
    // accumulation over x2 rows, preserving the reference row trajectory while
    // removing the compute-bound per-entry field updates.
#ifdef USE_HIGHWAY
    // Any subset of D1/D2/D12 may be active; nullable pointers select the
    // active aggregate and pairtype rows in the batched kernel.
    constexpr uint8_t kAnyD = OptionsForGradCalculation::D1 |
                              OptionsForGradCalculation::D2 |
                              OptionsForGradCalculation::D12;
    constexpr uint8_t kAnyPt = OptionsForGradCalculation::D1_pt |
                               OptionsForGradCalculation::D2_pt |
                               OptionsForGradCalculation::D12_pt;
    const bool hwy_fast = (calc_options & kAnyD) != 0 && n2 > 0;
    const bool hwy_pairtype = hwy_fast && (calc_options & kAnyPt) != 0;
    const bool hwy_d1 =
        hwy_fast && (calc_options & OptionsForGradCalculation::D1);
    const bool hwy_d2 =
        hwy_fast && (calc_options & OptionsForGradCalculation::D2);
    const bool hwy_d12 =
        hwy_fast && (calc_options & OptionsForGradCalculation::D12);
    const bool hwy_d1pt =
        hwy_d1 && (calc_options & OptionsForGradCalculation::D1_pt);
    const bool hwy_d2pt =
        hwy_d2 && (calc_options & OptionsForGradCalculation::D2_pt);
    const bool hwy_d12pt =
        hwy_d12 && (calc_options & OptionsForGradCalculation::D12_pt);
    double* const d1_data = hwy_d1 ? derivatives.D1->data() : nullptr;
    double* const d2_data = hwy_d2 ? derivatives.D2->data() : nullptr;
    double* const d12_data = hwy_d12 ? derivatives.D12->data() : nullptr;
    double* const d1pt_data = hwy_d1pt ? derivatives_pt.D1[pt].data() : nullptr;
    double* const d2pt_data = hwy_d2pt ? derivatives_pt.D2[pt].data() : nullptr;
    double* const d12pt_data =
        hwy_d12pt ? derivatives_pt.D12[pt].data() : nullptr;
    const Eigen::Index d_cols =
        hwy_d1 ? derivatives.D1->cols()
               : (hwy_d2 ? derivatives.D2->cols()
                         : (hwy_d12 ? derivatives.D12->cols() : 0));
    const double hwy_c = -4. * lengtScale2_rec;
#endif

#ifdef USE_HIGHWAY
    if (hwy_fast) {
        // Precompute the per-row invr1 / deriv_x1, then accumulate the whole
        // n1 x n2 block in ONE batched SIMD call -- amortizes the per-row
        // cross-TU dispatch/call overhead (perf: per-row wrapper 3.5% > 2.0%
        // AVX2 work).
        thread_local std::vector<double> invr1_arr;
        thread_local std::vector<double> deriv_x1_arr;
        invr1_arr.resize(static_cast<size_t>(n1));
        deriv_x1_arr.resize(static_cast<size_t>(n1));
        // Scalar gather -> stage r^2 / numerator, then one vectorised
        // 1/sqrt + cube for both branches. The pairtype branch used to keep
        // the scalar arithmetic on the grounds that its rows feed
        // trajectory-sensitive derivative fields, but the two forms are the
        // same values, not merely close: IEEE-754 requires sqrt and divide to
        // be correctly rounded, and the kernel cubes left-associated exactly
        // as the scalar expression does. Checked against the scalar formula
        // over 4096 mixed structured and random inputs, zero differing
        // elements in both outputs.
        for (Eigen::Index n = 0; n < n1; ++n) {
            const double* p1j = x1_data + n * x1_cols + x1_off_j;
            const double* p1i = x1_data + n * x1_cols + x1_off_i;
            const double dx = p1j[0] - p1i[0];
            const double dy = p1j[1] - p1i[1];
            const double dz = p1j[2] - p1i[2];
            invr1_arr[static_cast<size_t>(n)] = dx * dx + dy * dy + dz * dz;
            deriv_x1_arr[static_cast<size_t>(n)] = p1i[dx1] - p1j[dx1];
        }
        // Both branches need invr1 = 1/sqrt(r2) and num*invr1^3 over the same
        // array; the pairtype branch was doing it scalar while the branch
        // below called the vectorised kernel for the identical computation.
        gpr::hwy_kernels::recip_sqrt_cube(invr1_arr.data(), deriv_x1_arr.data(),
                                          invr1_arr.data(), deriv_x1_arr.data(),
                                          static_cast<int64_t>(n1));
        if (hwy_pairtype) {
            gpr::hwy_kernels::accumulate_gradient_blocks_batched_pairtype(
                d1_data, d2_data, d12_data, d1pt_data, d2pt_data, d12pt_data,
                static_cast<int64_t>(d_cols), static_cast<int64_t>(n1),
                invr1_arr.data(), deriv_x1_arr.data(), invr2.data(),
                deriv2.data(), hwy_c, static_cast<int64_t>(n2));
        } else {
            gpr::hwy_kernels::accumulate_gradient_blocks_batched(
                d1_data, d2_data, d12_data, static_cast<int64_t>(d_cols),
                static_cast<int64_t>(n1), invr1_arr.data(), deriv_x1_arr.data(),
                invr2.data(), deriv2.data(), hwy_c, static_cast<int64_t>(n2));
        }
        return;
    }
#endif

    for (Eigen::Index n = 0; n < n1; ++n) {
        const double* p1j = x1_data + n * x1_cols + x1_off_j;
        const double* p1i = x1_data + n * x1_cols + x1_off_i;
        const double dx = p1j[0] - p1i[0];
        const double dy = p1j[1] - p1i[1];
        const double dz = p1j[2] - p1i[2];
        const double r_ij_1 = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double invr1 = 1.0 / r_ij_1;
        const double deriv_x1 = (p1i[dx1] - p1j[dx1]) * invr1 * invr1 * invr1;
        for (Eigen::Index m = 0; m < n2; ++m) {
            double r_diff_rec = invr1 - invr2[m];

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D1,
                lengtScale2_rec, pt, deriv_x1, r_diff_rec, *derivatives.D1,
                derivatives_pt.D1);

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D2,
                lengtScale2_rec, pt, -r_diff_rec, deriv2[m], *derivatives.D2,
                derivatives_pt.D2);

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D12,
                lengtScale2_rec, pt, deriv_x1, deriv2[m], *derivatives.D12,
                derivatives_pt.D12);
        }
    }
}

void Gradient::calculateGradientBetweenMovingAndFrozenAtoms(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& conf_info,
    const gpr::FieldMatrixd& lengthScale, const gpr::Index_t direction_x1,
    const gpr::Index_t direction_x2, const gpr::Indices2D& ind,
    uint8_t calc_options, gpr::Derivatives<gpr::FieldMatrixd*> derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives_pt,
    std::vector<double>& invr2, std::vector<double>& deriv2)
{
    // x1-side scratch, mirroring the caller-supplied invr2/deriv2 pair.
    // thread_local so the capacity survives across calls instead of being
    // reallocated per moving-frozen atom pair.
    thread_local std::vector<double> invr1_scratch;
    thread_local std::vector<double> deriv1_scratch;

    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();

    gpr::Index_t pt =
        conf_info.pairtype(conf_info.atoms_mov.type(0, ind.i),
                           conf_info.atoms_froz_active.type(0, ind.j));
    // Index_t is unsigned, so a `pt < 0` test here is dead: EMPTY (-1)
    // arrives as UINT32_MAX and the equality catches it. The bound on the
    // next line is what keeps the lengthScale index in range.
    if (pt == static_cast<gpr::Index_t>(EMPTY)) return;
    if (lengthScale.size() != 1 && pt >= lengthScale.size()) return;

    const double length_scale = lengthScale.size() == 1
                                    ? lengthScale(0, 0)
                                    : *(lengthScale.data() + pt);
    double lengtScale2_rec = 1. / (length_scale * length_scale);

    // Direct pointer arithmetic; matches the Distance::dist_at /
    // calculateGradientBetweenMovingAtoms rewrite. Frozen position is
    // taken from atoms_froz_active.positions at row 0, column ind.j.
    const double* const x1_data = x1.data();
    const Eigen::Index x1_cols = x1.cols();
    const double* const x2_data = x2.data();
    const Eigen::Index x2_cols = x2.cols();
    const double* const froz_pos =
        conf_info.atoms_froz_active.positions.data() +
        3 * static_cast<Eigen::Index>(ind.j);
    const double fx = froz_pos[0];
    const double fy = froz_pos[1];
    const double fz = froz_pos[2];
    const int dx1 = static_cast<int>(direction_x1);
    const int dx2 = static_cast<int>(direction_x2);
    const double coord_x1 = froz_pos[dx1];
    const double coord_x2 = froz_pos[dx2];

    const Eigen::Index x2_off_i = 3 * static_cast<Eigen::Index>(ind.i);
    const Eigen::Index x1_off_i = 3 * static_cast<Eigen::Index>(ind.i);

    // Pre-compute x2-dependent quantities outside the n-loop
    // r^2 and the numerator in a cheap strided pass, then the reciprocal
    // square root and cube SIMD-wide, exactly as the moving-moving path above
    // already does. This block was the only remaining place evaluating that
    // transcendental one element at a time. Bit-identical: sqrt and divide are
    // correctly rounded under IEEE-754, and the cube keeps the same
    // left-to-right association.
    invr2.resize(n2);
    deriv2.resize(n2);
    for (Eigen::Index m = 0; m < n2; ++m) {
        const double* p2 = x2_data + m * x2_cols + x2_off_i;
        const double dx = p2[0] - fx;
        const double dy = p2[1] - fy;
        const double dz = p2[2] - fz;
        invr2[m] = dx * dx + dy * dy + dz * dz;  // r^2
        deriv2[m] = p2[dx2] - coord_x2;          // numerator
    }
#ifdef USE_HIGHWAY
    gpr::hwy_kernels::recip_sqrt_cube(invr2.data(), deriv2.data(), invr2.data(),
                                      deriv2.data(), static_cast<int64_t>(n2));
#else
    for (Eigen::Index m = 0; m < n2; ++m) {
        const double invr = 1.0 / std::sqrt(invr2[m]);
        invr2[m] = invr;
        deriv2[m] = deriv2[m] * invr * invr * invr;
    }
#endif

    // Same batching for the x1 side: r^2 and numerator first, then one
    // vectorised reciprocal-sqrt-and-cube pass, so the (n, m) loop below only
    // reads precomputed values.
    invr1_scratch.resize(static_cast<std::size_t>(n1));
    deriv1_scratch.resize(static_cast<std::size_t>(n1));
    for (Eigen::Index n = 0; n < n1; ++n) {
        const double* p1 = x1_data + n * x1_cols + x1_off_i;
        const double dx = p1[0] - fx;
        const double dy = p1[1] - fy;
        const double dz = p1[2] - fz;
        invr1_scratch[static_cast<std::size_t>(n)] =
            dx * dx + dy * dy + dz * dz;
        deriv1_scratch[static_cast<std::size_t>(n)] = p1[dx1] - coord_x1;
    }
#ifdef USE_HIGHWAY
    gpr::hwy_kernels::recip_sqrt_cube(
        invr1_scratch.data(), deriv1_scratch.data(), invr1_scratch.data(),
        deriv1_scratch.data(), static_cast<int64_t>(n1));
#else
    for (Eigen::Index n = 0; n < n1; ++n) {
        const double invr = 1.0 / std::sqrt(invr1_scratch[n]);
        invr1_scratch[n] = invr;
        deriv1_scratch[n] = deriv1_scratch[n] * invr * invr * invr;
    }
#endif

#ifdef USE_HIGHWAY
    // The (n, m) body below is character-for-character the same accumulation
    // that calculateGradientBetweenMovingAtoms performs, and that function
    // hands the whole n1 x n2 block to one batched SIMD call rather than
    // making three function calls per element. Use the same kernel here; the
    // moving-frozen path had no batched route at all, which is the path that
    // dominates once there are many active frozen atoms.
    {
        constexpr uint8_t kAnyD = OptionsForGradCalculation::D1 |
                                  OptionsForGradCalculation::D2 |
                                  OptionsForGradCalculation::D12;
        constexpr uint8_t kAnyPt = OptionsForGradCalculation::D1_pt |
                                   OptionsForGradCalculation::D2_pt |
                                   OptionsForGradCalculation::D12_pt;
        const bool hwy_fast = (calc_options & kAnyD) != 0 && n2 > 0;
        if (hwy_fast) {
            const bool hwy_pairtype = (calc_options & kAnyPt) != 0;
            const bool hwy_d1 =
                (calc_options & OptionsForGradCalculation::D1) != 0;
            const bool hwy_d2 =
                (calc_options & OptionsForGradCalculation::D2) != 0;
            const bool hwy_d12 =
                (calc_options & OptionsForGradCalculation::D12) != 0;
            const bool hwy_d1pt =
                hwy_d1 && (calc_options & OptionsForGradCalculation::D1_pt);
            const bool hwy_d2pt =
                hwy_d2 && (calc_options & OptionsForGradCalculation::D2_pt);
            const bool hwy_d12pt =
                hwy_d12 && (calc_options & OptionsForGradCalculation::D12_pt);
            double* const d1_data = hwy_d1 ? derivatives.D1->data() : nullptr;
            double* const d2_data = hwy_d2 ? derivatives.D2->data() : nullptr;
            double* const d12_data =
                hwy_d12 ? derivatives.D12->data() : nullptr;
            double* const d1pt_data =
                hwy_d1pt ? derivatives_pt.D1[pt].data() : nullptr;
            double* const d2pt_data =
                hwy_d2pt ? derivatives_pt.D2[pt].data() : nullptr;
            double* const d12pt_data =
                hwy_d12pt ? derivatives_pt.D12[pt].data() : nullptr;
            const Eigen::Index d_cols =
                hwy_d1 ? derivatives.D1->cols()
                       : (hwy_d2 ? derivatives.D2->cols()
                                 : (hwy_d12 ? derivatives.D12->cols() : 0));
            const double hwy_c = -4. * lengtScale2_rec;

            if (hwy_pairtype) {
                gpr::hwy_kernels::accumulate_gradient_blocks_batched_pairtype(
                    d1_data, d2_data, d12_data, d1pt_data, d2pt_data,
                    d12pt_data, static_cast<int64_t>(d_cols),
                    static_cast<int64_t>(n1), invr1_scratch.data(),
                    deriv1_scratch.data(), invr2.data(), deriv2.data(), hwy_c,
                    static_cast<int64_t>(n2));
            } else {
                gpr::hwy_kernels::accumulate_gradient_blocks_batched(
                    d1_data, d2_data, d12_data, static_cast<int64_t>(d_cols),
                    static_cast<int64_t>(n1), invr1_scratch.data(),
                    deriv1_scratch.data(), invr2.data(), deriv2.data(), hwy_c,
                    static_cast<int64_t>(n2));
            }
            return;
        }
    }
#endif

    for (Eigen::Index n = 0; n < n1; ++n) {
        const double r_ij_1_rec = invr1_scratch[static_cast<std::size_t>(n)];
        const double deriv_x1 = deriv1_scratch[static_cast<std::size_t>(n)];

        for (Eigen::Index m = 0; m < n2; ++m) {
            double r_diff_rec = r_ij_1_rec - invr2[m];

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D1,
                lengtScale2_rec, pt, deriv_x1, r_diff_rec, *derivatives.D1,
                derivatives_pt.D1);

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D2,
                lengtScale2_rec, pt, -r_diff_rec, deriv2[m], *derivatives.D2,
                derivatives_pt.D2);

            evaluateValueInDerivativeField(
                {n, m}, calc_options, OptionsForGradCalculation::D12,
                lengtScale2_rec, pt, deriv_x1, deriv2[m], *derivatives.D12,
                derivatives_pt.D12);
        }
    }
}

void Gradient::calculateDerivativesSameDim(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& conf_info,
    const gpr::FieldMatrixd& lengthScale, const gpr::FieldMatrixIdx& dims,
    uint8_t calc_options,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives_pt)
{
    // thread_local scratch: the accumulator matrices and the per-x2
    // distance/derivative vectors are resized + zeroed on every call
    // below (via resizeDerivativeFields and the pre-x1 loop in
    // calculateGradientBetweenMovingAtoms), so reusing their Eigen/std
    // storage across calls is value-identical while eliminating the
    // per-call heap allocation. thread_local (not static) keeps each
    // thread's scratch private under the OpenMP serial-oracle region.
    thread_local gpr::FieldMatrixd D1;
    thread_local gpr::FieldMatrixd D2;
    thread_local gpr::FieldMatrixd D12;
    thread_local std::vector<double> invr2_scratch;
    thread_local std::vector<double> deriv2_scratch;
    Eigen::Index N_mov = conf_info.atoms_mov.type.cols();
    Eigen::Index N_fro = conf_info.atoms_froz_active.type.cols();

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D1_pt, D1,
                           derivatives_pt.D1);

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D2_pt, D2,
                           derivatives_pt.D2);

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D12_pt, D12,
                           derivatives_pt.D12);

    // Reserve space to avoid reallocations during push_back
    const auto n_dims = static_cast<size_t>(dims.size());
    if (calc_options & OptionsForGradCalculation::D1)
        derivatives.D1.reserve(n_dims);
    if (calc_options & OptionsForGradCalculation::D2)
        derivatives.D2.reserve(n_dims);
    if (calc_options & OptionsForGradCalculation::D12)
        derivatives.D12.reserve(n_dims);

    for (Eigen::Index dim_counter = 0; dim_counter < dims.size();
         ++dim_counter) {
        gpr::Index_t i_dim = *(dims.data() + dim_counter);
        gpr::Index_t i = ceil(i_dim / 3.) - 1;
        gpr::Index_t xyz = i_dim - i * 3 - 1;

        // Gradient between moving atoms
        if (N_mov > 1) {
            for (Eigen::Index j = 0; j < N_mov; ++j) {
                if (i != j) {
                    calculateGradientBetweenMovingAtoms(
                        x1, x2, conf_info, lengthScale, xyz, xyz, {i, j},
                        calc_options, {&D1, &D2, &D12}, derivatives_pt,
                        invr2_scratch, deriv2_scratch);
                }
            }
        }

        // Gradient from moving atoms to active frozen atoms
        if (N_fro > 0) {
            for (Eigen::Index j = 0; j < N_fro; ++j) {
                calculateGradientBetweenMovingAndFrozenAtoms(
                    x1, x2, conf_info, lengthScale, xyz, xyz, {i, j},
                    calc_options, {&D1, &D2, &D12}, derivatives_pt,
                    invr2_scratch, deriv2_scratch);
            }
        }

        pushBackDerivativeField(calc_options, OptionsForGradCalculation::D1, D1,
                                derivatives.D1);

        pushBackDerivativeField(calc_options, OptionsForGradCalculation::D2, D2,
                                derivatives.D2);

        pushBackDerivativeField(calc_options, OptionsForGradCalculation::D12,
                                D12, derivatives.D12);
    }
}

void Gradient::calculateDerivativesDiffDim(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& conf_info,
    const gpr::FieldMatrixd& lengthScale, const gpr::FieldMatrixIdx& dims1,
    const gpr::FieldMatrixIdx& dims2, const uint8_t calc_options,
    [[maybe_unused]] const uint8_t direction_x2,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd> >& derivatives_pt)
{
    // thread_local scratch: D1/D2/D12/s2 are resized + (re)initialized
    // on every call below, so their Eigen storage is reused across
    // calls value-identically; thread_local keeps each thread private
    // under the OpenMP serial-oracle region.
    thread_local gpr::FieldMatrixd D1;
    thread_local gpr::FieldMatrixd D2;
    thread_local gpr::FieldMatrixd D12;
    thread_local gpr::FieldMatrixd s2;
    thread_local std::vector<double> invr2_scratch;
    thread_local std::vector<double> deriv2_scratch;
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();
    Eigen::Index N_mov = conf_info.atoms_mov.type.cols();
    Eigen::Index N_fro = conf_info.atoms_froz_active.type.cols();

    D1.resize(n1, n2);
    D1.setZero();
    D2.resize(n1, n2);
    D2.setZero();
    D12.resize(n1, n2);
    D12.setZero();
    s2.resize(1, lengthScale.size());

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D1_pt, D1,
                           derivatives_pt.D1);

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D2_pt, D2,
                           derivatives_pt.D2);

    resizeDerivativeFields(x1, x2, conf_info, calc_options,
                           OptionsForGradCalculation::D12_pt, D12,
                           derivatives_pt.D12);

    // Reserve space to avoid reallocations during push_back
    const auto total_dims =
        static_cast<size_t>(dims1.size()) * static_cast<size_t>(dims2.size());
    if (calc_options & OptionsForGradCalculation::D1)
        derivatives.D1.reserve(total_dims);
    if (calc_options & OptionsForGradCalculation::D2)
        derivatives.D2.reserve(total_dims);
    if (calc_options & OptionsForGradCalculation::D12)
        derivatives.D12.reserve(total_dims);

    for (Eigen::Index n = 0; n < s2.size(); ++n)
        *(s2.data() + n) =
            1. / (*(lengthScale.data() + n) * *(lengthScale.data() + n));

    for (Eigen::Index dim_counter_1 = 0; dim_counter_1 < dims1.size();
         ++dim_counter_1) {
        for (Eigen::Index dim_counter_2 = 0; dim_counter_2 < dims2.size();
             ++dim_counter_2) {
            gpr::Index_t i_dim_1 = *(dims1.data() + dim_counter_1);
            gpr::Index_t i_1 = ceil(i_dim_1 / 3.) - 1;
            gpr::Index_t i_dim_2 = *(dims2.data() + dim_counter_2);
            gpr::Index_t i_2 = ceil(i_dim_2 / 3.) - 1;
            gpr::Index_t xyz_1 = i_dim_1 - i_1 * 3 - 1;
            gpr::Index_t xyz_2 = i_dim_2 - i_2 * 3 - 1;
            gpr::Index_t i;

            if (i_1 != i_2) {
                i = i_1;
                if (N_mov > 1) {
                    for (Eigen::Index j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            calculateGradientBetweenMovingAtoms(
                                x1, x2, conf_info, lengthScale, xyz_1, xyz_1,
                                {i, j},
                                calc_options &
                                    (OptionsForGradCalculation::D1 |
                                     OptionsForGradCalculation::D1_pt),
                                {&D1, &D2, &D12}, derivatives_pt, invr2_scratch,
                                deriv2_scratch);
                        }
                    }
                }

                if (N_fro > 0) {
                    for (Eigen::Index j = 0; j < N_fro; ++j) {
                        calculateGradientBetweenMovingAndFrozenAtoms(
                            x1, x2, conf_info, lengthScale, xyz_1, xyz_1,
                            {i, j},
                            calc_options & (OptionsForGradCalculation::D1 |
                                            OptionsForGradCalculation::D1_pt),
                            {&D1, &D2, &D12}, derivatives_pt, invr2_scratch,
                            deriv2_scratch);
                    }
                }

                i = i_2;
                if (N_mov > 1) {
                    for (Eigen::Index j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            calculateGradientBetweenMovingAtoms(
                                x1, x2, conf_info, lengthScale, xyz_2, xyz_2,
                                {i, j},
                                calc_options &
                                    (OptionsForGradCalculation::D2 |
                                     OptionsForGradCalculation::D2_pt),
                                {&D1, &D2, &D12}, derivatives_pt, invr2_scratch,
                                deriv2_scratch);
                        }
                    }
                }

                if (N_fro > 0) {
                    for (Eigen::Index j = 0; j < N_fro; ++j) {
                        calculateGradientBetweenMovingAndFrozenAtoms(
                            x1, x2, conf_info, lengthScale, xyz_2, xyz_2,
                            {i, j},
                            calc_options & (OptionsForGradCalculation::D2 |
                                            OptionsForGradCalculation::D2_pt),
                            {&D1, &D2, &D12}, derivatives_pt, invr2_scratch,
                            deriv2_scratch);
                    }
                }

                calculateGradientBetweenMovingAtoms(
                    x1, x2, conf_info, lengthScale, xyz_1, xyz_2, {i_1, i_2},
                    calc_options & (OptionsForGradCalculation::D12 |
                                    OptionsForGradCalculation::D12_pt),
                    {&D1, &D2, &D12}, derivatives_pt, invr2_scratch,
                    deriv2_scratch);

                // We need to multiply D12 and D12_pt by -1, because
                // calculateGradientBetweenMovingAndFrozenAtoms function
                // evaluates gradient of x2 with opposite sign (according to the
                // Matlab code)
                for (Eigen::Index n = 0; n < D12.size(); ++n) {
                    *(D12.data() + n) *= -1;
                }

                if (calc_options & OptionsForGradCalculation::D12_pt) {
                    for (size_t n = 0; n < derivatives_pt.D12.size(); ++n) {
                        for (Eigen::Index m = 0;
                             m < derivatives_pt.D12[n].size(); ++m) {
                            *(derivatives_pt.D12[n].data() + m) *= -1.;
                        }
                    }
                }
            } else {
                i = i_1;

                if (N_mov > 1) {
                    for (Eigen::Index j = 0; j < N_mov; ++j) {
                        if (i != j) {
                            calculateGradientBetweenMovingAtoms(
                                x1, x2, conf_info, lengthScale, xyz_1, xyz_2,
                                {i, j}, calc_options, {&D1, &D2, &D12},
                                derivatives_pt, invr2_scratch, deriv2_scratch);
                        }
                    }
                }

                if (N_fro > 0) {
                    for (Eigen::Index j = 0; j < N_fro; ++j) {
                        calculateGradientBetweenMovingAndFrozenAtoms(
                            x1, x2, conf_info, lengthScale, xyz_1, xyz_2,
                            {i, j}, calc_options, {&D1, &D2, &D12},
                            derivatives_pt, invr2_scratch, deriv2_scratch);
                    }
                }
            }

            pushBackDerivativeField(calc_options, OptionsForGradCalculation::D1,
                                    D1, derivatives.D1);

            pushBackDerivativeField(calc_options, OptionsForGradCalculation::D2,
                                    D2, derivatives.D2);

            pushBackDerivativeField(calc_options,
                                    OptionsForGradCalculation::D12, D12,
                                    derivatives.D12);
        }
    }
}

} /* namespace aux */
