// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * Gradient.cpp
 *
 *  Created on: 20 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Gradient.h"

#include <array>
#include <stdexcept>

#include "../../backend/Macros.h"
#include "Distance.h"
#include "FarField.h"
#include "MinImage.h"
#include "PairCutoff.h"

#ifdef USE_HIGHWAY
#include "GradientHwy.h"
#endif

namespace aux {
namespace {

// Distance::kMinPairDistanceSq is the Sexpat inverse-distance floor.
// Below it the cached kernel value is the constant 1/r_min, so the
// coordinate derivative is zero. At and above the floor the arithmetic
// is the original 1/sqrt and left-associated cube.
void floorPairSquare(double& r2, double& numerator)
{
    if (std::isfinite(r2) && r2 < Distance::kMinPairDistanceSq) {
        r2 = Distance::kMinPairDistanceSq;
        numerator = 0.0;
    }
}

void inverseDistanceFactors(double r2, double numerator, double& invr,
                            double& deriv)
{
    floorPairSquare(r2, numerator);
    const double inv = 1.0 / std::sqrt(r2);
    invr = inv;
    deriv = numerator * inv * inv * inv;
}

void calculateCutoffDerivativeFields(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& configuration,
    const gpr::FieldMatrixd& lengths, double far_radius,
    const std::vector<std::pair<Eigen::Index, Eigen::Index>>& dimensions,
    uint8_t options,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& per_type)
{
    const Eigen::Index coordinates = 3 * configuration.atoms_mov.type.size();
    if (x1.cols() < coordinates || x2.cols() < coordinates)
        throw std::invalid_argument(
            "pair derivative rows do not contain every moving coordinate");
    // Observation/channel indices follow the Cartesian coordinate prefix.
    const auto left = gpr::radialPairFeatures(x1.leftCols(coordinates),
                                              configuration, far_radius);
    const auto right = gpr::radialPairFeatures(x2.leftCols(coordinates),
                                               configuration, far_radius);
    const std::array<uint8_t, 3> flags{OptionsForGradCalculation::D1,
                                       OptionsForGradCalculation::D2,
                                       OptionsForGradCalculation::D12};
    std::array<gpr::FieldMatrixd, 3> aggregate;
    const std::array<std::vector<gpr::FieldMatrixd>*, 3> grouped{
        &per_type.D1, &per_type.D2, &per_type.D12};
    const std::array<std::vector<gpr::FieldMatrixd>*, 3> output{
        &derivatives.D1, &derivatives.D2, &derivatives.D12};
    for (std::size_t field = 0; field < flags.size(); ++field) {
        aggregate[field] = gpr::FieldMatrixd::Zero(x1.rows(), x2.rows());
        grouped[field]->assign(
            options & (flags[field] << 4) ? configuration.n_pt : 0,
            gpr::FieldMatrixd::Zero(x1.rows(), x2.rows()));
    }
    for (const auto& dimension_pair: dimensions) {
        const Eigen::Index first = dimension_pair.first;
        const Eigen::Index second = dimension_pair.second;
        if (first < 0 || second < 0 || first >= coordinates ||
            second >= coordinates)
            throw std::invalid_argument(
                "cutoff derivative coordinate is outside the geometry");
        for (gpr::FieldMatrixd& block: aggregate)
            block.setZero();
        for (Eigen::Index i = 0; i < x1.rows(); ++i) {
            for (Eigen::Index j = 0; j < x2.rows(); ++j) {
                gpr::forEachCutoffPair(
                    left[i], right[j],
                    [&](const gpr::CutoffPairFeature* a,
                        const gpr::CutoffPairFeature* b) {
                        const Eigen::Index type = a ? a->type : b->type;
                        if (lengths.size() != 1 && type >= lengths.size())
                            return;
                        const double length =
                            lengths.data()[lengths.size() == 1 ? 0 : type];
                        const double inverse = 1.0 / (length * length);
                        const double delta =
                            (a ? a->value : 0.0) - (b ? b->value : 0.0);
                        const double da = a ? a->derivative(first) : 0.0;
                        const double db = b ? b->derivative(second) : 0.0;
                        const std::array<double, 3> values{
                            4.0 * inverse * delta * da,
                            -4.0 * inverse * delta * db,
                            -4.0 * inverse * da * db};
                        for (std::size_t field = 0; field < flags.size();
                             ++field) {
                            if (!(options & flags[field])) continue;
                            aggregate[field](i, j) += values[field];
                            // Pair-type fields store the negative derivative,
                            // as required by the shared geometry contractions.
                            if (options & (flags[field] << 4))
                                (*grouped[field])[type](i, j) -= values[field];
                        }
                    });
            }
        }
        // Push this coordinate pair on its own. The aggregate was
        // cleared at the start of the iteration.
        for (std::size_t field = 0; field < flags.size(); ++field)
            if (options & flags[field])
                output[field]->push_back(aggregate[field]);
    }
}

}  // namespace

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
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt,
    std::vector<double>& invr2, std::vector<double>& deriv2)
{
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();

    const Eigen::Index n_mov = conf_info.atoms_mov.type.cols();
    if (static_cast<Eigen::Index>(ind.i) >= n_mov ||
        static_cast<Eigen::Index>(ind.j) >= n_mov || direction_x1 > 2 ||
        direction_x2 > 2) {
        throw std::invalid_argument(
            "moving-atom gradient index is outside the moving-atom geometry");
    }
    const Eigen::Index off_i = 3 * static_cast<Eigen::Index>(ind.i);
    const Eigen::Index off_j = 3 * static_cast<Eigen::Index>(ind.j);
    if (off_i + 2 >= x1.cols() || off_j + 2 >= x1.cols() ||
        off_i + 2 >= x2.cols() || off_j + 2 >= x2.cols()) {
        throw std::invalid_argument(
            "moving-atom gradient coordinate is outside the geometry row");
    }

    const gpr::Index_t type_i = conf_info.atoms_mov.type(0, ind.i);
    const gpr::Index_t type_j = conf_info.atoms_mov.type(0, ind.j);
    if (static_cast<Eigen::Index>(type_i) >= conf_info.pairtype.rows() ||
        static_cast<Eigen::Index>(type_j) >= conf_info.pairtype.cols()) {
        throw std::invalid_argument(
            "moving-atom gradient pair type is outside the pair-type table");
    }
    gpr::Index_t pt = conf_info.pairtype(type_i, type_j);
    // Index_t is unsigned, so a `pt < 0` test here is dead: EMPTY (-1)
    // arrives as UINT32_MAX and the equality catches it. n_pt bounds the
    // pair-type derivative vector; the length-scale test only applies when
    // each pair type has its own length.
    if (pt == static_cast<gpr::Index_t>(EMPTY) || pt >= conf_info.n_pt) return;
    if (lengthScale.size() != 1 &&
        static_cast<Eigen::Index>(pt) >= lengthScale.size())
        return;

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
    const bool forward_pair = ind.i < ind.j;
    const Eigen::Index x2_off_low = forward_pair ? x2_off_i : x2_off_j;
    const Eigen::Index x2_off_high = forward_pair ? x2_off_j : x2_off_i;
    const Eigen::Index x1_off_low = forward_pair ? x1_off_i : x1_off_j;
    const Eigen::Index x1_off_high = forward_pair ? x1_off_j : x1_off_i;
    const int dx2 = static_cast<int>(direction_x2);
    const int dx1 = static_cast<int>(direction_x1);
    const gpr::geometry::PairBox box(conf_info.cell);

    // Pre-compute x2-dependent quantities outside the n-loop
    invr2.resize(n2);
    deriv2.resize(n2);
    // Scalar gather (strided coords): stage r^2 in invr2 and the deriv
    // numerator in deriv2, then transform in place with the vectorized
    // 1/sqrt + cube (the expensive transcendental, SIMD-wide). Bit-identical
    // to r=sqrt(r2); invr=1/r; deriv=num*invr^3.
    // Query PairBox in canonical index order (low -> high) so moving-atom
    // gradients stay antisymmetric on Wigner-Seitz half-box ties and match
    // PairLocalKernel and SexpatOperator.
    for (Eigen::Index m = 0; m < n2; ++m) {
        const double* p2_low = x2_data + m * x2_cols + x2_off_low;
        const double* p2_high = x2_data + m * x2_cols + x2_off_high;
        double dr[3];
        box.displacement(p2_low, p2_high, dr);
        double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
        double num = forward_pair ? -dr[dx2] : dr[dx2];  // numerator: i - j
        floorPairSquare(r2, num);
        invr2[m] = r2;
        deriv2[m] = num;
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
            const double* p1_low = x1_data + n * x1_cols + x1_off_low;
            const double* p1_high = x1_data + n * x1_cols + x1_off_high;
            double dr[3];
            box.displacement(p1_low, p1_high, dr);
            double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            double num = forward_pair ? -dr[dx1] : dr[dx1];
            floorPairSquare(r2, num);
            invr1_arr[static_cast<size_t>(n)] = r2;
            deriv_x1_arr[static_cast<size_t>(n)] = num;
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
        const double* p1_low = x1_data + n * x1_cols + x1_off_low;
        const double* p1_high = x1_data + n * x1_cols + x1_off_high;
        double dr[3];
        box.displacement(p1_low, p1_high, dr);
        const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
        double invr1 = 0.0;
        double deriv_x1 = 0.0;
        inverseDistanceFactors(r2, forward_pair ? -dr[dx1] : dr[dx1], invr1,
                               deriv_x1);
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
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt,
    std::vector<double>& invr2, std::vector<double>& deriv2)
{
    // x1-side scratch, mirroring the caller-supplied invr2/deriv2 pair.
    // thread_local so the capacity survives across calls instead of being
    // reallocated per moving-frozen atom pair.
    thread_local std::vector<double> invr1_scratch;
    thread_local std::vector<double> deriv1_scratch;

    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();

    const Eigen::Index n_mov = conf_info.atoms_mov.type.cols();
    const Eigen::Index n_fro = conf_info.atoms_froz_active.type.cols();
    if (n_mov <= 0 || n_fro <= 0 || static_cast<Eigen::Index>(ind.i) >= n_mov ||
        static_cast<Eigen::Index>(ind.j) >= n_fro || direction_x1 > 2 ||
        direction_x2 > 2) {
        throw std::invalid_argument(
            "moving-frozen gradient index is outside the geometry");
    }
    const Eigen::Index off_i = 3 * static_cast<Eigen::Index>(ind.i);
    if (conf_info.atoms_mov.type.rows() < 1 ||
        conf_info.atoms_froz_active.type.rows() < 1 || off_i + 2 >= x1.cols() ||
        off_i + 2 >= x2.cols() ||
        conf_info.atoms_froz_active.positions.size() <
            3 * (static_cast<Eigen::Index>(ind.j) + 1)) {
        throw std::invalid_argument(
            "moving-frozen gradient coordinate is outside the geometry row");
    }
    const gpr::Index_t type_i = conf_info.atoms_mov.type(0, ind.i);
    const gpr::Index_t type_j = conf_info.atoms_froz_active.type(0, ind.j);
    if (static_cast<Eigen::Index>(type_i) >= conf_info.pairtype.rows() ||
        static_cast<Eigen::Index>(type_j) >= conf_info.pairtype.cols()) {
        throw std::invalid_argument(
            "moving-frozen gradient pair type is outside the pair-type table");
    }
    gpr::Index_t pt = conf_info.pairtype(type_i, type_j);
    // Index_t is unsigned, so a `pt < 0` test here is dead: EMPTY (-1)
    // arrives as UINT32_MAX and the equality catches it. n_pt bounds the
    // pair-type derivative vector; the length-scale test only applies when
    // each pair type has its own length.
    if (pt == static_cast<gpr::Index_t>(EMPTY) || pt >= conf_info.n_pt) return;
    if (lengthScale.size() != 1 &&
        static_cast<Eigen::Index>(pt) >= lengthScale.size())
        return;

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
    const int dx1 = static_cast<int>(direction_x1);
    const int dx2 = static_cast<int>(direction_x2);
    const gpr::geometry::PairBox box(conf_info.cell);

    const Eigen::Index x2_off_i = 3 * static_cast<Eigen::Index>(ind.i);
    const Eigen::Index x1_off_i = 3 * static_cast<Eigen::Index>(ind.i);
    if (far_field_radius_ > 0.0 && n1 > 0 &&
        farFromCentre(box, farFieldCentre(conf_info, ind.i), froz_pos,
                      far_field_radius_))
        return;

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
        double dr[3];
        box.displacement(froz_pos, p2, dr);
        double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
        double num = dr[dx2];  // numerator: moving - frozen
        floorPairSquare(r2, num);
        invr2[m] = r2;
        deriv2[m] = num;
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
        double dr[3];
        box.displacement(froz_pos, p1, dr);
        double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
        double num = dr[dx1];
        floorPairSquare(r2, num);
        invr1_scratch[static_cast<std::size_t>(n)] = r2;
        deriv1_scratch[static_cast<std::size_t>(n)] = num;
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
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt)
{
    if (conf_info.pair_cutoff > 0.0 || far_field_radius_ > 0.0) {
        std::vector<std::pair<Eigen::Index, Eigen::Index>> dimensions;
        for (Eigen::Index i = 0; i < dims.size(); ++i)
            dimensions.emplace_back(dims.data()[i] - 1, dims.data()[i] - 1);
        calculateCutoffDerivativeFields(
            x1, x2, conf_info, lengthScale, far_field_radius_, dimensions,
            calc_options, derivatives, derivatives_pt);
        return;
    }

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
        // A later coordinate must not keep the pairs of an earlier one.
        D1.setZero();
        D2.setZero();
        D12.setZero();
        gpr::Index_t i_dim = *(dims.data() + dim_counter);
        const Eigen::Index n_coords = 3 * N_mov;
        if ((N_mov > 0 || N_fro > 0) &&
            (i_dim < 1 || static_cast<Eigen::Index>(i_dim) > n_coords)) {
            throw std::invalid_argument(
                "derivative coordinate is outside the moving-atom geometry");
        }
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
            accumulateFarFieldDerivatives(x1, x2, conf_info, lengthScale, i,
                                          xyz, xyz, calc_options, D1, D2, D12,
                                          derivatives_pt);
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
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt)
{
    if (conf_info.pair_cutoff > 0.0 || far_field_radius_ > 0.0) {
        std::vector<std::pair<Eigen::Index, Eigen::Index>> dimensions;
        for (Eigen::Index i = 0; i < dims1.size(); ++i)
            for (Eigen::Index j = 0; j < dims2.size(); ++j)
                dimensions.emplace_back(dims1.data()[i] - 1,
                                        dims2.data()[j] - 1);
        calculateCutoffDerivativeFields(
            x1, x2, conf_info, lengthScale, far_field_radius_, dimensions,
            calc_options, derivatives, derivatives_pt);
        return;
    }

    // thread_local scratch: D1/D2/D12 are resized + (re)initialized
    // on every call below, so their Eigen storage is reused across
    // calls value-identically; thread_local keeps each thread private
    // under the OpenMP serial-oracle region.
    thread_local gpr::FieldMatrixd D1;
    thread_local gpr::FieldMatrixd D2;
    thread_local gpr::FieldMatrixd D12;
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

    for (Eigen::Index dim_counter_1 = 0; dim_counter_1 < dims1.size();
         ++dim_counter_1) {
        for (Eigen::Index dim_counter_2 = 0; dim_counter_2 < dims2.size();
             ++dim_counter_2) {
            // A later coordinate pair must not keep an earlier pair.
            // D12 holds only this pair. The pair type field is the running
            // sum, so the two negations below flip only this pair.
            D1.setZero();
            D2.setZero();
            D12.setZero();
            gpr::Index_t i_dim_1 = *(dims1.data() + dim_counter_1);
            gpr::Index_t i_dim_2 = *(dims2.data() + dim_counter_2);
            const Eigen::Index n_coords = 3 * N_mov;
            if ((N_mov > 0 || N_fro > 0) &&
                (i_dim_1 < 1 || i_dim_2 < 1 ||
                 static_cast<Eigen::Index>(i_dim_1) > n_coords ||
                 static_cast<Eigen::Index>(i_dim_2) > n_coords)) {
                throw std::invalid_argument(
                    "derivative coordinate is outside the moving-atom "
                    "geometry");
            }
            gpr::Index_t i_1 = ceil(i_dim_1 / 3.) - 1;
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
                    accumulateFarFieldDerivatives(
                        x1, x2, conf_info, lengthScale, i, xyz_1, xyz_1,
                        calc_options & (OptionsForGradCalculation::D1 |
                                        OptionsForGradCalculation::D1_pt),
                        D1, D2, D12, derivatives_pt);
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
                    accumulateFarFieldDerivatives(
                        x1, x2, conf_info, lengthScale, i, xyz_2, xyz_2,
                        calc_options & (OptionsForGradCalculation::D2 |
                                        OptionsForGradCalculation::D2_pt),
                        D1, D2, D12, derivatives_pt);
                }

                // The pair-type field sums every coordinate pair. Negate it
                // before this pair is added and again afterwards, so only
                // this pair changes sign. One negation would also reverse
                // every earlier pair.
                if (calc_options & OptionsForGradCalculation::D12_pt) {
                    for (size_t n = 0; n < derivatives_pt.D12.size(); ++n) {
                        for (Eigen::Index m = 0;
                             m < derivatives_pt.D12[n].size(); ++m) {
                            *(derivatives_pt.D12[n].data() + m) *= -1.;
                        }
                    }
                }

                calculateGradientBetweenMovingAtoms(
                    x1, x2, conf_info, lengthScale, xyz_1, xyz_2, {i_1, i_2},
                    calc_options & (OptionsForGradCalculation::D12 |
                                    OptionsForGradCalculation::D12_pt),
                    {&D1, &D2, &D12}, derivatives_pt, invr2_scratch,
                    deriv2_scratch);

                // The cross derivative of two different atoms comes back
                // with the opposite sign from the Matlab convention. D12
                // holds only this pair, so one negation corrects it.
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
                    accumulateFarFieldDerivatives(
                        x1, x2, conf_info, lengthScale, i, xyz_1, xyz_2,
                        calc_options, D1, D2, D12, derivatives_pt);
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

void Gradient::setFarFieldRadius(double radius)
{
    if (!(radius >= 0.0) || !std::isfinite(radius)) {
        throw std::invalid_argument(
            "far-field radius must be finite and non-negative");
    }
    far_field_radius_ = radius;
}

void Gradient::accumulateFarFieldDerivatives(
    const gpr::Coord& x1, const gpr::Coord& x2,
    const gpr::AtomsConfiguration& conf_info,
    const gpr::FieldMatrixd& lengthScale, gpr::Index_t moving,
    gpr::Index_t direction_x1, gpr::Index_t direction_x2, uint8_t calc_options,
    gpr::FieldMatrixd& D1, gpr::FieldMatrixd& D2, gpr::FieldMatrixd& D12,
    gpr::Derivatives<std::vector<gpr::FieldMatrixd>>& derivatives_pt) const
{
    if (!(far_field_radius_ > 0.0) || x1.rows() == 0 || x2.rows() == 0) return;
    const Eigen::Index n_frozen = conf_info.atoms_froz_active.type.size();
    if (n_frozen == 0) return;
    const Eigen::Index n_pt =
        lengthScale.size() == 1 ? conf_info.n_pt : lengthScale.size();
    if (n_pt <= 0) return;
    const gpr::geometry::PairBox box(conf_info.cell);
    const double* frozen = conf_info.atoms_froz_active.positions.data();
    const double* centre = farFieldCentre(conf_info, moving);
    std::vector<std::array<double, 9>> tensor(static_cast<std::size_t>(n_pt));
    bool any = false;
    for (Eigen::Index i = 0; i < n_frozen; ++i) {
        const double* source = frozen + 3 * i;
        if (!farFromCentre(box, centre, source, far_field_radius_)) continue;
        const gpr::Index_t pt =
            conf_info.pairtype(conf_info.atoms_mov.type(0, moving),
                               conf_info.atoms_froz_active.type(0, i));
        if (pt == static_cast<gpr::Index_t>(EMPTY) ||
            static_cast<Eigen::Index>(pt) >= n_pt)
            continue;
        const double length = lengthScale.size() == 1
                                  ? lengthScale(0, 0)
                                  : *(lengthScale.data() + pt);
        const double two_s2 = 2.0 / (length * length);
        double r[3];
        box.displacement(source, centre, r);
        double block[3][3];
        for (int a = 0; a < 9; ++a)
            block[a / 3][a % 3] = tensor[static_cast<std::size_t>(pt)][a];
        addFarSource(block, r, two_s2);
        for (int a = 0; a < 9; ++a)
            tensor[static_cast<std::size_t>(pt)][a] = block[a / 3][a % 3];
        any = true;
    }
    if (!any) return;
    const int dx1 = static_cast<int>(direction_x1);
    const int dx2 = static_cast<int>(direction_x2);
    const double* x1_data = x1.data();
    const double* x2_data = x2.data();
    const Eigen::Index x1_cols = x1.cols();
    const Eigen::Index x2_cols = x2.cols();
    const Eigen::Index off = 3 * static_cast<Eigen::Index>(moving);
    for (Eigen::Index n = 0; n < x1.rows(); ++n) {
        const double* left = x1_data + n * x1_cols + off;
        for (Eigen::Index m = 0; m < x2.rows(); ++m) {
            const double* right = x2_data + m * x2_cols + off;
            double delta[3];
            farFieldDifference(box, centre, left, right, delta);
            for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
                double block[3][3];
                const auto& stored = tensor[static_cast<std::size_t>(pt)];
                for (int a = 0; a < 9; ++a)
                    block[a / 3][a % 3] = stored[a];
                double contracted[3];
                farContract(block, delta, contracted);
                if (calc_options & OptionsForGradCalculation::D1) {
                    const double d1 = 2.0 * contracted[dx1];
                    D1(n, m) += d1;
                    if (calc_options & OptionsForGradCalculation::D1_pt)
                        derivatives_pt.D1[static_cast<std::size_t>(pt)](n, m) -=
                            d1;
                }
                if (calc_options & OptionsForGradCalculation::D2) {
                    const double d2 = -2.0 * contracted[dx2];
                    D2(n, m) += d2;
                    if (calc_options & OptionsForGradCalculation::D2_pt)
                        derivatives_pt.D2[static_cast<std::size_t>(pt)](n, m) -=
                            d2;
                }
                if (calc_options & OptionsForGradCalculation::D12) {
                    const double d12 = -2.0 * block[dx1][dx2];
                    D12(n, m) += d12;
                    if (calc_options & OptionsForGradCalculation::D12_pt)
                        derivatives_pt.D12[static_cast<std::size_t>(pt)](
                            n, m) -= d12;
                }
            }
        }
    }
}

} /* namespace aux */
