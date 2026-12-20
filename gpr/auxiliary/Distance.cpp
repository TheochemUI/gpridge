// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * Distance.cpp
 *
 *  Created on: 30 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Distance.h"

#include "FarField.h"
#include "IRAAlign.h"
#include "MinImage.h"
#include "PairCutoff.h"
#ifdef USE_HIGHWAY
#include "DistanceHwy.h"
#endif

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

#include "../../backend/Macros.h"

#ifdef USE_OPENMP
#include <omp.h>
#endif

#ifdef USE_HIGHS
#include "Highs.h"
#endif

namespace aux {

namespace {

#ifdef USE_HIGHWAY
static_assert(gpr::hwy_kernels::kMinPairDistanceSq ==
                  Distance::kMinPairDistanceSq,
              "Distance and DistanceHwy minimum pair-distance floor mismatch");
#endif

[[nodiscard]] inline double safeInverseDistanceFromSq(double r2) noexcept
{
    return 1.0 / std::sqrt(r2 < Distance::kMinPairDistanceSq
                               ? Distance::kMinPairDistanceSq
                               : r2);
}

// 1/(l*l) for a positive finite square. A zero or underflowed square is
// +infinity, and infinity times a zero inverse-distance difference is NaN
// on the Gram diagonal. +/-infinity contributes nothing. NaN stays NaN.
[[nodiscard]] inline double inverseSquaredLengthscale(double l) noexcept
{
    const double l2 = l * l;
    if (l2 > 0.0 && std::isfinite(l2)) return 1.0 / l2;
    if (!std::isfinite(l)) {
        return std::isnan(l) ? std::numeric_limits<double>::quiet_NaN() : 0.0;
    }
    constexpr double kMinLength = 1.0e-150;
    return 1.0 / (kMinLength * kMinLength);
}

// Finite r^2 uses the original 1/sqrt, which matches the Highway kernel.
// A finite component whose square overflowed is scaled so 1/r stays finite.
[[nodiscard]] inline double inverseFromDisplacement(const double dr[3]) noexcept
{
    const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
    if (std::isfinite(r2) || !std::isfinite(dr[0]) || !std::isfinite(dr[1]) ||
        !std::isfinite(dr[2])) {
        return safeInverseDistanceFromSq(r2);
    }
    const double m =
        std::max(std::abs(dr[0]), std::max(std::abs(dr[1]), std::abs(dr[2])));
    const double sx = dr[0] / m;
    const double sy = dr[1] / m;
    const double sz = dr[2] / m;
    const double unit = std::sqrt(sx * sx + sy * sy + sz * sz);
    if (!(unit > 0.0) || !std::isfinite(m))
        return 1.0 / Distance::kMinPairDistance;
    return (1.0 / m) / unit;
}

[[nodiscard]] inline double inverseImage(const gpr::geometry::PairBox& box,
                                         const Eigen::Vector3d& from,
                                         const Eigen::Vector3d& to) noexcept
{
    const Eigen::Vector3d dr = box.displacement(from, to);
    return inverseFromDisplacement(dr.data());
}

// A 1 x N type row names the atoms. Trailing channel columns are ignored.
// An empty or non-row type falls back to the packed column count.
[[nodiscard]] inline Eigen::Index atomsInPackedRow(
    const gpr::FieldMatrixIdx& types, Eigen::Index cols)
{
    const Eigen::Index from_cols = cols / 3;
    if (types.rows() == 1 && types.cols() == types.size() && types.size() > 0 &&
        from_cols >= types.size()) {
        return types.size();
    }
    return from_cols;
}

void requireTypeRow(const gpr::FieldMatrixIdx& types,
                    const gpr::FieldMatrixi& pairtype, const char* what)
{
    if (types.size() == 0) return;
    if (types.rows() < 1 || types.cols() < types.size())
        throw std::invalid_argument(what);
    const Eigen::Index rows = pairtype.rows();
    const Eigen::Index cols = pairtype.cols();
    for (Eigen::Index i = 0; i < types.cols(); ++i) {
        const auto t = static_cast<Eigen::Index>(types(0, i));
        if (t >= rows || t >= cols) {
            throw std::invalid_argument(
                "atom type index is outside the pair-type map");
        }
    }
}

// Atoms the coordinate rows can actually index. One moving atom needs no
// pair. A shorter multiple of three is a subset of the moving set.
[[nodiscard]] Eigen::Index movingAtomsInCoordinateRows(
    const gpr::AtomsConfiguration& conf, Eigen::Index cols_a,
    Eigen::Index cols_b)
{
    const Eigen::Index listed = conf.atoms_mov.type.size();
    if (listed <= 1) return listed;
    const Eigen::Index width = cols_a < cols_b ? cols_a : cols_b;
    const Eigen::Index fit = width / 3;
    if (fit >= listed) return listed;
    if (fit > 0 && width % 3 == 0) return fit;
    return listed;
}

void requireDistanceGeometry(const gpr::Coord& x1, const gpr::Coord& x2,
                             const gpr::AtomsConfiguration& conf)
{
    const Eigen::Index n_mov = conf.atoms_mov.type.size();
    const auto row_ok = [&](Eigen::Index cols) {
        if (n_mov <= 1) return true;
        if (cols / 3 >= n_mov) return true;
        return cols > 0 && cols % 3 == 0;
    };
    const bool type_lists_atoms = conf.atoms_mov.type.rows() >= n_mov ||
                                  conf.atoms_mov.type.cols() >= n_mov;
    if (n_mov > 1 && (conf.atoms_mov.type.rows() < 1 || !type_lists_atoms ||
                      !row_ok(x1.cols()) || !row_ok(x2.cols()))) {
        throw std::invalid_argument(
            "distance rows do not contain every moving coordinate");
    }
    const Eigen::Index n_fro = conf.atoms_froz_active.type.size();
    if (n_fro > 0 && (conf.atoms_froz_active.type.rows() < 1 ||
                      conf.atoms_froz_active.type.cols() < n_fro ||
                      conf.atoms_froz_active.positions.size() / 3 < n_fro)) {
        throw std::invalid_argument(
            "frozen positions do not contain every active frozen atom");
    }
    requireTypeRow(conf.atoms_mov.type, conf.pairtype,
                   "moving atom types must be one index per atom");
    requireTypeRow(conf.atoms_froz_active.type, conf.pairtype,
                   "frozen atom types must be one index per atom");
}

// Move atoms 1..n-1 onto the image nearest atom 0. A displacement that
// already equals the Cartesian difference is left untouched.
void unwrapOntoFirstAtom(gpr::Coord& row, Eigen::Index n_atoms,
                         const gpr::geometry::PairBox& box)
{
    if (!box.periodic() || n_atoms < 2 || row.rows() < 1 ||
        row.cols() / 3 < n_atoms ||
        n_atoms > static_cast<Eigen::Index>(
                      std::numeric_limits<gpr::Index_t>::max())) {
        return;
    }
    const Eigen::Vector3d origin = gpr::coord::at(row, 0, 0);
    for (Eigen::Index atom = 1; atom < n_atoms; ++atom) {
        const Eigen::Vector3d here = gpr::coord::at(row, 0, atom);
        const Eigen::Vector3d raw = here - origin;
        const Eigen::Vector3d mic = box.displacement(origin, here);
        if ((mic - raw).squaredNorm() != 0.0) {
            gpr::coord::set(row, 0, static_cast<gpr::Index_t>(atom),
                            origin + mic);
        }
    }
}

}  // namespace

std::pair<gpr::Coord, gpr::FieldMatrixIdx> get_canonical_configuration(
    const gpr::Coord& x_in, const gpr::FieldMatrixIdx& types_in)
{
    const Eigen::Index num_atoms = types_in.size();
    if (num_atoms == 0) {
        return {gpr::Coord(), gpr::FieldMatrixIdx()};
    }
    if (num_atoms > static_cast<Eigen::Index>(
                        std::numeric_limits<gpr::Index_t>::max()) ||
        x_in.rows() < 1 || x_in.cols() / 3 < num_atoms || types_in.rows() < 1 ||
        types_in.cols() < num_atoms) {
        throw std::invalid_argument(
            "canonical configuration rows do not contain every atom");
    }

    std::vector<AtomSignature> atom_signatures(num_atoms);

    // For each atom, compute its signature
    for (Eigen::Index i = 0; i < num_atoms; ++i) {
        atom_signatures[i].original_index = i;
        atom_signatures[i].type = types_in(0, i);

        // The signature is the vector of inverse distances to all other atoms
        for (Eigen::Index j = 0; j < num_atoms; ++j) {
            if (i == j) continue;
            double r_ij =
                (gpr::coord::at(x_in, 0, i) - gpr::coord::at(x_in, 0, j))
                    .norm();
            // Coincident atoms would divide by zero. Record infinity rather
            // than dropping the entry: dropping made the signature shorter for
            // exactly those atoms, and operator< compares the vectors
            // lexicographically, so an atom's rank depended on how many
            // near-coincident neighbours it had rather than on its geometry.
            // Every atom now contributes num_atoms - 1 entries, so the
            // canonical order is well defined for degenerate input too. No
            // physically valid configuration reaches this branch -- nuclei do
            // not sit 1e-9 apart -- so the ordering is unchanged in practice.
            atom_signatures[i].signature_vec.push_back(
                r_ij > 1e-9 ? 1.0 / r_ij
                            : std::numeric_limits<double>::infinity());
        }
        // Sort the signature vector itself to make it invariant to the ordering
        // of other atoms
        std::sort(atom_signatures[i].signature_vec.begin(),
                  atom_signatures[i].signature_vec.end());
    }

    // Sort the atoms based on their type and signature
    std::sort(atom_signatures.begin(), atom_signatures.end());

    // Create the new canonical configuration based on the sorted order
    gpr::Coord x_canonical;
    x_canonical.resize(1, num_atoms * 3);
    gpr::FieldMatrixIdx types_canonical(1, num_atoms);

    for (Eigen::Index i = 0; i < num_atoms; ++i) {
        gpr::Index_t old_index = atom_signatures[i].original_index;
        gpr::coord::set(x_canonical, 0, i, gpr::coord::at(x_in, 0, old_index));
        types_canonical(0, i) = types_in(0, old_index);
    }

    return {x_canonical, types_canonical};
}

namespace {

// Kuhn-Munkres maximum-weight matching on the negated costs, i.e. the
// minimum-cost assignment. Returns xy[i] = column matched to row i, or an
// empty vector when the input is not a finite square matrix or no perfect
// matching was reached.
//
// Tightness is tested against a tolerance scaled by the largest magnitude in
// the matrix. An absolute tolerance silently misses tight edges once the costs
// are large, and a missed tight edge makes the slack `delta` come out at zero,
// which leaves the augmenting loop spinning without ever changing the
// potentials.
std::vector<int> hungarian_assignment(const Eigen::MatrixXd& cost_matrix)
{
    const int n = static_cast<int>(cost_matrix.rows());
    if (n == 0) return {};
    if (cost_matrix.cols() != n || !cost_matrix.allFinite()) return {};

    const Eigen::MatrixXd costs = -cost_matrix;
    const double scale = std::max(1.0, cost_matrix.cwiseAbs().maxCoeff());
    const double tight_tol = scale * 1e-9;

    Eigen::VectorXd lx = costs.rowwise().maxCoeff();
    Eigen::VectorXd ly = Eigen::VectorXd::Zero(n);
    std::vector<int> xy(n, -1);
    std::vector<int> yx(n, -1);
    std::vector<bool> S(n), T(n);

    auto match = [&](int u, auto& self) -> bool {
        S[u] = true;
        for (int v = 0; v < n; ++v) {
            if (!T[v] && std::abs(lx(u) + ly(v) - costs(u, v)) < tight_tol) {
                T[v] = true;
                if (yx[v] == -1 || self(yx[v], self)) {
                    yx[v] = u;
                    xy[u] = v;
                    return true;
                }
            }
        }
        return false;
    };

    for (int i = 0; i < n; ++i) {
        // Each pass either augments or relaxes the potentials by delta > 0,
        // which admits at least one new tight edge, so n rounds suffice. The
        // bound guards against a non-positive delta arising from rounding; it
        // is not part of the algorithm.
        for (int pass = 0; pass <= n; ++pass) {
            std::fill(S.begin(), S.end(), false);
            std::fill(T.begin(), T.end(), false);
            if (match(i, match)) break;

            double delta = std::numeric_limits<double>::max();
            for (int u = 0; u < n; ++u) {
                if (!S[u]) continue;
                for (int v = 0; v < n; ++v) {
                    if (!T[v])
                        delta = std::min(delta, lx(u) + ly(v) - costs(u, v));
                }
            }
            if (!(delta > 0.0) || delta == std::numeric_limits<double>::max()) {
                return {};
            }

            for (int j = 0; j < n; ++j) {
                if (S[j]) lx(j) -= delta;
                if (T[j]) ly(j) += delta;
            }
        }
        if (xy[i] == -1) return {};
    }

    return xy;
}

}  // namespace

double solve_assignment_problem(const Eigen::MatrixXd& cost_matrix)
{
    const int n = static_cast<int>(cost_matrix.rows());
    if (n == 0) return 0.0;

    const std::vector<int> xy = hungarian_assignment(cost_matrix);
    if (xy.empty()) return std::numeric_limits<double>::infinity();

    double min_cost = 0.0;
    for (int i = 0; i < n; ++i)
        min_cost += cost_matrix(i, xy[i]);
    return min_cost;
}

std::vector<int> solve_assignment_indices(const Eigen::MatrixXd& cost_matrix)
{
    return hungarian_assignment(cost_matrix);
}

#ifdef USE_HIGHS
// NOTE(rg):: Weirdly this is slower and spikier than the basic implementation
// above
double solve_assignment_problem_highs(const Eigen::MatrixXd& cost_matrix)
{
    const int n = cost_matrix.rows();
    if (n == 0) return 0.0;
    if (cost_matrix.cols() != n || !cost_matrix.allFinite()) {
        return std::numeric_limits<double>::infinity();
    }

    // 1. Create a HiGHS instance
    Highs highs;
    highs.setOptionValue("output_flag", false);  // Suppress solver output

    // 2. Define the LP model
    HighsModel model;
    model.lp_.num_col_ = n * n;  // n*n variables x_ij
    model.lp_.num_row_ = 2 * n;  // 2*n constraints

    // 3. Define the objective function (costs)
    // The variables are flattened: x_00, x_01, ..., x_0(n-1), x_10, ...
    model.lp_.col_cost_.resize(n * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            model.lp_.col_cost_[i * n + j] = cost_matrix(i, j);
        }
    }

    // 4. Define variable bounds (0 <= x_ij <= 1)
    model.lp_.col_lower_.assign(n * n, 0.0);
    model.lp_.col_upper_.assign(n * n, 1.0);

    // 5. Define the constraints
    // All constraint right-hand-sides are 1.
    model.lp_.row_lower_.assign(2 * n, 1.0);
    model.lp_.row_upper_.assign(2 * n, 1.0);

    // The constraint matrix A is very sparse. We define it in column-major
    // format. Each variable x_ij appears in exactly two constraints: row i and
    // row n+j.
    model.lp_.a_matrix_.start_.resize(n * n + 1);
    model.lp_.a_matrix_.index_.resize(2 * n * n);
    model.lp_.a_matrix_.value_.resize(2 * n * n);

    int nz = 0;  // Non-zero counter
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int var_idx = i * n + j;
            model.lp_.a_matrix_.start_[var_idx] = nz;

            // Entry for the "sum over j" constraint (row i)
            model.lp_.a_matrix_.index_[nz] = i;
            model.lp_.a_matrix_.value_[nz] = 1.0;
            nz++;

            // Entry for the "sum over i" constraint (row n+j)
            model.lp_.a_matrix_.index_[nz] = n + j;
            model.lp_.a_matrix_.value_[nz] = 1.0;
            nz++;
        }
    }
    model.lp_.a_matrix_.start_[n * n] = nz;
    model.lp_.a_matrix_.format_ = MatrixFormat::kColwise;  // Specify format

    // 6. Solve the model
    highs.passModel(model);
    HighsStatus status = highs.run();

    // kOk only says the run did not error; an iteration or time limit also
    // reports kOk while leaving a non-optimal objective behind. Require an
    // optimal model status before trusting the value.
    if (status != HighsStatus::kOk ||
        highs.getModelStatus() != HighsModelStatus::kOptimal) {
        // Infinity, matching solve_assignment_problem's failure value.
        // Returning DBL_MAX instead made an unsolved assignment arrive at
        // dist_emd as a huge but finite distance, which propagates as data.
        return std::numeric_limits<double>::infinity();
    }

    // 7. Return the optimal objective value
    return highs.getInfo().objective_function_value;
}
#endif

double calculate_aligned_rmsd(const gpr::Coord& P, const gpr::Coord& Q)
{
    // P and Q are single configurations, 1 x 3N rows.
    if (P.cols() != Q.cols() || P.rows() < 1 || Q.rows() < 1) {
        // Structures must have the same number of atoms.
        return std::numeric_limits<double>::max();
    }
    const Eigen::VectorXd p = P.row(0).transpose();
    const Eigen::VectorXd q = Q.row(0).transpose();
    return rigidAlignedRmsd(q, p);
}

Distance::Distance() { }

Distance::~Distance() { }

void Distance::setFarFieldRadius(double radius)
{
    if (!(radius >= 0.0) || !std::isfinite(radius)) {
        throw std::invalid_argument(
            "far-field radius must be finite and non-negative");
    }
    far_field_radius_ = radius;
    clearCache();
}

void Distance::inverseDistancesToPoint(const double* data, Eigen::Index cols,
                                       Eigen::Index off, double fx, double fy,
                                       double fz, Eigen::Index n, double* out,
                                       const gpr::geometry::PairBox& box)
{
    const double from[3] = {fx, fy, fz};
#ifdef USE_HIGHWAY
    if (n >= kReciprocalSqrtVectorThreshold) {
        bool overflowed = false;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double* p = data + i * cols + off;
            double dr[3];
            box.displacement(from, p, dr);
            const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            out[i] = r2;
            overflowed = overflowed || !std::isfinite(r2);
        }
        if (!overflowed) {
            gpr::hwy_kernels::recip_sqrt_inplace(out, static_cast<int64_t>(n));
            return;
        }
        for (Eigen::Index i = 0; i < n; ++i) {
            const double* p = data + i * cols + off;
            double dr[3];
            box.displacement(from, p, dr);
            out[i] = inverseFromDisplacement(dr);
        }
        return;
    }
#endif
    // Fused: staging r^2 into the buffer and inverting it in a second pass
    // only pays once the inversion is vectorised. Below the threshold the
    // extra traversal and the call are pure cost.
    for (Eigen::Index i = 0; i < n; ++i) {
        const double* p = data + i * cols + off;
        double dr[3];
        box.displacement(from, p, dr);
        out[i] = inverseFromDisplacement(dr);
    }
}

void Distance::inverseDistancesBetween(const double* data, Eigen::Index cols,
                                       Eigen::Index off_a, Eigen::Index off_b,
                                       Eigen::Index n, double* out,
                                       const gpr::geometry::PairBox& box)
{
#ifdef USE_HIGHWAY
    if (n >= kReciprocalSqrtVectorThreshold) {
        bool overflowed = false;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double* pa = data + i * cols + off_a;
            const double* pb = data + i * cols + off_b;
            double dr[3];
            box.displacement(pb, pa, dr);
            const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            out[i] = r2;
            overflowed = overflowed || !std::isfinite(r2);
        }
        if (!overflowed) {
            gpr::hwy_kernels::recip_sqrt_inplace(out, static_cast<int64_t>(n));
            return;
        }
        for (Eigen::Index i = 0; i < n; ++i) {
            const double* pa = data + i * cols + off_a;
            const double* pb = data + i * cols + off_b;
            double dr[3];
            box.displacement(pb, pa, dr);
            out[i] = inverseFromDisplacement(dr);
        }
        return;
    }
#endif
    for (Eigen::Index i = 0; i < n; ++i) {
        const double* pa = data + i * cols + off_a;
        const double* pb = data + i * cols + off_b;
        double dr[3];
        box.displacement(pb, pa, dr);
        out[i] = inverseFromDisplacement(dr);
    }
}

void Distance::reciprocalSqrtInPlace(double* r2, Eigen::Index count)
{
#ifdef USE_HIGHWAY
    // Below a couple of vectors' worth the cross-TU dynamic dispatch costs
    // more than the vector arithmetic saves: measured, batches this small
    // regressed dist_at by around 30% on the no-frozen-atom fixtures while
    // the large ones gained 20-28%. The same threshold idiom guards the
    // accumulate kernel (n2 >= 8). Both arms are the same arithmetic, so the
    // branch cannot change a result.
    if (count >= kReciprocalSqrtVectorThreshold) {
        gpr::hwy_kernels::recip_sqrt_inplace(r2, static_cast<int64_t>(count));
        return;
    }
#endif
    for (Eigen::Index i = 0; i < count; ++i) {
        r2[i] = safeInverseDistanceFromSq(r2[i]);
    }
}

void Distance::buildInverseSquaredLengthscales(
    const gpr::FieldMatrixd& lengthscale, gpr::Index_t n_pt,
    gpr::FieldMatrixd& s2)
{
    const Eigen::Index n_given = lengthscale.size();
    if (n_given == 1) {
        // Scalar (non-ARD) lengthscale: one value shared by every registered
        // pairtype. Read through the flat pointer so a row- or column-vector
        // lengthscale behaves the same.
        const double l = *lengthscale.data();
        const double inv_sq = inverseSquaredLengthscale(l);
        s2.resize(1, static_cast<Eigen::Index>(n_pt));
        s2.setConstant(inv_sq);
        return;
    }
    s2.resize(1, n_given);
    for (Eigen::Index n = 0; n < n_given; ++n) {
        const double l = *(lengthscale.data() + n);
        *(s2.data() + n) = inverseSquaredLengthscale(l);
    }
}

/**
 * @brief Calculates the aligned Root Mean Square Deviation (RMSD) between
 * sets of configurations.
 */
void Distance::dist_rmsd(const gpr::Coord& x1, const gpr::Coord& x2,
                         const gpr::AtomsConfiguration& conf_info,
                         gpr::FieldMatrixd& dist)
{
    Eigen::Index n1 = x1.rows();  // Number of configurations in x1
    Eigen::Index n2 = x2.rows();  // Number of configurations in x2
    Eigen::Index num_cols = x1.cols();

    // Basic check for consistent atom numbers
    if (num_cols != x2.cols()) {
        // Or throw an exception for a more robust error handling
        dist.resize(0, 0);
        return;
    }

    const gpr::FieldMatrixIdx& types = conf_info.atoms_mov.type;
    const Eigen::Index n_atoms = types.size();
    const bool mic = gpr::geometry::cellIsMicLattice(conf_info.cell) &&
                     n_atoms >= 2 && num_cols / 3 >= n_atoms &&
                     (n1 > 0 || n2 > 0);
    const gpr::geometry::PairBox mic_box =
        mic ? gpr::geometry::PairBox(conf_info.cell) : gpr::geometry::PairBox();

    dist.resize(n1, n2);

    // The canonical form of each x2 row does not depend on n; canonicalising
    // inside the n loop repeated the whole O(N^2 log N) signature sort n1
    // times.
    std::vector<gpr::Coord> x2_canonical(static_cast<std::size_t>(n2));
    for (Eigen::Index m = 0; m < n2; ++m) {
        gpr::Coord q;
        q.resize(1, num_cols);
        for (Eigen::Index k = 0; k < num_cols; ++k) {
            q(0, k) = x2(m, k);
        }
        if (mic) unwrapOntoFirstAtom(q, n_atoms, mic_box);
        x2_canonical[static_cast<std::size_t>(m)] =
            get_canonical_configuration(q, types).first;
    }

    for (Eigen::Index n = 0; n < n1; ++n) {
        // Manually extract the n-th configuration (row) from x1 into a new
        // single-row Coord object 'p'.
        gpr::Coord p;
        p.resize(1, num_cols);
        for (Eigen::Index k = 0; k < num_cols; ++k) {
            p(0, k) = x1(n, k);
        }
        if (mic) unwrapOntoFirstAtom(p, n_atoms, mic_box);

        auto p_canonical_pair = get_canonical_configuration(p, types);

        for (Eigen::Index m = 0; m < n2; ++m) {
            // Calculate the aligned RMSD and store it in the distance matrix.
            dist(n, m) = calculate_aligned_rmsd(
                p_canonical_pair.first,
                x2_canonical[static_cast<std::size_t>(m)]);
        }
    }
}

void Distance::dist_max1Dlog(const gpr::Coord& x1, const gpr::Coord& x2,
                             const gpr::AtomsConfiguration& conf_info,
                             gpr::FieldMatrixd& dist)
{
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();
    const Eigen::Index N_mov =
        atomsInPackedRow(conf_info.atoms_mov.type, x1.cols());
    const Eigen::Index N_fro =
        atomsInPackedRow(conf_info.atoms_froz_active.type,
                         conf_info.atoms_froz_active.positions.cols());
    if (x2.cols() / 3 < N_mov) {
        throw std::invalid_argument(
            "log-distance rows do not contain every moving atom");
    }

    dist.resize(n1, n2);
    dist.setZero();
    const gpr::geometry::PairBox box(conf_info.cell);

    // Distances between moving atoms
    if (N_mov > 1) {
        for (Eigen::Index i = 0; i < N_mov - 1; ++i) {
            for (Eigen::Index j = i + 1; j < N_mov; ++j) {
                for (Eigen::Index n = 0; n < n1; ++n) {
                    double r_ij_1 = box.displacement(gpr::coord::at(x1, n, i),
                                                     gpr::coord::at(x1, n, j))
                                        .norm();
                    for (Eigen::Index m = 0; m < n2; ++m) {
                        double r_ij_2 =
                            box.displacement(gpr::coord::at(x2, m, i),
                                             gpr::coord::at(x2, m, j))
                                .norm();
                        // Coincident atoms make the ratio 0/0 or x/0. The
                        // resulting NaN loses the `tmp > dist` comparison
                        // silently and a wrong finite distance is kept, so
                        // saturate to infinity instead.
                        const double tmp =
                            (r_ij_1 > 0. && r_ij_2 > 0.)
                                ? std::fabs(std::log(r_ij_2 / r_ij_1))
                                : std::numeric_limits<double>::infinity();
                        if (tmp > dist(n, m)) dist(n, m) = tmp;
                    }
                }
            }
        }
    }

    // Distances from moving atoms to active frozen atoms
    if (N_fro > 0) {
        for (Eigen::Index j = 0; j < N_mov; ++j) {
            for (Eigen::Index i = 0; i < N_fro; ++i) {
                Eigen::Vector3d froz_pos =
                    gpr::coord::at(conf_info.atoms_froz_active.positions, 0, i);
                for (Eigen::Index n = 0; n < n1; ++n) {
                    double r_ij_1 =
                        box.displacement(froz_pos, gpr::coord::at(x1, n, j))
                            .norm();
                    for (Eigen::Index m = 0; m < n2; ++m) {
                        double r_ij_2 =
                            box.displacement(froz_pos, gpr::coord::at(x2, m, j))
                                .norm();
                        // Coincident atoms make the ratio 0/0 or x/0. The
                        // resulting NaN loses the `tmp > dist` comparison
                        // silently and a wrong finite distance is kept, so
                        // saturate to infinity instead.
                        const double tmp =
                            (r_ij_1 > 0. && r_ij_2 > 0.)
                                ? std::fabs(std::log(r_ij_2 / r_ij_1))
                                : std::numeric_limits<double>::infinity();
                        if (tmp > dist(n, m)) dist(n, m) = tmp;
                    }
                }
            }
        }
    }
}

double Distance::range_at(const gpr::Coord& positions,
                          const gpr::AtomsConfiguration& conf_info,
                          const gpr::FieldMatrixd& lengthscale)
{
    const Eigen::Index dimensions = 3 * conf_info.atoms_mov.type.size();
    if (positions.cols() < dimensions)
        throw std::invalid_argument(
            "distance range requires all moving coordinates");
    if (positions.rows() == 0) return 0.0;
    if (!positions.leftCols(dimensions).allFinite())
        return std::numeric_limits<double>::quiet_NaN();

    std::map<std::vector<double>, Eigen::Index> seen;
    gpr::Coord unique(positions.rows(), dimensions);
    Eigen::Index count = 0;
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        std::vector<double> key(static_cast<std::size_t>(dimensions));
        for (Eigen::Index column = 0; column < dimensions; ++column)
            key[static_cast<std::size_t>(column)] = positions(row, column);
        if (seen.emplace(std::move(key), count).second)
            unique.row(count++) = positions.row(row).head(dimensions);
    }
    unique.conservativeResize(count, Eigen::NoChange);
    gpr::FieldMatrixd distances;
    dist_at(unique, unique, conf_info, lengthscale, distances);
    return distances.size() == 0 ? 0.0 : distances.maxCoeff();
}

namespace {

void addFarDipole(const double* x1, Eigen::Index x1_cols, Eigen::Index n1,
                  const double* x2, Eigen::Index x2_cols, Eigen::Index n2,
                  Eigen::Index atom, const double* frozen,
                  Eigen::Index n_frozen, const gpr::AtomsConfiguration& conf,
                  const gpr::FieldMatrixd& s2,
                  const gpr::geometry::PairBox& box, double radius, double sign,
                  gpr::FieldMatrixd* total,
                  std::vector<gpr::FieldMatrixd>* per_type)
{
    if (!(radius > 0.0) || n1 == 0 || n_frozen == 0) return;
    const double* centre = farFieldCentre(conf, atom);
    const Eigen::Index n_pt = s2.cols();
    std::vector<std::array<double, 9>> tensor(static_cast<std::size_t>(n_pt));
    bool any = false;
    for (Eigen::Index i = 0; i < n_frozen; ++i) {
        const double* source = frozen + 3 * i;
        if (!farFromCentre(box, centre, source, radius)) continue;
        const gpr::Index_t pt = conf.pairtype(conf.atoms_froz_active.type(0, i),
                                              conf.atoms_mov.type(0, atom));
        if (pt == static_cast<gpr::Index_t>(EMPTY) ||
            static_cast<Eigen::Index>(pt) >= n_pt)
            continue;
        double r[3];
        box.displacement(source, centre, r);
        const double two_s2 = 2.0 * s2(0, static_cast<Eigen::Index>(pt));
        double block[3][3];
        for (int a = 0; a < 9; ++a)
            block[a / 3][a % 3] = tensor[static_cast<std::size_t>(pt)][a];
        addFarSource(block, r, two_s2);
        for (int a = 0; a < 9; ++a)
            tensor[static_cast<std::size_t>(pt)][a] = block[a / 3][a % 3];
        any = true;
    }
    if (!any) return;
    for (Eigen::Index n = 0; n < n1; ++n) {
        const double* left = x1 + n * x1_cols + 3 * atom;
        for (Eigen::Index m = 0; m < n2; ++m) {
            const double* right = x2 + m * x2_cols + 3 * atom;
            double delta[3];
            farFieldDifference(box, centre, left, right, delta);
            for (Eigen::Index pt = 0; pt < n_pt; ++pt) {
                const auto& stored = tensor[static_cast<std::size_t>(pt)];
                double block[3][3];
                for (int a = 0; a < 9; ++a)
                    block[a / 3][a % 3] = stored[a];
                const double quad = sign * farQuadratic(block, delta);
                if (quad == 0.0) continue;
                if (total != nullptr) (*total)(n, m) += quad;
                if (per_type != nullptr)
                    (*per_type)[static_cast<std::size_t>(pt)](n, m) += quad;
            }
        }
    }
}

}  // namespace

void Distance::dist_at(const gpr::Coord& x1, const gpr::Coord& x2,
                       const gpr::AtomsConfiguration& conf_info,
                       const gpr::FieldMatrixd& lengthscale,
                       gpr::FieldMatrixd& dist, bool take_sqrt)
{
    requireDistanceGeometry(x1, x2, conf_info);
    // A pair cutoff uses the radial assembly. A far-field radius uses
    // the radial list only when that list was requested. The direct
    // loop, including the dipole outside the radius, is the default.
    if (selectsRadialFarField(conf_info)) {
        if (radial_far_field_list_) ++radial_list_entries_;
        dist = gpr::FieldMatrixd::Zero(x1.rows(), x2.rows());
        for (const auto& part: gpr::radialPairSquaredDistances(
                 x1, x2, conf_info, lengthscale, far_field_radius_))
            dist += part;
        if (take_sqrt) dist = dist.array().sqrt().matrix();
        return;
    }
    // Cell construction is shared by every pair in this distance batch.
    const gpr::geometry::PairBox box(conf_info.cell);
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();
    Eigen::Index N_mov =
        movingAtomsInCoordinateRows(conf_info, x1.cols(), x2.cols());
    Eigen::Index N_fro = conf_info.atoms_froz_active.type.size();
    gpr::FieldMatrixd s2;

    dist.resize(n1, n2);
    dist.setZero();

    buildInverseSquaredLengthscales(lengthscale, conf_info.n_pt, s2);

    // Replace gpr::coord::at(x, row, col) chains -- which return
    // Eigen::Vector3d by value and run through Eigen's expression
    // templates -- with raw pointer arithmetic. The Eigen .norm()
    // expression chain is the hot path here: cachegrind on a dense
    // molecular fixture attributes 19.4 % of all instructions to
    // Distance.cpp, with the bulk in EigenHelpers.h +
    // DenseCoeffsBase.h indexing
    // overhead. Direct pointer access skips the Vector3d construction
    // and operator- expression-template machinery; the math is
    // identical (dx=p2j[0]-p2i[0]; dy=...; dz=...; norm = sqrt(dx*dx +
    // dy*dy + dz*dz)). Storage layout: gpr::coord uses row-major-of-
    // packed-3D (mat.data() + row * mat.cols() + 3 * col gives the
    // Vector3d start, mirroring gpr::coord::at(mat, row, col)).
    const double* const x1_data = x1.data();
    const Eigen::Index x1_cols = x1.cols();
    const double* const x2_data = x2.data();
    const Eigen::Index x2_cols = x2.cols();

    // Distances between moving atoms
    if (N_mov > 1) {
        scratch_invr2_.assign(n2, 0.0);
        auto& invr2 = scratch_invr2_;
        for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
            for (Eigen::Index i = j + 1; i < N_mov; ++i) {
                const gpr::Index_t pt =
                    conf_info.pairtype(conf_info.atoms_mov.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!isActivePairtype(pt, s2.cols())) continue;
                double s2_val = s2(0, pt);
                double two_s2 = 2. * s2_val;
                const Eigen::Index x2_off_j = 3 * j;
                const Eigen::Index x2_off_i = 3 * i;
                // Accumulate r^2 first, then invert the whole batch in one
                // vectorised pass. The reciprocal square root is the expensive
                // part of this assembly and was being evaluated one element at
                // a time; the r^2 arithmetic is cheap and tolerates the
                // strided loads. Bit-identical: sqrt and divide are correctly
                // rounded under IEEE-754.
                inverseDistancesBetween(x2_data, x2_cols, x2_off_j, x2_off_i,
                                        n2, invr2.data(), box);
                const Eigen::Index x1_off_j = 3 * j;
                const Eigen::Index x1_off_i = 3 * i;
                // Same batching for x1: r^2 in a cheap strided pass, then one
                // vectorised reciprocal-sqrt, so the accumulation loop below
                // only reads a value.
                scratch_invr1_.resize(static_cast<std::size_t>(n1));
                inverseDistancesBetween(x1_data, x1_cols, x1_off_j, x1_off_i,
                                        n1, scratch_invr1_.data(), box);
                const double* const invr1 = scratch_invr1_.data();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (n1 >= 4096 && \
                                                  omp_get_max_threads() > 1)
#endif
                for (Eigen::Index n = 0; n < n1; ++n) {
                    const double invr_ij_1 = invr1[n];
#ifdef USE_HIGHWAY
                    if (n2 >= 8) {
                        gpr::hwy_kernels::accumulate_invr_diff_sq(
                            dist.data() + n * n2, invr2.data(), invr_ij_1,
                            two_s2, n2);
                    } else {
#endif
                        for (Eigen::Index m = 0; m < n2; ++m) {
                            double invr_diff = invr_ij_1 - invr2[m];
                            dist(n, m) += two_s2 * invr_diff * invr_diff;
                        }
#ifdef USE_HIGHWAY
                    }
#endif
                }
            }
        }
    }

    // Distances from moving atoms to active frozen atoms
    if (N_fro > 0) {
        scratch_invr2_.assign(n2, 0.0);
        auto& invr2 = scratch_invr2_;
        const double* const froz_data =
            conf_info.atoms_froz_active.positions.data();
        for (Eigen::Index j = 0; j < N_mov; ++j) {
            for (Eigen::Index i = 0; i < N_fro; ++i) {
                // Frozen position is taken from atoms_froz_active.positions
                // at row 0, column i. gpr::coord::at(mat, 0, i) maps to
                // mat.data() + 3 * i (row-major-packed-3D, row=0).
                const double* froz_pos = froz_data + 3 * i;
                const double fx = froz_pos[0];
                const double fy = froz_pos[1];
                const double fz = froz_pos[2];
                const gpr::Index_t pt =
                    conf_info.pairtype(conf_info.atoms_froz_active.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!isActivePairtype(pt, s2.cols())) continue;
                if (far_field_radius_ > 0.0 && n1 > 0 &&
                    farFromCentre(box, farFieldCentre(conf_info, j), froz_pos,
                                  far_field_radius_))
                    continue;
                double s2_val = s2(0, pt);
                double two_s2 = 2. * s2_val;
                const Eigen::Index x2_off_j = 3 * j;
                // r^2 first, then one vectorised reciprocal-sqrt pass; see
                // the moving-moving block above.
                inverseDistancesToPoint(x2_data, x2_cols, x2_off_j, fx, fy, fz,
                                        n2, invr2.data(), box);
                const Eigen::Index x1_off_j = 3 * j;
                // r^2 then one vectorised pass; see the moving-moving block.
                scratch_invr1_.resize(static_cast<std::size_t>(n1));
                inverseDistancesToPoint(x1_data, x1_cols, x1_off_j, fx, fy, fz,
                                        n1, scratch_invr1_.data(), box);
                const double* const invr1 = scratch_invr1_.data();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (n1 >= 4096 && \
                                                  omp_get_max_threads() > 1)
#endif
                for (Eigen::Index n = 0; n < n1; ++n) {
                    const double invr_ij_1 = invr1[n];
#ifdef USE_HIGHWAY
                    if (n2 >= 8) {
                        gpr::hwy_kernels::accumulate_invr_diff_sq(
                            dist.data() + n * n2, invr2.data(), invr_ij_1,
                            two_s2, n2);
                    } else {
#endif
                        for (Eigen::Index m = 0; m < n2; ++m) {
                            double invr_diff = invr_ij_1 - invr2[m];
                            dist(n, m) += two_s2 * invr_diff * invr_diff;
                        }
#ifdef USE_HIGHWAY
                    }
#endif
                }
            }
            if (far_field_radius_ > 0.0) {
                addFarDipole(x1_data, x1_cols, n1, x2_data, x2_cols, n2, j,
                             froz_data, N_fro, conf_info, s2, box,
                             far_field_radius_, 1.0, &dist, nullptr);
            }
        }
    }

    if (take_sqrt) {
        Eigen::Map<Eigen::ArrayXd>(dist.data(), dist.size()) =
            Eigen::Map<Eigen::ArrayXd>(dist.data(), dist.size()).sqrt();
    }
}

void Distance::dist_at_vec(const gpr::Coord& x1, const gpr::Coord& x2,
                           const gpr::AtomsConfiguration& conf_info,
                           const gpr::FieldMatrixd& lengthscale,
                           std::vector<gpr::FieldMatrixd>& dist)
{
    requireDistanceGeometry(x1, x2, conf_info);
    if (selectsRadialFarField(conf_info)) {
        if (radial_far_field_list_) ++radial_list_entries_;
        dist = gpr::radialPairSquaredDistances(x1, x2, conf_info, lengthscale,
                                               far_field_radius_);
        for (auto& part: dist)
            part = -part;
        return;
    }
    const gpr::geometry::PairBox box(conf_info.cell);
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();
    Eigen::Index N_mov =
        movingAtomsInCoordinateRows(conf_info, x1.cols(), x2.cols());
    Eigen::Index N_fro = conf_info.atoms_froz_active.type.size();
    gpr::FieldMatrixd s2;

    buildInverseSquaredLengthscales(lengthscale, conf_info.n_pt, s2);

    // One output block per lengthscale. Sizing by s2 rather than by n_pt keeps
    // dist[pt] in range when an ARD lengthscale disagrees with conf_info.n_pt;
    // the isActivePairtype bound below indexes both.
    dist.resize(static_cast<std::size_t>(s2.cols()));
    for (std::size_t n = 0; n < dist.size(); ++n) {
        dist[n].resize(n1, n2);
        dist[n].setZero();
    }

    const double* const x1_data = x1.data();
    const Eigen::Index x1_cols = x1.cols();
    const double* const x2_data = x2.data();
    const Eigen::Index x2_cols = x2.cols();

    // Distances between moving atoms
    if (N_mov > 1) {
        scratch_invr2_.assign(n2, 0.0);
        auto& invr2 = scratch_invr2_;
        for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
            for (Eigen::Index i = j + 1; i < N_mov; ++i) {
                gpr::Index_t pt =
                    conf_info.pairtype(conf_info.atoms_mov.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!isActivePairtype(pt, s2.cols())) continue;
                double s2_val = s2(0, pt);
                double two_s2 = 2. * s2_val;
                const Eigen::Index x2_off_j = 3 * j;
                const Eigen::Index x2_off_i = 3 * i;
                // Accumulate r^2 first, then invert the whole batch in one
                // vectorised pass. The reciprocal square root is the expensive
                // part of this assembly and was being evaluated one element at
                // a time; the r^2 arithmetic is cheap and tolerates the
                // strided loads. Bit-identical: sqrt and divide are correctly
                // rounded under IEEE-754.
                inverseDistancesBetween(x2_data, x2_cols, x2_off_j, x2_off_i,
                                        n2, invr2.data(), box);
                const Eigen::Index x1_off_j = 3 * j;
                const Eigen::Index x1_off_i = 3 * i;
                // Same batching for x1: r^2 in a cheap strided pass, then one
                // vectorised reciprocal-sqrt, so the accumulation loop below
                // only reads a value.
                scratch_invr1_.resize(static_cast<std::size_t>(n1));
                inverseDistancesBetween(x1_data, x1_cols, x1_off_j, x1_off_i,
                                        n1, scratch_invr1_.data(), box);
                const double* const invr1 = scratch_invr1_.data();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (n1 >= 4096 && \
                                                  omp_get_max_threads() > 1)
#endif
                for (Eigen::Index n = 0; n < n1; ++n) {
                    const double invr_ij_1 = invr1[n];
#ifdef USE_HIGHWAY
                    if (n2 >= 8) {
                        gpr::hwy_kernels::accumulate_invr_diff_sq(
                            dist[pt].data() + n * n2, invr2.data(), invr_ij_1,
                            -two_s2, n2);
                    } else {
#endif
                        for (Eigen::Index m = 0; m < n2; ++m) {
                            double invr_diff = invr_ij_1 - invr2[m];
                            dist[pt](n, m) -= two_s2 * invr_diff * invr_diff;
                        }
#ifdef USE_HIGHWAY
                    }
#endif
                }
            }
        }
    }

    // Distances from moving atoms to active frozen atoms
    if (N_fro > 0) {
        scratch_invr2_.assign(n2, 0.0);
        auto& invr2 = scratch_invr2_;
        const double* const froz_data =
            conf_info.atoms_froz_active.positions.data();
        for (Eigen::Index j = 0; j < N_mov; ++j) {
            for (Eigen::Index i = 0; i < N_fro; ++i) {
                const double* froz_pos = froz_data + 3 * i;
                const double fx = froz_pos[0];
                const double fy = froz_pos[1];
                const double fz = froz_pos[2];
                gpr::Index_t pt =
                    conf_info.pairtype(conf_info.atoms_froz_active.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!isActivePairtype(pt, s2.cols())) continue;
                if (far_field_radius_ > 0.0 && n1 > 0 &&
                    farFromCentre(box, farFieldCentre(conf_info, j), froz_pos,
                                  far_field_radius_))
                    continue;
                double s2_val = s2(0, pt);
                double two_s2 = 2. * s2_val;
                const Eigen::Index x2_off_j = 3 * j;
                // r^2 first, then one vectorised reciprocal-sqrt pass; see
                // the moving-moving block above.
                inverseDistancesToPoint(x2_data, x2_cols, x2_off_j, fx, fy, fz,
                                        n2, invr2.data(), box);
                const Eigen::Index x1_off_j = 3 * j;
                // r^2 then one vectorised pass; see the moving-moving block.
                scratch_invr1_.resize(static_cast<std::size_t>(n1));
                inverseDistancesToPoint(x1_data, x1_cols, x1_off_j, fx, fy, fz,
                                        n1, scratch_invr1_.data(), box);
                const double* const invr1 = scratch_invr1_.data();
#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (n1 >= 4096 && \
                                                  omp_get_max_threads() > 1)
#endif
                for (Eigen::Index n = 0; n < n1; ++n) {
                    const double invr_ij_1 = invr1[n];
#ifdef USE_HIGHWAY
                    if (n2 >= 8) {
                        gpr::hwy_kernels::accumulate_invr_diff_sq(
                            dist[pt].data() + n * n2, invr2.data(), invr_ij_1,
                            -two_s2, n2);
                    } else {
#endif
                        for (Eigen::Index m = 0; m < n2; ++m) {
                            double invr_diff = invr_ij_1 - invr2[m];
                            dist[pt](n, m) -= two_s2 * invr_diff * invr_diff;
                        }
#ifdef USE_HIGHWAY
                    }
#endif
                }
            }
            if (far_field_radius_ > 0.0) {
                addFarDipole(x1_data, x1_cols, n1, x2_data, x2_cols, n2, j,
                             froz_data, N_fro, conf_info, s2, box,
                             far_field_radius_, -1.0, nullptr, &dist);
            }
        }
    }

    //    for(Eigen::Index n = 0; n < n1; ++n) {
    //        for(Eigen::Index m = 0; m < n2; ++m) {
    //            dist(n, m) = sqrt(dist(n, m));
    //        }
    //    }
}

void Distance::mindist_interatomic(const gpr::Coord& x,
                                   const gpr::AtomsConfiguration& conf_info,
                                   gpr::FieldMatrixd& dist)
{
    // Use clearer variable names and correct size calculations
    const auto num_configs = x.rows();
    const auto& frozen_pos = conf_info.atoms_froz_active.positions;
    const auto num_moving_atoms =
        atomsInPackedRow(conf_info.atoms_mov.type, x.cols());
    const auto num_frozen_atoms =
        atomsInPackedRow(conf_info.atoms_froz_active.type, frozen_pos.cols());

    // Handle the edge case of no moving atoms
    if (num_moving_atoms == 0) {
        dist.resize(0, 0);
        return;
    }

    dist.resize(num_configs, num_moving_atoms);
    dist.setConstant(std::numeric_limits<double>::infinity());
    const gpr::geometry::PairBox box(conf_info.cell);

    auto consider = [&](Eigen::Index row, Eigen::Index atom, double r) {
        double& slot = dist(row, atom);
        if (std::isnan(r)) {
            slot = std::numeric_limits<double>::quiet_NaN();
            return;
        }
        if (std::isnan(slot)) return;
        if (r < slot) slot = r;
    };

    // Loop over configurations first to improve memory access patterns
    // (cache-friendlier)
    for (Eigen::Index n = 0; n < num_configs; ++n) {
        // --- Distances between moving atoms for configuration 'n' ---
        if (num_moving_atoms > 1) {
            for (Eigen::Index i = 0; i < num_moving_atoms - 1; ++i) {
                for (Eigen::Index j = i + 1; j < num_moving_atoms; ++j) {
                    const double r_ij =
                        box.displacement(gpr::coord::at(x, n, i),
                                         gpr::coord::at(x, n, j))
                            .norm();

                    // A NaN distance poisons the atom. A later finite pair
                    // must not clear it: std::min keeps the finite slot
                    // because NaN < x is false.
                    consider(n, i, r_ij);
                    consider(n, j, r_ij);
                }
            }
        }

        // --- Distances from moving to frozen atoms for configuration 'n' ---
        if (num_frozen_atoms > 0) {
            for (Eigen::Index j = 0; j < num_moving_atoms;
                 ++j) {  // For each moving atom
                for (Eigen::Index i = 0; i < num_frozen_atoms;
                     ++i) {  // Check against each frozen atom
                    const double r_ij =
                        box.displacement(gpr::coord::at(frozen_pos, 0, i),
                                         gpr::coord::at(x, n, j))
                            .norm();

                    // Update the minimum distance ONLY for the current moving
                    // atom 'j'
                    consider(n, j, r_ij);
                }
            }
        }
    }
}

void Distance::dist_emd(const gpr::Coord& x1, const gpr::Coord& x2,
                        const gpr::AtomsConfiguration& conf_info,
                        gpr::FieldMatrixd& dist)
{
    Eigen::Index n1 = x1.rows();  // Number of configurations in x1
    Eigen::Index n2 = x2.rows();  // Number of configurations in x2
    Eigen::Index num_atoms = x1.cols() / 3;

    if (num_atoms != x2.cols() / 3) {
        dist.resize(0, 0);
        return;
    }

    dist.resize(n1, n2);
    const gpr::geometry::PairBox box(conf_info.cell);
    const gpr::FieldMatrixIdx& types = conf_info.atoms_mov.type;
    if (types.size() > num_atoms ||
        types.size() > static_cast<Eigen::Index>(
                           std::numeric_limits<gpr::Index_t>::max()) ||
        (types.size() > 0 &&
         (types.rows() < 1 || types.cols() < types.size()))) {
        throw std::invalid_argument(
            "EMD atom types do not index the coordinate rows");
    }

    // Group atom indices by type
    std::map<gpr::Index_t, std::vector<gpr::Index_t>> indices_by_type;
    for (Eigen::Index i = 0; i < types.size(); ++i) {
        indices_by_type[types(0, i)].push_back(i);
    }

    for (Eigen::Index n = 0; n < n1; ++n) {
        for (Eigen::Index m = 0; m < n2; ++m) {
            double max_of_avg_type_emds = 0.0;
            double total_emd_for_type = 0.0;

            // Calculate EMD for each atom type separately
            for (auto const& [type, indices]: indices_by_type) {
                int num_type_atoms = indices.size();
                if (num_type_atoms == 0) continue;

                // Build the cost matrix for this type
                Eigen::MatrixXd cost_matrix(num_type_atoms, num_type_atoms);
                for (int i = 0; i < num_type_atoms; ++i) {
                    for (int j = 0; j < num_type_atoms; ++j) {
                        gpr::Index_t atom_idx1 = indices[i];
                        gpr::Index_t atom_idx2 = indices[j];
                        const Eigen::Vector3d p1 =
                            gpr::coord::at(x1, n, atom_idx1);
                        const Eigen::Vector3d p2 =
                            gpr::coord::at(x2, m, atom_idx2);
                        cost_matrix(i, j) =
                            (p1.allFinite() && p2.allFinite())
                                ? box.displacement(p2, p1).norm()
                                : std::numeric_limits<double>::infinity();
                    }
                }

                // Solve the assignment problem for this atom type
#ifdef USE_HIGHS
                total_emd_for_type =
                    solve_assignment_problem_highs(cost_matrix);
#else
                total_emd_for_type = solve_assignment_problem(cost_matrix);
#endif
                // Calculate the AVERAGE displacement for THIS type
                double avg_emd_for_type = total_emd_for_type / num_type_atoms;

                // Keep track of the MAXIMUM average we've seen
                if (avg_emd_for_type > max_of_avg_type_emds) {
                    max_of_avg_type_emds = avg_emd_for_type;
                }
            }

            // NOTE(rg): This is now INTENSIVE, so on average no atom group
            // should move more than this amount
            dist(n, m) = max_of_avg_type_emds;
        }
    }
}

void Distance::cacheInverseDistances(const gpr::Coord& x1, const gpr::Coord& x2,
                                     const gpr::AtomsConfiguration& conf_info)
{
    requireDistanceGeometry(x1, x2, conf_info);
    cache_.clear();
    if (conf_info.pair_cutoff > 0.0) return;
    cache_.x1_cached = x1;
    cache_.x2_cached = x2;
    for (int i = 0; i < 9; ++i)
        cache_.cell_cached[i] = conf_info.cell[i];
    cache_.n1 = x1.rows();
    cache_.n2 = x2.rows();
    cache_.n_mov = movingAtomsInCoordinateRows(conf_info, x1.cols(), x2.cols());
    cache_.n_fro = conf_info.atoms_froz_active.type.size();
    cache_.n_pt = conf_info.n_pt;
    cache_.frozen_positions = conf_info.atoms_froz_active.positions;
    cache_.moving_types = conf_info.atoms_mov.type;
    cache_.frozen_types = conf_info.atoms_froz_active.type;
    cache_.pairtype_map = conf_info.pairtype;
    const gpr::geometry::PairBox box(conf_info.cell);

    Eigen::Index N_mov = cache_.n_mov;
    Eigen::Index N_fro = cache_.n_fro;
    Eigen::Index n1 = cache_.n1;
    Eigen::Index n2 = cache_.n2;

    // Moving-moving pairs
    if (N_mov > 1) {
        for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
            for (Eigen::Index i = j + 1; i < N_mov; ++i) {
                gpr::Index_t pt =
                    conf_info.pairtype(conf_info.atoms_mov.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!isActivePairtype(
                        pt, static_cast<Eigen::Index>(conf_info.n_pt)))
                    continue;
                cache_.pair_types.push_back(pt);

                std::vector<double> ir1(n1), ir2(n2);
                for (Eigen::Index n = 0; n < n1; ++n) {
                    ir1[n] = inverseImage(box, gpr::coord::at(x1, n, i),
                                          gpr::coord::at(x1, n, j));
                }
                for (Eigen::Index m = 0; m < n2; ++m) {
                    ir2[m] = inverseImage(box, gpr::coord::at(x2, m, i),
                                          gpr::coord::at(x2, m, j));
                }
                cache_.invr_x1.push_back(std::move(ir1));
                cache_.invr_x2.push_back(std::move(ir2));
            }
        }
    }

    // Moving-frozen pairs
    if (N_fro > 0) {
        for (Eigen::Index j = 0; j < N_mov; ++j) {
            for (Eigen::Index i = 0; i < N_fro; ++i) {
                Eigen::Vector3d froz_pos =
                    gpr::coord::at(conf_info.atoms_froz_active.positions, 0, i);
                gpr::Index_t pt =
                    conf_info.pairtype(conf_info.atoms_froz_active.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                if (!isActivePairtype(
                        pt, static_cast<Eigen::Index>(conf_info.n_pt)))
                    continue;
                cache_.pair_types.push_back(pt);

                std::vector<double> ir1(n1), ir2(n2);
                for (Eigen::Index n = 0; n < n1; ++n) {
                    ir1[n] =
                        inverseImage(box, froz_pos, gpr::coord::at(x1, n, j));
                }
                for (Eigen::Index m = 0; m < n2; ++m) {
                    ir2[m] =
                        inverseImage(box, froz_pos, gpr::coord::at(x2, m, j));
                }
                cache_.invr_x1.push_back(std::move(ir1));
                cache_.invr_x2.push_back(std::move(ir2));
            }
        }
    }

    cache_.valid = true;
}

void Distance::accumulateCachedSquaredDistances(
    const gpr::AtomsConfiguration& conf_info,
    const gpr::FieldMatrixd& lengthscale, gpr::FieldMatrixd& dist)
{
    const Eigen::Index n1 = cache_.n1;
    const Eigen::Index n2 = cache_.n2;

    dist.resize(n1, n2);
    dist.setZero();

    gpr::FieldMatrixd s2;
    buildInverseSquaredLengthscales(lengthscale, conf_info.n_pt, s2);

    // Accumulate from cached inverse distances. The cache was filled against
    // conf_info.n_pt; an ARD lengthscale can be shorter, so bound against s2
    // here too rather than indexing it blind.
    for (std::size_t p = 0; p < cache_.pair_types.size(); ++p) {
        const gpr::Index_t pt = cache_.pair_types[p];
        if (!isActivePairtype(pt, s2.cols())) continue;
        const double two_s2 = 2.0 * s2(0, pt);
        const double* ir1 = cache_.invr_x1[p].data();
        const double* ir2 = cache_.invr_x2[p].data();

#ifdef USE_OPENMP
#pragma omp parallel for schedule(static) if (n1 >= 4096 && \
                                                  omp_get_max_threads() > 1)
#endif
        for (Eigen::Index n = 0; n < n1; ++n) {
            const double invr_ij_1 = ir1[n];
#ifdef USE_HIGHWAY
            if (n2 >= 8) {
                gpr::hwy_kernels::accumulate_invr_diff_sq(
                    dist.data() + n * n2, ir2, invr_ij_1, two_s2, n2);
            } else {
#endif
                for (Eigen::Index m = 0; m < n2; ++m) {
                    const double invr_diff = invr_ij_1 - ir2[m];
                    dist(n, m) += two_s2 * invr_diff * invr_diff;
                }
#ifdef USE_HIGHWAY
            }
#endif
        }
    }
}

void Distance::dist_at_cached(const gpr::Coord& x1, const gpr::Coord& x2,
                              const gpr::AtomsConfiguration& conf_info,
                              const gpr::FieldMatrixd& lengthscale,
                              gpr::FieldMatrixd& dist)
{
    if (far_field_radius_ > 0.0 || conf_info.pair_cutoff > 0.0 ||
        !cache_.matches(x1, x2, conf_info)) {
        dist_at(x1, x2, conf_info, lengthscale, dist);
        return;
    }

    accumulateCachedSquaredDistances(conf_info, lengthscale, dist);
    Eigen::Map<Eigen::ArrayXd>(dist.data(), dist.size()) =
        Eigen::Map<Eigen::ArrayXd>(dist.data(), dist.size()).sqrt();
}

void Distance::dist_at_cached_sq(const gpr::Coord& x1, const gpr::Coord& x2,
                                 const gpr::AtomsConfiguration& conf_info,
                                 const gpr::FieldMatrixd& lengthscale,
                                 gpr::FieldMatrixd& dist_sq)
{
    if (far_field_radius_ > 0.0 || conf_info.pair_cutoff > 0.0 ||
        !cache_.matches(x1, x2, conf_info)) {
        dist_at(x1, x2, conf_info, lengthscale, dist_sq, /*take_sqrt=*/false);
        return;
    }

    // No sqrt -- returns squared distances
    accumulateCachedSquaredDistances(conf_info, lengthscale, dist_sq);
}
} /* namespace aux */
