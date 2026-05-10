// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * Distance.cpp
 *
 *  Created on: 30 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Distance.h"
#ifdef USE_HIGHWAY
#include "DistanceHwy.h"
#endif

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>

#ifdef USE_OPENMP
#include <omp.h>
#endif

#ifdef USE_HIGHS
#include "Highs.h"
#endif

namespace {
struct DistCacheCounters {
    std::atomic<long long> sq_calls{0};
    std::atomic<long long> sq_hits{0};
    std::atomic<long long> sq_misses_cache_invalid{0};
    std::atomic<long long> sq_misses_shape{0};
    std::atomic<long long> slice_calls{0};
    std::atomic<long long> slice_invalid{0};
    std::atomic<long long> cache_builds{0};

    ~DistCacheCounters()
    {
        if (std::getenv("GPR_DIST_CACHE_STATS")) {
            std::fprintf(
                stderr,
                "[dist-cache] builds=%lld sq_calls=%lld sq_hits=%lld "
                "sq_invalid=%lld sq_shape_miss=%lld slice_calls=%lld "
                "slice_invalid=%lld\n",
                cache_builds.load(), sq_calls.load(), sq_hits.load(),
                sq_misses_cache_invalid.load(), sq_misses_shape.load(),
                slice_calls.load(), slice_invalid.load());
        }
    }
};
DistCacheCounters& dist_counters()
{
    static DistCacheCounters c;
    return c;
}
}

namespace aux {

std::pair<gpr::Coord, gpr::FieldMatrixIdx> get_canonical_configuration(
    const gpr::Coord& x_in, const gpr::FieldMatrixIdx& types_in)
{
    const Eigen::Index num_atoms = types_in.size();
    if (num_atoms == 0) {
        return {gpr::Coord(), gpr::FieldMatrixIdx()};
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
            // Avoid division by zero, though unlikely in real systems
            if (r_ij > 1e-9) {
                atom_signatures[i].signature_vec.push_back(1.0 / r_ij);
            }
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

double solve_assignment_problem(const Eigen::MatrixXd& cost_matrix)
{
    const int n = cost_matrix.rows();
    if (n == 0) return 0.0;

    // We want to find a maximum weight matching, so we use max costs.
    // EMD is a minimum cost problem, so we negate the distances later.
    const Eigen::MatrixXd costs = -cost_matrix;

    Eigen::VectorXd lx = costs.rowwise().maxCoeff();
    Eigen::VectorXd ly = Eigen::VectorXd::Zero(n);
    std::vector<int> xy(n, -1);
    std::vector<int> yx(n, -1);
    std::vector<bool> S(n), T(n);

    auto match = [&](int u, auto& self) -> bool {
        S[u] = true;
        for (int v = 0; v < n; ++v) {
            if (!T[v] && std::abs(lx(u) + ly(v) - costs(u, v)) < 1e-9) {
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
        while (true) {
            std::fill(S.begin(), S.end(), false);
            std::fill(T.begin(), T.end(), false);
            if (match(i, match)) break;

            double delta = std::numeric_limits<double>::max();
            for (int u = 0; u < n; ++u) {
                if (S[u]) {
                    for (int v = 0; v < n; ++v) {
                        if (!T[v]) {
                            delta =
                                std::min(delta, lx(u) + ly(v) - costs(u, v));
                        }
                    }
                }
            }

            for (int j = 0; j < n; ++j) {
                if (S[j]) lx(j) -= delta;
                if (T[j]) ly(j) += delta;
            }
        }
    }

    double min_cost = 0.0;
    for (int i = 0; i < n; ++i) {
        min_cost += cost_matrix(i, xy[i]);
    }
    return min_cost;
}

#ifdef USE_HIGHS
// NOTE(rg):: Weirdly this is slower and spikier than the basic implementation
// above
double solve_assignment_problem_highs(const Eigen::MatrixXd& cost_matrix)
{
    const int n = cost_matrix.rows();
    if (n == 0) return 0.0;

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

    if (status != HighsStatus::kOk) {
        // Handle error
        return std::numeric_limits<double>::max();
    }

    // 7. Return the optimal objective value
    return highs.getInfo().objective_function_value;
}
#endif

double calculate_aligned_rmsd(const gpr::Coord& P, const gpr::Coord& Q)
{
    // Assumes P and Q are single configurations (e.g., 1xN*3 vectors or Nx3
    // matrices)
    const Eigen::Index num_atoms = P.cols() / 3;
    if (num_atoms != Q.cols() / 3) {
        // Handle error: structures must have the same number of atoms
        return std::numeric_limits<double>::max();
    }

    // Convert to a more convenient format, e.g., Eigen::MatrixX3d
    Eigen::MatrixX3d P_mat(num_atoms, 3);
    Eigen::MatrixX3d Q_mat(num_atoms, 3);
    for (Eigen::Index i = 0; i < num_atoms; ++i) {
        P_mat.row(i) << P(0, 3 * i), P(0, 3 * i + 1), P(0, 3 * i + 2);
        Q_mat.row(i) << Q(0, 3 * i), Q(0, 3 * i + 1), Q(0, 3 * i + 2);
    }

    // 1. Center the coordinates
    Eigen::RowVector3d p_centroid = P_mat.colwise().mean();
    Eigen::RowVector3d q_centroid = Q_mat.colwise().mean();
    P_mat.rowwise() -= p_centroid;
    Q_mat.rowwise() -= q_centroid;

    // 2. Calculate the covariance matrix H = P_centered^T * Q_centered
    Eigen::Matrix3d H = P_mat.transpose() * Q_mat;

    // 3. Compute SVD of H
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d V = svd.matrixV();
    Eigen::Matrix3d U = svd.matrixU();

    // 4. Calculate the optimal rotation matrix R
    double d = (V * U.transpose()).determinant();
    Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
    D(2, 2) = d;
    Eigen::Matrix3d R = V * D * U.transpose();

    // 5. Apply rotation to P and calculate RMSD
    P_mat = (R * P_mat.transpose()).transpose();

    double sum_sq_dist = (P_mat - Q_mat).squaredNorm();
    return std::sqrt(sum_sq_dist / num_atoms);
}

Distance::Distance() { }

Distance::~Distance() { }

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

    dist.resize(n1, n2);
    const gpr::FieldMatrixIdx& types = conf_info.atoms_mov.type;

    for (Eigen::Index n = 0; n < n1; ++n) {
        // Manually extract the n-th configuration (row) from x1 into a new
        // single-row Coord object 'p'.
        gpr::Coord p;
        p.resize(1, num_cols);
        for (Eigen::Index k = 0; k < num_cols; ++k) {
            p(0, k) = x1(n, k);
        }

        auto p_canonical_pair = get_canonical_configuration(p, types);

        for (Eigen::Index m = 0; m < n2; ++m) {
            // Manually extract the m-th configuration (row) from x2 into 'q'.
            gpr::Coord q;
            q.resize(1, num_cols);
            for (Eigen::Index k = 0; k < num_cols; ++k) {
                q(0, k) = x2(m, k);
            }

            auto q_canonical_pair = get_canonical_configuration(q, types);

            // Calculate the aligned RMSD and store it in the distance matrix.
            dist(n, m) = calculate_aligned_rmsd(p_canonical_pair.first,
                                                q_canonical_pair.first);
        }
    }
}

void Distance::dist_max1Dlog(const gpr::Coord& x1, const gpr::Coord& x2,
                             const gpr::AtomsConfiguration& conf_info,
                             gpr::FieldMatrixd& dist)
{
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();
    Eigen::Index N_mov = x1.cols() / 3;
    Eigen::Index N_fro = conf_info.atoms_froz_active.positions.cols() / 3;

    dist.resize(n1, n2);
    dist.setZero();

    // Distances between moving atoms
    if (N_mov > 1) {
        for (Eigen::Index i = 0; i < N_mov - 1; ++i) {
            for (Eigen::Index j = i + 1; j < N_mov; ++j) {
                for (Eigen::Index n = 0; n < n1; ++n) {
                    double r_ij_1 =
                        (gpr::coord::at(x1, n, j) - gpr::coord::at(x1, n, i))
                            .norm();
                    for (Eigen::Index m = 0; m < n2; ++m) {
                        double r_ij_2 = (gpr::coord::at(x2, m, j) -
                                         gpr::coord::at(x2, m, i))
                                            .norm();
                        double tmp = fabs(log(r_ij_2 / r_ij_1));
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
                        (gpr::coord::at(x1, n, j) - froz_pos).norm();
                    for (Eigen::Index m = 0; m < n2; ++m) {
                        double r_ij_2 =
                            (gpr::coord::at(x2, m, j) - froz_pos).norm();
                        double tmp = fabs(log(r_ij_2 / r_ij_1));
                        if (tmp > dist(n, m)) dist(n, m) = tmp;
                    }
                }
            }
        }
    }
}

void Distance::dist_at(const gpr::Coord& x1, const gpr::Coord& x2,
                       const gpr::AtomsConfiguration& conf_info,
                       const gpr::FieldMatrixd& lengthscale,
                       gpr::FieldMatrixd& dist)
{
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();
    Eigen::Index N_mov = conf_info.atoms_mov.type.size();
    Eigen::Index N_fro = conf_info.atoms_froz_active.type.size();
    gpr::FieldMatrixd s2;
    Eigen::Index size_s2 = lengthscale.size();

    dist.resize(n1, n2);
    dist.setZero();

    s2.resize(1, size_s2);
    for (Eigen::Index n = 0; n < s2.size(); ++n)
        *(s2.data() + n) =
            1. / (*(lengthscale.data() + n) * *(lengthscale.data() + n));

    // If ARD is not used make s a vector of equal elements
    if (size_s2 == 1) {
        double ref_s2 = s2(0, 0);
        size_s2 = conf_info.n_pt;
        s2.resize(1, size_s2);
        for (Eigen::Index n = 0; n < size_s2; ++n) {
            s2(0, n) = ref_s2;
        }
    }

    // Replace gpr::coord::at(x, row, col) chains -- which return
    // Eigen::Vector3d by value and run through Eigen's expression
    // templates -- with raw pointer arithmetic. The .norm() chain in
    // the original was a hot path: cachegrind on np=1 d016 INLA showed
    // 19.4 % of all instructions inside Distance.cpp, with the bulk
    // attributable to EigenHelpers.h + DenseCoeffsBase.h indexing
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
        std::vector<double> invr2(n2);
        for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
            for (Eigen::Index i = j + 1; i < N_mov; ++i) {
                double s2_val =
                    s2(0, conf_info.pairtype(conf_info.atoms_mov.type(0, i),
                                             conf_info.atoms_mov.type(0, j)));
                double two_s2 = 2. * s2_val;
                const Eigen::Index x2_off_j = 3 * j;
                const Eigen::Index x2_off_i = 3 * i;
                for (Eigen::Index m = 0; m < n2; ++m) {
                    const double* p2j = x2_data + m * x2_cols + x2_off_j;
                    const double* p2i = x2_data + m * x2_cols + x2_off_i;
                    const double dx = p2j[0] - p2i[0];
                    const double dy = p2j[1] - p2i[1];
                    const double dz = p2j[2] - p2i[2];
                    invr2[m] = 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
                }
                const Eigen::Index x1_off_j = 3 * j;
                const Eigen::Index x1_off_i = 3 * i;
#ifdef USE_OPENMP
                #pragma omp parallel for schedule(static)
#endif
                for (Eigen::Index n = 0; n < n1; ++n) {
                    const double* p1j = x1_data + n * x1_cols + x1_off_j;
                    const double* p1i = x1_data + n * x1_cols + x1_off_i;
                    const double dx = p1j[0] - p1i[0];
                    const double dy = p1j[1] - p1i[1];
                    const double dz = p1j[2] - p1i[2];
                    const double invr_ij_1 =
                        1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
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
        std::vector<double> invr2(n2);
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
                double s2_val = s2(
                    0,
                    conf_info.pairtype(conf_info.atoms_froz_active.type(0, i),
                                       conf_info.atoms_mov.type(0, j)));
                double two_s2 = 2. * s2_val;
                const Eigen::Index x2_off_j = 3 * j;
                for (Eigen::Index m = 0; m < n2; ++m) {
                    const double* p2j = x2_data + m * x2_cols + x2_off_j;
                    const double dx = p2j[0] - fx;
                    const double dy = p2j[1] - fy;
                    const double dz = p2j[2] - fz;
                    invr2[m] = 1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
                }
                const Eigen::Index x1_off_j = 3 * j;
#ifdef USE_OPENMP
                #pragma omp parallel for schedule(static)
#endif
                for (Eigen::Index n = 0; n < n1; ++n) {
                    const double* p1j = x1_data + n * x1_cols + x1_off_j;
                    const double dx = p1j[0] - fx;
                    const double dy = p1j[1] - fy;
                    const double dz = p1j[2] - fz;
                    const double invr_ij_1 =
                        1.0 / std::sqrt(dx * dx + dy * dy + dz * dz);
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

    Eigen::Map<Eigen::ArrayXd>(dist.data(), dist.size()) =
        Eigen::Map<Eigen::ArrayXd>(dist.data(), dist.size()).sqrt();
}

void Distance::dist_at_vec(const gpr::Coord& x1, const gpr::Coord& x2,
                           const gpr::AtomsConfiguration& conf_info,
                           const gpr::FieldMatrixd& lengthscale,
                           std::vector<gpr::FieldMatrixd>& dist)
{
    Eigen::Index n1 = x1.rows();
    Eigen::Index n2 = x2.rows();
    Eigen::Index N_mov = conf_info.atoms_mov.type.size();
    Eigen::Index N_fro = conf_info.atoms_froz_active.type.size();
    gpr::FieldMatrixd s2;
    Eigen::Index size_s2 = lengthscale.size();

    dist.resize(conf_info.n_pt);
    for (gpr::Index_t n = 0; n < static_cast<gpr::Index_t>(dist.size()); ++n) {
        dist[n].resize(n1, n2);
        dist[n].setZero();
    }

    s2.resize(1, size_s2);
    for (Eigen::Index n = 0; n < size_s2; ++n)
        s2(0, n) = 1. / (lengthscale(0, n) * lengthscale(0, n));

    // If ARD is not used make s a vector of equal elements
    if (size_s2 == 1) {
        double ref_s2 = s2(0, 0);
        size_s2 = conf_info.n_pt;
        s2.resize(1, size_s2);
        for (Eigen::Index n = 0; n < size_s2; ++n) {
            s2(0, n) = ref_s2;
        }
    }

    // Distances between moving atoms
    if (N_mov > 1) {
        std::vector<double> invr2(n2);
        for (Eigen::Index j = 0; j < N_mov - 1; ++j) {
            for (Eigen::Index i = j + 1; i < N_mov; ++i) {
                gpr::Index_t pt =
                    conf_info.pairtype(conf_info.atoms_mov.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                double s2_val = s2(0, pt);
                double two_s2 = 2. * s2_val;
                for (Eigen::Index m = 0; m < n2; ++m) {
                    invr2[m] = 1.0 / (gpr::coord::at(x2, m, j) -
                                      gpr::coord::at(x2, m, i))
                                         .norm();
                }
#ifdef USE_OPENMP
                #pragma omp parallel for schedule(static)
#endif
                for (Eigen::Index n = 0; n < n1; ++n) {
                    double invr_ij_1 = 1.0 / (gpr::coord::at(x1, n, j) -
                                              gpr::coord::at(x1, n, i))
                                                 .norm();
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
        std::vector<double> invr2(n2);
        for (Eigen::Index j = 0; j < N_mov; ++j) {
            for (Eigen::Index i = 0; i < N_fro; ++i) {
                Eigen::Vector3d froz_pos =
                    gpr::coord::at(conf_info.atoms_froz_active.positions, 0, i);
                gpr::Index_t pt =
                    conf_info.pairtype(conf_info.atoms_froz_active.type(0, i),
                                       conf_info.atoms_mov.type(0, j));
                double s2_val = s2(0, pt);
                double two_s2 = 2. * s2_val;
                for (Eigen::Index m = 0; m < n2; ++m) {
                    invr2[m] =
                        1.0 / (gpr::coord::at(x2, m, j) - froz_pos).norm();
                }
#ifdef USE_OPENMP
                #pragma omp parallel for schedule(static)
#endif
                for (Eigen::Index n = 0; n < n1; ++n) {
                    double invr_ij_1 =
                        1.0 / (gpr::coord::at(x1, n, j) - froz_pos).norm();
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
    const auto num_moving_atoms = x.cols() / 3;
    const auto& frozen_pos = conf_info.atoms_froz_active.positions;
    const auto num_frozen_atoms = frozen_pos.cols() / 3;

    // Handle the edge case of no moving atoms
    if (num_moving_atoms == 0) {
        dist.resize(0, 0);
        return;
    }

    dist.resize(num_configs, num_moving_atoms);
    dist.setConstant(DBL_MAX);

    // Loop over configurations first to improve memory access patterns
    // (cache-friendlier)
    for (Eigen::Index n = 0; n < num_configs; ++n) {
        // --- Distances between moving atoms for configuration 'n' ---
        if (num_moving_atoms > 1) {
            for (Eigen::Index i = 0; i < num_moving_atoms - 1; ++i) {
                for (Eigen::Index j = i + 1; j < num_moving_atoms; ++j) {
                    const double r_ij =
                        (gpr::coord::at(x, n, j) - gpr::coord::at(x, n, i))
                            .norm();

                    // Update the minimum distance for both atoms in the pair
                    // Use std::min for clarity and correctness.
                    dist(n, i) = std::min(dist(n, i), r_ij);
                    dist(n, j) = std::min(dist(n, j), r_ij);
                }
            }
        }

        // --- Distances from moving to frozen atoms for configuration 'n' ---
        if (num_frozen_atoms > 0) {
            for (Eigen::Index j = 0; j < num_moving_atoms;
                 ++j) {  // For each moving atom
                for (Eigen::Index i = 0; i < num_frozen_atoms;
                     ++i) {  // Check against each frozen atom
                    const double r_ij = (gpr::coord::at(x, n, j) -
                                         gpr::coord::at(frozen_pos, 0, i))
                                            .norm();

                    // Update the minimum distance ONLY for the current moving
                    // atom 'j'
                    dist(n, j) = std::min(dist(n, j), r_ij);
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
    const gpr::FieldMatrixIdx& types = conf_info.atoms_mov.type;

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
                        cost_matrix(i, j) = (gpr::coord::at(x1, n, atom_idx1) -
                                             gpr::coord::at(x2, m, atom_idx2))
                                                .norm();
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

void Distance::cacheInverseDistances(const gpr::Coord& x1,
                                     const gpr::Coord& x2,
                                     const gpr::AtomsConfiguration& conf_info)
{
    dist_counters().cache_builds.fetch_add(1, std::memory_order_relaxed);
    cache_.clear();
    cache_.n1 = x1.rows();
    cache_.n2 = x2.rows();
    cache_.n_mov = conf_info.atoms_mov.type.size();
    cache_.n_fro = conf_info.atoms_froz_active.type.size();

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
                cache_.pair_types.push_back(pt);

                std::vector<double> ir1(n1), ir2(n2);
                for (Eigen::Index n = 0; n < n1; ++n) {
                    ir1[n] = 1.0 / (gpr::coord::at(x1, n, j) -
                                    gpr::coord::at(x1, n, i))
                                       .norm();
                }
                for (Eigen::Index m = 0; m < n2; ++m) {
                    ir2[m] = 1.0 / (gpr::coord::at(x2, m, j) -
                                    gpr::coord::at(x2, m, i))
                                       .norm();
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
                cache_.pair_types.push_back(pt);

                std::vector<double> ir1(n1), ir2(n2);
                for (Eigen::Index n = 0; n < n1; ++n) {
                    ir1[n] =
                        1.0 / (gpr::coord::at(x1, n, j) - froz_pos).norm();
                }
                for (Eigen::Index m = 0; m < n2; ++m) {
                    ir2[m] =
                        1.0 / (gpr::coord::at(x2, m, j) - froz_pos).norm();
                }
                cache_.invr_x1.push_back(std::move(ir1));
                cache_.invr_x2.push_back(std::move(ir2));
            }
        }
    }

    cache_.valid = true;
}

void Distance::dist_at_cached(const gpr::Coord& x1, const gpr::Coord& x2,
                               const gpr::AtomsConfiguration& conf_info,
                               const gpr::FieldMatrixd& lengthscale,
                               gpr::FieldMatrixd& dist)
{
    if (!cache_.valid || cache_.n1 != x1.rows() || cache_.n2 != x2.rows()) {
        dist_at(x1, x2, conf_info, lengthscale, dist);
        return;
    }

    Eigen::Index n1 = cache_.n1;
    Eigen::Index n2 = cache_.n2;
    Eigen::Index size_s2 = lengthscale.size();

    dist.resize(n1, n2);
    dist.setZero();

    gpr::FieldMatrixd s2;
    s2.resize(1, size_s2);
    for (Eigen::Index n = 0; n < s2.size(); ++n)
        *(s2.data() + n) =
            1. / (*(lengthscale.data() + n) * *(lengthscale.data() + n));

    if (size_s2 == 1) {
        double ref_s2 = s2(0, 0);
        size_s2 = conf_info.n_pt;
        s2.resize(1, size_s2);
        for (Eigen::Index n = 0; n < size_s2; ++n) {
            s2(0, n) = ref_s2;
        }
    }

    // Accumulate from cached inverse distances
    for (size_t p = 0; p < cache_.pair_types.size(); ++p) {
        gpr::Index_t pt = cache_.pair_types[p];
        double two_s2 = 2.0 * s2(0, pt);
        const double* ir1 = cache_.invr_x1[p].data();
        const double* ir2 = cache_.invr_x2[p].data();

#ifdef USE_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (Eigen::Index n = 0; n < n1; ++n) {
            double invr_ij_1 = ir1[n];
#ifdef USE_HIGHWAY
            if (n2 >= 8) {
                gpr::hwy_kernels::accumulate_invr_diff_sq(
                    dist.data() + n * n2, ir2, invr_ij_1, two_s2, n2);
            } else {
#endif
            for (Eigen::Index m = 0; m < n2; ++m) {
                double invr_diff = invr_ij_1 - ir2[m];
                dist(n, m) += two_s2 * invr_diff * invr_diff;
            }
#ifdef USE_HIGHWAY
            }
#endif
        }
    }

    Eigen::Map<Eigen::ArrayXd>(dist.data(), dist.size()) =
        Eigen::Map<Eigen::ArrayXd>(dist.data(), dist.size()).sqrt();
}

void Distance::dist_at_cached_sq(const gpr::Coord& x1, const gpr::Coord& x2,
                                  const gpr::AtomsConfiguration& conf_info,
                                  const gpr::FieldMatrixd& lengthscale,
                                  gpr::FieldMatrixd& dist_sq)
{
    dist_counters().sq_calls.fetch_add(1, std::memory_order_relaxed);
    if (!cache_.valid || cache_.n1 != x1.rows() || cache_.n2 != x2.rows()) {
        if (!cache_.valid) {
            dist_counters().sq_misses_cache_invalid.fetch_add(
                1, std::memory_order_relaxed);
        } else {
            dist_counters().sq_misses_shape.fetch_add(
                1, std::memory_order_relaxed);
        }
        // Fallback: compute via dist_at then square
        dist_at(x1, x2, conf_info, lengthscale, dist_sq);
        dist_sq.array() *= dist_sq.array();
        return;
    }
    dist_counters().sq_hits.fetch_add(1, std::memory_order_relaxed);

    Eigen::Index n1 = cache_.n1;
    Eigen::Index n2 = cache_.n2;
    Eigen::Index size_s2 = lengthscale.size();

    dist_sq.resize(n1, n2);
    dist_sq.setZero();

    gpr::FieldMatrixd s2;
    s2.resize(1, size_s2);
    for (Eigen::Index n = 0; n < s2.size(); ++n)
        *(s2.data() + n) =
            1. / (*(lengthscale.data() + n) * *(lengthscale.data() + n));

    if (size_s2 == 1) {
        double ref_s2 = s2(0, 0);
        size_s2 = conf_info.n_pt;
        s2.resize(1, size_s2);
        for (Eigen::Index n = 0; n < size_s2; ++n) {
            s2(0, n) = ref_s2;
        }
    }

    for (size_t p = 0; p < cache_.pair_types.size(); ++p) {
        gpr::Index_t pt = cache_.pair_types[p];
        double two_s2 = 2.0 * s2(0, pt);
        const double* ir1 = cache_.invr_x1[p].data();
        const double* ir2 = cache_.invr_x2[p].data();

#ifdef USE_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (Eigen::Index n = 0; n < n1; ++n) {
            double invr_ij_1 = ir1[n];
#ifdef USE_HIGHWAY
            if (n2 >= 8) {
                gpr::hwy_kernels::accumulate_invr_diff_sq(
                    dist_sq.data() + n * n2, ir2, invr_ij_1, two_s2, n2);
            } else {
#endif
            for (Eigen::Index m = 0; m < n2; ++m) {
                double invr_diff = invr_ij_1 - ir2[m];
                dist_sq(n, m) += two_s2 * invr_diff * invr_diff;
            }
#ifdef USE_HIGHWAY
            }
#endif
        }
    }
    // No sqrt -- returns squared distances
}

void Distance::dist_at_cached_sq_slice(Eigen::Index r1_offset,
                                        Eigen::Index r1_count,
                                        Eigen::Index r2_offset,
                                        Eigen::Index r2_count,
                                        const gpr::FieldMatrixd& lengthscale,
                                        gpr::FieldMatrixd& dist_sq) const
{
    // Slice path: per-tile callers (Decompose's build_distributed_covariance
    // tile loop, INLA-side kernel-block builders) populate the cache once
    // for the full-N training matrix via cacheInverseDistances, then call
    // this method to read a contiguous (r1_count, r2_count) sub-block at
    // offsets (r1_offset, r2_offset). Saves the .norm() -computation pass
    // that the un-sliced dist_at_cached_sq would do as a fallback when its
    // (n1, n2) check rejects the per-tile shapes.
    //
    // Caller MUST have called cacheInverseDistances before; this method
    // does not fall back to a fresh dist_at recompute because the slice
    // indices identify what the caller wants and require the cache to be
    // in scope. Bench-then-keep gate; revert if the cache invariant is
    // violated.
    dist_counters().slice_calls.fetch_add(1, std::memory_order_relaxed);
    if (!cache_.valid || r1_offset < 0 || r2_offset < 0 ||
        r1_offset + r1_count > cache_.n1 ||
        r2_offset + r2_count > cache_.n2 ||
        cache_.pair_types.empty()) {
        dist_counters().slice_invalid.fetch_add(1, std::memory_order_relaxed);
        // Conservative empty fill: callers can detect via dist_sq.size()==0
        // and fall back to the full dist_at_cached_sq (which itself
        // handles cache-invalid by recomputing).
        dist_sq.resize(0, 0);
        return;
    }

    Eigen::Index size_s2 = lengthscale.size();
    gpr::FieldMatrixd s2;
    s2.resize(1, size_s2);
    for (Eigen::Index n = 0; n < s2.size(); ++n)
        *(s2.data() + n) =
            1. / (*(lengthscale.data() + n) * *(lengthscale.data() + n));

    // ARD broadcast: if a single lengthscale is given, every cached pair-
    // type uses the same s2; expand to cache_.pair_types.size() entries
    // so the loop can index s2 by pair-type id.
    Eigen::Index s2_pt_count = size_s2;
    if (size_s2 == 1) {
        const double ref_s2 = s2(0, 0);
        // Find the max pair type index in the cache so we size s2 correctly.
        Eigen::Index max_pt = 0;
        for (gpr::Index_t pt : cache_.pair_types) {
            if (static_cast<Eigen::Index>(pt) > max_pt) {
                max_pt = static_cast<Eigen::Index>(pt);
            }
        }
        s2_pt_count = max_pt + 1;
        s2.resize(1, s2_pt_count);
        for (Eigen::Index n = 0; n < s2_pt_count; ++n) s2(0, n) = ref_s2;
    }

    dist_sq.resize(r1_count, r2_count);
    dist_sq.setZero();

    for (size_t p = 0; p < cache_.pair_types.size(); ++p) {
        const gpr::Index_t pt = cache_.pair_types[p];
        const double two_s2 = 2.0 * s2(0, pt);
        const double* ir1 = cache_.invr_x1[p].data() + r1_offset;
        const double* ir2 = cache_.invr_x2[p].data() + r2_offset;

#ifdef USE_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (Eigen::Index n = 0; n < r1_count; ++n) {
            const double invr_ij_1 = ir1[n];
#ifdef USE_HIGHWAY
            if (r2_count >= 8) {
                gpr::hwy_kernels::accumulate_invr_diff_sq(
                    dist_sq.data() + n * r2_count, ir2, invr_ij_1, two_s2,
                    r2_count);
            } else {
#endif
            for (Eigen::Index m = 0; m < r2_count; ++m) {
                const double invr_diff = invr_ij_1 - ir2[m];
                dist_sq(n, m) += two_s2 * invr_diff * invr_diff;
            }
#ifdef USE_HIGHWAY
            }
#endif
        }
    }
    // No sqrt -- returns squared distances, matching dist_at_cached_sq.
}

} /* namespace aux */
