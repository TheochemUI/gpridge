// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "SteinVariational.h"

#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <exception>
#include <rgsafemath_exp.h>
#include <stdexcept>
#include <vector>

#include "gpr/linalg/BackendContext.h"

#include "gpr/linalg/CollectiveAssembly.h"
#include "gpr/linalg/MpiCollectives.h"

namespace gpr {
namespace laplace {

namespace {

// CCD point set in z-space (Rue, Martino, Chopin 2009 Section 4.1).
// 1 centre + 2p axis points + 2^p factorial corners. Same generator as
// LaplaceINLA::buildGrid; duplicated locally for SVGD initialisation
// to avoid coupling header dependencies.
std::vector<Eigen::VectorXd> ccdSet(int p, double f0)
{
    if (p <= 0 || f0 <= 0.0) return {};
    std::vector<Eigen::VectorXd> out;
    // Origin
    out.emplace_back(Eigen::VectorXd::Zero(p));
    // Axis points
    for (int d = 0; d < p; ++d) {
        Eigen::VectorXd z = Eigen::VectorXd::Zero(p);
        z(d) = f0;
        out.push_back(z);
        z(d) = -f0;
        out.push_back(z);
    }
    // Factorial corners at radius f0 in L2.
    if (p >= 2) {
        const int n_corner = 1 << p;
        const double corner_axis = f0 / std::sqrt(static_cast<double>(p));
        for (int mask = 0; mask < n_corner; ++mask) {
            Eigen::VectorXd z = Eigen::VectorXd::Zero(p);
            for (int d = 0; d < p; ++d) {
                const double sign = ((mask >> d) & 1) ? +1.0 : -1.0;
                z(d) = sign * corner_axis;
            }
            out.push_back(z);
        }
    }
    return out;
}

double ruesDefaultF0(int p)
{
    // Liu & Wang 2016 don't prescribe an initial spread; we reuse the
    // Rue 2009 CCD default, matching LaplaceINLA::buildGrid.
    if (p <= 0) return 0.0;
    return std::sqrt(static_cast<double>(p) + 2.0);
}

}  // namespace

void SteinVariational::initFromCCD(const Eigen::VectorXd& theta_star,
                                   const Eigen::MatrixXd& L, double f0)
{
    invalidate();
    const int p = static_cast<int>(theta_star.size());
    if (p <= 0) {
        throw std::invalid_argument(
            "SteinVariational::initFromCCD: empty theta_star");
    }
    const int q = static_cast<int>(L.cols());
    if (L.rows() != p || q <= 0 || q > p || !L.allFinite()) {
        throw std::invalid_argument(
            "SteinVariational::initFromCCD: L dimension mismatch");
    }
    if (q < p) {
        const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> factor(L);
        if (factor.rank() != q) {
            throw std::invalid_argument(
                "SteinVariational::initFromCCD: dependent parameter "
                "directions");
        }
        parameter_basis_ =
            factor.householderQ() * Eigen::MatrixXd::Identity(p, q);
    }
    if (f0 <= 0.0) f0 = ruesDefaultF0(q);

    const auto z_pts = ccdSet(q, f0);
    particles_.clear();
    particles_.reserve(z_pts.size());
    for (const auto& z: z_pts) {
        particles_.emplace_back(theta_star + L * z);
    }
}

Eigen::MatrixXd SteinVariational::rbfKernel(double* h_out) const
{
    const std::size_t K = particles_.size();
    if (K == 0) {
        if (h_out) *h_out = 0.0;
        return {};
    }
    // Pairwise squared distances + median heuristic for bandwidth.
    Eigen::MatrixXd dist_sq(K, K);
    std::vector<double> all_dist;
    all_dist.reserve(K * (K - 1) / 2);
    for (std::size_t i = 0; i < K; ++i) {
        dist_sq(i, i) = 0.0;
        for (std::size_t j = i + 1; j < K; ++j) {
            const double d2 = (particles_[i] - particles_[j]).squaredNorm();
            dist_sq(i, j) = d2;
            dist_sq(j, i) = d2;
            all_dist.push_back(d2);
        }
    }
    // Median of pairwise squared distances; h = sqrt(median / log K)
    // is the Liu & Wang 2016 heuristic.
    double h = 1.0;
    if (!all_dist.empty()) {
        const auto mid = all_dist.size() / 2;
        std::nth_element(all_dist.begin(), all_dist.begin() + mid,
                         all_dist.end());
        const double median_sq = all_dist[mid];
        const double log_K = std::log(std::max<double>(K, 2.0));
        h = std::sqrt(std::max(median_sq, 1e-12) / log_K);
    }
    if (h_out) *h_out = h;
    const double inv_2h2 = 1.0 / (2.0 * h * h);
    Eigen::MatrixXd K_mat(K, K);
    for (std::size_t i = 0; i < K; ++i) {
        for (std::size_t j = 0; j < K; ++j) {
            K_mat(i, j) = rgsafemath_exp_scalar(-dist_sq(i, j) * inv_2h2);
        }
    }
    return K_mat;
}

int SteinVariational::fit(GradOracle grad_oracle, int T, double eps,
                          double conv_tol)
{
    return fit(std::move(grad_oracle), T, eps, conv_tol,
               linalg::BackendContext{}.mpi());
}

int SteinVariational::fit(GradOracle grad_oracle, int T, double eps,
                          double conv_tol,
                          const linalg::MpiContext& process_group)
{
    if (particles_.empty()) {
        throw std::runtime_error(
            "SteinVariational::fit: call initFromCCD first");
    }
    if (T <= 0) {
        fitted_ = true;
        return 0;
    }

    const std::size_t K = particles_.size();
    const int p = static_cast<int>(particles_.front().size());

    const int mpi_rank = process_group.rank;
    const int mpi_size = process_group.nprocs;

    fitted_ = false;
    Eigen::MatrixXd gradients;
    // SVGD iteration loop. Convergence: max particle update norm
    // falls below conv_tol relative to median pairwise distance.
    int t_done = 0;
    for (int t = 0; t < T; ++t) {
        // Every particle has one owner. The oracle uses a local factorization
        // because ranks may evaluate different particles or have no work.
        enum : unsigned { invalid = 1, failed = 2 };
        unsigned status = 0;
        std::exception_ptr failure;
        try {
            gradients.setZero(p, K);
            for (std::size_t k = mpi_rank; k < K; k += mpi_size) {
                Eigen::VectorXd gradient = grad_oracle(particles_[k]);
                if (gradient.size() != p || !gradient.allFinite()) {
                    status = invalid;
                    break;
                }
                if (parameter_basis_.cols() > 0) {
                    gradient = parameter_basis_ *
                               (parameter_basis_.transpose() * gradient).eval();
                    if (!gradient.allFinite()) {
                        status = invalid;
                        break;
                    }
                }
                gradients.col(k) = gradient;
            }
        } catch (...) {
            failure = std::current_exception();
            status = failed;
        }
        // Agree before reading any column. Idle ranks participate even when
        // the owning rank rejected a short gradient or the oracle threw.
        status = linalg::rank_flags(status, process_group);
        if (status & failed)
            linalg::shareCollectiveFailure(process_group, failure,
                                           "particle gradient");
        if (status & invalid) return t_done;
        linalg::replicate_owned_values(gradients.data(), gradients.size(),
                                       process_group);

        // RBF kernel + bandwidth.
        double h = 1.0;
        const Eigen::MatrixXd K_mat = rbfKernel(&h);
        const double inv_h2 = 1.0 / (h * h);

        // SVGD update direction phi*(theta_k):
        //   phi*(theta_k) = (1/K) sum_j [k(theta_j, theta_k) * grad_j
        //                                + grad_{theta_j} k(theta_j, theta_k)]
        //
        // For RBF kernel k(x, y) = exp(-||x-y||^2 / 2h^2):
        //   grad_y k(x, y) = -(y - x) / h^2 * k(x, y)
        // and we want grad_{theta_j} k(theta_j, theta_k) =
        //   -(theta_j - theta_k) / h^2 * k(theta_j, theta_k)
        // = (theta_k - theta_j) / h^2 * k(theta_j, theta_k)
        std::vector<Eigen::VectorXd> phi(K, Eigen::VectorXd::Zero(p));
        for (std::size_t k = 0; k < K; ++k) {
            for (std::size_t j = 0; j < K; ++j) {
                const double k_jk = K_mat(j, k);
                phi[k] += k_jk * gradients.col(j);
                phi[k] += inv_h2 * k_jk * (particles_[k] - particles_[j]);
            }
            phi[k] /= static_cast<double>(K);
        }

        // Apply update + check convergence (max particle move).
        double max_move = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            const Eigen::VectorXd step = eps * phi[k];
            particles_[k] += step;
            max_move = std::max(max_move, step.norm());
        }
        ++t_done;
        if (max_move < conv_tol) break;
    }

    fitted_ = true;
    return t_done;
}

Eigen::VectorXd SteinVariational::uniformWeights() const
{
    const std::size_t K = particles_.size();
    if (K == 0) return {};
    return Eigen::VectorXd::Constant(K, 1.0 / static_cast<double>(K));
}

}  // namespace laplace
}  // namespace gpr
