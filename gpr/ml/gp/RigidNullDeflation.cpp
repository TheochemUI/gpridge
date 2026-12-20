// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "gpr/ml/gp/RigidNullDeflation.h"

#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "gpr/ml/gp/Helpers.h"

namespace gpr {
namespace detail {

namespace {

inline Eigen::Index fullGradIndex(const RigidDeflationState& state,
                                  Eigen::Index geom, Eigen::Index c) noexcept
{
    if (state.factor_order) {
        return state.blocks[static_cast<std::size_t>(geom)].full_row_offset +
               1 + c;
    }
    return (c + 1) * state.num_geometries + geom;
}

inline Eigen::Index fullEnergyIndex(const RigidDeflationState& state,
                                    Eigen::Index geom) noexcept
{
    if (state.factor_order) {
        return state.blocks[static_cast<std::size_t>(geom)].full_row_offset;
    }
    return geom;
}

inline Eigen::Index deflatedEnergyIndex(const RigidDeflationState& state,
                                        Eigen::Index geom) noexcept
{
    if (state.factor_order) {
        return state.blocks[static_cast<std::size_t>(geom)].deflated_row_offset;
    }
    return geom;
}

inline Eigen::Index deflatedGradOffset(const RigidDeflationState& state,
                                       Eigen::Index geom) noexcept
{
    const auto& block = state.blocks[static_cast<std::size_t>(geom)];
    if (state.factor_order) {
        return block.deflated_row_offset + 1;
    }
    return block.deflated_row_offset;
}

}  // namespace

void RigidDeflationState::reset() noexcept
{
    active = false;
    factor_order = true;
    full_rows = 0;
    deflated_rows = 0;
    num_geometries = 0;
    grad_dim = 0;
    blocks.clear();
    rigid_nlml_logdet_term = 0.0;
    rigid_logdet_only = 0.0;
    rigid_quad_term = 0.0;
    rigid_alpha_sq_norm = 0.0;
    rigid_inv_trace = 0.0;
    rigid_inv_sq_trace = 0.0;
    rigid_alpha_weighted_sq_norm = 0.0;
    a_rigid.resize(0);
}

EigenMatrix RigidDeflationState::projectRows(const EigenMatrix& full_mat) const
{
    EigenMatrix out = EigenMatrix::Zero(deflated_rows, full_mat.cols());
    if (factor_order) {
        for (Eigen::Index i = 0; i < num_geometries; ++i) {
            const auto& blk = blocks[static_cast<std::size_t>(i)];
            out.row(blk.deflated_row_offset) =
                full_mat.row(blk.full_row_offset);
            if (blk.deflated_grad_dim > 0) {
                out.middleRows(blk.deflated_row_offset + 1,
                               blk.deflated_grad_dim)
                    .noalias() = blk.B.transpose() *
                                 full_mat.middleRows(blk.full_row_offset + 1,
                                                     blk.full_grad_dim);
            }
        }
        return out;
    }

    EigenMatrix grad_buf(grad_dim, full_mat.cols());
    for (Eigen::Index i = 0; i < num_geometries; ++i) {
        const auto& blk = blocks[static_cast<std::size_t>(i)];
        out.row(i) = full_mat.row(i);
        if (blk.deflated_grad_dim > 0) {
            for (Eigen::Index c = 0; c < grad_dim; ++c) {
                grad_buf.row(c) = full_mat.row((c + 1) * num_geometries + i);
            }
            out.middleRows(blk.deflated_row_offset, blk.deflated_grad_dim)
                .noalias() = blk.B.transpose() * grad_buf;
        }
    }
    return out;
}

Eigen::VectorXd RigidDeflationState::projectVector(
    const Eigen::VectorXd& full_vec) const
{
    Eigen::VectorXd out = Eigen::VectorXd::Zero(deflated_rows);
    if (factor_order) {
        for (Eigen::Index i = 0; i < num_geometries; ++i) {
            const auto& blk = blocks[static_cast<std::size_t>(i)];
            out(blk.deflated_row_offset) = full_vec(blk.full_row_offset);
            if (blk.deflated_grad_dim > 0) {
                out.segment(blk.deflated_row_offset + 1, blk.deflated_grad_dim)
                    .noalias() = blk.B.transpose() *
                                 full_vec.segment(blk.full_row_offset + 1,
                                                  blk.full_grad_dim);
            }
        }
        return out;
    }

    Eigen::VectorXd grad_buf(grad_dim);
    for (Eigen::Index i = 0; i < num_geometries; ++i) {
        const auto& blk = blocks[static_cast<std::size_t>(i)];
        out(i) = full_vec(i);
        if (blk.deflated_grad_dim > 0) {
            for (Eigen::Index c = 0; c < grad_dim; ++c) {
                grad_buf(c) = full_vec((c + 1) * num_geometries + i);
            }
            out.segment(blk.deflated_row_offset, blk.deflated_grad_dim)
                .noalias() = blk.B.transpose() * grad_buf;
        }
    }
    return out;
}

EigenMatrix RigidDeflationState::projectSymmetric(
    const EigenMatrix& full_sym) const
{
    const EigenMatrix left = projectRows(full_sym);
    EigenMatrix out = projectRows(left.transpose()).transpose();
    out = 0.5 * (out + out.transpose());
    return out;
}

EigenMatrix RigidDeflationState::liftRowsZeroRigid(
    const EigenMatrix& deflated_mat) const
{
    EigenMatrix out = EigenMatrix::Zero(full_rows, deflated_mat.cols());
    if (factor_order) {
        for (Eigen::Index i = 0; i < num_geometries; ++i) {
            const auto& blk = blocks[static_cast<std::size_t>(i)];
            out.row(blk.full_row_offset) =
                deflated_mat.row(blk.deflated_row_offset);
            if (blk.deflated_grad_dim > 0) {
                out.middleRows(blk.full_row_offset + 1, blk.full_grad_dim)
                    .noalias() =
                    blk.B * deflated_mat.middleRows(blk.deflated_row_offset + 1,
                                                    blk.deflated_grad_dim);
            }
        }
        return out;
    }

    EigenMatrix grad_buf(grad_dim, deflated_mat.cols());
    for (Eigen::Index i = 0; i < num_geometries; ++i) {
        const auto& blk = blocks[static_cast<std::size_t>(i)];
        out.row(i) = deflated_mat.row(i);
        if (blk.deflated_grad_dim > 0) {
            grad_buf.noalias() =
                blk.B * deflated_mat.middleRows(blk.deflated_row_offset,
                                                blk.deflated_grad_dim);
            for (Eigen::Index c = 0; c < grad_dim; ++c) {
                out.row((c + 1) * num_geometries + i) = grad_buf.row(c);
            }
        }
    }
    return out;
}

Eigen::VectorXd RigidDeflationState::liftVectorZeroRigid(
    const Eigen::VectorXd& deflated_vec) const
{
    Eigen::VectorXd out = Eigen::VectorXd::Zero(full_rows);
    if (factor_order) {
        for (Eigen::Index i = 0; i < num_geometries; ++i) {
            const auto& blk = blocks[static_cast<std::size_t>(i)];
            out(blk.full_row_offset) = deflated_vec(blk.deflated_row_offset);
            if (blk.deflated_grad_dim > 0) {
                out.segment(blk.full_row_offset + 1, blk.full_grad_dim)
                    .noalias() =
                    blk.B * deflated_vec.segment(blk.deflated_row_offset + 1,
                                                 blk.deflated_grad_dim);
            }
        }
        return out;
    }

    Eigen::VectorXd grad_buf(grad_dim);
    for (Eigen::Index i = 0; i < num_geometries; ++i) {
        const auto& blk = blocks[static_cast<std::size_t>(i)];
        out(i) = deflated_vec(i);
        if (blk.deflated_grad_dim > 0) {
            grad_buf.noalias() =
                blk.B * deflated_vec.segment(blk.deflated_row_offset,
                                             blk.deflated_grad_dim);
            for (Eigen::Index c = 0; c < grad_dim; ++c) {
                out((c + 1) * num_geometries + i) = grad_buf(c);
            }
        }
    }
    return out;
}

Eigen::VectorXd RigidDeflationState::liftSolvedVector(
    const Eigen::VectorXd& rhs_full, const Eigen::VectorXd& solved_r) const
{
    Eigen::VectorXd out = liftVectorZeroRigid(solved_r);
    for (Eigen::Index i = 0; i < num_geometries; ++i) {
        const auto& blk = blocks[static_cast<std::size_t>(i)];
        if (blk.rigid_modes <= 0) continue;
        const double inv_s2 = 1.0 / blk.grad_noise_variance;
        if (factor_order) {
            const auto rhs_g =
                rhs_full.segment(blk.full_row_offset + 1, blk.full_grad_dim);
            out.segment(blk.full_row_offset + 1, blk.full_grad_dim).noalias() +=
                inv_s2 * (blk.R * (blk.R.transpose() * rhs_g));
        } else {
            Eigen::VectorXd rhs_g(grad_dim);
            for (Eigen::Index c = 0; c < grad_dim; ++c)
                rhs_g(c) = rhs_full((c + 1) * num_geometries + i);
            const Eigen::VectorXd rig =
                inv_s2 * (blk.R * (blk.R.transpose() * rhs_g));
            for (Eigen::Index c = 0; c < grad_dim; ++c)
                out((c + 1) * num_geometries + i) += rig(c);
        }
    }
    return out;
}

EigenMatrix RigidDeflationState::liftSolvedColumns(
    const EigenMatrix& rhs_full, const EigenMatrix& solved_r) const
{
    EigenMatrix out = liftRowsZeroRigid(solved_r);
    for (Eigen::Index i = 0; i < num_geometries; ++i) {
        const auto& blk = blocks[static_cast<std::size_t>(i)];
        if (blk.rigid_modes <= 0) continue;
        const double inv_s2 = 1.0 / blk.grad_noise_variance;
        if (factor_order) {
            const auto rhs_g =
                rhs_full.middleRows(blk.full_row_offset + 1, blk.full_grad_dim);
            out.middleRows(blk.full_row_offset + 1, blk.full_grad_dim)
                .noalias() += inv_s2 * (blk.R * (blk.R.transpose() * rhs_g));
        } else {
            EigenMatrix rhs_g(grad_dim, rhs_full.cols());
            for (Eigen::Index c = 0; c < grad_dim; ++c)
                rhs_g.row(c) = rhs_full.row((c + 1) * num_geometries + i);
            const EigenMatrix rig =
                inv_s2 * (blk.R * (blk.R.transpose() * rhs_g));
            for (Eigen::Index c = 0; c < grad_dim; ++c)
                out.row((c + 1) * num_geometries + i) += rig.row(c);
        }
    }
    return out;
}

EigenMatrix RigidDeflationState::liftInverse(const EigenMatrix& inv_r) const
{
    const EigenMatrix left = liftRowsZeroRigid(inv_r);
    EigenMatrix out = liftRowsZeroRigid(left.transpose()).transpose();
    for (Eigen::Index i = 0; i < num_geometries; ++i) {
        const auto& blk = blocks[static_cast<std::size_t>(i)];
        if (blk.rigid_modes <= 0) continue;
        const double inv_s2 = 1.0 / blk.grad_noise_variance;
        const EigenMatrix rig = inv_s2 * (blk.R * blk.R.transpose());
        if (factor_order) {
            out.block(blk.full_row_offset + 1, blk.full_row_offset + 1,
                      blk.full_grad_dim, blk.full_grad_dim)
                .noalias() += rig;
        } else {
            for (Eigen::Index c1 = 0; c1 < grad_dim; ++c1) {
                for (Eigen::Index c2 = 0; c2 < grad_dim; ++c2) {
                    out((c1 + 1) * num_geometries + i,
                        (c2 + 1) * num_geometries + i) += rig(c1, c2);
                }
            }
        }
    }
    out = 0.5 * (out + out.transpose());
    return out;
}

Eigen::VectorXd RigidDeflationState::fullInverseDiagonalFromFactor(
    const EigenMatrix& lower_r) const
{
    Eigen::VectorXd diag = Eigen::VectorXd::Zero(full_rows);
    const EigenMatrix W_r =
        lower_r.template triangularView<Eigen::Lower>().solve(
            EigenMatrix::Identity(deflated_rows, deflated_rows));
    for (Eigen::Index i = 0; i < num_geometries; ++i) {
        const auto& blk = blocks[static_cast<std::size_t>(i)];
        const Eigen::Index e_full = fullEnergyIndex(*this, i);
        const Eigen::Index e_def = deflatedEnergyIndex(*this, i);
        diag(e_full) = W_r.col(e_def).squaredNorm();
        Eigen::VectorXd g_diag = Eigen::VectorXd::Zero(blk.full_grad_dim);
        if (blk.deflated_grad_dim > 0) {
            const Eigen::Index g_def = deflatedGradOffset(*this, i);
            const EigenMatrix W_g =
                W_r.middleCols(g_def, blk.deflated_grad_dim) *
                blk.B.transpose();
            g_diag += W_g.colwise().squaredNorm().transpose();
        }
        if (blk.rigid_modes > 0) {
            const double inv_s2 = 1.0 / blk.grad_noise_variance;
            g_diag.array() += inv_s2 * blk.R.rowwise().squaredNorm().array();
        }
        for (Eigen::Index c = 0; c < blk.full_grad_dim; ++c) {
            diag(fullGradIndex(*this, i, c)) = g_diag(c);
        }
    }
    return diag;
}

void RigidDeflationState::updateTargetStats(const Eigen::VectorXd& y_layout)
{
    if (y_layout.size() != full_rows) {
        throw std::invalid_argument(
            "rigid deflation target length does not match full_rows");
    }
    rigid_nlml_logdet_term = 0.0;
    rigid_logdet_only = 0.0;
    rigid_quad_term = 0.0;
    rigid_alpha_sq_norm = 0.0;
    rigid_inv_trace = 0.0;
    rigid_inv_sq_trace = 0.0;
    rigid_alpha_weighted_sq_norm = 0.0;
    a_rigid = Eigen::VectorXd::Zero(full_rows);

    constexpr double kLog2Pi = 1.83787706640934548356;  // std::log(2 * pi)
    for (Eigen::Index i = 0; i < num_geometries; ++i) {
        const auto& blk = blocks[static_cast<std::size_t>(i)];
        if (blk.rigid_modes <= 0) continue;
        const double s2 = blk.grad_noise_variance;
        const double inv_s2 = 1.0 / s2;
        const double r_d = static_cast<double>(blk.rigid_modes);
        rigid_nlml_logdet_term += 0.5 * r_d * (kLog2Pi + std::log(s2));
        rigid_logdet_only += r_d * std::log(s2);
        rigid_inv_trace += r_d * inv_s2;
        rigid_inv_sq_trace += r_d * inv_s2 * inv_s2;

        Eigen::VectorXd g_i(blk.full_grad_dim);
        for (Eigen::Index c = 0; c < blk.full_grad_dim; ++c) {
            g_i(c) = y_layout(fullGradIndex(*this, i, c));
        }
        const Eigen::VectorXd proj = blk.R.transpose() * g_i;
        const double sq_norm = proj.squaredNorm();
        rigid_quad_term += sq_norm * inv_s2;
        rigid_alpha_sq_norm += sq_norm * inv_s2 * inv_s2;
        rigid_alpha_weighted_sq_norm += sq_norm * inv_s2 * inv_s2 * inv_s2;
        const Eigen::VectorXd alpha_rig = inv_s2 * (blk.R * proj);
        for (Eigen::Index c = 0; c < blk.full_grad_dim; ++c) {
            a_rigid(fullGradIndex(*this, i, c)) = alpha_rig(c);
        }
    }
}

bool buildRigidMotionBasisForGeometry(const Eigen::RowVectorXd& coords,
                                      const double cell[9], EigenMatrix& R_out,
                                      EigenMatrix& B_out)
{
    const Eigen::Index D = coords.size();
    const Eigen::Index A = D / 3;
    if (D <= 0 || D != 3 * A || !coords.allFinite()) return false;

    Eigen::MatrixXd T_trans = Eigen::MatrixXd::Zero(D, 3);
    const double inv_sqrt_a = 1.0 / std::sqrt(static_cast<double>(A));
    for (Eigen::Index a = 0; a < A; ++a) {
        T_trans(3 * a + 0, 0) = inv_sqrt_a;
        T_trans(3 * a + 1, 1) = inv_sqrt_a;
        T_trans(3 * a + 2, 2) = inv_sqrt_a;
    }

    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (Eigen::Index a = 0; a < A; ++a) {
        centroid(0) += coords(3 * a + 0);
        centroid(1) += coords(3 * a + 1);
        centroid(2) += coords(3 * a + 2);
    }
    centroid /= static_cast<double>(A);
    if (!centroid.allFinite()) return false;

    std::vector<Eigen::VectorXd> rot_cols;
    rot_cols.reserve(3);

    if (!geometry::cellIsMicLattice(cell)) {
        Eigen::MatrixXd G_rot = Eigen::MatrixXd::Zero(D, 3);
        for (Eigen::Index a = 0; a < A; ++a) {
            const Eigen::Vector3d dx(coords(3 * a + 0) - centroid(0),
                                     coords(3 * a + 1) - centroid(1),
                                     coords(3 * a + 2) - centroid(2));
            // k = 0: e_x x dx = (0, -dz, dy)
            G_rot(3 * a + 1, 0) = -dx(2);
            G_rot(3 * a + 2, 0) = dx(1);
            // k = 1: e_y x dx = (dz, 0, -dx)
            G_rot(3 * a + 0, 1) = dx(2);
            G_rot(3 * a + 2, 1) = -dx(0);
            // k = 2: e_z x dx = (-dy, dx, 0)
            G_rot(3 * a + 0, 2) = -dx(1);
            G_rot(3 * a + 1, 2) = dx(0);
        }
        const double grot_norm = G_rot.norm();
        if (std::isfinite(grot_norm) && grot_norm > 0.0) {
            Eigen::JacobiSVD<Eigen::MatrixXd> svd(G_rot, Eigen::ComputeThinU);
            const auto& sv = svd.singularValues();
            const double s0 = sv.size() > 0 ? sv(0) : 0.0;
            for (Eigen::Index j = 0; j < sv.size(); ++j) {
                if (s0 > 0.0 && sv(j) > 1e-10 * s0) {
                    rot_cols.push_back(svd.matrixU().col(j));
                }
            }
        }
    } else {
        const auto periodic = geometry::cellPeriodicAxes(cell);
        const int n_periodic = (periodic[0] ? 1 : 0) + (periodic[1] ? 1 : 0) +
                               (periodic[2] ? 1 : 0);
        if (n_periodic == 1) {
            const int axis_row = periodic[0] ? 0 : (periodic[1] ? 1 : 2);
            Eigen::Vector3d axis_vec(cell[3 * axis_row + 0],
                                     cell[3 * axis_row + 1],
                                     cell[3 * axis_row + 2]);
            const double axis_norm = axis_vec.norm();
            if (std::isfinite(axis_norm) && axis_norm > 0.0) {
                axis_vec /= axis_norm;
                Eigen::VectorXd g_ax(D);
                double extent2 = 0.0;
                for (Eigen::Index a = 0; a < A; ++a) {
                    const Eigen::Vector3d dx(coords(3 * a + 0) - centroid(0),
                                             coords(3 * a + 1) - centroid(1),
                                             coords(3 * a + 2) - centroid(2));
                    extent2 += dx.squaredNorm();
                    const Eigen::Vector3d cross = axis_vec.cross(dx);
                    g_ax(3 * a + 0) = cross(0);
                    g_ax(3 * a + 1) = cross(1);
                    g_ax(3 * a + 2) = cross(2);
                }
                const double nrm = g_ax.norm();
                const double extent = std::sqrt(extent2);
                if (std::isfinite(nrm) && extent > 0.0 &&
                    nrm > 1e-10 * extent) {
                    rot_cols.push_back(g_ax);
                }
            }
        }
    }

    std::vector<Eigen::VectorXd> rigid_cols;
    rigid_cols.reserve(3 + rot_cols.size());
    for (Eigen::Index k = 0; k < 3; ++k) {
        rigid_cols.push_back(T_trans.col(k));
    }
    for (Eigen::Index j = 0; j < static_cast<Eigen::Index>(rot_cols.size());
         ++j) {
        Eigen::VectorXd v = rot_cols[static_cast<std::size_t>(j)];
        const double v_before = v.norm();
        v.noalias() -= T_trans * (T_trans.transpose() * v);
        const double vn = v.norm();
        if (!(vn > 0.0) || !std::isfinite(vn)) continue;
        if (v_before > 0.0 && vn <= 1e-10 * v_before) continue;
        rigid_cols.push_back(v / vn);
    }
    if (rigid_cols.empty() ||
        static_cast<Eigen::Index>(rigid_cols.size()) > D) {
        return false;
    }
    Eigen::MatrixXd R_raw(D, static_cast<Eigen::Index>(rigid_cols.size()));
    for (Eigen::Index j = 0; j < static_cast<Eigen::Index>(rigid_cols.size());
         ++j) {
        R_raw.col(j) = rigid_cols[static_cast<std::size_t>(j)];
    }
    if (!R_raw.allFinite()) return false;

    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(R_raw);
    qr.setThreshold(1e-10);
    const Eigen::Index rank = qr.rank();
    if (rank <= 0 || rank > D) return false;
    auto sequence = qr.householderQ();
    sequence.setLength(rank);
    const Eigen::MatrixXd rigid =
        (sequence * Eigen::MatrixXd::Identity(D, rank)).eval();
    if (rigid.cols() != rank || !rigid.allFinite()) return false;
    Eigen::HouseholderQR<Eigen::MatrixXd> complete(rigid);
    const Eigen::MatrixXd Q =
        complete.householderQ() * Eigen::MatrixXd::Identity(D, D);
    R_out = Q.leftCols(rank);
    B_out = Q.rightCols(D - rank);
    return R_out.allFinite() && B_out.allFinite();
}

bool prepareRigidDeflationState(
    bool enabled, bool factor_order, const AtomsConfiguration& conf_info,
    const EigenMatrix& x_layout, const Eigen::VectorXd& x_ind_layout,
    const Eigen::VectorXd& diag_noise_layout, double uniform_extra_noise,
    bool unsupported_kernel_or_likelihood, RigidDeflationState& state,
    RigidDeflationDiagnostic& diag)
{
    state.reset();
    diag = RigidDeflationDiagnostic{};
    diag.requested = enabled;
    diag.full_rows = x_layout.rows();
    diag.deflated_rows = x_layout.rows();

    if (!enabled) {
        diag.reason = "disabled_by_config";
        return false;
    }
    if (unsupported_kernel_or_likelihood) {
        diag.reason = "unsupported_kernel_or_likelihood";
        return false;
    }

    const Eigen::Index N = x_layout.rows();
    const Eigen::Index D = x_layout.cols() - 1;
    if (N <= 0 || D <= 0 || x_ind_layout.size() != N ||
        diag_noise_layout.size() != N || !x_layout.allFinite() ||
        !x_ind_layout.allFinite() || !diag_noise_layout.allFinite()) {
        diag.reason = "non_cartesian_channel_layout";
        return false;
    }

    // Require no frozen or active-frozen atoms in the kernel frame, and all D
    // coordinates matching 3 * n_moving_atoms.
    const bool has_frozen_frame =
        conf_info.atoms_froz_active.positions.size() > 0 ||
        conf_info.atoms_froz_inactive.positions.size() > 0 ||
        conf_info.atoms_mov.type.size() <= 0 ||
        D != 3 * conf_info.atoms_mov.type.size() ||
        (conf_info.is_frozen.size() > 0 &&
         !(conf_info.is_frozen.array() == MOVING_ATOM).all());
    if (has_frozen_frame) {
        diag.reason = "frozen_atoms_in_kernel_frame";
        return false;
    }

    // Complete Cartesian channel layout verification.
    if (N % (1 + D) != 0) {
        diag.reason = "non_cartesian_channel_layout";
        return false;
    }
    const Eigen::Index M = N / (1 + D);
    diag.geometries = M;

    if (factor_order) {
        for (Eigen::Index i = 0; i < M; ++i) {
            const Eigen::Index base = i * (1 + D);
            if (x_ind_layout(base) != 0.0) {
                diag.reason = "non_cartesian_channel_layout";
                return false;
            }
            const auto ref_pos = x_layout.row(base).head(D);
            for (Eigen::Index c = 0; c < D; ++c) {
                if (x_ind_layout(base + 1 + c) != static_cast<double>(c + 1) ||
                    !(x_layout.row(base + 1 + c).head(D).array() ==
                      ref_pos.array())
                         .all()) {
                    diag.reason = "non_cartesian_channel_layout";
                    return false;
                }
            }
        }
    } else {
        const ObservationChannelLayout channels(x_ind_layout);
        if (!channels.completeCartesian(D) ||
            !channels.repeatsCoordinates(x_layout, D) ||
            channels.rowsPerChannel() != M) {
            diag.reason = "non_cartesian_channel_layout";
            return false;
        }
    }

    state.factor_order = factor_order;
    state.full_rows = N;
    state.num_geometries = M;
    state.grad_dim = D;
    state.blocks.resize(static_cast<std::size_t>(M));

    Eigen::Index def_offset = factor_order ? 0 : M;
    Eigen::Index total_rigid = 0;

    for (Eigen::Index i = 0; i < M; ++i) {
        auto& blk = state.blocks[static_cast<std::size_t>(i)];
        blk.full_row_offset = factor_order ? i * (1 + D) : i;
        blk.deflated_row_offset = def_offset;
        blk.full_grad_dim = D;

        // Uniform per-row noise check within each gradient block.
        double vmin = std::numeric_limits<double>::infinity();
        double vmax = -std::numeric_limits<double>::infinity();
        double vsum = 0.0;
        for (Eigen::Index c = 0; c < D; ++c) {
            const Eigen::Index idx =
                factor_order ? (i * (1 + D) + 1 + c) : ((c + 1) * M + i);
            const double v = diag_noise_layout(idx) + uniform_extra_noise;
            vmin = std::min(vmin, v);
            vmax = std::max(vmax, v);
            vsum += v;
        }
        const double vavg = vsum / static_cast<double>(D);
        if (!std::isfinite(vmin) || !std::isfinite(vmax) || !(vmin > 0.0) ||
            (vmax - vmin) > 1e-12 * vmax) {
            state.reset();
            diag.reason = "nonuniform_gradient_noise";
            return false;
        }
        blk.grad_noise_variance = vavg;

        const Eigen::RowVectorXd coords =
            factor_order ? x_layout.row(i * (1 + D)).head(D)
                         : x_layout.row(i).head(D);
        if (!buildRigidMotionBasisForGeometry(coords, conf_info.cell, blk.R,
                                              blk.B)) {
            state.reset();
            diag.reason = "zero_rigid_modes";
            return false;
        }
        blk.rigid_modes = blk.R.cols();
        blk.deflated_grad_dim = blk.B.cols();
        if (blk.rigid_modes <= 0) {
            state.reset();
            diag.reason = "zero_rigid_modes";
            return false;
        }

        total_rigid += blk.rigid_modes;
        def_offset +=
            factor_order ? (1 + blk.deflated_grad_dim) : blk.deflated_grad_dim;
    }

    state.deflated_rows = def_offset;
    diag.deflated_rows = state.deflated_rows;
    diag.rigid_modes = total_rigid;
    if (total_rigid <= 0 || state.deflated_rows >= state.full_rows) {
        state.reset();
        diag.reason = "zero_rigid_modes";
        return false;
    }

    return true;
}

bool verifySignalKernelRigidNullspace(const EigenMatrix& signal_kernel,
                                      const RigidDeflationState& state,
                                      RigidDeflationDiagnostic& diag,
                                      double rel_tol)
{
    if (signal_kernel.rows() != state.full_rows ||
        signal_kernel.cols() != state.full_rows) {
        diag.reason = "kernel_nullspace_check_failed";
        return false;
    }

    double kr_sq = 0.0;
    double k_grad_sq = 0.0;
    double schur_err = 0.0;
    const Eigen::Index M = state.num_geometries;
    const Eigen::Index D = state.grad_dim;

    if (state.factor_order) {
        for (Eigen::Index i = 0; i < M; ++i) {
            const auto& blk = state.blocks[static_cast<std::size_t>(i)];
            const auto K_cols =
                signal_kernel.middleCols(blk.full_row_offset + 1, D);
            const double blk_k_sq = K_cols.squaredNorm();
            k_grad_sq += blk_k_sq;
            const EigenMatrix KR = K_cols * blk.R;
            const double blk_kr_sq = KR.squaredNorm();
            kr_sq += blk_kr_sq;
            if (!(blk.grad_noise_variance > 0.0)) {
                diag.reason = "kernel_nullspace_check_failed";
                return false;
            }
            schur_err += blk_kr_sq / blk.grad_noise_variance;
        }
    } else {
        EigenMatrix K_cols(state.full_rows, D);
        for (Eigen::Index i = 0; i < M; ++i) {
            const auto& blk = state.blocks[static_cast<std::size_t>(i)];
            for (Eigen::Index c = 0; c < D; ++c) {
                K_cols.col(c) = signal_kernel.col((c + 1) * M + i);
            }
            const double blk_k_sq = K_cols.squaredNorm();
            k_grad_sq += blk_k_sq;
            const EigenMatrix KR = K_cols * blk.R;
            const double blk_kr_sq = KR.squaredNorm();
            kr_sq += blk_kr_sq;
            if (!(blk.grad_noise_variance > 0.0)) {
                diag.reason = "kernel_nullspace_check_failed";
                return false;
            }
            schur_err += blk_kr_sq / blk.grad_noise_variance;
        }
    }

    const double kr_norm = std::sqrt(kr_sq);
    const double k_grad_norm = std::sqrt(k_grad_sq);
    const double scale = std::max(1.0e-30, k_grad_norm);
    const double rel_norm = kr_norm / scale;
    // ||KR||^2 / sigma2 grows as the noise shrinks. Dividing by ||K||, not
    // by ||K||^2 / sigma2, is what separates deflated_exact from
    // deflated_projected.
    const double rel_schur_err = schur_err / scale;
    diag.kernel_null_norm = kr_norm;
    diag.kernel_relative_null_norm = rel_norm;
    diag.kernel_schur_null_error = schur_err;
    diag.kernel_relative_schur_null_error = rel_schur_err;

    if (!std::isfinite(kr_norm) || !std::isfinite(k_grad_norm) ||
        !std::isfinite(schur_err) || kr_norm > rel_tol * scale) {
        diag.applied = false;
        diag.reason = "kernel_nullspace_check_failed";
        diag.deflated_rows = diag.full_rows;
        diag.rigid_modes = 0;
        return false;
    }

    diag.applied = true;
    diag.reason =
        (rel_schur_err <= rel_tol) ? "deflated_exact" : "deflated_projected";
    return true;
}

bool verifyCrossBlockRigidNullspace(const EigenMatrix& cross_kernel,
                                    const RigidDeflationState& tail_state,
                                    const RigidDeflationState& old_state,
                                    RigidDeflationDiagnostic& diag,
                                    double rel_tol)
{
    if (!tail_state.factor_order || !old_state.factor_order ||
        cross_kernel.rows() != tail_state.full_rows ||
        cross_kernel.cols() != old_state.full_rows) {
        diag.applied = false;
        diag.reason = "kernel_nullspace_check_failed";
        return false;
    }

    double left_kr_sq = 0.0;
    double left_grad_sq = 0.0;
    double left_schur_err = 0.0;
    for (Eigen::Index i = 0; i < tail_state.num_geometries; ++i) {
        const auto& blk = tail_state.blocks[static_cast<std::size_t>(i)];
        const auto K_rows =
            cross_kernel.middleRows(blk.full_row_offset + 1, blk.full_grad_dim);
        const double blk_k_sq = K_rows.squaredNorm();
        left_grad_sq += blk_k_sq;
        const EigenMatrix RK = blk.R.transpose() * K_rows;
        const double blk_sq = RK.squaredNorm();
        left_kr_sq += blk_sq;
        if (!(blk.grad_noise_variance > 0.0)) {
            diag.applied = false;
            diag.reason = "kernel_nullspace_check_failed";
            return false;
        }
        left_schur_err += blk_sq / blk.grad_noise_variance;
    }

    double right_kr_sq = 0.0;
    double right_grad_sq = 0.0;
    double right_schur_err = 0.0;
    for (Eigen::Index j = 0; j < old_state.num_geometries; ++j) {
        const auto& blk = old_state.blocks[static_cast<std::size_t>(j)];
        const auto K_cols =
            cross_kernel.middleCols(blk.full_row_offset + 1, blk.full_grad_dim);
        const double blk_k_sq = K_cols.squaredNorm();
        right_grad_sq += blk_k_sq;
        const EigenMatrix KR = K_cols * blk.R;
        const double blk_sq = KR.squaredNorm();
        right_kr_sq += blk_sq;
        if (!(blk.grad_noise_variance > 0.0)) {
            diag.applied = false;
            diag.reason = "kernel_nullspace_check_failed";
            return false;
        }
        right_schur_err += blk_sq / blk.grad_noise_variance;
    }

    const double kr_norm = std::sqrt(left_kr_sq + right_kr_sq);
    const double k_grad_norm = std::sqrt(left_grad_sq + right_grad_sq);
    const double scale = std::max(1.0e-30, k_grad_norm);
    const double rel_norm = kr_norm / scale;
    const double schur_err = left_schur_err + right_schur_err;
    const double rel_schur_err = schur_err / scale;

    diag.kernel_null_norm = std::max(diag.kernel_null_norm, kr_norm);
    diag.kernel_relative_null_norm =
        std::max(diag.kernel_relative_null_norm, rel_norm);
    diag.kernel_schur_null_error =
        std::max(diag.kernel_schur_null_error, schur_err);
    diag.kernel_relative_schur_null_error =
        std::max(diag.kernel_relative_schur_null_error, rel_schur_err);

    if (!std::isfinite(kr_norm) || !std::isfinite(k_grad_norm) ||
        !std::isfinite(schur_err) || kr_norm > rel_tol * scale) {
        diag.applied = false;
        diag.reason = "kernel_nullspace_check_failed";
        diag.deflated_rows = diag.full_rows;
        diag.rigid_modes = 0;
        return false;
    }

    diag.applied = true;
    diag.reason = (std::max(diag.kernel_relative_schur_null_error,
                            rel_schur_err) <= rel_tol)
                      ? "deflated_exact"
                      : "deflated_projected";
    return true;
}

void validateRigidNullDeflationConfiguration(bool use_rigid_null_deflation,
                                             bool principled_nugget,
                                             bool scalapack_backend)
{
    if (!use_rigid_null_deflation) return;
    if (scalapack_backend) {
        throw std::invalid_argument(
            "use_rigid_null_deflation is not supported with the ScaLAPACK "
            "distributed backend; set use_rigid_null_deflation = false or "
            "build without ScaLAPACK");
    }
    if (principled_nugget) {
        throw std::invalid_argument(
            "use_rigid_null_deflation cannot be combined with "
            "principled_nugget: the Marchildon-Zingg diagonal nugget "
            "eta * diag(K) is orientation-dependent and couples rigid-motion "
            "modes to internal coordinates (B^T diag(K) R != 0). Disable "
            "principled_nugget (principled_nugget = false / "
            "--principled-nugget false) when enabling "
            "use_rigid_null_deflation");
    }
}

}  // namespace detail
}  // namespace gpr
