// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "RFFModel.h"

#include <random>
#include <stdexcept>

#include "JointObservation.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

#include "../auxiliary/InverseDistanceDescriptor.h"
#include "../linalg/CutlassGemm.h"
#include "../linalg/DenseLLTInverse.h"
#include "../linalg/ExactSum.h"
#include "../linalg/MpiCollectives.h"
#include "../linalg/MpiCommunicator.h"
#ifdef GPR_LINALG_SCALAPACK
#include "../linalg/DistributedState.h"
#include "../linalg/ScalapackPDPotrfInverse.h"
#endif

// Per-instance Cholesky/solve via the KernelInverse interface keeps the RFF
// BLR factorisation isolated from the GP's training-cov factorisation.
// The GP-side decomposeCovarianceMatrixScalapack path owns
// DistributedState::cached_L(); RFF factorisations therefore keep their L
// state on the KernelInverse instance (DenseLLTInverse holds an Eigen::LLT,
// ScalapackPDPotrfInverse holds its own L_dist_).
namespace gpr {

RFFModel::RFFModel(std::shared_ptr<const linalg::MpiCommunicator> communication)
    : communication_(std::move(communication))
{
    if (!communication_)
        throw std::invalid_argument("RFF model requires communication");
}

void RFFModel::build(SexpatCF& kernel, const AtomsConfiguration&,
                     const Observation& training_data, int D_rff,
                     double noise_var, double grad_noise_var)
{
    built_ = false;
    inverse_.reset();
    detail::requireJointTrainingObservation(training_data, "RFFModel::build");
    D_rff_ = D_rff;
    normal_equation_backend_ = NormalEquationBackend::Eigen;
    conf_info_.copy(kernel.getConfInfo());
    far_field_radius_ = kernel.farFieldRadius();

    int d_feat = InverseDistanceDescriptor::featureDimension(conf_info_,
                                                             far_field_radius_);
    Eigen::Index N = training_data.R.rows();
    Eigen::Index D = training_data.R.cols();  // 3 * N_mov

    // --- Sample frequencies from spectral density ---
    // The SE kernel with dist_at convention has effective per-feature
    // variance 1/(2*l^2), giving spectral density N(0, 2/l^2).
    // s2 = 1/l^2, so std_dev = sqrt(2 * s2) = sqrt(2) / l.
    FieldMatrixd& ls = kernel.getLengthScaleRef();
    std::vector<int> pt = InverseDistanceDescriptor::featurePairtypes(
        conf_info_, far_field_radius_);

    // s2 per pairtype: s2[p] = 1/l_p^2
    Eigen::Index n_pt = ls.size();
    Eigen::VectorXd s2(n_pt);
    for (Eigen::Index p = 0; p < n_pt; ++p) {
        double l = *(ls.data() + p);
        s2(p) = 1.0 / (l * l);
    }
    // If single lengthscale (non-ARD), replicate to all pairtypes
    if (n_pt == 1 && conf_info_.n_pt > 1) {
        double ref = s2(0);
        s2.resize(conf_info_.n_pt);
        s2.setConstant(ref);
    }

    // Sample W: each column f has std_dev = sqrt(2 * s2[pt[f]])
    std::mt19937 rng(42);  // fixed seed for reproducibility
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 2.0 * M_PI);

    W_.resize(D_rff, d_feat);
    b_.resize(D_rff);
    for (int f = 0; f < d_feat; ++f) {
        const int ptf = pt[static_cast<std::size_t>(f)];
        double s2_f = 0.0;
        if (ptf >= 0 && ptf < s2.size()) {
            s2_f = s2(ptf);
        } else if (s2.size() == 1) {
            s2_f = s2(0);
        } else {
            continue;
        }
        const double std_dev = std::sqrt(2.0 * s2_f);
        for (int r = 0; r < D_rff; ++r) {
            W_(r, f) = normal(rng) * std_dev;
        }
    }
    for (int r = 0; r < D_rff; ++r) {
        b_(r) = uniform(rng);
    }

    double sigma = std::sqrt(kernel.getMagnSigma2());
    c_ = sigma * std::sqrt(2.0 / D_rff);

    // --- Build design matrix Z ---
    // Layout: [energy rows (N); gradient rows (N*D)]
    // Gradient rows are in column-major order within each point:
    //   row N + (i-1)*D + d for point i, dimension d (0-indexed: N + i*D + d)
    //
    // Constant-feature column (D_eff = D_rff + 1, last column): the
    // ConstantCF kernel adds a constant offset to the GP energy that
    // a pure cosine-feature RFF cannot represent (cos(W phi + b)
    // has zero mean over the random b ~ U(0, 2 pi) for a generic
    // input). Without this column the BLR cannot fit the data's
    // constant component and the predict mean produces large errors
    // (downstream the dimer's curvature finite-difference goes NaN).
    // Mirror of the Rust ChemGP implementation
    // (rg_main/Rust/ChemGP/crates/chemgp-core/src/rff.rs lines 91-93).
    // The constant feature is 1.0 on energy rows and 0.0 on gradient
    // rows (the constant kernel has no spatial derivative).
    const Eigen::Index D_eff = D_rff + 1;

    // --- MPI distribution of Z assembly + ZtP*Z ----------------------
    //
    // With MPI (GPR_HAVE_MPI build + MPI_Initialized at runtime + np
    // > 1): partition the N training points across ranks via a contig
    // [my_lo, my_hi) slab. Each rank assembles its local Z_loc
    // (n_loc_rows x D_eff with n_loc_rows = (my_hi - my_lo) * (1 + D)),
    // forms its partial A_loc = Z_loc^T diag(prec_loc) Z_loc and
    // rhs_loc = Z_loc^T diag(prec_loc) y_loc. Multi-rank builds reduce
    // the compact normal equations to rank 0, scatter A into the BLACS
    // grid, and factor the distributed matrix through KernelInverse.
    //
    // Why collect A + rhs rather than Z: the global Z is
    // n_obs x D_eff = O(N * D * D_rff) entries, vs A which is fixed at
    // D_eff^2 = O(D_rff^2). For N >> D_rff (the regime where RFF wins
    // over exact GP) the reduction volume drops from O(N * D * D_rff)
    // to O(D_rff^2) -- 4-5 orders of magnitude smaller for the smoke
    // sizes (~200 obs * 15 dim * 256 features vs 257^2).
    int mpi_nprocs = 1;
    int mpi_rank = 0;
#ifdef GPR_HAVE_CUTLASS
    int mpi_local_nprocs = 1;
    int mpi_local_rank = 0;
#endif
#ifdef GPR_HAVE_MPI
    {
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            if (!communication_)
                communication_ =
                    std::make_shared<linalg::MpiCommunicator>(MPI_COMM_WORLD);
            const auto process_group = communication_->view();
            mpi_nprocs = process_group.nprocs;
            mpi_rank = process_group.rank;

#ifdef GPR_HAVE_CUTLASS
            // Device selection uses the node-local ranks of this process
            // group; other searches need not enter this collective.
            MPI_Comm local_comm = MPI_COMM_NULL;
            MPI_Comm_split_type(process_group.comm, MPI_COMM_TYPE_SHARED,
                                mpi_rank, MPI_INFO_NULL, &local_comm);
            if (local_comm != MPI_COMM_NULL) {
                MPI_Comm_size(local_comm, &mpi_local_nprocs);
                MPI_Comm_rank(local_comm, &mpi_local_rank);
                MPI_Comm_free(&local_comm);
            }
#endif
        }
    }
#endif

    // Contig slab partition: rank r owns points [N*r/np, N*(r+1)/np).
    // Falls back to the full range when np == 1, so the serial path is
    // covered by the same code below (no separate uniprocessor branch).
    // --- Energy reference (MPI-uniform training_data.E(0,0) read) ---
    const auto energy_at = [&](Eigen::Index row) -> double {
        return training_data.E.rows() == 1 ? training_data.E(0, row)
                                           : training_data.E(row, 0);
    };
    e_ref_ = training_data.E.size() > 0 ? energy_at(0) : 0.0;

    // Fixed canonical observation tiles so local GEMM blocking and exact
    // cross-rank accumulation are independent of mpi_nprocs.
    constexpr Eigen::Index kObsTile = 8;
    const Eigen::Index n_obs_tiles = (N + kObsTile - 1) / kObsTile;
    std::vector<EigenMatrix> owned_A_tiles;
    std::vector<linalg::ExactSum> rhs_exact(static_cast<std::size_t>(D_eff));
    Eigen::VectorXd phi;
    EigenMatrix J_phi;

    for (Eigen::Index tile = mpi_rank; tile < n_obs_tiles; tile += mpi_nprocs) {
        const Eigen::Index tile_lo = tile * kObsTile;
        const Eigen::Index n_loc = std::min(kObsTile, N - tile_lo);
        const Eigen::Index n_loc_rows = n_loc * (1 + D);
        EigenMatrix Z_loc = EigenMatrix::Zero(n_loc_rows, D_eff);
        Eigen::VectorXd y_loc(n_loc_rows);
        Eigen::VectorXd prec_loc(n_loc_rows);

        for (Eigen::Index i_loc = 0; i_loc < n_loc; ++i_loc) {
            const Eigen::Index i = tile_lo + i_loc;
            Coord xi(1, D);
            xi.row(0) = training_data.R.row(i);
            InverseDistanceDescriptor::computeWithJacobian(
                xi, conf_info_, phi, J_phi, far_field_radius_);

            Eigen::VectorXd u = W_ * phi + b_;
            Eigen::VectorXd z = c_ * u.array().cos().matrix();

            Z_loc.row(i_loc).head(D_rff) = z.transpose();
            Z_loc(i_loc, D_rff) = 1.0;
            y_loc(i_loc) = energy_at(i) - e_ref_;
            prec_loc(i_loc) = 1.0 / noise_var;

            Eigen::VectorXd sin_u = u.array().sin().matrix();
            EigenMatrix WJ = W_ * J_phi;
            for (Eigen::Index d = 0; d < D; ++d) {
                const Eigen::Index row = n_loc + i_loc * D + d;
                Z_loc.row(row).head(D_rff) =
                    (-c_ * sin_u.array() * WJ.col(d).array())
                        .matrix()
                        .transpose();
                y_loc(row) = training_data.G(i, d);
                prec_loc(row) = 1.0 / grad_noise_var;
            }
        }

        EigenMatrix ZtP_loc = Z_loc.transpose();
        for (Eigen::Index j = 0; j < n_loc_rows; ++j) {
            ZtP_loc.col(j) *= prec_loc(j);
        }

        EigenMatrix A_tile(D_eff, D_eff);
        Eigen::VectorXd rhs_tile(D_eff);
        bool used_cutlass = false;
#ifdef GPR_HAVE_CUTLASS
        if (linalg::cutlass::availableForLocalRank(mpi_local_rank,
                                                   mpi_local_nprocs)) {
            A_tile = linalg::cutlass::gemm_nn(ZtP_loc, Z_loc);
            EigenMatrix y_mat(y_loc.rows(), 1);
            y_mat.col(0) = y_loc;
            const EigenMatrix rhs_mat =
                linalg::cutlass::gemm_nn(ZtP_loc, y_mat);
            rhs_tile = rhs_mat.col(0);
            used_cutlass = true;
            normal_equation_backend_ = NormalEquationBackend::Cutlass;
        }
#endif
        if (!used_cutlass) {
            A_tile.noalias() = ZtP_loc * Z_loc;
            rhs_tile.noalias() = ZtP_loc * y_loc;
        }
        owned_A_tiles.push_back(std::move(A_tile));
        for (Eigen::Index r = 0; r < D_eff; ++r) {
            rhs_exact[static_cast<std::size_t>(r)].add(rhs_tile(r));
        }
    }

#ifdef GPR_HAVE_MPI
    if (mpi_nprocs > 1) {
#ifndef GPR_LINALG_SCALAPACK
        throw std::runtime_error(
            "RFFModel::build: multi-rank MPI RFF requires "
            "linalg_backend=scalapack");
#endif
    }
#endif

    if (mpi_nprocs > 1) {
        linalg::exact_sum_bcast(rhs_exact.data(), static_cast<int>(D_eff),
                                communication_->view());
    }
    Eigen::VectorXd rhs(D_eff);
    for (Eigen::Index r = 0; r < D_eff; ++r)
        rhs(r) = rhs_exact[static_cast<std::size_t>(r)].value();

    EigenMatrix A(D_eff, D_eff);
    constexpr Eigen::Index kRowBatch = 32;
    std::vector<linalg::ExactSum> row_exact;
    for (Eigen::Index r0 = 0; r0 < D_eff; r0 += kRowBatch) {
        const Eigen::Index rlen = std::min(kRowBatch, D_eff - r0);
        row_exact.assign(static_cast<std::size_t>(rlen * D_eff),
                         linalg::ExactSum{});
        for (const auto& tile_mat: owned_A_tiles) {
            for (Eigen::Index col = 0; col < D_eff; ++col) {
                for (Eigen::Index dr = 0; dr < rlen; ++dr) {
                    row_exact[static_cast<std::size_t>(dr + col * rlen)].add(
                        tile_mat(r0 + dr, col));
                }
            }
        }
        if (mpi_nprocs > 1) {
            linalg::exact_sum_bcast(row_exact.data(),
                                    static_cast<int>(rlen * D_eff),
                                    communication_->view());
        }
        for (Eigen::Index col = 0; col < D_eff; ++col) {
            for (Eigen::Index dr = 0; dr < rlen; ++dr) {
                A(r0 + dr, col) =
                    row_exact[static_cast<std::size_t>(dr + col * rlen)]
                        .value();
            }
        }
    }
    if (mpi_nprocs > 1 && mpi_rank != 0) {
        A.resize(0, 0);
        rhs.resize(0);
    }

    // BLR ridge: A <- A + I (regularises the small-D_rff overdetermined
    // system; same coefficient as the serial BLR path). The energy rows
    // are centered on training_data.E(0, 0) during y_loc assembly so the
    // BLR coefficients stay small
    // when the absolute energy magnitude must be represented by random
    // cosine features; mirror of ChemGP's chemgp-core/src/predict.rs
    // build_pred_model_full).
    A.diagonal().array() += 1.0;

    // Factorise A = L L^T through the build-selected KernelInverse impl.
    // ScalapackPDPotrfInverse scatters rank 0's A through the BLACS grid
    // and runs pdpotrf on the distributed slab so the (D_eff x D_eff)
    // Cholesky and every downstream solve is a real ScaLAPACK collective,
    // matching the dimer / GP training-cov factorisation pattern.
    // DenseLLTInverse is the rank-local Eigen LLT fallback for the eigen
    // backend or for the np == 1 single-rank case.
    //
    // Per-instance L state in both impls is the explicit reason the RFF
    // factorisation does not pollute DistributedState's singleton L cache,
    // which the GP-side decomposeCovarianceMatrixScalapack owns and
    // reuses via cached_L() across hot-path calculateVariance calls.
    auto try_factor = [&](double ridge_bump) -> bool {
        if (ridge_bump > 0.0) A.diagonal().array() += ridge_bump;

#ifdef GPR_LINALG_SCALAPACK
        if (mpi_nprocs > 1) {
            if (!distributed_state_)
                distributed_state_ =
                    std::make_shared<linalg::DistributedState>(communication_);
            auto& st = *distributed_state_;
            st.initialize();
            int desc[9];
            std::vector<double> A_dist = st.scatter(
                A, static_cast<int>(D_eff), static_cast<int>(D_eff), desc);
            auto inv = std::make_unique<linalg::ScalapackPDPotrfInverse>(
                distributed_state_);
            if (!inv->factorise(std::move(A_dist), desc,
                                static_cast<int>(D_eff))) {
                return false;
            }
            inverse_ = std::move(inv);
            return true;
        }
#endif
        auto inv = std::make_unique<linalg::DenseLLTInverse>();
        if (!inv->factorise(A)) return false;
        inverse_ = std::move(inv);
        return true;
    };

    bool ok = try_factor(0.0);
    if (!ok) ok = try_factor(1e-6);
    if (!ok) {
        throw std::runtime_error(
            "RFFModel::build: Cholesky failed even after 1e-6 ridge bump");
    }

    // alpha = A^{-1} rhs, where rhs is the collective
    // sum_r Z_r^T diag(prec_r) y_r. Single solve through the per-instance
    // KernelInverse -- pdtrsm collectives under scalapack, Eigen LLT
    // solve_mat under eigen.
    alpha_ = inverse_->solve(rhs);

    built_ = true;
}

void RFFModel::calculatePotential(Observation& image) const
{
    Eigen::Index N_test = image.R.rows();
    Eigen::Index D = image.R.cols();

    // Layout matches the rest of the GPR predict path
    // (writeBMAOutput / calculatePotential MAP convention):
    //   image.E is (1, N_test) row vector -- caller indexes E(0, k)
    //   image.G is (N_test, D)            -- caller indexes G(k, d)
    // The dimer reads approx_obs.E(0, 1) for the second image during
    // rotation/translation steps, so E uses the row-vector layout here.
    image.E.resize(1, N_test);
    image.G.resize(N_test, D);

    Eigen::VectorXd phi;
    EigenMatrix J_phi;

    // alpha layout matches the constant-feature build: alpha[0..D_rff)
    // are the cosine-feature weights, alpha[D_rff] is the constant
    // offset. Predict separately so the constant always contributes
    // to energy but never to the gradient.
    const Eigen::Index D_rff = W_.rows();
    const auto alpha_cos = alpha_.head(D_rff);
    const double alpha_const = (alpha_.size() > D_rff) ? alpha_(D_rff) : 0.0;

    for (Eigen::Index i = 0; i < N_test; ++i) {
        Coord xi(1, D);
        xi.row(0) = image.R.row(i);

        InverseDistanceDescriptor::computeWithJacobian(
            xi, conf_info_, phi, J_phi, far_field_radius_);

        Eigen::VectorXd u = W_ * phi + b_;
        Eigen::VectorXd z = c_ * u.array().cos().matrix();

        // Energy prediction: cosine-feature contribution + constant
        // offset + reference energy added back (mirror of ChemGP's
        // apply_prior_to_prediction with PriorMeanConfig::Zero;
        // prior_e = reference_energy in that branch). E is the
        // (1, N_test) row vector laid out by the resize above.
        image.E(0, i) = z.dot(alpha_cos) + alpha_const + e_ref_;

        // Gradient prediction: G_d = J_z[:,d]^T * alpha_cos
        // (constant kernel has zero spatial derivative)
        Eigen::VectorXd sin_u = u.array().sin().matrix();
        EigenMatrix WJ = W_ * J_phi;  // (D_rff x D)
        for (Eigen::Index d = 0; d < D; ++d) {
            Eigen::VectorXd jz_d =
                (-c_ * sin_u.array() * WJ.col(d).array()).matrix();
            image.G(i, d) = jz_d.dot(alpha_cos);
        }
    }
}

bool RFFModel::meanHessianVector(const Eigen::VectorXd& x,
                                 const Eigen::VectorXd& v,
                                 Eigen::VectorXd& action) const
{
    action.resize(0);
    if (!built_ || x.size() == 0 || v.size() != x.size()) return false;
    Coord xi(1, x.size());
    xi.row(0) = x.transpose();
    Eigen::VectorXd phi;
    EigenMatrix J_phi, H_phi_direction;
    InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
        xi, conf_info_, v, phi, J_phi, H_phi_direction, far_field_radius_);
    if (phi.size() != W_.cols()) return false;
    // m = c alpha^T cos(u), u = W phi + b, so with s = alpha o sin(u):
    // H v = J^T W^T (-c alpha o cos(u) o (W J v)) + (D_v J)^T W^T (-c s).
    const Eigen::Index D_rff = W_.rows();
    const auto alpha_cos = alpha_.head(D_rff);
    const Eigen::VectorXd u = W_ * phi + b_;
    const Eigen::VectorXd curvature =
        (-c_ * alpha_cos.array() * u.array().cos() * (W_ * (J_phi * v)).array())
            .matrix();
    const Eigen::VectorXd slope =
        (-c_ * alpha_cos.array() * u.array().sin()).matrix();
    action = J_phi.transpose() * (W_.transpose() * curvature) +
             H_phi_direction.transpose() * (W_.transpose() * slope);
    return action.allFinite();
}

void RFFModel::calculateVariance(Observation& image) const
{
    Eigen::Index N_test = image.R.rows();
    Eigen::Index D = image.R.cols();

    // (1, N_test) layout to match the rest of the GPR predict path
    // (see calculatePotential above for the rationale).
    image.E.resize(1, N_test);
    image.G.resize(N_test, D);

    if (!inverse_) {
        throw std::logic_error(
            "RFFModel::calculateVariance called before build()");
    }

    Eigen::VectorXd phi;
    EigenMatrix J_phi;

    for (Eigen::Index i = 0; i < N_test; ++i) {
        Coord xi(1, D);
        xi.row(0) = image.R.row(i);

        InverseDistanceDescriptor::computeWithJacobian(
            xi, conf_info_, phi, J_phi, far_field_radius_);

        Eigen::VectorXd u = W_ * phi + b_;

        // Energy feature vector with the constant column at index
        // D_rff (matches the build's D_eff = D_rff + 1 layout).
        const Eigen::Index D_rff = W_.rows();
        Eigen::VectorXd z_eff(D_rff + 1);
        z_eff.head(D_rff) = c_ * u.array().cos().matrix();
        z_eff(D_rff) = 1.0;

        // Energy variance: var(E) = z^T A^{-1} z. The KernelInverse
        // .solve() returns A^{-1} z; one z.dot(...) finishes the
        // quadratic form. Under scalapack this is two pdtrsm collectives
        // on a single-column RHS through the per-instance L_dist_;
        // under eigen it's an Eigen::LLT solve.
        const Eigen::VectorXd Ainv_z = inverse_->solve(z_eff);
        image.E(0, i) = z_eff.dot(Ainv_z);

        // Gradient variance: constant column has zero spatial
        // derivative, so the gradient feature vector is
        // (-c sin(u) * W J_phi[:,d]) padded with a trailing 0.
        Eigen::VectorXd sin_u = u.array().sin().matrix();
        EigenMatrix WJ = W_ * J_phi;
        for (Eigen::Index d = 0; d < D; ++d) {
            Eigen::VectorXd jz_d_eff(D_rff + 1);
            jz_d_eff.head(D_rff) =
                (-c_ * sin_u.array() * WJ.col(d).array()).matrix();
            jz_d_eff(D_rff) = 0.0;
            const Eigen::VectorXd Ainv_jz = inverse_->solve(jz_d_eff);
            image.G(i, d) = jz_d_eff.dot(Ainv_jz);
        }
    }
}

bool RFFModel::prepareMeanHessian(const Coord& R,
                                  PreparedMeanHessian& prepared) const
{
    prepared = PreparedMeanHessian{};
    if (!built_ || R.rows() != 1 || R.cols() <= 0 || !R.allFinite())
        return false;
    const Eigen::Index D = R.cols();
    const Eigen::Index D_rff = W_.rows();
    if (D_rff <= 0 || alpha_.size() < D_rff || b_.size() != D_rff) return false;

    Eigen::VectorXd phi;
    EigenMatrix J_phi;
    InverseDistanceDescriptor::computeWithJacobian(R, conf_info_, phi, J_phi,
                                                   far_field_radius_);
    if (phi.size() != W_.cols() || J_phi.rows() != W_.cols() ||
        J_phi.cols() != D || !phi.allFinite() || !J_phi.allFinite())
        return false;

    const auto alpha_cos = alpha_.head(D_rff);
    const Eigen::VectorXd u = W_ * phi + b_;
    const Eigen::VectorXd sin_weights =
        (-c_ * alpha_cos.array() * u.array().sin()).matrix();
    const Eigen::VectorXd cos_weights =
        (-c_ * alpha_cos.array() * u.array().cos()).matrix();
    const Eigen::VectorXd grad_phi = W_.transpose() * sin_weights;

    prepared.WJ.noalias() = W_ * J_phi;
    prepared.cos_weights = cos_weights;
    prepared.pair_curvature_blocks =
        InverseDistanceDescriptor::weightedPairCurvatureBlocks(
            R, conf_info_, grad_phi, far_field_radius_);
    prepared.dof = D;
    prepared.valid =
        prepared.WJ.allFinite() && prepared.cos_weights.allFinite();
    return prepared.valid;
}

bool RFFModel::applyMeanHessianBlock(const PreparedMeanHessian& prepared,
                                     const Eigen::MatrixXd& directions,
                                     Eigen::MatrixXd& hessian_block) const
{
    if (!prepared.valid || directions.rows() != prepared.dof ||
        directions.cols() == 0 || !directions.allFinite())
        return false;
    const Eigen::MatrixXd u_dot = prepared.WJ * directions;  // (D_rff x K)
    const Eigen::MatrixXd weighted =
        (u_dot.array().colwise() * prepared.cos_weights.array()).matrix();
    hessian_block.noalias() = prepared.WJ.transpose() * weighted;
    InverseDistanceDescriptor::addWeightedPairCurvatureAction(
        prepared.pair_curvature_blocks, directions, hessian_block);
    return hessian_block.allFinite();
}

bool RFFModel::applyMeanHessianVector(const PreparedMeanHessian& prepared,
                                      const Eigen::VectorXd& direction,
                                      Eigen::VectorXd& hessian_vector) const
{
    if (!prepared.valid || direction.size() != prepared.dof ||
        !direction.allFinite())
        return false;
    Eigen::MatrixXd dirs(prepared.dof, 1);
    dirs.col(0) = direction;
    Eigen::MatrixXd out;
    if (!applyMeanHessianBlock(prepared, dirs, out) || out.cols() != 1)
        return false;
    hessian_vector = out.col(0);
    return hessian_vector.allFinite();
}

bool RFFModel::assembleMeanHessian(const PreparedMeanHessian& prepared,
                                   Eigen::MatrixXd& hessian) const
{
    if (!prepared.valid || prepared.dof <= 0) return false;
    const Eigen::MatrixXd weighted =
        (prepared.WJ.array().colwise() * prepared.cos_weights.array()).matrix();
    hessian.noalias() = prepared.WJ.transpose() * weighted;
    InverseDistanceDescriptor::addWeightedPairCurvatureMatrix(
        prepared.pair_curvature_blocks, hessian);
    hessian = 0.5 * (hessian + hessian.transpose()).eval();
    return hessian.allFinite();
}

bool RFFModel::calculateMeanHessianVector(const Coord& R,
                                          const Eigen::VectorXd& direction,
                                          Eigen::VectorXd& hessian_vector) const
{
    PreparedMeanHessian prepared;
    return prepareMeanHessian(R, prepared) &&
           applyMeanHessianVector(prepared, direction, hessian_vector);
}

bool RFFModel::calculateMeanHessian(const Coord& R,
                                    Eigen::MatrixXd& hessian) const
{
    PreparedMeanHessian prepared;
    return prepareMeanHessian(R, prepared) &&
           assembleMeanHessian(prepared, hessian);
}

}  // namespace gpr
