// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "RFFModel.h"

#include <random>

#include <Eigen/Cholesky>

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

#include "../auxiliary/InverseDistanceDescriptor.h"

// RFFModel does NOT include ../linalg/Backend.h on purpose. The BLR system is
// (D_rff + 1) x (D_rff + 1), per-rank-local, and identical on every rank
// (deterministic feature seeds, replicated training data). Routing the
// Cholesky and triangular solves through gpr::linalg::* would dispatch into
// the ScaLAPACK backend in scalapack-real builds and clobber the singleton
// ScalapackState L cache that the GP's distributed training Cholesky relies
// on -- next caller of GP-side calculateVariance then tries to re-scatter a
// 0x0 dense L (cholesky_distributed always sets L.resize(0,0)) and Cpdgemr2d
// SEGVs on the rank-0 stack pointer. See vault note
// RFF_LayeredPredict_2026_05.org "ScaLAPACK cache pollution" entry.
namespace gpr {

namespace {

// Per-rank dense Cholesky for the small RFF BLR system. Eigen-only on
// purpose; see file-level comment above for why this must NOT route through
// gpr::linalg in the SCALAPACK build.
inline bool denseCholesky(const EigenMatrix& A, EigenMatrix& L)
{
    Eigen::LLT<EigenMatrix> llt;
    llt.compute(A);
    if (llt.info() != Eigen::Success) return false;
    L = llt.matrixL();
    return true;
}

inline Eigen::VectorXd denseForwardSolve(const EigenMatrix& L,
                                         const Eigen::VectorXd& b)
{
    return L.template triangularView<Eigen::Lower>().solve(b);
}

inline Eigen::VectorXd denseBackSolve(const EigenMatrix& L,
                                      const Eigen::VectorXd& b)
{
    return L.transpose().template triangularView<Eigen::Upper>().solve(b);
}

}  // namespace

void RFFModel::build(SexpatCF& kernel,
                     const AtomsConfiguration& conf_info,
                     const Observation& training_data, int D_rff,
                     double noise_var, double grad_noise_var) {
    D_rff_ = D_rff;
    conf_info_.copy(conf_info);

    int d_feat = InverseDistanceDescriptor::featureDimension(conf_info);
    Eigen::Index N = training_data.R.rows();
    Eigen::Index D = training_data.R.cols();  // 3 * N_mov

    // --- Sample frequencies from spectral density ---
    // The SE kernel with dist_at convention has effective per-feature
    // variance 1/(2*l^2), giving spectral density N(0, 2/l^2).
    // s2 = 1/l^2, so std_dev = sqrt(2 * s2) = sqrt(2) / l.
    FieldMatrixd& ls = kernel.getLengthScaleRef();
    std::vector<int> pt =
        InverseDistanceDescriptor::featurePairtypes(conf_info);

    // s2 per pairtype: s2[p] = 1/l_p^2
    Eigen::Index n_pt = ls.size();
    Eigen::VectorXd s2(n_pt);
    for (Eigen::Index p = 0; p < n_pt; ++p) {
        double l = *(ls.data() + p);
        s2(p) = 1.0 / (l * l);
    }
    // If single lengthscale (non-ARD), replicate to all pairtypes
    if (n_pt == 1 && conf_info.n_pt > 1) {
        double ref = s2(0);
        s2.resize(conf_info.n_pt);
        s2.setConstant(ref);
    }

    // Sample W: each column f has std_dev = sqrt(2 * s2[pt[f]])
    std::mt19937 rng(42);  // fixed seed for reproducibility
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 2.0 * M_PI);

    W_.resize(D_rff, d_feat);
    b_.resize(D_rff);
    for (int f = 0; f < d_feat; ++f) {
        double std_dev = std::sqrt(2.0 * s2(pt[f]));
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
    // Without MPI: every rank does the full N-point sweep + N*(1+D) x
    // D_eff matrix multiply. Single hot thread per process leaves the
    // other np-1 ranks idle (this was task A14: "RFF not wired into
    // HPC paths").
    //
    // With MPI (GPR_HAVE_MPI build + MPI_Initialized at runtime + np
    // > 1): partition the N training points across ranks via a contig
    // [my_lo, my_hi) slab. Each rank assembles its local Z_loc
    // (n_loc_rows x D_eff with n_loc_rows = (my_hi - my_lo) * (1 + D)),
    // forms its partial A_loc = Z_loc^T diag(prec_loc) Z_loc and
    // rhs_loc = Z_loc^T diag(prec_loc) y_loc, then a single
    // MPI_Allreduce sums each into the full A and rhs on every rank.
    // Cholesky and the (D_eff x D_eff) triangular solves stay
    // per-rank-replicated (tiny work, communication-free).
    //
    // Why Allreduce on A + rhs rather than on Z: the global Z is
    // n_obs x D_eff = O(N * D * D_rff) entries, vs A which is fixed at
    // D_eff^2 = O(D_rff^2). For N >> D_rff (the regime where RFF wins
    // over exact GP) the reduction volume drops from O(N * D * D_rff)
    // to O(D_rff^2) -- 4-5 orders of magnitude smaller for the smoke
    // sizes (~200 obs * 15 dim * 256 features vs 257^2).
    int mpi_nprocs = 1;
    int mpi_rank = 0;
#ifdef GPR_HAVE_MPI
    {
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            MPI_Comm_size(MPI_COMM_WORLD, &mpi_nprocs);
            MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        }
    }
#endif

    // Contig slab partition: rank r owns points [N*r/np, N*(r+1)/np).
    // Falls back to the full range when np == 1, so the serial path is
    // covered by the same code below (no separate uniprocessor branch).
    const Eigen::Index my_lo = (N * mpi_rank) / mpi_nprocs;
    const Eigen::Index my_hi = (N * (mpi_rank + 1)) / mpi_nprocs;
    const Eigen::Index n_loc = my_hi - my_lo;

    // Per-rank A_loc, rhs_loc accumulators. Both stay D_eff^2 / D_eff
    // sized so the Allreduce volume below is independent of N.
    EigenMatrix A_loc = EigenMatrix::Zero(D_eff, D_eff);
    Eigen::VectorXd rhs_loc = Eigen::VectorXd::Zero(D_eff);

    // --- Energy reference (rank-replicated, set above by MPI-uniform
    //     training_data.E(0,0) read; identical on every rank) -------
    e_ref_ = (training_data.E.rows() > 0 && training_data.E.cols() > 0)
                 ? training_data.E(0, 0)
                 : 0.0;

    // Local Z block: (n_loc * (1 + D)) rows x D_eff cols. Allocated
    // even when n_loc == 0 (rank may have an empty slab if np > N) so
    // the sizes downstream stay consistent; the GEMMs against an
    // empty matrix are no-ops and still contribute zero to the
    // Allreduce.
    if (n_loc > 0) {
        const Eigen::Index n_loc_rows = n_loc * (1 + D);
        EigenMatrix Z_loc(n_loc_rows, D_eff);
        Z_loc.setZero();
        Eigen::VectorXd y_loc(n_loc_rows);
        Eigen::VectorXd prec_loc(n_loc_rows);

        Eigen::VectorXd phi;
        EigenMatrix J_phi;

        for (Eigen::Index i_loc = 0; i_loc < n_loc; ++i_loc) {
            const Eigen::Index i = my_lo + i_loc;

            Coord xi(1, D);
            xi.row(0) = training_data.R.row(i);

            InverseDistanceDescriptor::computeWithJacobian(
                xi, conf_info, phi, J_phi);

            Eigen::VectorXd u = W_ * phi + b_;
            Eigen::VectorXd z = c_ * u.array().cos().matrix();

            // Energy row: i_loc within the local energy block.
            Z_loc.row(i_loc).head(D_rff) = z.transpose();
            Z_loc(i_loc, D_rff) = 1.0;
            y_loc(i_loc) = training_data.E(i, 0) - e_ref_;
            prec_loc(i_loc) = 1.0 / noise_var;

            // Gradient rows: n_loc + i_loc*D + d. Constant column 0
            // already set by setZero().
            Eigen::VectorXd sin_u = u.array().sin().matrix();
            EigenMatrix WJ = W_ * J_phi;
            for (Eigen::Index d = 0; d < D; ++d) {
                const Eigen::Index row = n_loc + i_loc * D + d;
                Z_loc.row(row).head(D_rff) =
                    (-c_ * sin_u.array() * WJ.col(d).array())
                        .matrix().transpose();
                y_loc(row) = training_data.G(i, d);
                prec_loc(row) = 1.0 / grad_noise_var;
            }
        }

        // Fold the precision into Z^T once (same trick as the serial
        // code, just on the local slab). ZtP_loc is D_eff x n_loc_rows.
        EigenMatrix ZtP_loc = Z_loc.transpose();
        for (Eigen::Index j = 0; j < n_loc_rows; ++j) {
            ZtP_loc.col(j) *= prec_loc(j);
        }

        // GEMM the local contributions; threaded BLAS will saturate
        // OMP_NUM_THREADS within each rank, so the np * OMP_NUM_THREADS
        // product effectively scales the build phase.
        A_loc.noalias() = ZtP_loc * Z_loc;
        rhs_loc.noalias() = ZtP_loc * y_loc;
    }

    // --- Allreduce A and rhs across ranks (no-op when np == 1) -----
    EigenMatrix A = A_loc;
    Eigen::VectorXd rhs = rhs_loc;
#ifdef GPR_HAVE_MPI
    if (mpi_nprocs > 1) {
        MPI_Allreduce(MPI_IN_PLACE, A.data(),
                      static_cast<int>(D_eff * D_eff),
                      MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, rhs.data(),
                      static_cast<int>(D_eff),
                      MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
#endif

    // BLR ridge: A <- A + I (regularises the small-D_rff overdetermined
    // system; same coefficient as the original serial code).
    A.diagonal().array() += 1.0;

    // Cholesky decomposition. Per-rank dense Eigen LLT (see file-level
    // comment): the BLR system is small and rank-replicated after the
    // Allreduce, and routing through the ScaLAPACK backend would corrupt
    // the GP's cached training-cov L. Energies were already centered on
    // training_data.E(0, 0) when y_loc was assembled per rank above
    // (centering keeps BLR coefficients small and avoids the overfit /
    // NaN-gradient pathology observed when absolute energy magnitude
    // ~ -7 eV per atom had to be fit by the cosine features alone;
    // mirror of ChemGP's chemgp-core/src/predict.rs build_pred_model_full).
    bool ok = denseCholesky(A, L_chol_);
    if (!ok) {
        A.diagonal().array() += 1e-6;
        ok = denseCholesky(A, L_chol_);
    }

    // alpha = A^{-1} rhs, where rhs = sum_r Z_r^T diag(prec_r) y_r was
    // already Allreduce'd above. Per-rank dense triangular solves; do
    // NOT route through gpr::linalg.
    Eigen::VectorXd tmp = denseForwardSolve(L_chol_, rhs);
    alpha_ = denseBackSolve(L_chol_, tmp);

    built_ = true;
}

void RFFModel::calculatePotential(Observation& image) const {
    Eigen::Index N_test = image.R.rows();
    Eigen::Index D = image.R.cols();

    // Layout matches the rest of the GPR predict path
    // (writeBMAOutput / calculatePotential MAP convention):
    //   image.E is (1, N_test) row vector -- caller indexes E(0, k)
    //   image.G is (N_test, D)            -- caller indexes G(k, d)
    // The dimer reads approx_obs.E(0, 1) for the second image during
    // rotation/translation steps; the previous (N_test, 1) shape from
    // the PR transposed E and made the dimer read uninitialised /
    // out-of-bounds entries (NaN downstream of the curvature
    // finite-difference).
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
    const double alpha_const =
        (alpha_.size() > D_rff) ? alpha_(D_rff) : 0.0;

    for (Eigen::Index i = 0; i < N_test; ++i) {
        Coord xi(1, D);
        xi.row(0) = image.R.row(i);

        InverseDistanceDescriptor::computeWithJacobian(
            xi, conf_info_, phi, J_phi);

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

void RFFModel::calculateVariance(Observation& image) const {
    Eigen::Index N_test = image.R.rows();
    Eigen::Index D = image.R.cols();

    // (1, N_test) layout to match the rest of the GPR predict path
    // (see calculatePotential above for the rationale).
    image.E.resize(1, N_test);
    image.G.resize(N_test, D);

    Eigen::VectorXd phi;
    EigenMatrix J_phi;

    for (Eigen::Index i = 0; i < N_test; ++i) {
        Coord xi(1, D);
        xi.row(0) = image.R.row(i);

        InverseDistanceDescriptor::computeWithJacobian(
            xi, conf_info_, phi, J_phi);

        Eigen::VectorXd u = W_ * phi + b_;

        // Energy feature vector with the constant column at index
        // D_rff (matches the build's D_eff = D_rff + 1 layout).
        const Eigen::Index D_rff = W_.rows();
        Eigen::VectorXd z_eff(D_rff + 1);
        z_eff.head(D_rff) = c_ * u.array().cos().matrix();
        z_eff(D_rff) = 1.0;

        // Energy variance: var(E) = z^T A^{-1} z = ||L^{-1} z||^2
        // (1, N_test) row-vector layout per the resize above.
        // Dense Eigen solve per the file-level ScaLAPACK-cache rationale.
        Eigen::VectorXd v = denseForwardSolve(L_chol_, z_eff);
        image.E(0, i) = v.dot(v);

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
            Eigen::VectorXd v_d = denseForwardSolve(L_chol_, jz_d_eff);
            image.G(i, d) = v_d.dot(v_d);
        }
    }
}

}  // namespace gpr
