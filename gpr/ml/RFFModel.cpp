// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "RFFModel.h"

#include <random>

#include <Eigen/Cholesky>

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
    Eigen::Index n_obs = N * (1 + D);
    EigenMatrix Z(n_obs, D_eff);
    Z.setZero();

    Eigen::VectorXd phi;
    EigenMatrix J_phi;

    for (Eigen::Index i = 0; i < N; ++i) {
        // Extract coordinates for point i as (1 x D) Coord
        Coord xi(1, D);
        xi.row(0) = training_data.R.row(i);

        InverseDistanceDescriptor::computeWithJacobian(
            xi, conf_info, phi, J_phi);

        // u = W * phi + b
        Eigen::VectorXd u = W_ * phi + b_;

        // Energy feature row: z = c * cos(u), then constant 1.0
        Eigen::VectorXd z = c_ * u.array().cos().matrix();
        Z.row(i).head(D_rff) = z.transpose();
        Z(i, D_rff) = 1.0;

        // Gradient feature rows: J_z = -c * sin(u) .* (W * J_phi)
        // J_z is (D_rff x D), each column d gives the gradient feature row.
        // Constant column stays 0 (no spatial derivative).
        Eigen::VectorXd sin_u = u.array().sin().matrix();
        EigenMatrix WJ = W_ * J_phi;  // (D_rff x D)
        for (Eigen::Index d = 0; d < D; ++d) {
            // Row index: N + i*D + d
            Z.row(N + i * D + d).head(D_rff) =
                (-c_ * sin_u.array() * WJ.col(d).array()).matrix().transpose();
            // Z(N + i*D + d, D_rff) = 0;  // already set by setZero()
        }
    }

    // --- Noise precision vector ---
    Eigen::VectorXd prec(n_obs);
    prec.head(N).setConstant(1.0 / noise_var);
    prec.tail(N * D).setConstant(1.0 / grad_noise_var);

    // --- BLR: A = Z^T diag(prec) Z + I ---
    // ZtP = Z^T * diag(prec), shape (D_rff x n_obs)
    EigenMatrix ZtP = Z.transpose();
    for (Eigen::Index j = 0; j < n_obs; ++j) {
        ZtP.col(j) *= prec(j);
    }

    EigenMatrix A = ZtP * Z;
    A.diagonal().array() += 1.0;

    // Cholesky decomposition. Per-rank dense Eigen LLT (see file-level
    // comment): the BLR system is small and replicated, and routing through
    // the ScaLAPACK backend would corrupt the GP's cached training-cov L.
    bool ok = denseCholesky(A, L_chol_);
    if (!ok) {
        // Fallback: add more regularization
        A.diagonal().array() += 1e-6;
        ok = denseCholesky(A, L_chol_);
    }

    // alpha = A^{-1} * Z^T * diag(prec) * y
    // Assemble y vector in blocked layout: [E; G]. Energies are
    // CENTERED on training_data.E(0, 0) before fit (mirror of
    // ChemGP's chemgp-core/src/predict.rs build_pred_model_full).
    // The reference is added back to predict means in
    // calculatePotential. Centering keeps the BLR coefficients
    // small and avoids the overfit / NaN-gradient pathology
    // observed when the absolute energy magnitude (~ -7 eV per
    // atom) had to be fit by the cosine features alone.
    e_ref_ = (training_data.E.rows() > 0 && training_data.E.cols() > 0)
                 ? training_data.E(0, 0)
                 : 0.0;
    Eigen::VectorXd y(n_obs);
    for (Eigen::Index i = 0; i < N; ++i) {
        y(i) = training_data.E(i, 0) - e_ref_;
    }
    for (Eigen::Index i = 0; i < N; ++i) {
        for (Eigen::Index d = 0; d < D; ++d) {
            // Gradients are not centered (no offset on derivatives).
            y(N + i * D + d) = training_data.G(i, d);
        }
    }

    Eigen::VectorXd rhs = ZtP * y;
    // Per-rank dense triangular solves; do NOT route through gpr::linalg.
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
