// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Hilbert-Schmidt SVD (HS-SVD) stable basis for the squared-exponential /
// Gaussian kernel -- the conditioning fix that makes the working interpolation
// matrix O(1)-conditioned INDEPENDENT of the nugget (the nugget only floors
// cond at 1/eps ~ 1e4; the stable basis removes the ill-conditioning at the
// representation level).
//
// Algorithm (validated numerically in scripts/hssvd_prototype.py: cond(K)
// 1.8e18 -> cond(Psi) 1.000, interpolant identical to 5e-9):
//   K(X,X) = Phi Lambda Phi^T = A A^T,  A = Phi diag(sqrt(lambda))  (M x N)
//   thin SVD  A = U S V^T
//   stable basis  Psi(x) = A(x) V S^{-1}     (= U at the nodes, orthonormal)
//   drop the Mercer tail  S_i <= sv_rtol * S_0  (else 1/S reinjects cond)
// The eigenfunctions phi_n / eigenvalues lambda_n are the Fasshauer-McCourt
// Gaussian Mercer pair (symbolically verified in scripts/derive_hssvd_gradient
// .py), evaluated via a stably-scaled Hermite recurrence (numpy hermval
// overflows for the large n the flat regime needs).
//
// References (DOIs verified via ookcite):
//   Fasshauer & McCourt, "Stable Evaluation of Gaussian RBF Interpolants",
//     SIAM J. Sci. Comput. 34(2):A737-A762, 2012.  doi:10.1137/110824784
//   Fornberg, Larsson & Flyer, "Stable Computations with Gaussian RBF",
//     SIAM J. Sci. Comput. 33(2):869-892, 2011.    doi:10.1137/09076756X
//   Fasshauer & McCourt, "Kernel-based Approximation Methods using MATLAB",
//     World Scientific, 2015.  doi:10.1142/9335

#ifndef GPR_ML_GP_STABLE_BASIS_H_
#define GPR_ML_GP_STABLE_BASIS_H_

#include <Eigen/Core>

namespace gpr {

// 1D HS-SVD stable basis for K(x,z) = exp(-eps^2 (x-z)^2). The d-dimensional
// separable SE kernel composes these per descriptor dimension via the
// tensor-product eigenfunctions (build-out); this 1D core is the validated
// kernel of the algorithm.
class StableBasis1D {
public:
    // Factorize on training nodes x (length M). eps = shape parameter
    // (eps^2 = inv_l2 / 2 for the SexpatCF per-pairtype length scale); alpha =
    // global scale of the Gaussian weight (a tuning knob, O(1)); n_extra =
    // eigenfunctions beyond M (N = M + n_extra); sv_rtol drops the Mercer tail.
    void factorize(const Eigen::VectorXd& x, double eps, double alpha,
                   int n_extra = 20, double sv_rtol = 1e-13);

    // Solve Psi_X b = y in least-squares sense (Psi_X is M x rank, consistent
    // to Mercer-truncation accuracy). Returns the stable-basis coefficients b.
    Eigen::VectorXd solve(const Eigen::VectorXd& y) const;

    // Evaluate the stable basis at new points: Psi(x*) = A(x*) V S^{-1}.
    Eigen::MatrixXd evalBasis(const Eigen::VectorXd& xstar) const;

    // Predict s(x*) = Psi(x*) b.
    Eigen::VectorXd predict(const Eigen::VectorXd& xstar,
                            const Eigen::VectorXd& b) const;

    double conditionNumber() const;  // cond(Psi_X); ~1 when stable
    int rank() const { return rank_; }

private:
    // Hermite-Gaussian eigenfunctions phi_n(x), n=0..N-1, at the points x.
    // Stably-scaled three-term recurrence (avoids 2^n n! overflow).
    Eigen::MatrixXd eigenfunctions(const Eigen::VectorXd& x) const;

    double eps_ = 0.0;
    double alpha_ = 1.0;
    double beta_ = 1.0;
    double delta2_ = 0.0;
    int N_ = 0;
    int M_ = 0;
    int rank_ = 0;
    Eigen::VectorXd sqrt_lam_;  // sqrt(lambda_n), length N
    Eigen::MatrixXd W_;             // V S^{-1}, N x rank
    Eigen::MatrixXd Psi_X_;         // A(X) W, M x rank (= U[:, kept])
};

}  // namespace gpr

#endif  // GPR_ML_GP_STABLE_BASIS_H_
