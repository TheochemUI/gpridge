// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Cholesky>
#include <cmath>
#include <stdexcept>
namespace gaussianinfluence {
struct Result {
    double action;
    Eigen::VectorXd mean;
    Eigen::MatrixXd response;
};
inline Result evaluate(const Eigen::MatrixXd& G, const Eigen::MatrixXd& C,
                       const Eigen::VectorXd& f, double hbar)
{
    if (!(hbar > 0.) || !std::isfinite(hbar) || G.rows() == 0 ||
        G.rows() != G.cols() || C.rows() != G.rows() || C.cols() != G.cols() ||
        f.size() != G.rows() || !G.allFinite() || !C.allFinite() ||
        !f.allFinite())
        throw std::invalid_argument("Finite matching influence data required");
    if (!G.isApprox(G.transpose(), 1e-12) || !C.isApprox(C.transpose(), 1e-12))
        throw std::invalid_argument("Symmetric influence operators required");
    Eigen::LLT<Eigen::MatrixXd> base(G);
    if (base.info() != Eigen::Success)
        throw std::domain_error("Nonpositive reference");
    const Eigen::MatrixXd L = base.matrixL();
    const Eigen::MatrixXd A =
        Eigen::MatrixXd::Identity(G.rows(), G.cols()) + L.transpose() * C * L;
    Eigen::LLT<Eigen::MatrixXd> update(A);
    if (update.info() != Eigen::Success)
        throw std::domain_error("Nonpositive influence");
    const Eigen::MatrixXd Q = L * update.solve(L.transpose());
    const Eigen::VectorXd diagonal =
        Eigen::MatrixXd(update.matrixL()).diagonal();
    return {-.5 * f.dot(Q * f) + hbar * diagonal.array().log().sum(), -Q * f,
            Q};
}
// Coordinate derivatives keep the reference response and hbar fixed.
inline double coordinateGradient(const Result& r, const Eigen::MatrixXd& Ci,
                                 const Eigen::VectorXd& fi, double hbar)
{
    const Eigen::MatrixXd moment =
        r.mean * r.mean.transpose() + hbar * r.response;
    return r.mean.dot(fi) + .5 * moment.cwiseProduct(Ci.transpose()).sum();
}
inline double coordinateHessian(const Result& r, const Eigen::MatrixXd& Ci,
                                const Eigen::VectorXd& fi,
                                const Eigen::MatrixXd& Cj,
                                const Eigen::VectorXd& fj,
                                const Eigen::MatrixXd& Cij,
                                const Eigen::VectorXd& fij, double hbar)
{
    const Eigen::MatrixXd moment =
        r.mean * r.mean.transpose() + hbar * r.response;
    const Eigen::VectorXd ai = fi + Ci * r.mean, aj = fj + Cj * r.mean;
    return r.mean.dot(fij) + .5 * moment.cwiseProduct(Cij.transpose()).sum() -
           ai.dot(r.response * aj) -
           .5 * hbar * (r.response * Ci * r.response * Cj).trace();
}
}  // namespace gaussianinfluence
