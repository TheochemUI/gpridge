// SPDX-License-Identifier: MIT
#include <Eigen/LU>
#include <Eigen/QR>
#include <iostream>

#include "gpr/quantum/HarmonicBathResponse.h"
namespace {
using namespace gpr::quantum::bathresponse;
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
void positive(const Matrix& A, const char* message)
{
    Eigen::SelfAdjointEigenSolver<Matrix> eig(.5 * (A + A.transpose()),
                                              Eigen::EigenvaluesOnly);
    require(eig.info() == Eigen::Success &&
                eig.eigenvalues().minCoeff() >= -2e-10 * std::max(1., A.norm()),
            message);
}
Matrix append(const Matrix& Q, const Matrix& candidates, Eigen::Index count)
{
    Matrix extended = Q;
    for (Eigen::Index j = 0; j < candidates.cols() && count > 0; ++j) {
        Vector v = candidates.col(j);
        for (int pass = 0; pass < 2; ++pass)
            if (extended.cols())
                v -= extended * (extended.transpose() * v).eval();
        const double norm = v.stableNorm();
        if (norm < 1e-11) continue;
        const auto col = extended.cols();
        extended.conservativeResize(Eigen::NoChange, col + 1);
        extended.col(col) = v / norm;
        --count;
    }
    return extended;
}
}  // namespace
int main()
{
    try {
        constexpr Eigen::Index n = 24, r = 3;
        Matrix L = Matrix::Zero(n, n), B(n, r);
        for (Eigen::Index j = 0; j < n; ++j) {
            L(j, j) = .4 + .04 * j;
            if (j) L(j, j - 1) = .17;
            for (Eigen::Index k = 0; k < r; ++k)
                B(j, k) = std::sin(.19 * (j + 1) * (k + 1)) +
                          .1 * std::cos(.31 * (j + k + 1));
        }
        const Matrix A = L * L.transpose() + .3 * Matrix::Identity(n, n);
        Eigen::HouseholderQR<Matrix> qr(B);
        Matrix Q = qr.householderQ() * Matrix::Identity(n, r);
        for (double alpha: {0., .3})
            for (double shift: {.0001, .05, 1., 12.}) {
                Matrix full = A;
                full.diagonal().array() += shift;
                const Matrix exact = B.transpose() * full.llt().solve(B);
                Matrix previousLower = Matrix::Zero(r, r), previousUpper;
                Matrix basis = Q;
                for (int step = 0; step < 4; ++step) {
                    const Matrix action = A * basis;
                    const auto bounds =
                        boundResponse(B, basis, action, alpha, shift);
                    for (const Model* model:
                         {&bounds.lowerModel, &bounds.upperModel}) {
                        Matrix pencil = model->gleDrift();
                        pencil.diagonal().array() += std::sqrt(shift);
                        const Matrix transfer =
                            model->gleOutput() *
                            pencil.partialPivLu().solve(model->gleInput());
                        const Matrix response = model->response(shift);
                        require((transfer - response).norm() <
                                    2e-10 * std::max(1., response.norm()),
                                "Physical GLE matrix differs from the "
                                "imaginary-time response");
                    }
                    positive(exact - bounds.lower,
                             "Galerkin bath response is not a lower bound");
                    positive(bounds.upper - exact,
                             "Residual-completed bath response is not an upper "
                             "bound");
                    positive(bounds.lower - previousLower,
                             "Nested bath lower bound decreases");
                    if (step)
                        positive(previousUpper - bounds.upper,
                                 "Nested bath upper bound increases");
                    Matrix units = Matrix::Identity(r, r);
                    units(0, 0) = 1e-8;
                    units(2, 2) = 1e8;
                    const auto scaled =
                        boundResponse(B * units, basis, action, alpha, shift);
                    const Matrix undo = units.inverse();
                    require((undo * scaled.lower * undo - bounds.lower).norm() <
                                1e-10 * std::max(1., bounds.lower.norm()),
                            "Bath lower bound depends on coupling units");
                    require((undo * scaled.upper * undo - bounds.upper).norm() <
                                1e-10 * std::max(1., bounds.upper.norm()),
                            "Bath upper bound depends on coupling units");
                    previousLower = bounds.lower;
                    previousUpper = bounds.upper;
                    if (step < 3)
                        basis = append(basis, bounds.residualDirections, r);
                }
                const auto complete =
                    boundResponse(B, Matrix::Identity(n, n), A, alpha, shift);
                require(
                    (complete.lower - exact).norm() < 1e-11 * exact.norm() &&
                        (complete.upper - exact).norm() < 1e-11 * exact.norm(),
                    "Complete bath subspace differs from native resolvent");
                std::cout << "alpha=" << alpha << " shift=" << shift
                          << " retained=" << basis.cols() << " response_gap="
                          << (previousUpper - previousLower).norm() << '\n';
            }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
