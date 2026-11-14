// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

// The manifold handle is ABI minor 41. A build against develop's rgmin
// (minor 36) compiles the guard below and keeps the local retraction.
// Against the handle, the same fixture checks the QR retraction, the
// affine-invariant gradient, and one product step.

#include <gtest/gtest.h>

#include <rgmin.h>

#include <Eigen/Dense>
#include <cmath>
#include <vector>

namespace {

Eigen::MatrixXd householderQr(const Eigen::MatrixXd& Y)
{
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(Y);
    Eigen::MatrixXd thin =
        qr.householderQ() * Eigen::MatrixXd::Identity(Y.rows(), Y.cols());
    const Eigen::MatrixXd triangular =
        qr.matrixQR().topRows(Y.cols()).triangularView<Eigen::Upper>();
    for (Eigen::Index column = 0; column < thin.cols(); ++column) {
        if (triangular(column, column) < 0.0) thin.col(column) *= -1.0;
    }
    return thin;
}

}  // namespace

#if defined(RGMIN_ABI_VERSION_MINOR) && RGMIN_ABI_VERSION_MINOR >= 41
#include <rgmin/optimize.hpp>

namespace {

std::vector<double> pack(const Eigen::MatrixXd& A)
{
    return {A.data(), A.data() + A.size()};
}

Eigen::MatrixXd unpack(const std::vector<double>& packed, Eigen::Index rows,
                       Eigen::Index cols)
{
    Eigen::MatrixXd out(rows, cols);
    std::copy(packed.begin(), packed.end(), out.data());
    return out;
}

}  // namespace

TEST(RgminManifoldApi, QrRetractionMatchesHouseholder)
{
    Eigen::MatrixXd seed = Eigen::MatrixXd::Zero(4, 2);
    seed << 1.0, 0.2, 0.1, 1.0, -0.3, 0.4, 0.2, -0.5;
    const Eigen::MatrixXd frame = householderQr(seed);
    Eigen::MatrixXd ambient = Eigen::MatrixXd::Zero(4, 2);
    ambient << 0.2, -0.1, 0.0, 0.3, -0.2, 0.1, 0.4, 0.0;
    auto stiefel =
        rgmin::Manifold::stiefel(4, 2, RGMIN_STIEFEL_QR);
    const std::vector<double> x = pack(frame);
    const std::vector<double> v = pack(ambient);
    std::vector<double> projected(stiefel.len()), retracted(stiefel.len());
    stiefel.project(x.data(), v.data(), projected.data());
    const Eigen::MatrixXd local_projected =
        ambient - frame * 0.5 *
                      (frame.transpose() * ambient +
                       (frame.transpose() * ambient).transpose());
    EXPECT_LT((unpack(projected, 4, 2) - local_projected).norm(), 1e-10);

    std::vector<double> step = projected;
    for (double& entry: step) entry *= 0.1;
    stiefel.retract(x.data(), step.data(), retracted.data());
    const Eigen::MatrixXd local =
        householderQr(frame + 0.1 * local_projected);
    EXPECT_LT((unpack(retracted, 4, 2) - local).norm(), 1e-8);
    const Eigen::MatrixXd arrived = unpack(retracted, 4, 2);
    EXPECT_LT((arrived.transpose() * arrived - Eigen::Matrix2d::Identity()).norm(),
              1e-10);
}

TEST(RgminManifoldApi, AffineInvariantGradientIsTheCongruence)
{
    Eigen::MatrixXd S(2, 2);
    S << 2.0, 0.3, 0.3, 1.5;
    Eigen::MatrixXd G(2, 2);
    G << 0.4, -0.2, 0.1, 0.3;
    const Eigen::MatrixXd symmetric = 0.5 * (G + G.transpose());
    const Eigen::MatrixXd local = S * symmetric * S;
    auto spd = rgmin::Manifold::spd(2, RGMIN_SPD_AFFINE_INVARIANT);
    const std::vector<double> x = pack(S);
    const std::vector<double> egrad = pack(G);
    std::vector<double> rgrad(spd.len());
    spd.egrad_to_rgrad(x.data(), egrad.data(), rgrad.data());
    EXPECT_LT((unpack(rgrad, 2, 2) - local).norm(), 1e-10);
}

TEST(RgminManifoldApi, ProductStepStaysOnStiefelAndSpd)
{
    Eigen::MatrixXd target_seed(4, 2);
    target_seed << 0.4, -0.2, 1.1, 0.3, -0.5, 0.8, 0.2, 0.6;
    Eigen::MatrixXd target_U = householderQr(target_seed);
    Eigen::MatrixXd target_S(2, 2);
    target_S << 1.4, 0.2, 0.2, 0.8;
    Eigen::MatrixXd U = householderQr(Eigen::MatrixXd::Identity(4, 2));
    Eigen::MatrixXd S = Eigen::MatrixXd::Identity(2, 2);
    auto frame = rgmin::Manifold::stiefel(4, 2, RGMIN_STIEFEL_QR);
    auto spd = rgmin::Manifold::spd(2, RGMIN_SPD_LOG_EUCLIDEAN);
    auto product = rgmin::Manifold::product(frame, spd);
    const double first = 0.5 * (U - target_U).squaredNorm() +
                         0.5 * (S - target_S).squaredNorm();
    double previous = first;
    for (int step = 0; step < 40; ++step) {
        std::vector<double> x(product.len()), egrad(product.len());
        std::copy(U.data(), U.data() + U.size(), x.begin());
        std::copy(S.data(), S.data() + S.size(), x.begin() + U.size());
        Eigen::MatrixXd gU = U - target_U;
        Eigen::MatrixXd gS = S - target_S;
        std::copy(gU.data(), gU.data() + gU.size(), egrad.begin());
        std::copy(gS.data(), gS.data() + gS.size(), egrad.begin() + gU.size());
        std::vector<double> rgrad(product.len()), y(product.len());
        product.gradient_step(x.data(), egrad.data(), 0.2, rgrad.data(),
                              y.data());
        U = unpack({y.begin(), y.begin() + U.size()}, 4, 2);
        S = unpack({y.begin() + U.size(), y.end()}, 2, 2);
        const double cost = 0.5 * (U - target_U).squaredNorm() +
                            0.5 * (S - target_S).squaredNorm();
        EXPECT_LT(cost, previous);
        previous = cost;
    }
    EXPECT_LT((U.transpose() * U - Eigen::Matrix2d::Identity()).norm(), 1e-8);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(S);
    EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);
    EXPECT_LT(previous, 1e-3 * first);
}

#else

TEST(RgminManifoldApi, DevelopPinKeepsTheLocalRetraction)
{
    // fb3a852, the pin with SCG options and the objective-roundoff window,
    // does not declare the manifold handle. The fit keeps its own
    // retraction on that header.
    EXPECT_LT(RGMIN_ABI_VERSION_MINOR, 41);
}

#endif
