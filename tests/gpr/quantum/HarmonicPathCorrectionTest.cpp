// SPDX-License-Identifier: MIT
#include <Eigen/QR>
#include <iostream>

#include "gpr/quantum/GaussianSegments.h"
#include "gpr/quantum/HarmonicPathCorrection.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
void check(bool ok, const char* text)
{
    if (!ok) throw std::runtime_error(text);
}
void verify(const V& omega, double period, const std::vector<double>& times,
            const std::vector<HarmonicPointCurvature>& updates, const M& normal,
            const M& modes)
{
    const auto d = omega.size(), n = static_cast<Eigen::Index>(times.size()),
               D = n * d, c = normal.cols();
    const M rotation = modes.size() ? modes : M::Identity(d, d);
    const M stiffness = rotation *
                        omega.array().square().matrix().asDiagonal() *
                        rotation.transpose();
    M reference = M::Zero(D, D);
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto j = (i + 1) % n;
        const double h =
            j ? times[j] - times[i] : period - times[i] + times.front();
        const auto link = gaussian::exactSegment(stiffness, h);
        reference.block(i * d, i * d, d, d) += link.A;
        reference.block(j * d, j * d, d, d) += link.rightEndpoint();
        reference.block(i * d, j * d, d, d) -= link.L;
        reference.block(j * d, i * d, d, d) -= link.L.transpose();
    }
    M full = reference;
    for (const auto& update: updates)
        full.block(update.node * d, update.node * d, d, d).noalias() +=
            update.strength * update.direction * update.direction.transpose();
    M complement = M::Identity(D, D);
    if (c) {
        Eigen::HouseholderQR<M> qr(normal);
        complement = (qr.householderQ() * M::Identity(D, D)).rightCols(D - c);
    }
    const M restricted = complement.transpose() * full * complement;
    Eigen::SelfAdjointEigenSolver<M> base(reference), physical(restricted);
    check(base.info() == Eigen::Success && base.eigenvalues().minCoeff() > 0,
          "Dense reference is not positive");
    check(physical.info() == Eigen::Success,
          "Dense restricted eigensolve fails");
    double logarithm = -base.eigenvalues().array().log().sum();
    Eigen::Index negative = 0, zero = 0;
    for (double value: physical.eigenvalues()) {
        if (std::abs(value) < 1e-11)
            ++zero;
        else {
            negative += value < 0;
            logarithm += std::log(std::abs(value));
        }
    }
    HarmonicPathCorrection reduced(omega, period, times, updates, normal,
                                   modes);
    check(reduced.inertia().negative == negative &&
              reduced.inertia().unresolved == zero,
          "Reduced signed inertia differs from the independent dense kernel");
    check(std::abs(reduced.logAbsDeterminantRatio() - logarithm) < 2e-9,
          "Reduced determinant differs from the independent dense kernel");
    if (!negative && !zero) {
        const M covariance =
            .07 * complement * physical.eigenvectors() *
            physical.eigenvalues().cwiseInverse().asDiagonal() *
            physical.eigenvectors().transpose() * complement.transpose();
        for (Eigen::Index node = 0; node < n; ++node)
            check((reduced.marginalCovariance(node, .07) -
                   covariance.block(node * d, node * d, d, d))
                          .norm() < 2e-10,
                  "Reduced positional covariance differs from the independent "
                  "dense inverse");
    } else {
        bool rejected = false;
        try {
            reduced.marginalCovariance(0, .07);
        } catch (const std::domain_error&) {
            rejected = true;
        }
        check(rejected,
              "An unstable Gaussian is presented as a probability covariance");
    }
}
int main()
try {
    V omega(3);
    omega << .7, 1.4, 2.2;
    V axis(3);
    axis << 1, 2, 3;
    axis.normalize();
    const M rotation = M::Identity(3, 3) - 2 * axis * axis.transpose();
    const std::vector<double> times{0., .2, .9, 1.7};
    V a(3), b(3);
    a << .3, .4, -.2;
    b << 1., -.3, .2;
    const std::vector<HarmonicPointCurvature> updates{
        {1, a, -.03}, {2, b, .12}, {2, a, .01}};
    for (double period: {2., 8., 150.})
        for (bool rotated: {false, true})
            for (Eigen::Index c: {0, 1, 2}) {
                M normal(12, c);
                for (Eigen::Index k = 0; k < c; ++k) {
                    V column(12);
                    for (Eigen::Index j = 0; j < 12; ++j)
                        column[j] = std::sin(.37 * (j + 1) * (k + 1));
                    for (Eigen::Index p = 0; p < k; ++p)
                        column -= normal.col(p).dot(column) * normal.col(p);
                    normal.col(k) = column.normalized();
                }
                verify(omega, period, times, updates, normal,
                       rotated ? rotation : M{});
            }
    V one(1);
    one << .8;
    V direction = V::Ones(1);
    std::vector<double> three{0., .4, 1.7};
    std::vector<HarmonicPointCurvature> negative{{1, direction, -4.}};
    verify(one, 8., three, negative, M(3, 0), M{});
    M normal = M::Zero(3, 1);
    normal(1, 0) = 1;
    verify(one, 8., three, negative, normal, M{});
    const double g = .5 / one[0] / std::tanh(one[0] * 4.);
    HarmonicPathCorrection singular(one, 8., {0.}, {{0, direction, -1. / g}},
                                    M(1, 0));
    check(singular.inertia().unresolved == 1, "An exact phase pole is hidden");
    bool rejected = false;
    try {
        singular.logAbsDeterminantRatio();
    } catch (const std::domain_error&) {
        rejected = true;
    }
    check(rejected, "An unresolved determinant is assigned a finite logarithm");
    V stiff(1);
    stiff << 1e12;
    HarmonicPathCorrection fixed(stiff, 1., {0.}, {}, M::Identity(1, 1));
    check(
        fixed.inertia().unresolved == 0 &&
            std::abs(fixed.logAbsDeterminantRatio() + std::log(2e12)) < 1e-12,
        "Constraint units turn a resolved harmonic density into a phase pole");
    V many = V::LinSpaced(1000, .5, 3.5), few(3);
    few << many[0], many[499], many[999];
    std::vector<double> nodes{0., .13, .7, 2.1, 7.9};
    V aw = V::Zero(1000), bw = V::Zero(1000);
    aw[0] = a[0];
    aw[499] = a[1];
    aw[999] = a[2];
    bw[0] = b[0];
    bw[499] = b[1];
    bw[999] = b[2];
    HarmonicPathCorrection compact(few, 20., nodes, {{1, a, -.2}, {3, b, .1}},
                                   M(15, 0));
    HarmonicPathCorrection wide(many, 20., nodes, {{1, aw, -.2}, {3, bw, .1}},
                                M(5000, 0));
    check(std::abs(compact.logAbsDeterminantRatio() -
                   wide.logAbsDeterminantRatio()) < 1e-12,
          "Harmonic spectator modes change the reduced fluctuation ratio");
    check(wide.reducedDimension() == 2 && wide.nodalDimension() == 5000,
          "The reference bath is expanded into a dense nodal factorization");
    std::cout << "nonuniform_harmonic_reference=passed signed_inertia=passed "
                 "constraints=passed positional_covariance=passed\n";
    std::cout << "nodal_coordinates=" << wide.nodalDimension()
              << " factored_dimension=" << wide.reducedDimension() << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
