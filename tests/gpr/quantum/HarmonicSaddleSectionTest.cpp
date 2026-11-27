#include <Eigen/QR>
#include <iostream>

#include "gpr/quantum/HarmonicPathCorrection.h"
#include "gpr/quantum/HarmonicReference.h"
using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
int main()
{
    try {
        const std::size_t n = 5;
        const Eigen::Index d = 2;
        const double period = 5., hbar = .064;
        const std::vector<double> times{0., .2, .8, 1.5, 2.2};
        V frequencies(2);
        frequencies << 1., 2.;
        M rotation(2, 2);
        rotation << std::cos(.4), -std::sin(.4), std::sin(.4), std::cos(.4);
        const M well = rotation *
                       frequencies.array().square().matrix().asDiagonal() *
                       rotation.transpose();
        M phase = M::Zero(n * d, 1);
        phase(0, 0) = .1;
        phase(1, 0) = 1.;
        phase /= phase.norm();
        V second(2);
        second << .6, .8;
        const std::vector<HarmonicPointCurvature> updates{
            {2, rotation.col(0), -20.}, {1, rotation * second, .4}};
        const HarmonicPathCorrection saddle(frequencies, period, times, updates,
                                            phase, rotation);
        if (saddle.inertia().negative != 1 || saddle.inertia().unresolved)
            throw std::runtime_error(
                "The independent section control has no resolved saddle");
        const V section = saddle.stableSectionNormal();
        if (std::abs(section.norm() - 1) > 1e-12 ||
            std::abs(phase.col(0).dot(section)) > 1e-12)
            throw std::runtime_error(
                "Saddle section does not preserve the supplied phase plane");
        M normals(n * d, 2);
        normals << phase, section;
        const HarmonicPathCorrection stable(frequencies, period, times, updates,
                                            normals, rotation);
        if (stable.inertia().negative || stable.inertia().unresolved)
            throw std::runtime_error(
                "The constructed transverse section is not positive");
        M precision = M::Zero(n * d, n * d);
        for (std::size_t j = 0; j < n; ++j) {
            const auto next = (j + 1) % n;
            const double dt = next ? times[next] - times[j] : period - times[j];
            const HarmonicReference reference(well, dt);
            const auto& link = reference.kernel();
            precision.block(j * d, j * d, d, d) += link.A;
            precision.block(next * d, next * d, d, d) += link.rightEndpoint();
            precision.block(j * d, next * d, d, d) -= link.L;
            precision.block(next * d, j * d, d, d) -= link.L.transpose();
        }
        for (const auto& update: updates)
            precision.block(update.node * d, update.node * d, d, d) +=
                update.strength * update.direction *
                update.direction.transpose();
        const Eigen::HouseholderQR<M> qr(normals);
        const M basis = (qr.householderQ() * M::Identity(n * d, n * d))
                            .rightCols(n * d - 2);
        const M restricted = basis.transpose() * precision * basis;
        const Eigen::SelfAdjointEigenSolver<M> spectrum(restricted);
        if (spectrum.info() != Eigen::Success ||
            spectrum.eigenvalues().minCoeff() <= 0)
            throw std::runtime_error(
                "Independent dense section precision is not positive");
        const M expected =
            hbar * basis *
            restricted.ldlt().solve(M::Identity(n * d - 2, n * d - 2)) *
            basis.transpose();
        double error = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const M covariance = stable.marginalCovariance(j, hbar);
            error = std::max(
                error,
                (covariance - expected.block(j * d, j * d, d, d)).norm());
        }
        if (error > 1e-11)
            throw std::runtime_error(
                "Compact Gaussian section covariance differs from independent "
                "dense restriction");
        std::cout << "nodal_dimension=" << n * d
                  << " factored_dimension=" << stable.reducedDimension()
                  << " negative_after_section=" << stable.inertia().negative
                  << " covariance_error=" << error
                  << " dense_minimum_transverse_curvature="
                  << spectrum.eigenvalues().minCoeff() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
