#include <iostream>

#include "gpr/quantum/HarmonicPathCorrection.h"
#include "gpr/quantum/PositiveArcAction.h"
using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
int main()
{
    try {
        const std::size_t n = 5;
        const Eigen::Index d = 3;
        const double period = 150., duration = 2.1, hbar = .064;
        const std::vector<double> weights{.2, .3, .25, .25};
        V frequencies(3);
        frequencies << 1., 100., 100000.;
        const M well = frequencies.array().square().matrix().asDiagonal();
        const PositiveArcAction action(well, period, hbar, weights);
        const auto modal = action.referenceModalGreen(duration);
        std::vector<double> times(n, 0.);
        for (std::size_t j = 0; j + 1 < n; ++j)
            times[j + 1] = times[j] + duration * weights[j];
        M phase = M::Zero(n * d, 1);
        phase(0, 0) = 1.;
        V direction = V::Zero(d);
        direction[0] = 1.;
        direction[1] = .001;
        const std::vector<HarmonicPointCurvature> updates{{2, direction, -20.}};
        const HarmonicPathCorrection saddle(frequencies, period, times, updates,
                                            phase, {}, 1e-12, modal);
        const V section = saddle.stableSectionNormal();
        M normals(n * d, 2);
        normals.col(0) = phase;
        normals.col(1) = section;
        const HarmonicPathCorrection model(frequencies, period, times, updates,
                                           normals, {}, 1e-12, modal);
        const HarmonicPathCorrection nodal(frequencies, period, times, {},
                                           normals, {}, 1e-12, modal);
        const HarmonicPathCorrection exact(frequencies, period, times, {},
                                           normals);
        const double spectator = hbar / (2 * frequencies[2]);
        double error = 0, minimum = 1e100;
        for (std::size_t j = 0; j < n; ++j) {
            const M correction = exact.marginalCovariance(j, hbar) -
                                 nodal.marginalCovariance(j, hbar);
            const M covariance = model.marginalCovariance(j, hbar) + correction;
            const Eigen::SelfAdjointEigenSolver<M> a(correction), b(covariance);
            if (a.info() != Eigen::Success || b.info() != Eigen::Success ||
                a.eigenvalues().minCoeff() < -1e-11 ||
                b.eigenvalues().minCoeff() < -1e-11)
                throw std::runtime_error(
                    "Reference covariance calibration loses positive "
                    "transverse probability");
            error = std::max(error, std::abs(covariance(2, 2) / spectator - 1));
            minimum = std::min(minimum, b.eigenvalues().minCoeff());
            if (nodal.marginalCovariance(j, hbar)(2, 2) > .01 * spectator)
                throw std::runtime_error(
                    "The stiff spectator control does not resolve its "
                    "primitive covariance deficit");
        }
        if (error > 1e-10)
            throw std::runtime_error(
                "Reference calibration fails exact stiff-spectator "
                "cancellation");
        std::cout << "spectator_frequency=" << frequencies[2]
                  << " exact_spectator_variance=" << spectator
                  << " relative_variance_error=" << error
                  << " minimum_section_covariance_eigenvalue=" << minimum
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
