// SPDX-License-Identifier: MIT
#include <Eigen/LU>
#include <iostream>
#include <stdexcept>

#include "gpr/quantum/CentroidResponseFit.h"
namespace {
using Matrix = Eigen::MatrixXd;
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
void recover(const Matrix& response, const Matrix& forcing, double beta)
{
    using gpr::quantum::bathresponse::fitCentroidResponse;
    const Matrix yy = response * forcing * response + response / beta;
    const Matrix ya = -response * forcing;
    for (bool rescale: {false, true}) {
        Matrix units = Matrix::Identity(response.rows(), response.rows());
        if (rescale) {
            units(0, 0) = 1e-8;
            units(units.rows() - 1, units.rows() - 1) = 1e8;
        }
        const Matrix undo = units.inverse();
        const auto fit = fitCentroidResponse(
            undo * forcing * undo, units * yy * units, units * ya * undo, beta);
        require((undo * fit.response * undo - response).norm() <
                    3e-10 * response.norm(),
                "Centroid Riccati response differs from the generating "
                "physical response");
        require(
            (undo * fit.conditionalCovariance * undo - response / beta).norm() <
                3e-10 * (response / beta).norm(),
            "Centroid conditional noise does not have covariance R/beta");
        require(fit.relativeScoreResidual < 3e-11,
                "Centroid response fails its moment equation");
        require(fit.scaledMeanResidual < 3e-9,
                "Conditional centroid mean is inconsistent");
    }
}
}  // namespace
int main()
{
    try {
        using gpr::quantum::bathresponse::fitCentroidResponse;
        Matrix response(3, 3), forcing(3, 3);
        response << 2., .3, .2, .3, 1.5, -.1, .2, -.1, 1.;
        forcing << 1., .2, .1, .2, .5, .3, .1, .3, 1.7;
        require((response * forcing - forcing * response).norm() > .1,
                "Response fixture must exercise noncommuting moments");
        for (double beta: {.01, 1., 2320.903624310064})
            recover(response, forcing, beta);
        Matrix singular = Matrix::Zero(3, 3);
        singular(0, 0) = 2.;
        singular(1, 1) = .5;
        recover(response, singular, 1.);
        recover(response, Matrix::Zero(3, 3), 2320.903624310064);
        Matrix rankTwo = Matrix::Zero(3, 3);
        rankTwo(0, 0) = 2.;
        rankTwo(1, 1) = .5;
        recover(rankTwo, forcing, 1.);
        const Matrix yy = response * forcing * response + response;
        const auto inconsistent =
            fitCentroidResponse(forcing, yy, Matrix::Zero(3, 3), 1.);
        require(inconsistent.scaledMeanResidual > .9,
                "A solved moment equation must not hide an inconsistent "
                "conditional mean");
        bool rejected = false;
        try {
            fitCentroidResponse(-forcing, yy, Matrix::Zero(3, 3), 1.);
        } catch (const std::domain_error&) {
            rejected = true;
        }
        require(rejected, "Indefinite physical forcing moment accepted");
        rejected = false;
        try {
            fitCentroidResponse(forcing, yy, yy, 0.);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "Zero physical temperature inverse accepted");
        std::cout << "noncommuting_centroid_response=passed\n"
                  << "positive_unit_congruence=passed\n"
                  << "singular_forcing_and_density=passed\n"
                  << "independent_mean_check=passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
