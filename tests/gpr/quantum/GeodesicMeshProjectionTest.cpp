// SPDX-License-Identifier: MIT
#include <Eigen/Cholesky>
#include <iostream>

#include "gpr/quantum/GeodesicMeshProjection.h"
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
using namespace gpr::quantum;
namespace {
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}
V independent(const std::vector<V>& q, const std::vector<double>& weights)
{
    V result(q.size() - 2);
    for (std::size_t j = 1; j + 1 < q.size(); ++j)
        result[j - 1] = 2 *
                        (weights[j] * (q[j] - q[j - 1]).norm() -
                         weights[j - 1] * (q[j + 1] - q[j]).norm()) /
                        (weights[j] + weights[j - 1]);
    return result;
}
double difference(const std::vector<V>& a, const std::vector<V>& b)
{
    double value = 0.;
    for (std::size_t j = 0; j < a.size(); ++j)
        value += (a[j] - b[j]).squaredNorm();
    return std::sqrt(value);
}
}  // namespace
int main()
{
    try {
        std::vector<V> seed;
        for (int j = 0; j < 7; ++j) {
            const double x = double(j) / 6;
            V q(3);
            q << x, .25 * std::sin(std::acos(-1.) * x),
                .06 * std::sin(2 * std::acos(-1.) * x);
            seed.push_back(q);
        }
        const std::vector<double> weights = {1., .8, 1.2, .9, 1.1, 1.};
        const auto projected = retractGeodesicMesh(seed, weights, 1e-13);
        require(independent(projected, weights).cwiseAbs().maxCoeff() < 2e-12,
                "Geodesic retraction fails the prescribed chord-length "
                "constraints");
        require((projected.front() - seed.front()).norm() == 0. &&
                    (projected.back() - seed.back()).norm() == 0.,
                "Geodesic mesh projection changes an endpoint");
        require(difference(projected, retractGeodesicMesh(projected, weights,
                                                          1e-13)) < 1e-13,
                "Geodesic mesh retraction is not idempotent");
        auto weighted = weights;
        for (auto& w: weighted)
            w *= 1e120;
        require(difference(projected,
                           retractGeodesicMesh(seed, weighted, 1e-13)) < 2e-11,
                "Geodesic mesh depends on the common weight scale");
        for (double units: {1e-8, 1e8}) {
            auto scaled = seed;
            for (auto& q: scaled)
                q *= units;
            auto result = retractGeodesicMesh(scaled, weights, units * 1e-13);
            for (auto& q: result)
                q /= units;
            require(difference(result, projected) < 2e-11,
                    "Geodesic mesh depends on spatial units");
        }
        constexpr Eigen::Index columns = 15;
        M jacobian(5, columns);
        const double h = 1e-5;
        for (Eigen::Index k = 0; k < columns; ++k) {
            auto plus = projected, minus = projected;
            plus[1 + k / 3][k % 3] += h;
            minus[1 + k / 3][k % 3] -= h;
            jacobian.col(k) =
                (independent(plus, weights) - independent(minus, weights)) /
                (2 * h);
        }
        V raw(columns);
        for (Eigen::Index k = 0; k < columns; ++k)
            raw[k] = std::sin(.73 * (k + 1));
        const M normal = jacobian * jacobian.transpose();
        const V multiplier = normal.ldlt().solve(jacobian * raw);
        V tangent = raw - jacobian.transpose() * multiplier;
        tangent.normalize();
        double error[2];
        for (int i = 0; i < 2; ++i) {
            const double step = i ? .0005 : .001;
            auto perturbed = projected;
            for (Eigen::Index k = 0; k < columns; ++k)
                perturbed[1 + k / 3][k % 3] += step * tangent[k];
            error[i] = difference(
                perturbed, retractGeodesicMesh(perturbed, weights, 1e-13));
        }
        std::cout << "quadratic_retraction_errors=" << error[0] << ','
                  << error[1] << '\n';
        require(error[0] > 1e-12 && error[1] / error[0] > .15 &&
                    error[1] / error[0] < .35,
                "Mesh retraction does not preserve a constraint-tangent step "
                "to first order");
        auto halfway = seed;
        for (std::size_t j = 0; j < seed.size(); ++j)
            halfway[j] = .6 * projected[j] + .4 * seed[j];
        const V target = .4 * independent(seed, weights);
        const auto continued =
            retractGeodesicMesh(halfway, weights, 1e-13, target);
        require(
            (independent(continued, weights) - target).cwiseAbs().maxCoeff() <
                2e-12,
            "Mesh retraction does not preserve the prescribed infeasibility "
            "continuation");
        std::cout << "endpoints_units_and_infeasible_continuation=passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
