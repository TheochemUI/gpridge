// SPDX-License-Identifier: MIT
#include <iostream>
#include <limits>

#include "gpr/quantum/ZeroEnergyGeodesic.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool yes) {
            ++checks;
            if (!yes)
                throw std::runtime_error("Geodesic regrid check " +
                                         std::to_string(checks));
        };
        auto reject = [&](const auto& call) {
            bool refused = false;
            try {
                call();
            } catch (const std::exception&) {
                refused = true;
            }
            check(refused);
        };
        V a(2), b(2), c(2);
        a << 0, 0;
        b << 1, 0;
        c << 1, 3;
        const std::vector<V> path{a, b, c};
        const auto sampled = regridGeodesicPath(path, {1, 1, 2});
        check(sampled.size() == 4);
        check((sampled.front().array() == a.array()).all());
        check((sampled.back().array() == c.array()).all());
        V expected(2);
        expected << 1, 1;
        check((sampled[1] - b).norm() < 1e-14);
        check((sampled[2] - expected).norm() < 1e-14);
        const auto scaled = regridGeodesicPath(path, {10, 10, 20});
        for (std::size_t j = 0; j < sampled.size(); ++j)
            check((sampled[j] - scaled[j]).norm() < 1e-14);
        const auto identity = regridGeodesicPath(path, {1, 3});
        for (std::size_t j = 0; j < path.size(); ++j)
            check((path[j] - identity[j]).norm() < 1e-14);
        const auto uniform = regridGeodesicPath(path);
        expected << 1, 1;
        check((uniform[1] - expected).norm() < 1e-14);
        V translated(2);
        translated << 4, -7;
        std::vector<V> shifted;
        for (const auto& p: path)
            shifted.push_back(p + translated);
        const auto shiftedGrid = regridGeodesicPath(shifted, {1, 1, 2});
        for (std::size_t j = 0; j < sampled.size(); ++j)
            check((shiftedGrid[j] - sampled[j] - translated).norm() < 1e-14);
        const auto endpoints = regridGeodesicPath(path, {1});
        check(endpoints.size() == 2);
        check((endpoints.front() - a).norm() == 0 &&
              (endpoints.back() - c).norm() == 0);
        b << 2, 0;
        c << 2, 3;
        const auto massChart = regridGeodesicPath({a, b, c}, {1, 3, 1});
        expected << 1, 0;
        check((massChart[1] - expected).norm() < 1e-14);
        expected << 2, 2;
        check((massChart[2] - expected).norm() < 1e-14);
        reject([&] { regridGeodesicPath({a}); });
        reject([&] { regridGeodesicPath({a, a, c}); });
        reject([&] { regridGeodesicPath(path, {1, 0}); });
        reject([&] { regridGeodesicPath(path, {-1, 2}); });
        reject([&] {
            regridGeodesicPath(path,
                               {1, std::numeric_limits<double>::infinity()});
        });
        auto invalid = path;
        invalid[1][0] = std::numeric_limits<double>::quiet_NaN();
        reject([&] { regridGeodesicPath(invalid); });
        std::cout << checks
                  << " graded arclength, mass-chart, endpoint identity and "
                     "geometry-only resampling checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
