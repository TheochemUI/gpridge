// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>

#include "gpr/neb/GPNEB.h"
#include "managers/MpiLifetime.h"

int main(int argc, char** argv)
{
    gpr::MpiLifetime runtime(argc, argv);
    const bool early = argc > 1 && std::string(argv[1]) == "early";
    int calls = 0;
    int ticks = 0;
    const auto epoch = gpr::WallClockLimit::Clock::time_point{};
    auto limit =
        std::make_shared<gpr::WallClockLimit>(early ? 0.005 : 0.025, [&] {
            return epoch +
                   std::chrono::milliseconds(10 * (early ? ticks : calls));
        });
    if (early) ticks = 1;
    Eigen::VectorXd initial = Eigen::VectorXd::Zero(6);
    initial(5) = 1.0;
    Eigen::VectorXd final_state = initial;
    final_state(5) = 1.3;
    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::Standard;
    config.n_atoms = 2;
    config.moving_atoms = {1, 1};
    config.use_idpp = false;
    config.climbing_image = false;
    config.force_stop_certificate = false;
    config.max_outer_iter = 8;
    config.max_inner_iter_gp = 16;
    config.conv_tol = 1e-12;
    config.verbose = false;
    config.wall_clock_limit = limit;
    const auto oracle = [&](const Eigen::VectorXd& position)
        -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        const Eigen::Vector3d separation =
            position.tail<3>() - position.head<3>();
        Eigen::VectorXd gradient(6);
        gradient.head<3>() = -separation;
        gradient.tail<3>() = separation;
        return {0.5 * separation.squaredNorm(), gradient};
    };
    int passed = 0;
    try {
        const auto result =
            gpr::neb::gpNEB(oracle, initial, final_state, 3, config);
        passed =
            !result.converged && result.path && calls <= 3 &&
            result.stop_reason == gpr::neb::GPNEBStopReason::WallClockLimit;
        if (early)
            passed = passed && calls == 0 && std::isnan(result.barrier_energy);
        else
            passed = passed && result.path->image(0).evaluated &&
                     result.path->image(2).evaluated;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }
    // Every rank must leave the search before the completion collective.
    MPI_Barrier(MPI_COMM_WORLD);
    int all_passed = 0;
    MPI_Allreduce(&passed, &all_passed, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    int total_calls = 0;
    MPI_Allreduce(&calls, &total_calls, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
        std::cout << "case=" << (early ? "early" : "skew")
                  << " passed=" << all_passed << " actual_calls=" << total_calls
                  << '\n';
    return all_passed ? 0 : 1;
}
