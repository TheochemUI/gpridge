// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <mpi.h>

#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

#include "../../../gpr/ml/AtomicInducingPosterior.h"

namespace {
using gpr::AtomicEnvironments;
using gpr::AtomicInducingPosterior;
using gpr::Observation;
using Matrix = gpr::EigenMatrix;
using Vector = Eigen::VectorXd;

AtomicEnvironments descriptor(const Vector& x)
{
    AtomicEnvironments result;
    result.atomic_numbers = {78, 78};
    result.values.resize(2, 2);
    result.values << x(0), x(1), x(2), x(0) * x(1);
    result.jacobians.assign(2, Matrix::Zero(3, 2));
    result.jacobians[0](0, 0) = 1.0;
    result.jacobians[0](1, 1) = 1.0;
    result.jacobians[1](2, 0) = 1.0;
    result.jacobians[1](0, 1) = x(1);
    result.jacobians[1](1, 1) = x(0);
    return result;
}

Observation observations()
{
    Observation result;
    result.R.resize(3, 3);
    result.R << 0.2, -0.4, 0.1, -0.3, 0.5, 0.6, 0.7, 0.1, -0.2;
    result.E.resize(1, 3);
    result.E << 0.6, -0.1, 0.3;
    result.G = Matrix::Zero(3, 3);
    return result;
}

AtomicInducingPosterior::Basis basis()
{
    AtomicInducingPosterior::Basis result;
    result.atomic_numbers = {78, 78};
    result.values.resize(2, 2);
    result.values << 0.0, 0.0, 0.5, -0.2;
    return result;
}

bool fit(AtomicInducingPosterior& model,
         const gpr::SpeciesEnvironmentKernel::Descriptor& callback)
{
    model.prepare(observations(), callback, basis());
    return model.fit(model.initialParameters(1.0, {{78, 1.0}}, 0.1, 0.1));
}

void printFailure(int rank, const char* message)
{
    if (rank == 0) std::cerr << message << '\n';
}
}  // namespace

int main(int argc, char** argv)
{
    int provided = MPI_THREAD_SINGLE;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) !=
        MPI_SUCCESS) {
        std::cerr
            << "MPI_Init_thread failed while requesting MPI_THREAD_MULTIPLE\n";
        return 1;
    }

    int rank = 0, ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (provided < MPI_THREAD_MULTIPLE) {
        printFailure(rank,
                     "MPI_THREAD_MULTIPLE is required for the lock-scope "
                     "regression");
        MPI_Finalize();
        return 1;
    }
    if (ranks != 2) {
        printFailure(rank,
                     "the lock-scope regression requires exactly two ranks");
        MPI_Finalize();
        return 1;
    }

    MPI_Comm callback_comm = MPI_COMM_NULL, worker_comm = MPI_COMM_NULL;
    if (MPI_Comm_dup(MPI_COMM_WORLD, &callback_comm) != MPI_SUCCESS ||
        MPI_Comm_dup(MPI_COMM_WORLD, &worker_comm) != MPI_SUCCESS) {
        printFailure(rank, "could not duplicate MPI communicators");
        if (callback_comm != MPI_COMM_NULL) MPI_Comm_free(&callback_comm);
        MPI_Finalize();
        return 1;
    }

    bool local_success = true;
    try {
        AtomicInducingPosterior nested;
        std::atomic<bool> nested_armed{false};
        if (!fit(nested, [&](const Vector& x) {
                if (nested_armed && MPI_Barrier(worker_comm) != MPI_SUCCESS)
                    throw std::runtime_error(
                        "worker callback collective failed");
                return descriptor(x);
            })) {
            local_success = false;
        }

        std::promise<bool> nested_finished;
        auto finished = nested_finished.get_future();
        std::thread worker;
        bool completed_before_timeout = false;
        bool started = false;
        std::atomic<bool> armed{false};
        const auto callback = [&](const Vector& x) {
            if (armed && !started) {
                started = true;
                if (MPI_Barrier(callback_comm) != MPI_SUCCESS)
                    throw std::runtime_error("callback collective failed");
                worker = std::thread([&]() {
                    try {
                        Observation image;
                        image.R = observations().R.topRows(1);
                        nested.calculatePotential(image);
                        nested_finished.set_value(true);
                    } catch (...) {
                        nested_finished.set_value(false);
                    }
                });
                completed_before_timeout =
                    finished.wait_for(std::chrono::seconds(5)) ==
                    std::future_status::ready;
            }
            return descriptor(x);
        };

        AtomicInducingPosterior outer;
        if (!fit(outer, callback)) local_success = false;
        Observation image;
        image.R = observations().R.topRows(1);
        nested_armed = true;
        armed = true;
        outer.calculatePotential(image);
        if (worker.joinable()) worker.join();
        if (!completed_before_timeout || !finished.get()) local_success = false;
    } catch (const std::exception& error) {
        std::cerr << "rank " << rank << ": " << error.what() << '\n';
        local_success = false;
    }

    int local = local_success ? 1 : 0, global = 0;
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!global)
        printFailure(rank,
                     "a descriptor callback waited for a serial Eigen guard");

    MPI_Comm_free(&worker_comm);
    MPI_Comm_free(&callback_comm);
    MPI_Finalize();
    return global ? 0 : 1;
}
