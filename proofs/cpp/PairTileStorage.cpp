// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef EIGEN_RUNTIME_NO_MALLOC
#error "Compile this audit with EIGEN_RUNTIME_NO_MALLOC."
#endif

#include "../../gpr/ml/gp/PairLocalKernel.h"

#ifdef EIGEN_NO_DEBUG
#error "The Eigen allocation audit requires enabled assertions."
#endif

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

class ForbidEigenAllocation {
public:
    ForbidEigenAllocation()
    {
        Eigen::internal::set_is_malloc_allowed(false);
    }
    ~ForbidEigenAllocation()
    {
        Eigen::internal::set_is_malloc_allowed(true);
    }
};
}  // namespace

int main(int argc, char** argv)
{
    require(argc == 2, "expected a binary trace output path");
    gpr::pairlocal::Geometry geometry;
    geometry.n_conf = 2;
    geometry.dof = 6;
    geometry.n_pt = 1;
    geometry.pairs = {{0, 1, 0}};
    geometry.q.resize(2, 1);
    geometry.q << 1.0, 0.5;
    geometry.grad.resize(2, 3);
    geometry.grad << 1.0, 0.0, 0.0, 0.25, 0.0, 0.0;
    geometry.valid = true;
    gpr::pairlocal::Weights weights;
    weights.magnitude = 2.0;
    weights.inverse_square = Eigen::VectorXd::Constant(1, 2.0);
    weights.valid = true;
    gpr::pairlocal::TileEvaluator evaluator(geometry, weights);
    Eigen::MatrixXd fresh, reused(7, 7), derivative;
    std::ofstream trace(argv[1], std::ios::binary);
    require(trace.good(), "cannot open tile trace");
    for (Eigen::Index i = 0; i < 2; ++i) {
        for (Eigen::Index j = 0; j < 2; ++j) {
            evaluator.prepare(i, j);
            evaluator.tile(0, fresh);
            evaluator.tile(1, derivative);
            reused.setConstant(std::numeric_limits<double>::quiet_NaN());
            {
                ForbidEigenAllocation guard;
                evaluator.tile(0, reused);
            }
            require(std::memcmp(fresh.data(), reused.data(),
                                fresh.size() * sizeof(double)) == 0,
                    "reused covariance differs from fresh storage");
            for (const auto* matrix: {&reused, &derivative})
                trace.write(reinterpret_cast<const char*>(matrix->data()),
                            matrix->size() * sizeof(double));
        }
    }
    evaluator.prepare(0, 1);
    evaluator.tile(0, reused);
    evaluator.tile(1, derivative);
    const double k = 2.0 * std::exp(-0.5);
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(7, 7);
    covariance(0, 0) = k;
    covariance(0, 1) = 0.5 * k;
    covariance(0, 4) = -0.5 * k;
    covariance(1, 0) = -2.0 * k;
    covariance(4, 0) = 2.0 * k;
    require((reused.array() == covariance.array()).all(),
            "two-atom covariance identity failed");
    Eigen::MatrixXd length_derivative = covariance;
    length_derivative.row(0).tail(6) *= -1.0;
    length_derivative.col(0).tail(6) *= -1.0;
    length_derivative(1, 1) = 2.0 * k;
    length_derivative(1, 4) = -2.0 * k;
    length_derivative(4, 1) = -2.0 * k;
    length_derivative(4, 4) = 2.0 * k;
    require((derivative.array() == length_derivative.array()).all(),
            "two-atom log-length derivative identity failed");
    trace.close();
    require(trace.good(), "cannot finish tile trace");
}
