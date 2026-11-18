// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "LongStrideGP.h"

#include <cmath>
#include <stdexcept>

namespace gpr::md {

LongStrideGP::LongStrideGP(std::size_t input_dimension,
                           std::size_t output_dimension)
    : LongStrideGP(input_dimension, output_dimension, Config{})
{
}

LongStrideGP::LongStrideGP(std::size_t input_dimension,
                           std::size_t output_dimension, Config config)
    : input_dimension_(input_dimension),
      output_dimension_(output_dimension),
      config_(config),
      inputs_(0, static_cast<Eigen::Index>(input_dimension)),
      outputs_(0, static_cast<Eigen::Index>(output_dimension))
{
    if (input_dimension_ == 0 || output_dimension_ == 0)
        throw std::invalid_argument("LongStrideGP dimensions must be positive");
    if (!(config_.length_scale > 0.0) ||
        !(config_.signal_variance > 0.0) ||
        !(config_.noise_variance >= 0.0))
        throw std::invalid_argument("LongStrideGP kernel parameters are invalid");
}

double LongStrideGP::kernel(const Eigen::VectorXd& left,
                            const Eigen::VectorXd& right) const
{
    const double distance2 = (left - right).squaredNorm();
    const double scale2 = config_.length_scale * config_.length_scale;
    return config_.signal_variance * std::exp(-0.5 * distance2 / scale2);
}

void LongStrideGP::append(const Eigen::Ref<const Eigen::VectorXd>& input,
                          const Eigen::Ref<const Eigen::VectorXd>& output)
{
    if (input.size() != static_cast<Eigen::Index>(input_dimension_) ||
        output.size() != static_cast<Eigen::Index>(output_dimension_))
        throw std::invalid_argument("LongStrideGP observation shape mismatch");
    if (!input.allFinite() || !output.allFinite())
        throw std::invalid_argument("LongStrideGP observation is non-finite");
    const Eigen::Index row = inputs_.rows();
    inputs_.conservativeResize(row + 1, Eigen::NoChange);
    outputs_.conservativeResize(row + 1, Eigen::NoChange);
    inputs_.row(row) = input.transpose();
    outputs_.row(row) = output.transpose();
    fitted_ = false;
}

void LongStrideGP::fit()
{
    const Eigen::Index count = inputs_.rows();
    if (count == 0)
        throw std::logic_error("LongStrideGP needs observations before fit");
    Eigen::MatrixXd covariance(count, count);
    for (Eigen::Index row = 0; row < count; ++row) {
        for (Eigen::Index column = 0; column <= row; ++column) {
            const double value =
                kernel(inputs_.row(row).transpose(),
                       inputs_.row(column).transpose());
            covariance(row, column) = value;
            covariance(column, row) = value;
        }
        covariance(row, row) += config_.noise_variance;
    }
    factor_.compute(covariance);
    if (factor_.info() != Eigen::Success)
        throw std::runtime_error("LongStrideGP covariance factorization failed");
    output_mean_ = outputs_.colwise().mean();
    Eigen::MatrixXd standardized = outputs_.rowwise() - output_mean_;
    output_scale_.resize(outputs_.cols());
    for (Eigen::Index column = 0; column < outputs_.cols(); ++column) {
        const double rms =
            std::sqrt(standardized.col(column).squaredNorm() /
                      static_cast<double>(count));
        output_scale_(column) = rms > 0.0 ? rms : 1.0;
        standardized.col(column) /= output_scale_(column);
    }
    weights_ = factor_.solve(standardized);
    if (factor_.info() != Eigen::Success || !weights_.allFinite())
        throw std::runtime_error("LongStrideGP posterior solve failed");
    fitted_ = true;
}

bool LongStrideGP::fitted() const noexcept
{
    return fitted_;
}

std::size_t LongStrideGP::trainingSize() const noexcept
{
    return static_cast<std::size_t>(inputs_.rows());
}

void LongStrideGP::predict(const Eigen::Ref<const Eigen::VectorXd>& input,
                           Eigen::VectorXd& mean, double& variance) const
{
    if (!fitted_) throw std::logic_error("LongStrideGP is not fitted");
    if (input.size() != static_cast<Eigen::Index>(input_dimension_) ||
        !input.allFinite())
        throw std::invalid_argument("LongStrideGP query shape is invalid");
    Eigen::VectorXd cross(inputs_.rows());
    for (Eigen::Index row = 0; row < inputs_.rows(); ++row)
        cross(row) = kernel(inputs_.row(row).transpose(), input);
    mean = weights_.transpose() * cross;
    mean.array() *= output_scale_.transpose().array();
    mean.array() += output_mean_.transpose().array();
    const Eigen::VectorXd solved = factor_.solve(cross);
    if (factor_.info() != Eigen::Success)
        throw std::runtime_error("LongStrideGP variance solve failed");
    const double latent =
        config_.signal_variance - cross.dot(solved);
    const double output_scale2 =
        output_scale_.array().square().maxCoeff();
    variance = (latent > 0.0 ? latent : 0.0) * output_scale2;
}

}  // namespace gpr::md
