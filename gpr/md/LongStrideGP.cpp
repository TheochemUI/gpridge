// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "LongStrideGP.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace gpr::md {

namespace {

void require_positive(double value, const char* name)
{
    if (!(value > 0.0) || !std::isfinite(value))
        throw DynamicsError(std::string(name) + " must be finite and positive");
}

}  // namespace

LongStrideGP::Config& LongStrideGP::Config::with_length_scale(double value)
{
    require_positive(value, "length_scale");
    length_scale = value;
    return *this;
}

LongStrideGP::Config& LongStrideGP::Config::with_signal_variance(double value)
{
    require_positive(value, "signal_variance");
    signal_variance = value;
    return *this;
}

LongStrideGP::Config& LongStrideGP::Config::with_noise_variance(double value)
{
    if (!(value >= 0.0) || !std::isfinite(value))
        throw DynamicsError("noise_variance must be finite and non-negative");
    noise_variance = value;
    return *this;
}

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
        throw DynamicsError("LongStrideGP dimensions must be positive");
    require_positive(config_.length_scale, "length_scale");
    require_positive(config_.signal_variance, "signal_variance");
    if (!(config_.noise_variance >= 0.0) || !std::isfinite(config_.noise_variance))
        throw DynamicsError("noise_variance must be finite and non-negative");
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
        throw DynamicsError("LongStrideGP observation shape mismatch");
    if (!input.allFinite() || !output.allFinite())
        throw DynamicsError("LongStrideGP observation is non-finite");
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
        throw DynamicsError("LongStrideGP needs observations before fit");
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
        throw DynamicsError("LongStrideGP covariance factorization failed");
    output_mean_ = outputs_.colwise().mean();
    Eigen::MatrixXd standardized = outputs_.rowwise() - output_mean_;
    output_scale_.resize(outputs_.cols());
    for (Eigen::Index column = 0; column < outputs_.cols(); ++column) {
        const double rms =
            std::sqrt(standardized.col(column).squaredNorm() /
                      static_cast<double>(count));
        if (!(rms >= 0.0) || !std::isfinite(rms))
            throw DynamicsError("LongStrideGP output scale is not finite");
        // A constant component is already the column mean. Leave its
        // standardized column at zero and its scale at zero so it cannot
        // inflate the shared posterior variance.
        output_scale_(column) = rms;
        if (rms > 0.0) standardized.col(column) /= rms;
    }
    weights_ = factor_.solve(standardized);
    if (factor_.info() != Eigen::Success || !weights_.allFinite())
        throw DynamicsError("LongStrideGP posterior solve failed");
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
    if (!fitted_) throw DynamicsError("LongStrideGP is not fitted");
    if (input.size() != static_cast<Eigen::Index>(input_dimension_) ||
        !input.allFinite())
        throw DynamicsError("LongStrideGP query shape is invalid");
    Eigen::VectorXd cross(inputs_.rows());
    for (Eigen::Index row = 0; row < inputs_.rows(); ++row)
        cross(row) = kernel(inputs_.row(row).transpose(), input);
    mean = weights_.transpose() * cross;
    mean.array() *= output_scale_.transpose().array();
    mean.array() += output_mean_.transpose().array();
    const Eigen::VectorXd solved = factor_.solve(cross);
    if (factor_.info() != Eigen::Success)
        throw DynamicsError("LongStrideGP variance solve failed");
    const double latent = config_.signal_variance - cross.dot(solved);
    if (!(latent >= 0.0) || !std::isfinite(latent))
        throw PosteriorVarianceError(
            "LongStrideGP posterior variance is not finite and non-negative");
    const double output_scale2 = output_scale_.size() == 0
                                     ? 0.0
                                     : output_scale_.array().square().maxCoeff();
    variance = latent * output_scale2;
    if (!std::isfinite(variance))
        throw PosteriorVarianceError(
            "LongStrideGP posterior variance is not finite");
}

}  // namespace gpr::md
