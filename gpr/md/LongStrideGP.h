// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_MD_LONGSTRIDEGP_H_
#define GPR_MD_LONGSTRIDEGP_H_

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <cstddef>
#include <limits>

#include "DynamicsError.h"

namespace gpr::md {

/// Shared-kernel, multi-output Gaussian process for a phase-space flow map.
///
/// Inputs are one complete phase-space state. Outputs are the mass-scaled
/// displacement and future mass-scaled momentum used by FlashMD. Every output
/// shares one scalar squared-exponential posterior covariance, so fitting
/// factorizes the training kernel once and solves all flow-map components.
class LongStrideGP {
public:
    struct Config {
        double length_scale = 1.0;
        double signal_variance = 1.0;
        double noise_variance =
            64.0 * std::numeric_limits<double>::epsilon();

        [[nodiscard]] static Config defaults()
        {
            return {};
        }
        Config& with_length_scale(double value);
        Config& with_signal_variance(double value);
        Config& with_noise_variance(double value);
    };

    LongStrideGP(std::size_t input_dimension, std::size_t output_dimension);
    LongStrideGP(std::size_t input_dimension, std::size_t output_dimension,
                 Config config);

    void append(const Eigen::Ref<const Eigen::VectorXd>& input,
                const Eigen::Ref<const Eigen::VectorXd>& output);
    void fit();

    [[nodiscard]] bool fitted() const noexcept;
    [[nodiscard]] std::size_t trainingSize() const noexcept;

    /// Predict all outputs and their shared latent posterior variance.
    void predict(const Eigen::Ref<const Eigen::VectorXd>& input,
                 Eigen::VectorXd& mean, double& variance) const;

private:
    std::size_t input_dimension_;
    std::size_t output_dimension_;
    Config config_;
    Eigen::MatrixXd inputs_;
    Eigen::MatrixXd outputs_;
    Eigen::LLT<Eigen::MatrixXd> factor_;
    Eigen::MatrixXd weights_;
    Eigen::RowVectorXd output_mean_;
    Eigen::RowVectorXd output_scale_;
    bool fitted_ = false;

    [[nodiscard]] double kernel(
        const Eigen::VectorXd& left, const Eigen::VectorXd& right) const;
};

}  // namespace gpr::md

#endif
