// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_BO_LATTICE_BAYESIAN_CUBATURE_H_
#define GPR_BO_LATTICE_BAYESIAN_CUBATURE_H_

#include <Eigen/Dense>
#include <complex>
#include <vector>

namespace gpr::bo {

/// Discrete Fourier transform of any length. Powers of two use an iterative
/// radix-2 transform; other lengths use Bluestein's chirp-z algorithm on a
/// power-of-two convolution. Twiddle factors are evaluated from reduced
/// integer phases, so there is no recurrence error growth. The inverse is
/// scaled by 1/n.
[[nodiscard]] std::vector<std::complex<double>> discreteFourierTransform(
    std::vector<std::complex<double>> values, bool inverse);

/// Shift-invariant Bernoulli kernel on the unit torus,
///   K(t) = prod_d [1 + eta_d * omega_r(t_d)],
///   omega_r(t) = (-1)^(r+1) (2 pi)^(2r) B_{2r}({t}) / (2r)!
///              = 2 sum_{h >= 1} cos(2 pi h t) / h^(2r),
/// so the Fourier coefficient at frequency h is prod_d eta_d / |h_d|^(2r) and
/// the zero mode is one. The kernel mean over the unit cube is the constant
/// one, and the double integral is one.
struct LatticeKernelSpec {
    /// Smoothness order r in {1, 2, 3}.
    int order = 2;
    /// Shape eta_d > 0 per coordinate.
    Eigen::VectorXd shape;
    /// Signal variance s^2 > 0 multiplying the kernel.
    double scale = 1.0;
    /// Noise variance sigma^2 >= 0 added to every datum.
    double noise_variance = 0.0;
};

struct LatticePosterior {
    double mean = 0.0;
    double variance = 0.0;
};

struct LatticeFitConfig {
    /// Search interval for eta, [eta_center / f, eta_center * f]. Zero
    /// selects f = 1e4.
    double shape_range_factor = 0.0;
    /// Search interval for the scale, [mean square / f, mean square * f].
    /// Zero selects f = 1e4.
    double scale_range_factor = 0.0;
    /// Golden-section tolerance on the logarithms; zero selects sqrt(eps).
    double log_tolerance = 0.0;
    /// Coordinate sweeps; each sweep fits the scale, then one shared eta.
    int sweeps = 6;
    /// A sweep that raises the log marginal likelihood by less than this
    /// stops the search. Zero selects 1e-6.
    double sweep_tolerance = 0.0;
    bool constant_mean = true;
};

/// Bayesian cubature on a rank-1 lattice (Jagadeeswaran and Hickernell,
/// 2019). The Gram matrix of a shift-invariant kernel on lattice nodes is
/// circulant, so linear solves, the log determinant and the marginal
/// likelihood are exact in O(n log n) with the FFT. With a flat prior on a
/// constant mean the posterior mean is the sample mean, and the posterior
/// variance is the squared worst-case error (lambda_0 s^2 + sigma^2) / n - s^2.
class LatticeBayesianCubature {
public:
    LatticeBayesianCubature(long long n,
                            std::vector<long long> generating_vector,
                            Eigen::VectorXd shift, LatticeKernelSpec spec);

    [[nodiscard]] long long size() const noexcept
    {
        return n_;
    }
    [[nodiscard]] int dimension() const noexcept
    {
        return static_cast<int>(generating_vector_.size());
    }
    [[nodiscard]] const LatticeKernelSpec& spec() const noexcept
    {
        return spec_;
    }
    /// x_i = frac(i z / n + shift), one row per node.
    [[nodiscard]] Eigen::MatrixXd points() const;
    /// First column c_m = s^2 K(frac(m z / n)) + sigma^2 delta_m0 of the
    /// circulant matrix.
    [[nodiscard]] const Eigen::VectorXd& firstColumn() const noexcept
    {
        return column_;
    }
    /// Eigenvalues lambda_k = sum_m c_m cos(2 pi m k / n) of the circulant.
    [[nodiscard]] const Eigen::VectorXd& eigenvalues() const noexcept
    {
        return eigenvalues_;
    }

    /// Solves (s^2 K + sigma^2 I) x = b exactly through the FFT.
    [[nodiscard]] Eigen::VectorXd solve(
        const Eigen::Ref<const Eigen::VectorXd>& b) const;

    [[nodiscard]] LatticePosterior integrate(
        const Eigen::Ref<const Eigen::VectorXd>& values,
        bool constant_mean = true) const;
    /// Restricted log marginal likelihood when constant_mean is true, the
    /// ordinary one otherwise.
    [[nodiscard]] double logMarginalLikelihood(
        const Eigen::Ref<const Eigen::VectorXd>& values,
        bool constant_mean = true) const;
    /// Posterior of f(x) at an arbitrary point of the unit cube.
    [[nodiscard]] LatticePosterior predict(
        const Eigen::Ref<const Eigen::VectorXd>& x,
        const Eigen::Ref<const Eigen::VectorXd>& values,
        bool constant_mean = true) const;

    /// Kernel value K(t) with unit scale.
    [[nodiscard]] static double kernel(
        int order, const Eigen::Ref<const Eigen::VectorXd>& shape,
        const Eigen::Ref<const Eigen::VectorXd>& t);
    /// One-dimensional factor omega_r(t).
    [[nodiscard]] static double omega(int order, double t);

    /// Component-by-component search for a generating vector that minimises
    /// the squared worst-case error (1/n) sum_i prod_d (1 + eta_d omega(i z_d /
    /// n)) - 1 one coordinate at a time. z_1 = 1; candidates are the integers
    /// in [1, n) coprime to n, so the lattice has full period n.
    [[nodiscard]] static std::vector<long long> constructGeneratingVector(
        long long n, int order, const Eigen::Ref<const Eigen::VectorXd>& shape);

    /// Maximises the restricted log marginal likelihood over the scale and
    /// one shared shape eta, starting from `initial`.
    [[nodiscard]] static LatticeKernelSpec fit(
        long long n, const std::vector<long long>& generating_vector,
        const Eigen::Ref<const Eigen::VectorXd>& values,
        const LatticeKernelSpec& initial, const LatticeFitConfig& config = {});

private:
    long long n_;
    std::vector<long long> generating_vector_;
    Eigen::VectorXd shift_;
    LatticeKernelSpec spec_;
    Eigen::VectorXd column_;
    Eigen::VectorXd eigenvalues_;
};

}  // namespace gpr::bo

#endif  // GPR_BO_LATTICE_BAYESIAN_CUBATURE_H_
